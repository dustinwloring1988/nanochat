"""
Tests for model training/inference efficiency optimizations:
- Chunked cross-entropy (mean & none, with ignore_index=-1)
- Block activation checkpointing
- Zero torch.compile graph breaks
- GQA + Engine.generate vs GPT.generate equivalence (prefill last-token lm_head & KVCache._pos)
- FP8 _to_fp8 quantization accuracy
- Dataloader O(log N) best-fit packing
"""

import pytest
import torch
import torch.nn.functional as F
from unittest.mock import patch

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import Engine, KVCache
from nanochat.fp8 import _to_fp8
from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _make_tiny_gpt(n_kv_head=2):
    torch.manual_seed(123)
    cfg = GPTConfig(
        sequence_len=32,
        vocab_size=128,
        n_layer=4,
        n_head=4,
        n_kv_head=n_kv_head,
        n_embd=64,
        window_pattern="SSSL",
    )
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=DEVICE)
    model.init_weights()
    return model


def test_chunked_cross_entropy_and_grad_checkpoint_match_reference():
    model = _make_tiny_gpt(n_kv_head=2)
    x = torch.randint(0, 128, (2, 32), device=DEVICE)
    y = torch.randint(0, 128, (2, 32), device=DEVICE)
    # Include ignore_index=-1 tokens (as in SFT)
    y[0, :7] = -1
    y[1, 20:] = -1

    # Reference: unchunked, no activation checkpointing
    model.train()
    model.ce_chunk_size = 0
    model.grad_checkpoint_every = 0
    loss_ref = model(x, y)
    loss_ref.backward()
    grads_ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    rtol, atol = (1e-2, 1e-3) if COMPUTE_DTYPE == torch.bfloat16 else (1e-5, 1e-6)

    # Optimized: chunked CE (16 tokens/chunk -> 4 chunks) + activation checkpointing every 2 blocks and every 1 block
    for ckpt_every in (1, 2):
        model.zero_grad()
        model.ce_chunk_size = 16
        model.grad_checkpoint_every = ckpt_every
        loss_opt = model(x, y)
        loss_opt.backward()
        grads_opt = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-6)
        for name, grad_ref in grads_ref.items():
            torch.testing.assert_close(grads_opt[name], grad_ref, rtol=rtol, atol=atol)

    # Check loss_reduction='none' equivalence (used by evaluate_bpb)
    model.eval()
    with torch.no_grad():
        model.ce_chunk_size = 0
        loss_none_ref = model(x, y, loss_reduction="none")
        model.ce_chunk_size = 15  # non-divisible chunk size
        loss_none_opt = model(x, y, loss_reduction="none")
        assert loss_none_opt.shape == y.shape
        torch.testing.assert_close(loss_none_opt, loss_none_ref, rtol=1e-5, atol=1e-6)


def test_dynamo_zero_graph_breaks():
    model = _make_tiny_gpt(n_kv_head=2)
    model.ce_chunk_size = 16
    model.grad_checkpoint_every = 1
    x = torch.randint(0, 128, (2, 32), device=DEVICE)
    y = torch.randint(0, 128, (2, 32), device=DEVICE)

    model.train()
    exp_train = torch._dynamo.explain(model)(x, y)
    assert exp_train.graph_count == 1, f"Expected 1 graph, got {exp_train.graph_count}: {exp_train.break_reasons}"
    assert exp_train.break_reasons == []

    model.eval()
    with torch.no_grad():
        exp_eval = torch._dynamo.explain(model)(x, y, loss_reduction="none")
        assert exp_eval.graph_count == 1, f"Expected 1 graph, got {exp_eval.graph_count}: {exp_eval.break_reasons}"
        assert exp_eval.break_reasons == []


class _TinyTokenizer:
    def encode_special(self, s):
        return {
            "<|python_start|>": 120,
            "<|python_end|>": 121,
            "<|output_start|>": 122,
            "<|output_end|>": 123,
            "<|assistant_end|>": 124,
        }[s]

    def get_bos_token_id(self):
        return 125

    def encode(self, docs, prepend=None, num_threads=1):
        out = []
        for d in docs:
            toks = [b % 100 for b in d.encode("utf-8")]
            if prepend is not None:
                toks = [prepend] + toks
            out.append(toks)
        return out


def test_engine_matches_naive_gpt_generate_with_gqa():
    model = _make_tiny_gpt(n_kv_head=2)
    model.eval()
    tok = _TinyTokenizer()
    engine = Engine(model, tok)

    prompt = [125, 10, 20, 30, 40, 50]
    ref_tokens = list(model.generate(prompt, max_tokens=8, temperature=0.0))
    eng_tokens = [col[0] for col, _ in engine.generate(prompt, num_samples=1, max_tokens=8, temperature=0.0)]
    # Engine stops early if <|assistant_end|> (124) or <|bos|> (125) is sampled
    assert len(eng_tokens) >= 1
    assert eng_tokens == ref_tokens[:len(eng_tokens)]

    # Also check kv_cache prefill returns single-step logits (last token only)
    kv = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=16, num_layers=4, device=DEVICE, dtype=COMPUTE_DTYPE)
    with torch.no_grad():
        logits = model(torch.tensor([prompt], device=DEVICE), kv_cache=kv)
    assert logits.shape == (1, 1, 128)
    assert kv.get_pos() == len(prompt)


def test_fp8_to_fp8_matches_reference():
    EPS = 1e-12
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            x = torch.randn(32, 64, dtype=dtype) * 5.0
            fp8_max = torch.finfo(fp8_dtype).max
            amax_ref = x.float().abs().max()
            scale_ref = (fp8_max / amax_ref.double().clamp(min=EPS)).float()
            ref_fp8 = (x.float() * scale_ref).clamp(-fp8_max, fp8_max).to(fp8_dtype)
            ref_inv = scale_ref.reciprocal()

            opt_fp8, opt_inv = _to_fp8(x, fp8_dtype)
            assert torch.equal(opt_fp8.to(torch.float32), ref_fp8.to(torch.float32))
            assert torch.equal(opt_inv, ref_inv)


def test_dataloader_bestfit_packing():
    tok = _TinyTokenizer()
    docs = [f"doc_{i}_" + ("x" * ((i * 7) % 40)) for i in range(60)]

    def fake_doc_batches(split, resume_state_dict, tokenizer_batch_size):
        idx = 0
        while True:
            batch = [docs[(idx + j) % len(docs)] for j in range(16)]
            idx += 16
            yield batch, (0, idx, 1)

    with patch("nanochat.dataloader._document_batches", side_effect=fake_doc_batches):
        loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tok, B=4, T=32, split="train", device="cpu", buffer_size=20, tokenizer_batch_size=16
        )
        inputs, targets, state = next(loader)
        assert inputs.shape == (4, 32)
        assert targets.shape == (4, 32)
        assert (inputs[:, 0] == tok.get_bos_token_id()).all()
        assert state["epoch"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pinned transfers")
def test_dataloader_cuda_device_stages_batches_in_pinned_memory():
    tokenizer = _TinyTokenizer()

    def document_batches(*args):
        for index in range(8):
            yield [str(index) * 8], (0, index, 1)

    with patch("nanochat.dataloader._document_batches", side_effect=document_batches):
        cpu_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, B=1, T=8, split="train", device="cpu", buffer_size=1
        )
        cuda_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, B=1, T=8, split="train", device=torch.device("cuda"), buffer_size=1
        )

        with patch("nanochat.dataloader.torch.empty", wraps=torch.empty) as allocate:
            actual = []
            expected = []
            for _ in range(8):
                cuda_x, cuda_y, cuda_state = next(cuda_loader)
                cpu_x, cpu_y, cpu_state = next(cpu_loader)
                actual.append((cuda_x.clone(), cuda_y.clone()))
                expected.append((cpu_x.clone(), cpu_y.clone()))
                assert cuda_state == cpu_state

        assert any(call.kwargs.get("pin_memory") is True for call in allocate.call_args_list)
        for (cuda_x, cuda_y), (cpu_x, cpu_y) in zip(actual, expected):
            torch.testing.assert_close(cuda_x.cpu(), cpu_x)
            torch.testing.assert_close(cuda_y.cpu(), cpu_y)
