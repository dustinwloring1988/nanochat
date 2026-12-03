"""
Unified Flash Attention interface with automatic FA3/FA2/SDPA switching.

Exports `flash_attn` module that matches the FA2/FA3 API, using:
- Flash Attention 3 on Hopper (SM 90)
- Flash Attention 2 on Ampere / Ada (SM 80-89), with PyTorch's built-in
  kernel for training when the external kernel is unavailable
- PyTorch SDPA fallback on incompatible CUDA GPUs, MPS, and CPU

Override with `NANOCHAT_FLASH_ATTN=fa2|fa3|sdpa`.

Usage (drop-in replacement for FA3):
    from nanochat.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def _torch_fa2(q, k, v, causal=False, window_size=(-1, -1)):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.varlen import varlen_attn

    batch, query_len, heads, head_dim = q.shape
    key_len = k.size(1)
    offsets = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
    window = (window_size[0], 0) if causal else window_size
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        output = varlen_attn(
            q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
            offsets * query_len, offsets * key_len, query_len, key_len,
            window_size=window, enable_gqa=heads != k.size(2),
        )
    return output.reshape(batch, query_len, heads, head_dim)


# =============================================================================
# Detection: Try to load FA3 (Hopper) or FA2 (Ampere/Ada) on CUDA GPUs
# =============================================================================
def _load_flash_attention_kernel():
    """Try to load Flash Attention 3 (Hopper) or Flash Attention 2 (Ampere/Ada)."""
    if not torch.cuda.is_available():
        return None, None
    pref = os.environ.get("NANOCHAT_FLASH_ATTN", "auto").lower()
    if pref == "sdpa":
        return None, None
    major, _ = torch.cuda.get_device_capability()
    try:
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel, has_kernel

        if pref == "fa3" or (pref == "auto" and major == 9):
            hf_kernel = "varunneal/flash-attention-3" if major == 9 else "kernels-community/flash-attn3"
            if major == 9 or has_kernel(hf_kernel):
                return get_kernel(hf_kernel).flash_attn_interface, "fa3"

        if pref == "fa2" or (pref == "auto" and major == 8):
            hf_kernel = "kernels-community/flash-attn2"
            if has_kernel(hf_kernel):
                return get_kernel(hf_kernel).flash_attn_interface, "fa2"

    except Exception:
        pass

    if major == 8 and pref in ("auto", "fa2") and torch.backends.cuda.is_flash_attention_available():
        try:
            from torch.nn.attention.varlen import varlen_attn
        except ImportError:
            pass
        else:
            return SimpleNamespace(flash_attn_func=_torch_fa2), "fa2"
    return None, None


_fa3, _FA_KERNEL_VERSION = _load_flash_attention_kernel()
HAS_FA3 = _fa3 is not None

# Override for testing: set to 'fa3', 'sdpa', or None (auto)
_override_impl = None


def _resolve_use_fa3():
    """Decide once whether to use Flash Attention kernel, based on availability, override, and dtype."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    if HAS_FA3:
        # FA2/FA3 kernels support bf16 (and FA2 also supports fp16, though nanochat uses bf16 on SM80+)
        from nanochat.common import COMPUTE_DTYPE
        if COMPUTE_DTYPE == torch.bfloat16 or (_FA_KERNEL_VERSION == "fa2" and COMPUTE_DTYPE == torch.float16):
            return True
        return False
    return False

USE_FA3 = _resolve_use_fa3()
FLASH_ATTN_VERSION = _FA_KERNEL_VERSION if USE_FA3 else "sdpa"


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    if USE_FA3 and q.is_cuda:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1)):
    """
    Flash Attention with KV cache for inference.

    Flash Attention updates k_cache/v_cache in-place. The SDPA fallback does
    the same and handles KV caching when using PyTorch's built-in Flash Attention.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if USE_FA3 and q.is_cuda and hasattr(_fa3, "flash_attn_with_kvcache"):
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # SDPA fallback: manually manage KV cache
    B, T_new, H, D = q.shape
    pos = cache_seqlens[0].item()  # assume uniform position across batch

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    # Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)

    return y_sdpa.transpose(1, 2)  # back to (B, T, H, D)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
