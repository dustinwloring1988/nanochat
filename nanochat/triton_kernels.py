"""Triton kernels for the Ada FP8 training path.

Adapted from modded-nanogpt's Triton kernels without Hopper-only PTX or TMA:
- transpose_copy: coalesced 2D tiled transpose copy (replaces .t().contiguous())
- quantize_fp8: tensorwise amax reduction followed by quantization, optionally
  writing both row-major and transposed outputs from one read.
"""

import torch
import triton
import triton.language as tl

_FP8_EPS = 1e-12


@triton.jit
def _maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _transpose_copy_kernel(
    src_ptr,
    dst_ptr,
    M,
    N,
    src_stride_m,
    src_stride_n,
    dst_stride_0,
    dst_stride_1,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(
        src_ptr + offs_m[:, None] * src_stride_m + offs_n[None, :] * src_stride_n,
        mask=mask,
        other=0.0,
    )

    mask_t = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tl.store(
        dst_ptr + offs_n[:, None] * dst_stride_0 + offs_m[None, :] * dst_stride_1,
        tl.trans(tile),
        mask=mask_t,
    )


def transpose_copy(src: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
    """Tiled 2D transpose copy: dst = src.T using coalesced reads and writes."""
    assert src.ndim == 2
    M, N = src.shape
    if dst is None:
        dst = torch.empty((N, M), device=src.device, dtype=src.dtype)
    else:
        assert dst.shape == (N, M) and dst.dtype == src.dtype

    # View 1-byte FP8 tensors as uint8 for Triton load/store compatibility
    is_byte = src.element_size() == 1
    src_view = src.view(torch.uint8) if is_byte else src
    dst_view = dst.view(torch.uint8) if is_byte else dst

    if is_byte and dst_view.stride(1) == 1:
        BLOCK_M, BLOCK_N = 128, 128
    else:
        BLOCK_M, BLOCK_N = 64, 128

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _transpose_copy_kernel[grid](
        src_view,
        dst_view,
        M,
        N,
        src_view.stride(0),
        src_view.stride(1),
        dst_view.stride(0),
        dst_view.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=8,
        num_stages=2,
    )
    return dst


@triton.jit
def _amax_partial_kernel(
    x_ptr,
    partial_amax_ptr,
    numel,
    NUM_PARTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    part = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    local_amax = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    stride = NUM_PARTS * BLOCK_SIZE
    for start in tl.range(part * BLOCK_SIZE, numel, stride):
        idx = (start + offsets).to(tl.int64)
        vals = tl.load(x_ptr + idx, mask=idx < numel, other=0.0).to(tl.float32)
        local_amax = _maximum_with_nan(local_amax, tl.abs(vals))
    tl.store(partial_amax_ptr + part, tl.reduce(local_amax, 0, _maximum_with_nan))


@triton.jit
def _quantize_fp8_1d_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    numel,
    FP8_MAX: tl.constexpr,
    IS_E5M2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    mask = idx < numel
    vals = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr)
    scaled = tl.clamp(vals * scale, -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
    out_dtype = tl.float8e5 if IS_E5M2 else tl.float8e4nv
    tl.store(out_ptr + idx, scaled.to(out_dtype), mask=mask)


# Triton 3.9 can lose byte lanes in the transposed store when strides specialize.
@triton.jit(do_not_specialize_on_alignment=["M", "N"])
def _quantize_fp8_dual_2d_kernel(
    x_ptr,
    row_ptr,
    col_t_ptr,
    scale_ptr,
    M,
    N,
    FP8_MAX: tl.constexpr,
    IS_E5M2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    vals = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr)
    scaled = tl.clamp(vals * scale, -FP8_MAX, FP8_MAX, propagate_nan=tl.PropagateNan.ALL)
    out_dtype = tl.float8e5 if IS_E5M2 else tl.float8e4nv
    q = scaled.to(out_dtype)
    tl.store(row_ptr + offs_m[:, None] * N + offs_n[None, :], q, mask=mask)
    mask_t = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tl.store(col_t_ptr + offs_n[:, None] * M + offs_m[None, :], tl.trans(q), mask=mask_t)


@torch.library.custom_op("nanochat::transpose_copy", mutates_args=())
def transpose_copy_op(src: torch.Tensor) -> torch.Tensor:
    return transpose_copy(src)


@transpose_copy_op.register_fake
def _transpose_copy_fake(src: torch.Tensor) -> torch.Tensor:
    return src.new_empty((src.shape[1], src.shape[0]))


def quantize_fp8_triton(x: torch.Tensor, fp8_dtype: torch.dtype, dual: bool = False):
    """Quantize a 2D contiguous CUDA tensor to FP8 using Triton kernels.

    Returns (x_fp8, inv_scale) if dual=False, or (x_fp8, x_fp8_T, inv_scale) if dual=True
    where x_fp8_T is the [N, M] row-major transpose written in the same pass.
    """
    assert x.is_cuda and x.ndim == 2
    if not x.is_contiguous():
        x = x.contiguous()
    M, N = x.shape
    numel = M * N
    fp8_max = float(torch.finfo(fp8_dtype).max)
    is_e5m2 = fp8_dtype == torch.float8_e5m2
    assert is_e5m2 or fp8_dtype == torch.float8_e4m3fn

    block_amax = 2048
    num_parts = min(64, triton.cdiv(numel, block_amax))
    partial_amax = torch.empty(num_parts, device=x.device, dtype=torch.float32)
    _amax_partial_kernel[(num_parts,)](
        x, partial_amax, numel, NUM_PARTS=num_parts, BLOCK_SIZE=block_amax, num_warps=8, num_stages=1,
    )
    amax = partial_amax.amax()
    scale = (fp8_max / amax.double().clamp(min=_FP8_EPS)).float()
    inv_scale = scale.reciprocal()

    row_fp8 = torch.empty((M, N), device=x.device, dtype=fp8_dtype)
    if not dual:
        block_q = 2048
        _quantize_fp8_1d_kernel[(triton.cdiv(numel, block_q),)](
            x, row_fp8, scale, numel, FP8_MAX=fp8_max, IS_E5M2=is_e5m2, BLOCK_SIZE=block_q, num_warps=8, num_stages=2,
        )
        return row_fp8, inv_scale

    col_t_fp8 = torch.empty((N, M), device=x.device, dtype=fp8_dtype)
    BM, BN = 64, 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _quantize_fp8_dual_2d_kernel[grid](
        x, row_fp8, col_t_fp8, scale, M, N,
        FP8_MAX=fp8_max, IS_E5M2=is_e5m2, BLOCK_M=BM, BLOCK_N=BN, num_warps=8, num_stages=2,
    )
    return row_fp8, col_t_fp8, inv_scale


@torch.library.custom_op("nanochat::triton_quantize_fp8", mutates_args=())
def quantize_fp8_op(x: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_fp8_triton(x, dtype, dual=False)


@quantize_fp8_op.register_fake
def _quantize_fp8_fake(x: torch.Tensor, dtype: torch.dtype):
    return (
        torch.empty_like(x, dtype=dtype, memory_format=torch.contiguous_format),
        x.new_empty((), dtype=torch.float32),
    )


@torch.library.custom_op("nanochat::triton_quantize_fp8_dual", mutates_args=())
def quantize_fp8_dual_op(x: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return quantize_fp8_triton(x, dtype, dual=True)


@quantize_fp8_dual_op.register_fake
def _quantize_fp8_dual_fake(x: torch.Tensor, dtype: torch.dtype):
    return (
        torch.empty_like(x, dtype=dtype, memory_format=torch.contiguous_format),
        x.new_empty((x.shape[1], x.shape[0]), dtype=dtype),
        x.new_empty((), dtype=torch.float32),
    )
