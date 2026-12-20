"""SM120 NVFP4-unit-global-KV pool & Triton kernels for Muse Glimmer 1.5 (Meta QAT spec).

Exact Meta QAT format (qat_quantization_spec.json):
- fp4_e2m1 elements, packed 2 per uint8 (low nibble = even idx, high = odd idx)
- fp8_e4m3fn block scale per 16 elements along head_dim, clamped [2^-9, 448.0]
- global_scale = 1.0 fixed (unit scale)
- Geometry: H_q=32, H_kv=2, D=128 (G=16)

Memory layout (slot-major NHD):
- k_buffer[i], v_buffer[i]:             [num_slots, H_kv, D // 2]  uint8
- k_scale_buffer[i], v_scale_buffer[i]: [num_slots, H_kv, D // 16] uint8 (bitcast float8_e4m3fn)
Total: 2 * 2 * (64 + 8) = 288 B/tok/layer (1.778x smaller than FP8, 3.556x vs BF16).
"""
from __future__ import annotations

from contextlib import nullcontext
import ctypes
import os
import shutil
import subprocess
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc


@triton.jit
def _e2m1x2_pack_pair(a_f32, b_f32):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 %tmp;
            cvt.rn.satfinite.e2m1x2.f32 %tmp, $2, $1;
            cvt.u32.u8 $0, %tmp;
        }
        """,
        constraints="=r,f,f",
        args=[a_f32, b_f32],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _e2m1x2_to_f16x2_u32(packed_u8):
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 %b;
            cvt.u8.u32 %b, $1;
            cvt.rn.f16x2.e2m1x2 $0, %b;
        }
        """,
        constraints="=r,r",
        args=[packed_u8.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e2m1x2_dequant_f16x2_pack(packed_u8, scale_f16):
    """Dequantize packed e2m1x2 (uint8) by fp16 scale via native cvt + mul.rn.f16x2."""
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b8 %b;
            .reg .b16 %sh;
            .reg .b32 %x, %s2, %y;
            cvt.u8.u32 %b, $1;
            cvt.rn.f16x2.e2m1x2 %x, %b;
            cvt.u16.u32 %sh, $2;
            mov.b32 %s2, {%sh, %sh};
            mul.rn.f16x2 %y, %x, %s2;
            mov.b32 $0, %y;
        }
        """,
        constraints="=r,r,r",
        args=[packed_u8.to(tl.uint32), scale_f16.to(tl.uint16, bitcast=True).to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _nvfp4_quant_store_kernel(
    k_ptr, v_ptr,
    loc_ptr,
    k_buf_ptr, v_buf_ptr,
    ks_buf_ptr, vs_buf_ptr,
    k_stride_t, k_stride_h,
    v_stride_t, v_stride_h,
    loc_stride,
    num_tokens,
    H_KV: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    tok = pid // H_KV
    h = pid % H_KV
    if tok >= num_tokens:
        return
    slot = tl.load(loc_ptr + tok * loc_stride).to(tl.int64)
    if slot < 0:
        return

    blk = tl.arange(0, N_BLK)
    off_even = blk[:, None] * 16 + tl.arange(0, 8)[None, :] * 2
    off_odd = off_even + 1
    dst_off = blk[:, None] * 8 + tl.arange(0, 8)[None, :]

    for is_v in tl.static_range(2):
        if is_v == 0:
            src_base = k_ptr + tok * k_stride_t + h * k_stride_h
            dst_ptr = k_buf_ptr + (slot * H_KV + h) * D_HALF
            dst_s_ptr = ks_buf_ptr + (slot * H_KV + h) * N_BLK
        else:
            src_base = v_ptr + tok * v_stride_t + h * v_stride_h
            dst_ptr = v_buf_ptr + (slot * H_KV + h) * D_HALF
            dst_s_ptr = vs_buf_ptr + (slot * H_KV + h) * N_BLK

        e = tl.load(src_base + off_even).to(tl.float32)
        o = tl.load(src_base + off_odd).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(e), axis=1), tl.max(tl.abs(o), axis=1))
        sc_f32 = tl.maximum(tl.minimum(amax * (1.0 / 6.0), 448.0), 1.0 / 512.0)
        sc_e4m3 = sc_f32.to(tl.float8e4nv)
        sc_q = sc_e4m3.to(tl.float32)
        inv_sc = tl.where(sc_q > 0.0, 1.0 / sc_q, 0.0)[:, None]
        packed = _e2m1x2_pack_pair(e * inv_sc, o * inv_sc)
        tl.store(dst_ptr + dst_off, packed)
        tl.store(dst_s_ptr + blk, sc_e4m3.to(tl.uint8, bitcast=True))


def nvfp4_kv_quant_store(
    k: torch.Tensor, v: torch.Tensor, loc: torch.Tensor,
    k_buf: torch.Tensor, v_buf: torch.Tensor,
    k_scale_buf: torch.Tensor, v_scale_buf: torch.Tensor,
) -> None:
    T = k.shape[0]
    if T == 0:
        return
    H_kv = k.shape[1]
    _nvfp4_quant_store_kernel[(T * H_kv,)](
        k, v, loc,
        k_buf, v_buf, k_scale_buf, v_scale_buf,
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        loc.stride(0),
        T,
        H_KV=H_kv, D_HALF=64, N_BLK=8,
        num_warps=2,
    )


@triton.jit
def _nvfp4_kv_dequant_range_kernel(
    k_buf_ptr, v_buf_ptr,
    ks_buf_ptr, vs_buf_ptr,
    req_to_token_ptr,
    req_idx_ptr,
    start_pos,
    k_out_ptr, v_out_ptr,
    r2t_stride_r,
    length,
    H_KV: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    t_rel = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_rel < length
    req_idx = tl.load(req_idx_ptr).to(tl.int64)
    slots = tl.load(
        req_to_token_ptr + req_idx * r2t_stride_r + start_pos + t_rel,
        mask=t_mask, other=0,
    ).to(tl.int64)

    d_pair_f = tl.arange(0, D_HALF)
    blk_of_pair = d_pair_f // 8

    for h in tl.static_range(H_KV):
        row_base = slots[:, None] * H_KV + h
        for is_v in tl.static_range(2):
            buf_p = k_buf_ptr if is_v == 0 else v_buf_ptr
            sc_p = ks_buf_ptr if is_v == 0 else vs_buf_ptr
            out_p = k_out_ptr if is_v == 0 else v_out_ptr
            packed = tl.load(buf_p + row_base * D_HALF + d_pair_f[None, :], mask=t_mask[:, None], other=0)
            sc_u8 = tl.load(sc_p + row_base * N_BLK + blk_of_pair[None, :], mask=t_mask[:, None], other=0)
            sc = sc_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            u32 = _e2m1x2_to_f16x2_u32(packed)
            lo_f32 = (u32 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sc
            hi_f32 = (u32 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sc
            out_base = (t_rel[:, None] * H_KV + h) * 128
            tl.store(out_p + out_base + d_pair_f[None, :] * 2, lo_f32.to(tl.bfloat16), mask=t_mask[:, None])
            tl.store(out_p + out_base + d_pair_f[None, :] * 2 + 1, hi_f32.to(tl.bfloat16), mask=t_mask[:, None])


def nvfp4_kv_dequant_range(
    k_buf: torch.Tensor, v_buf: torch.Tensor,
    k_scale_buf: torch.Tensor, v_scale_buf: torch.Tensor,
    req_to_token: torch.Tensor, req_idx_tensor: torch.Tensor,
    start_pos: int, length: int,
    k_out: torch.Tensor, v_out: torch.Tensor,
) -> None:
    if length <= 0:
        return
    BLOCK_T = 16
    _nvfp4_kv_dequant_range_kernel[(triton.cdiv(length, BLOCK_T),)](
        k_buf, v_buf, k_scale_buf, v_scale_buf,
        req_to_token, req_idx_tensor, start_pos,
        k_out, v_out,
        req_to_token.stride(0), length,
        H_KV=k_buf.shape[1], D_HALF=64, N_BLK=8, BLOCK_T=BLOCK_T,
        num_warps=4,
    )


@triton.jit
def _nvfp4_kv_gather_k_permuted_kernel(
    k_buf_ptr,
    ks_buf_ptr,
    req_to_token_ptr,
    req_idx_ptr,
    start_pos,
    k_out_ptr,
    k_sc_out_ptr,
    r2t_stride_r,
    length,
    n_pad,
    H_KV: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
):
    """Gather NVFP4 K directly into SM120 interleaved32 + tiled e4m3 scale layout.

    Matches flashinfer nvfp4_attention_sm120 scaled_fp4_quant_kernel<D, 128, true>
    with zero dequantization and zero requantization.
    Grid: (n_pad // 64, H_KV).
    """
    pid_t64 = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    tok_base = pid_t64 * 64
    t_loc = tl.arange(0, 64)

    # Exact interleaved32 permutation within each 32-token group (bijective involution):
    # load_residue = (r // 8) * 2 + ((r % 8) // 2) * 8 + (r % 8) % 2
    res = t_loc % 32
    load_tok = (
        tok_base
        + (t_loc // 32) * 32
        + (res // 8) * 2
        + ((res % 8) // 2) * 8
        + (res % 2)
    )
    t_mask = load_tok < length

    req_idx = tl.load(req_idx_ptr).to(tl.int64)
    slots = tl.load(
        req_to_token_ptr + req_idx * r2t_stride_r + start_pos + load_tok,
        mask=t_mask,
        other=0,
    ).to(tl.int64)
    row_base = slots[:, None] * H_KV + h

    d_pair = tl.arange(0, D_HALF)
    kp = tl.load(
        k_buf_ptr + row_base * D_HALF + d_pair[None, :],
        mask=t_mask[:, None],
        other=0,
    )
    k_dst = k_out_ptr + (h * n_pad + tok_base + t_loc[:, None]) * D_HALF + d_pair[None, :]
    tl.store(k_dst, kp)

    col = tl.arange(0, N_BLK)
    ks = tl.load(
        ks_buf_ptr + row_base * N_BLK + col[None, :],
        mask=t_mask[:, None],
        other=0,
    )
    # Exact scale tile offset within each 64-token tile (tok_base is a multiple of 64):
    # offset_local = (col / 4) * 256 + (tok_local % 16) * 16 + (tok_local / 16) * 4 + (col % 4)
    sf_base = k_sc_out_ptr + (h * n_pad + tok_base) * N_BLK
    sf_off = (
        (col[None, :] // 4) * 256
        + (t_loc[:, None] % 16) * 16
        + (t_loc[:, None] // 16) * 4
        + (col[None, :] % 4)
    )
    tl.store(sf_base + sf_off, ks)


def nvfp4_kv_gather_k_permuted(
    k_buf: torch.Tensor,
    k_scale_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    req_idx_tensor: torch.Tensor,
    start_pos: int,
    length: int,
    k_out: torch.Tensor,
    k_sc_out: torch.Tensor,
) -> None:
    """Gather packed NVFP4 K from KV pool directly into SM120 attention layout."""
    n_pad = k_out.shape[2]
    if n_pad == 0:
        return
    assert n_pad % 64 == 0, f"n_pad must be a multiple of 64, got {n_pad}"
    h_kv = k_buf.shape[1]
    d_half = k_buf.shape[2]
    n_blk = k_scale_buf.shape[2]
    k_sc_u8 = k_sc_out.view(torch.uint8) if k_sc_out.dtype != torch.uint8 else k_sc_out
    _nvfp4_kv_gather_k_permuted_kernel[(n_pad // 64, h_kv)](
        k_buf,
        k_scale_buf,
        req_to_token,
        req_idx_tensor,
        start_pos,
        k_out,
        k_sc_u8,
        req_to_token.stride(0),
        length,
        n_pad,
        H_KV=h_kv,
        D_HALF=d_half,
        N_BLK=n_blk,
        num_warps=4,
    )


@triton.jit
def _nvfp4_kv_gather_v_trans_kernel(
    v_buf_ptr,
    vs_buf_ptr,
    req_to_token_ptr,
    req_idx_ptr,
    start_pos,
    v_t_out_ptr,
    v_sc_t_out_ptr,
    r2t_stride_r,
    length,
    n_pad_half,
    n_pad_blk,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
):
    """Gather NVFP4 V, dequant in registers, transpose & re-quantize along seq dim (block=16).

    Matches flashinfer nvfp4_attention_sm120 scaled_fp4_quant_trans_kernel<D, 128>
    with exact tiled e4m3 scale layout:
      base = (d // 64) * 64 * (n_pad // 16)
      offset = (col // 4) * 256 + (col % 4) + (row_local // 16) * 4 + (row_local % 16) * 16
    Grid: (n_pad // 64, D // 64, H_KV).
    """
    pid_c4 = tl.program_id(0)
    pid_d64 = tl.program_id(1)
    h = tl.program_id(2).to(tl.int64)

    tok_base = pid_c4 * 64
    d_base = pid_d64 * 64
    j_base = pid_d64 * 32

    p_all = tl.arange(0, 32)
    tok_e = tok_base + p_all * 2
    tok_o = tok_e + 1
    me = tok_e < length
    mo = tok_o < length

    req_idx = tl.load(req_idx_ptr).to(tl.int64)
    slot_e = tl.load(
        req_to_token_ptr + req_idx * r2t_stride_r + start_pos + tok_e,
        mask=me,
        other=0,
    ).to(tl.int64)
    slot_o = tl.load(
        req_to_token_ptr + req_idx * r2t_stride_r + start_pos + tok_o,
        mask=mo,
        other=0,
    ).to(tl.int64)

    j_loc = tl.arange(0, 32)
    j = j_base + j_loc
    b_idx = j // 8

    rb_e = slot_e[:, None] * H_KV + h
    rb_o = slot_o[:, None] * H_KV + h

    pe = tl.load(v_buf_ptr + rb_e * D_HALF + j[None, :], mask=me[:, None], other=0)
    po = tl.load(v_buf_ptr + rb_o * D_HALF + j[None, :], mask=mo[:, None], other=0)
    se = tl.load(
        vs_buf_ptr + rb_e * N_BLK + b_idx[None, :], mask=me[:, None], other=0
    ).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    so = tl.load(
        vs_buf_ptr + rb_o * N_BLK + b_idx[None, :], mask=mo[:, None], other=0
    ).to(tl.float8e4nv, bitcast=True).to(tl.float32)

    ue = _e2m1x2_to_f16x2_u32(pe)
    uo = _e2m1x2_to_f16x2_u32(po)

    g_loc = tl.arange(0, 4)[:, None]
    vt_h_base = v_t_out_ptr + h * D * n_pad_half
    sf_base = (
        v_sc_t_out_ptr
        + h * D * n_pad_blk
        + pid_d64.to(tl.int64) * 64 * n_pad_blk
        + pid_c4.to(tl.int64) * 256
    )

    for sub in tl.static_range(2):
        if sub == 0:
            ev = (ue & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * se
            ov = (uo & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * so
        else:
            ev = (ue >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * se
            ov = (uo >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * so

        e3 = tl.reshape(ev, (4, 8, 32))
        o3 = tl.reshape(ov, (4, 8, 32))
        amax = tl.maximum(tl.max(tl.abs(e3), axis=1), tl.max(tl.abs(o3), axis=1))
        sc_f32 = tl.minimum(amax * (1.0 / 6.0), 448.0)
        sc_e4m3 = sc_f32.to(tl.float8e4nv)
        sc_q = sc_e4m3.to(tl.float32)
        inv = tl.where(sc_q > 0.0, 1.0 / sc_q, 0.0)
        pk = _e2m1x2_pack_pair(e3 * inv[:, None, :], o3 * inv[:, None, :])
        pk_2d = tl.reshape(pk, (32, 32))

        row_local = j_loc * 2 + sub
        vt_ptr = (
            vt_h_base
            + (d_base + row_local)[:, None].to(tl.int64) * n_pad_half
            + (pid_c4 * 32 + p_all)[None, :]
        )
        tl.store(vt_ptr, tl.trans(pk_2d))

        sf_off = (
            g_loc
            + (row_local[None, :] // 16) * 4
            + (row_local[None, :] % 16) * 16
        )
        tl.store(sf_base + sf_off, sc_e4m3.to(tl.uint8, bitcast=True))


def nvfp4_kv_gather_v_trans(
    v_buf: torch.Tensor,
    v_scale_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    req_idx_tensor: torch.Tensor,
    start_pos: int,
    length: int,
    v_t_out: torch.Tensor,
    v_sc_t_out: torch.Tensor,
) -> None:
    """Gather NVFP4 V from KV pool directly into SM120 transposed NVFP4 attention layout."""
    n_pad_half = v_t_out.shape[3]
    if n_pad_half == 0:
        return
    n_pad = n_pad_half * 2
    n_pad_blk = v_sc_t_out.shape[3]
    assert n_pad % 64 == 0, f"n_pad must be a multiple of 64, got {n_pad}"
    h_kv = v_buf.shape[1]
    d_half = v_buf.shape[2]
    d = d_half * 2
    n_blk = v_scale_buf.shape[2]
    assert d % 64 == 0, f"head_dim must be a multiple of 64, got {d}"
    v_sc_u8 = v_sc_t_out.view(torch.uint8) if v_sc_t_out.dtype != torch.uint8 else v_sc_t_out
    _nvfp4_kv_gather_v_trans_kernel[(n_pad // 64, d // 64, h_kv)](
        v_buf,
        v_scale_buf,
        req_to_token,
        req_idx_tensor,
        start_pos,
        v_t_out,
        v_sc_u8,
        req_to_token.stride(0),
        length,
        n_pad_half,
        n_pad_blk,
        H_KV=h_kv,
        D=d,
        D_HALF=d_half,
        N_BLK=n_blk,
        num_warps=4,
    )


@triton.jit
def _nvfp4_kv_qm_dot_k_kernel(
    qm_ptr,
    k_buf_ptr,
    ks_buf_ptr,
    req_to_token_ptr,
    req_idx_ptr,
    start_pos,
    corr_ptr,
    qm_stride_h,
    qm_stride_m,
    r2t_stride_r,
    m_rows,
    length,
    n_pad,
    H_KV: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute corr[1, H_kv, M_rows, n_pad] = qm[1, H_kv, M_rows, D] @ K^T directly from NVFP4 K pool.

    Avoids materializing BF16/FP32 K buffers for the Q-mean correction term.
    Zero-pads columns [length, n_pad).
    Grid: (n_pad // BLOCK_N, cdiv(m_rows, BLOCK_M), H_KV).
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    h = tl.program_id(2).to(tl.int64)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < length
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < m_rows

    req_idx = tl.load(req_idx_ptr).to(tl.int64)
    slots = tl.load(
        req_to_token_ptr + req_idx * r2t_stride_r + start_pos + n_offs,
        mask=n_mask,
        other=0,
    ).to(tl.int64)

    d_pair = tl.arange(0, D_HALF)
    b_idx = d_pair // 8
    rb = slots[:, None] * H_KV + h

    kp = tl.load(k_buf_ptr + rb * D_HALF + d_pair[None, :], mask=n_mask[:, None], other=0)
    ks = tl.load(
        ks_buf_ptr + rb * N_BLK + b_idx[None, :], mask=n_mask[:, None], other=0
    ).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    ku = _e2m1x2_to_f16x2_u32(kp)
    ke = (ku & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * ks
    ko = (ku >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * ks

    qm_base = qm_ptr + h * qm_stride_h + m_offs[:, None].to(tl.int64) * qm_stride_m
    qe = tl.load(qm_base + (d_pair * 2)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    qo = tl.load(qm_base + (d_pair * 2 + 1)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)

    acc = tl.dot(qe, tl.trans(ke), input_precision="ieee")
    acc = tl.dot(qo, tl.trans(ko), acc=acc, input_precision="ieee")

    corr_base = corr_ptr + (h * m_rows + m_offs[:, None].to(tl.int64)) * n_pad + n_offs[None, :]
    tl.store(corr_base, acc, mask=m_mask[:, None])


def nvfp4_kv_qm_dot_k(
    qm: torch.Tensor,
    k_buf: torch.Tensor,
    k_scale_buf: torch.Tensor,
    req_to_token: torch.Tensor,
    req_idx_tensor: torch.Tensor,
    start_pos: int,
    length: int,
    corr_out: torch.Tensor,
) -> None:
    """Compute FP32 Q-mean @ K^T correction directly from NVFP4 K pool."""
    n_pad = corr_out.shape[-1]
    if n_pad == 0:
        return
    if qm.stride(-1) != 1:
        qm = qm.contiguous()
    h_kv = k_buf.shape[1]
    d_half = k_buf.shape[2]
    n_blk = k_scale_buf.shape[2]
    m_rows = qm.shape[2]
    assert n_pad % 64 == 0, f"n_pad must be a multiple of 64, got {n_pad}"
    assert corr_out.is_contiguous(), "corr_out must be contiguous"
    block_m = 16 if m_rows <= 16 else 32
    block_n = 64
    _nvfp4_kv_qm_dot_k_kernel[(n_pad // block_n, triton.cdiv(m_rows, block_m), h_kv)](
        qm,
        k_buf,
        k_scale_buf,
        req_to_token,
        req_idx_tensor,
        start_pos,
        corr_out,
        qm.stride(1),
        qm.stride(2),
        req_to_token.stride(0),
        m_rows,
        length,
        n_pad,
        H_KV=h_kv,
        D_HALF=d_half,
        N_BLK=n_blk,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )


@triton.jit
def _nvfp4_decode_stage1_kernel(
    q_ptr,
    k_buf_ptr, v_buf_ptr,
    ks_buf_ptr, vs_buf_ptr,
    req_to_token_ptr,
    req_pool_idx_ptr,
    seq_lens_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    q_stride_t, q_stride_h,
    r2t_stride_r,
    sm_scale_log2,
    QLEN: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL_VERIFY: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_KV
    hkv = pid_bh % H_KV

    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    bps = tl.cdiv(num_blocks, NUM_SPLITS)
    b0 = pid_s * bps
    b1 = tl.minimum(b0 + bps, num_blocks)
    kv_start = b0 * BLOCK_N
    kv_end = tl.minimum(b1 * BLOCK_N, seq_len)

    Q_ROWS: tl.constexpr = QLEN * G
    qr = tl.arange(0, Q_ROWS)
    qp = qr // G
    hq = hkv * G + (qr % G)
    lse_off = ((b * QLEN + qp) * H_Q + hq) * NUM_SPLITS + pid_s
    if kv_start >= kv_end:
        tl.store(mid_lse_ptr + lse_off, tl.full((Q_ROWS,), -float("inf"), tl.float32))
        return

    req_idx = tl.load(req_pool_idx_ptr + b).to(tl.int64)
    r2t_b = req_to_token_ptr + req_idx * r2t_stride_r
    po = tl.arange(0, D_HALF)
    bo = po // 8
    qs = tl.full((), sm_scale_log2, tl.float16)
    qb = q_ptr + (b * QLEN + qp[:, None]) * q_stride_t + hq[:, None] * q_stride_h
    qe = tl.load(qb + (po * 2)[None, :]).to(tl.float16) * qs
    qo = tl.load(qb + (po * 2 + 1)[None, :]).to(tl.float16) * qs

    m_i = tl.full((Q_ROWS,), -float("inf"), tl.float32)
    l_i = tl.zeros((Q_ROWS,), tl.float32)
    ae = tl.zeros((Q_ROWS, D_HALF), tl.float32)
    ao = tl.zeros((Q_ROWS, D_HALF), tl.float32)
    no = tl.arange(0, BLOCK_N)
    causal_lim = (seq_len - QLEN + qp) if IS_CAUSAL_VERIFY else (seq_len - 1)
    max_full_kv = (seq_len - QLEN) if IS_CAUSAL_VERIFY else (seq_len - 1)

    for bi in range(b0, b1):
        sn = bi * BLOCK_N
        pn = sn + no
        mk = pn < kv_end
        p0 = tl.load(r2t_b + (sn // PAGE_SIZE) * PAGE_SIZE).to(tl.int64) + (sn & (PAGE_SIZE - 1))
        rb = (p0 + no)[:, None] * H_KV + hkv

        kp = tl.load(k_buf_ptr + rb * D_HALF + po[None, :], mask=mk[:, None], other=0)
        ks = tl.load(ks_buf_ptr + rb * N_BLK + bo[None, :], mask=mk[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        ku = _e2m1x2_to_f16x2_u32(kp)
        ke = (ku & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * ks
        qk = tl.dot(qe, tl.trans(ke))
        ko = (ku >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * ks
        qk = tl.dot(qo, tl.trans(ko), acc=qk)
        if IS_CAUSAL_VERIFY and (sn + BLOCK_N - 1 > max_full_kv):
            qk = tl.where(pn[None, :] <= causal_lim[:, None], qk, -float("inf"))
        elif sn + BLOCK_N > kv_end:
            qk = tl.where(mk[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(m_ij > -1e30, m_ij, 0.0)
        p = tl.where(qk > -1e30, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        al = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * al + tl.sum(p, axis=1)
        ae = ae * al[:, None]
        ao = ao * al[:, None]
        pf = p.to(tl.float16)

        vp = tl.load(v_buf_ptr + rb * D_HALF + po[None, :], mask=mk[:, None], other=0)
        vs = tl.load(vs_buf_ptr + rb * N_BLK + bo[None, :], mask=mk[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        vu = _e2m1x2_to_f16x2_u32(vp)
        ve = (vu & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * vs
        ae = tl.dot(pf, ve, acc=ae)
        vo = (vu >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * vs
        ao = tl.dot(pf, vo, acc=ao)
        m_i = m_ij

    il = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ob = ((b * QLEN + qp[:, None]) * H_Q + hq[:, None]) * NUM_SPLITS * D + pid_s * D
    tl.store(mid_o_ptr + ob + (po * 2)[None, :], (ae * il[:, None]).to(tl.bfloat16))
    tl.store(mid_o_ptr + ob + (po * 2 + 1)[None, :], (ao * il[:, None]).to(tl.bfloat16))
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -float("inf"))
    tl.store(mid_lse_ptr + lse_off, lse)


@triton.jit
def _nvfp4_decode_combine_kernel(
    mid_o_ptr, mid_lse_ptr, out_ptr,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    s_offs = tl.arange(0, NUM_SPLITS)
    lse = tl.load(mid_lse_ptr + pid * NUM_SPLITS + s_offs)
    m = tl.max(lse, axis=0)
    m_safe = tl.where(m > -1e30, m, 0.0)
    w = tl.where(lse > -1e30, tl.math.exp2(lse - m_safe), 0.0)
    denom = tl.sum(w, axis=0)
    w = w / tl.maximum(denom, 1e-30)
    d_offs = tl.arange(0, D)
    o = tl.load(mid_o_ptr + (pid * NUM_SPLITS + s_offs[:, None]) * D + d_offs[None, :]).to(tl.float32)
    res = tl.sum(o * w[:, None], axis=0)
    tl.store(out_ptr + pid * D + d_offs, res.to(tl.bfloat16))


def _pick_splits(bs: int, qlen: int) -> int:
    # Target ~192-512 CTAs across 188 SM120 SMs; keep mid_o small at high batch!
    if bs <= 2:
        return 128 if qlen <= 4 else 64
    if bs <= 8:
        return 32
    if bs <= 16:
        return 16
    if bs <= 32:
        return 8
    return 4




@triton.jit
def _nvfp4_decode_stage1_v2_kernel(
    q_ptr,
    k_buf_ptr, v_buf_ptr,
    ks_buf_ptr, vs_buf_ptr,
    req_to_token_ptr,
    req_pool_idx_ptr,
    seq_lens_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    q_stride_t, q_stride_h,
    r2t_stride_r,
    sm_scale_log2,
    QLEN: tl.constexpr,
    Q_TILE: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL_VERIFY: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bhqt = tl.program_id(1)
    NQ: tl.constexpr = QLEN // Q_TILE
    qt = pid_bhqt % NQ
    pid_bh = pid_bhqt // NQ
    b = pid_bh // H_KV
    hkv = pid_bh % H_KV

    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    bps = tl.cdiv(num_blocks, NUM_SPLITS)
    b0 = pid_s * bps
    b1 = tl.minimum(b0 + bps, num_blocks)
    kv_start = b0 * BLOCK_N
    kv_end = tl.minimum(b1 * BLOCK_N, seq_len)

    Q_ROWS: tl.constexpr = Q_TILE * G
    qr = tl.arange(0, Q_ROWS) + qt * Q_ROWS
    qp = qr // G
    hq = hkv * G + (qr % G)
    lse_off = ((b * QLEN + qp) * H_Q + hq) * NUM_SPLITS + pid_s
    if kv_start >= kv_end:
        tl.store(mid_lse_ptr + lse_off, tl.full((Q_ROWS,), -float("inf"), tl.float32))
        return

    req_idx = tl.load(req_pool_idx_ptr + b).to(tl.int64)
    r2t_b = req_to_token_ptr + req_idx * r2t_stride_r
    po = tl.arange(0, D_HALF)
    bo = po // 8
    qs = tl.full((), sm_scale_log2, tl.float16)
    qb = q_ptr + (b * QLEN + qp[:, None]) * q_stride_t + hq[:, None] * q_stride_h
    qe = tl.load(qb + (po * 2)[None, :]).to(tl.float16) * qs
    qo = tl.load(qb + (po * 2 + 1)[None, :]).to(tl.float16) * qs

    m_i = tl.full((Q_ROWS,), -float("inf"), tl.float32)
    l_i = tl.zeros((Q_ROWS,), tl.float32)
    ae = tl.zeros((Q_ROWS, D_HALF), tl.float32)
    ao = tl.zeros((Q_ROWS, D_HALF), tl.float32)
    no = tl.arange(0, BLOCK_N)
    causal_lim = (seq_len - QLEN + qp) if IS_CAUSAL_VERIFY else (seq_len - 1)
    max_full_kv = (seq_len - QLEN) if IS_CAUSAL_VERIFY else (seq_len - 1)

    for bi in range(b0, b1):
        sn = bi * BLOCK_N
        pn = sn + no
        mk = pn < kv_end
        p0 = tl.load(r2t_b + (sn // PAGE_SIZE) * PAGE_SIZE).to(tl.int64) + (sn & (PAGE_SIZE - 1))
        rb = (p0 + no)[:, None] * H_KV + hkv

        kp = tl.load(k_buf_ptr + rb * D_HALF + po[None, :], mask=mk[:, None], other=0)
        ks = tl.load(ks_buf_ptr + rb * N_BLK + bo[None, :], mask=mk[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        ku = _e2m1x2_to_f16x2_u32(kp)
        ke = (ku & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * ks
        qk = tl.dot(qe, tl.trans(ke))
        ko = (ku >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * ks
        qk = tl.dot(qo, tl.trans(ko), acc=qk)
        if IS_CAUSAL_VERIFY and (sn + BLOCK_N - 1 > max_full_kv):
            qk = tl.where(pn[None, :] <= causal_lim[:, None], qk, -float("inf"))
        elif sn + BLOCK_N > kv_end:
            qk = tl.where(mk[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(m_ij > -1e30, m_ij, 0.0)
        p = tl.where(qk > -1e30, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        al = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * al + tl.sum(p, axis=1)
        ae = ae * al[:, None]
        ao = ao * al[:, None]
        pf = p.to(tl.float16)

        vp = tl.load(v_buf_ptr + rb * D_HALF + po[None, :], mask=mk[:, None], other=0)
        vs = tl.load(vs_buf_ptr + rb * N_BLK + bo[None, :], mask=mk[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        vu = _e2m1x2_to_f16x2_u32(vp)
        ve = (vu & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True) * vs
        ae = tl.dot(pf, ve, acc=ae)
        vo = (vu >> 16).to(tl.uint16).to(tl.float16, bitcast=True) * vs
        ao = tl.dot(pf, vo, acc=ao)
        m_i = m_ij

    il = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ob = ((b * QLEN + qp[:, None]) * H_Q + hq[:, None]) * NUM_SPLITS * D + pid_s * D
    tl.store(mid_o_ptr + ob + (po * 2)[None, :], (ae * il[:, None]).to(tl.bfloat16))
    tl.store(mid_o_ptr + ob + (po * 2 + 1)[None, :], (ao * il[:, None]).to(tl.bfloat16))
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -float("inf"))
    tl.store(mid_lse_ptr + lse_off, lse)


@triton.jit
def _nvfp4_decode_combine_np2_kernel(
    mid_o_ptr, mid_lse_ptr, out_ptr,
    NUM_SPLITS: tl.constexpr,
    SP_NP2: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    s_offs = tl.arange(0, SP_NP2)
    sm = s_offs < NUM_SPLITS
    lse = tl.load(mid_lse_ptr + pid * NUM_SPLITS + s_offs, mask=sm, other=-float("inf"))
    m = tl.max(lse, axis=0)
    m_safe = tl.where(m > -1e30, m, 0.0)
    w = tl.where(sm & (lse > -1e30), tl.math.exp2(lse - m_safe), 0.0)
    w = w / tl.maximum(tl.sum(w, axis=0), 1e-30)
    d_offs = tl.arange(0, D)
    o = tl.load(
        mid_o_ptr + (pid * NUM_SPLITS + s_offs[:, None]) * D + d_offs[None, :],
        mask=sm[:, None], other=0.0,
    ).to(tl.float32)
    res = tl.sum(o * w[:, None], axis=0)
    tl.store(out_ptr + pid * D + d_offs, res.to(tl.bfloat16))


@triton.jit
def _nvfp4_decode_stage1_v3_kernel(
    q_ptr,
    k_buf_ptr, v_buf_ptr,
    ks_buf_ptr, vs_buf_ptr,
    req_to_token_ptr,
    req_pool_idx_ptr,
    seq_lens_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    q_stride_t, q_stride_h,
    r2t_stride_r,
    sm_scale_log2,
    QLEN: tl.constexpr,
    Q_TILE: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    D_HALF: tl.constexpr,
    N_BLK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL_VERIFY: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bhqt = tl.program_id(1)
    NQ: tl.constexpr = QLEN // Q_TILE
    qt = pid_bhqt % NQ
    pid_bh = pid_bhqt // NQ
    b = pid_bh // H_KV
    hkv = pid_bh % H_KV

    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    num_blocks = tl.cdiv(seq_len, BLOCK_N)
    bps = tl.cdiv(num_blocks, NUM_SPLITS)
    b0 = pid_s * bps
    b1 = tl.minimum(b0 + bps, num_blocks)
    kv_start = b0 * BLOCK_N
    kv_end = tl.minimum(b1 * BLOCK_N, seq_len)

    Q_ROWS: tl.constexpr = Q_TILE * G
    qr = tl.arange(0, Q_ROWS) + qt * Q_ROWS
    qp = qr // G
    hq = hkv * G + (qr % G)
    lse_off = ((b * QLEN + qp) * H_Q + hq) * NUM_SPLITS + pid_s
    if kv_start >= kv_end:
        tl.store(mid_lse_ptr + lse_off, tl.full((Q_ROWS,), -float("inf"), tl.float32))
        return

    req_idx = tl.load(req_pool_idx_ptr + b).to(tl.int64)
    r2t_b = req_to_token_ptr + req_idx * r2t_stride_r
    po = tl.arange(0, D_HALF)
    bo_blk = tl.arange(0, N_BLK)
    BLK_SZ_HALF: tl.constexpr = D_HALF // N_BLK
    qs = tl.full((), sm_scale_log2, tl.float16)
    qb = q_ptr + (b * QLEN + qp[:, None]) * q_stride_t + hq[:, None] * q_stride_h
    qe = tl.load(qb + (po * 2)[None, :]).to(tl.float16) * qs
    qo = tl.load(qb + (po * 2 + 1)[None, :]).to(tl.float16) * qs

    m_i = tl.full((Q_ROWS,), -float("inf"), tl.float32)
    l_i = tl.zeros((Q_ROWS,), tl.float32)
    ae = tl.zeros((Q_ROWS, D_HALF), tl.float32)
    ao = tl.zeros((Q_ROWS, D_HALF), tl.float32)
    no = tl.arange(0, BLOCK_N)
    causal_lim = (seq_len - QLEN + qp) if IS_CAUSAL_VERIFY else (seq_len - 1)
    max_full_kv = (seq_len - QLEN) if IS_CAUSAL_VERIFY else (seq_len - 1)

    for bi in range(b0, b1):
        sn = bi * BLOCK_N
        pn = sn + no
        mk = pn < kv_end
        p0 = tl.load(r2t_b + (sn // PAGE_SIZE) * PAGE_SIZE).to(tl.int64) + (sn & (PAGE_SIZE - 1))
        rb = (p0 + no)[:, None] * H_KV + hkv

        kp = tl.load(
            k_buf_ptr + rb * D_HALF + po[None, :],
            mask=mk[:, None], other=0,
            cache_modifier=".cg", eviction_policy="evict_first",
        )
        ks_blk = tl.load(
            ks_buf_ptr + rb * N_BLK + bo_blk[None, :],
            mask=mk[:, None], other=0,
            cache_modifier=".cg", eviction_policy="evict_first",
        ).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        ks = tl.reshape(tl.broadcast_to(ks_blk[:, :, None], (BLOCK_N, N_BLK, BLK_SZ_HALF)), (BLOCK_N, D_HALF))
        ku = _e2m1x2_dequant_f16x2_pack(kp, ks)
        ke = (ku & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        qk = tl.dot(qe, tl.trans(ke))
        ko = (ku >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        qk = tl.dot(qo, tl.trans(ko), acc=qk)
        if IS_CAUSAL_VERIFY and (sn + BLOCK_N - 1 > max_full_kv):
            qk = tl.where(pn[None, :] <= causal_lim[:, None], qk, -float("inf"))
        elif sn + BLOCK_N > kv_end:
            qk = tl.where(mk[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(m_ij > -1e30, m_ij, 0.0)
        p = tl.where(qk > -1e30, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        al = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * al + tl.sum(p, axis=1)
        ae = ae * al[:, None]
        ao = ao * al[:, None]
        pf = p.to(tl.float16)

        vp = tl.load(
            v_buf_ptr + rb * D_HALF + po[None, :],
            mask=mk[:, None], other=0,
            cache_modifier=".cg", eviction_policy="evict_first",
        )
        vs_blk = tl.load(
            vs_buf_ptr + rb * N_BLK + bo_blk[None, :],
            mask=mk[:, None], other=0,
            cache_modifier=".cg", eviction_policy="evict_first",
        ).to(tl.float8e4nv, bitcast=True).to(tl.float16)
        vs = tl.reshape(tl.broadcast_to(vs_blk[:, :, None], (BLOCK_N, N_BLK, BLK_SZ_HALF)), (BLOCK_N, D_HALF))
        vu = _e2m1x2_dequant_f16x2_pack(vp, vs)
        ve = (vu & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        ae = tl.dot(pf, ve, acc=ae)
        vo = (vu >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        ao = tl.dot(pf, vo, acc=ao)
        m_i = m_ij

    il = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ob = ((b * QLEN + qp[:, None]) * H_Q + hq[:, None]) * NUM_SPLITS * D + pid_s * D
    tl.store(mid_o_ptr + ob + (po * 2)[None, :], (ae * il[:, None]).to(tl.bfloat16))
    tl.store(mid_o_ptr + ob + (po * 2 + 1)[None, :], (ao * il[:, None]).to(tl.bfloat16))
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -float("inf"))
    tl.store(mid_lse_ptr + lse_off, lse)


@triton.jit
def _nvfp4_decode_combine_v3_kernel(
    mid_o_ptr, mid_lse_ptr, out_ptr,
    NUM_SPLITS: tl.constexpr,
    SP_NP2: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    s_offs = tl.arange(0, SP_NP2)
    sm = s_offs < NUM_SPLITS
    lse = tl.load(mid_lse_ptr + pid * NUM_SPLITS + s_offs, mask=sm, other=-float("inf"))
    m = tl.max(lse, axis=0)
    m_safe = tl.where(m > -1e30, m, 0.0)
    active = sm & (lse > -1e30)
    w = tl.where(active, tl.math.exp2(lse - m_safe), 0.0)
    w = w / tl.maximum(tl.sum(w, axis=0), 1e-30)
    d_offs = tl.arange(0, D)
    o = tl.load(
        mid_o_ptr + (pid * NUM_SPLITS + s_offs[:, None]) * D + d_offs[None, :],
        mask=active[:, None], other=0.0,
    ).to(tl.float32)
    res = tl.sum(o * w[:, None], axis=0)
    tl.store(out_ptr + pid * D + d_offs, res.to(tl.bfloat16))


_CUDA_DECODE_LIB = None
_CUDA_DECODE_LOAD_FAILED = False


def _load_sm120_nvfp4_decode_cuda():
    global _CUDA_DECODE_LIB, _CUDA_DECODE_LOAD_FAILED
    if _CUDA_DECODE_LIB is not None:
        return _CUDA_DECODE_LIB
    if _CUDA_DECODE_LOAD_FAILED:
        return None
    try:
        cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sm120_nvfp4_decode.cu")
        if not os.path.isfile(cu_path):
            raise FileNotFoundError(cu_path)
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "sglang")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, "sm120_nvfp4_decode_sm120a.so")
        need_build = (not os.path.isfile(so_path)) or (os.path.getmtime(cu_path) > os.path.getmtime(so_path))
        if need_build:
            nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
            tmp_so = f"{so_path}.tmp.{os.getpid()}"
            cmd = [
                nvcc,
                "-shared",
                "-Xcompiler", "-fPIC",
                "-O3",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-o", tmp_so,
                cu_path,
            ]
            subprocess.check_call(cmd)
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(so_path)
        lib.sm120_nvfp4_decode_stage1_launch.argtypes = [
            ctypes.c_void_p,  # q
            ctypes.c_void_p,  # k_buf
            ctypes.c_void_p,  # v_buf
            ctypes.c_void_p,  # ks_buf
            ctypes.c_void_p,  # vs_buf
            ctypes.c_void_p,  # req_to_token
            ctypes.c_void_p,  # req_pool_indices
            ctypes.c_int,     # rpi_is_i64
            ctypes.c_void_p,  # seq_lens
            ctypes.c_void_p,  # mid_o
            ctypes.c_void_p,  # mid_lse
            ctypes.c_int64,   # q_stride_t
            ctypes.c_int64,   # q_stride_h
            ctypes.c_int64,   # r2t_stride_r
            ctypes.c_float,   # sm_scale_log2
            ctypes.c_int,     # B
            ctypes.c_int,     # qlen
            ctypes.c_int,     # num_splits
            ctypes.c_int,     # is_causal_verify
            ctypes.c_void_p,  # stream
        ]
        lib.sm120_nvfp4_decode_stage1_launch.restype = ctypes.c_int
        lib.sm120_nvfp4_decode_combine_launch.argtypes = [
            ctypes.c_void_p,  # mid_o
            ctypes.c_void_p,  # mid_lse
            ctypes.c_void_p,  # out
            ctypes.c_int,     # total_rows
            ctypes.c_int,     # num_splits
            ctypes.c_void_p,  # stream
        ]
        lib.sm120_nvfp4_decode_combine_launch.restype = ctypes.c_int
        _CUDA_DECODE_LIB = lib
        return lib
    except Exception as e:
        _CUDA_DECODE_LOAD_FAILED = True
        print(f"[sm120_nvfp4_kv] CUDA C++ decode kernel disabled (fallback to Triton): {e}", flush=True)
        return None


def _pick_splits_v2(bs: int, qlen: int) -> int:
    # Align CTAs with 188 SM120 SMs; keep mid_o <= ~6.3M bf16 (fits in 16M workspace).
    if bs <= 1:
        return 188 if qlen <= 4 else 94
    if bs <= 2:
        return 94 if qlen <= 4 else 47
    if bs <= 8:
        return 24
    if bs <= 16:
        return 12
    if bs <= 32:
        return 6
    return 4

def nvfp4_kv_decode(
    q: torch.Tensor,
    k_buf: torch.Tensor, v_buf: torch.Tensor,
    k_scale_buf: torch.Tensor, v_scale_buf: torch.Tensor,
    req_to_token: torch.Tensor, req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    qlen: int = 1,
    page_size: int = 64,
    is_causal_verify: bool = False,
    ws_mid_o: Optional[torch.Tensor] = None,
    ws_mid_lse: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B = req_pool_indices.shape[0]
    H_Q, D = q.shape[1], q.shape[2]
    H_KV = k_buf.shape[1]
    G = H_Q // H_KV
    _use_cuda = (
        os.environ.get("SGLANG_SM120_NVFP4_DECODE_CUDA", "0") == "1"
        and qlen in (1, 2, 4, 8, 16)
        and page_size == 64
        and H_Q == 32
        and H_KV == 2
        and D == 128
        and q.dtype == torch.bfloat16
        and q.stride(2) == 1
        and req_to_token.dtype == torch.int32
        and req_to_token.stride(1) == 1
        and seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
        and req_pool_indices.dtype in (torch.int32, torch.int64)
        and req_pool_indices.is_contiguous()
        and k_buf.is_contiguous() and v_buf.is_contiguous()
        and k_scale_buf.is_contiguous() and v_scale_buf.is_contiguous()
    )
    # Decode kernel precedence:
    #   1. SGLANG_SM120_NVFP4_DECODE_CUDA=1
    #   2. SGLANG_SM120_NVFP4_DECODE_HYBRID=1 (V3 for qlen in (1, 2), V2 for qlen in (4, 8, 16))
    #   3. SGLANG_SM120_NVFP4_DECODE_V3=1
    #   4. SGLANG_SM120_NVFP4_DECODE_V2=1
    #   5. Default Triton V1 kernel
    _use_hybrid = (
        os.environ.get("SGLANG_SM120_NVFP4_DECODE_HYBRID", "0") == "1"
        and (qlen in (1, 2, 4, 8, 16))
    )
    _use_v3 = (
        (_use_hybrid and qlen in (1, 2))
        or (
            not _use_hybrid
            and os.environ.get("SGLANG_SM120_NVFP4_DECODE_V3", "0") == "1"
            and (qlen in (1, 2, 4, 8, 16))
        )
    )
    _use_v2 = (
        (_use_hybrid and qlen in (4, 8, 16))
        or (
            not _use_hybrid
            and os.environ.get("SGLANG_SM120_NVFP4_DECODE_V2", "0") == "1"
            and (qlen in (1, 2, 4, 8, 16))
        )
    )
    sp = _pick_splits_v2(B, qlen) if (_use_cuda or _use_v3 or _use_v2) else _pick_splits(B, qlen)
    need_o = B * qlen * H_Q * sp * D
    need_l = B * qlen * H_Q * sp
    if ws_mid_o is not None and ws_mid_o.numel() >= need_o:
        mid_o = ws_mid_o.view(-1)[:need_o].view(B, qlen, H_Q, sp, D)
    else:
        mid_o = torch.empty((B, qlen, H_Q, sp, D), dtype=torch.bfloat16, device=q.device)
    if ws_mid_lse is not None and ws_mid_lse.numel() >= need_l:
        mid_lse = ws_mid_lse.view(-1)[:need_l].view(B, qlen, H_Q, sp)
    else:
        mid_lse = torch.empty((B, qlen, H_Q, sp), dtype=torch.float32, device=q.device)
    out = torch.empty((B * qlen, H_Q, D), dtype=torch.bfloat16, device=q.device)

    sm_scale_log2 = float(sm_scale * 1.4426950408889634)

    if _use_cuda and sp <= 256:
        _lib = _load_sm120_nvfp4_decode_cuda()
        if _lib is not None:
            _stream = torch.cuda.current_stream(q.device).cuda_stream
            _rc1 = _lib.sm120_nvfp4_decode_stage1_launch(
                q.data_ptr(),
                k_buf.data_ptr(), v_buf.data_ptr(),
                k_scale_buf.data_ptr(), v_scale_buf.data_ptr(),
                req_to_token.data_ptr(),
                req_pool_indices.data_ptr(),
                1 if req_pool_indices.dtype == torch.int64 else 0,
                seq_lens.data_ptr(),
                mid_o.data_ptr(),
                mid_lse.data_ptr(),
                q.stride(0), q.stride(1),
                req_to_token.stride(0),
                sm_scale_log2,
                B, qlen, sp,
                1 if is_causal_verify else 0,
                _stream,
            )
            if _rc1 == 0:
                _rc2 = _lib.sm120_nvfp4_decode_combine_launch(
                    mid_o.data_ptr(),
                    mid_lse.data_ptr(),
                    out.data_ptr(),
                    B * qlen * H_Q, sp,
                    _stream,
                )
                if _rc2 == 0:
                    return out
            print(f"[sm120_nvfp4_kv] CUDA decode launch failed (rc1={_rc1}); falling back to Triton", flush=True)

    if _use_v3:
        qt_env = int(os.environ.get("SGLANG_SM120_NVFP4_DECODE_QT", "4"))
        qt = min(qt_env, qlen)
        if qt <= 0 or (qlen % qt != 0) or (qt & (qt - 1)) != 0:
            qt = min(4, qlen)
        nq = qlen // qt
        kw3 = {"maxnreg": 128} if qlen == 1 else {}
        _nvfp4_decode_stage1_v3_kernel[(sp, B * H_KV * nq)](
            q, k_buf, v_buf, k_scale_buf, v_scale_buf,
            req_to_token, req_pool_indices, seq_lens,
            mid_o, mid_lse,
            q.stride(0), q.stride(1),
            req_to_token.stride(0),
            sm_scale_log2,
            QLEN=qlen, Q_TILE=qt, H_Q=H_Q, H_KV=H_KV, G=G, D=D, D_HALF=D // 2, N_BLK=D // 16,
            BLOCK_N=64, NUM_SPLITS=sp,
            IS_CAUSAL_VERIFY=is_causal_verify,
            PAGE_SIZE=page_size,
            num_warps=4, num_stages=3,
            **kw3,
        )
        _nvfp4_decode_combine_v3_kernel[(B * qlen * H_Q,)](
            mid_o, mid_lse, out,
            NUM_SPLITS=sp, SP_NP2=triton.next_power_of_2(sp), D=D,
            num_warps=4,
        )
        return out

    if _use_v2:
        qt = min(4, qlen)
        nq = qlen // qt
        _nvfp4_decode_stage1_v2_kernel[(sp, B * H_KV * nq)](
            q, k_buf, v_buf, k_scale_buf, v_scale_buf,
            req_to_token, req_pool_indices, seq_lens,
            mid_o, mid_lse,
            q.stride(0), q.stride(1),
            req_to_token.stride(0),
            float(sm_scale * 1.4426950408889634),
            QLEN=qlen, Q_TILE=qt, H_Q=H_Q, H_KV=H_KV, G=G, D=D, D_HALF=D // 2, N_BLK=D // 16,
            BLOCK_N=64, NUM_SPLITS=sp,
            IS_CAUSAL_VERIFY=is_causal_verify,
            PAGE_SIZE=page_size,
            num_warps=4, num_stages=3,
        )
        _nvfp4_decode_combine_np2_kernel[(B * qlen * H_Q,)](
            mid_o, mid_lse, out,
            NUM_SPLITS=sp, SP_NP2=triton.next_power_of_2(sp), D=D,
            num_warps=4,
        )
        return out

    bn = 32 if qlen == 4 else 64
    nw = 8 if qlen >= 8 else 4
    mr = 160 if qlen <= 4 else None
    kw = {"maxnreg": mr} if mr is not None else {}
    _nvfp4_decode_stage1_kernel[(sp, B * H_KV)](
        q, k_buf, v_buf, k_scale_buf, v_scale_buf,
        req_to_token, req_pool_indices, seq_lens,
        mid_o, mid_lse,
        q.stride(0), q.stride(1),
        req_to_token.stride(0),
        float(sm_scale * 1.4426950408889634),
        QLEN=qlen, H_Q=H_Q, H_KV=H_KV, G=G, D=D, D_HALF=D // 2, N_BLK=D // 16,
        BLOCK_N=bn, NUM_SPLITS=sp,
        IS_CAUSAL_VERIFY=is_causal_verify,
        PAGE_SIZE=page_size,
        num_warps=nw, num_stages=2,
        **kw,
    )
    _nvfp4_decode_combine_kernel[(B * qlen * H_Q,)](
        mid_o, mid_lse, out,
        NUM_SPLITS=sp, D=D,
        num_warps=4,
    )
    return out


class SM120Nvfp4GlobalKVPool(MHATokenToKVPool):
    """MHA global KV pool storing Meta QAT NVFP4 (unit global scale, block=16, e4m3 scales).

    Note: exposes raw packed (k_buf, v_buf) via get_kv_buffer; FlashInferAttnBackend
    intercepts global layers when SGLANG_SM120_HYBRID_NVFP4_GLOBAL_KV=1.
    """
    is_sm120_nvfp4_pool: bool = True

    def _create_buffers(self):
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ):
                m = self.size + self.page_size
                n = self.head_num
                k = self.head_dim
                assert k == 128, f"SM120Nvfp4GlobalKVPool expects head_dim=128, got {k}"
                self.store_dtype = torch.uint8
                self.k_buffer = [
                    torch.zeros((m, n, k // 2), dtype=torch.uint8, device=self.device)
                    for _ in range(self.layer_num)
                ]
                self.v_buffer = [
                    torch.zeros((m, n, k // 2), dtype=torch.uint8, device=self.device)
                    for _ in range(self.layer_num)
                ]
                self.k_scale_buffer = [
                    torch.zeros((m, n, k // 16), dtype=torch.uint8, device=self.device)
                    for _ in range(self.layer_num)
                ]
                self.v_scale_buffer = [
                    torch.zeros((m, n, k // 16), dtype=torch.uint8, device=self.device)
                    for _ in range(self.layer_num)
                ]
                # Pre-allocated reusable workspaces for NVFP4 decode & chunked prefill
                # mid_o: 32 MiB bf16 (fits B=64, qlen=16, H_Q=32, sp=4, D=128)
                # mid_lse: 0.5 MiB f32 (fits B=64, qlen=16, H_Q=32, sp=4)
                _pref_len = max(1, int(os.environ.get("SGLANG_SM120_NVFP4_PREFILL_CHUNK", "32768")))
                _mid_o_elems = 16 * 1024 * 1024
                _mid_lse_elems = 128 * 1024
                _pref_k_elems = _pref_len * n * k
                self._nvfp4_mid_o = torch.empty((_mid_o_elems,), dtype=torch.bfloat16, device=self.device)
                self._nvfp4_mid_lse = torch.empty((_mid_lse_elems,), dtype=torch.float32, device=self.device)
                if os.environ.get("SGLANG_SM120_NVFP4_ALIAS_WS", "0") == "1" and (2 * _pref_k_elems <= _mid_o_elems):
                    self._nvfp4_pref_k = self._nvfp4_mid_o[:_pref_k_elems].view(_pref_len, n, k)
                    self._nvfp4_pref_v = self._nvfp4_mid_o[_pref_k_elems : 2 * _pref_k_elems].view(_pref_len, n, k)
                else:
                    self._nvfp4_pref_k = torch.empty((_pref_len, n, k), dtype=torch.bfloat16, device=self.device)
                    self._nvfp4_pref_v = torch.empty((_pref_len, n, k), dtype=torch.bfloat16, device=self.device)

    def _init_kv_copy_and_warmup(self):
        if os.environ.get("SGLANG_SM120_NVFP4_WARMUP", "1") != "1":
            return
        try:
            n = self.head_num
            k = self.head_dim
            dev = self.device
            tmp_slots = 256
            kb = torch.zeros((tmp_slots, n, k // 2), dtype=torch.uint8, device=dev)
            vb = torch.zeros((tmp_slots, n, k // 2), dtype=torch.uint8, device=dev)
            ksb = torch.zeros((tmp_slots, n, k // 16), dtype=torch.uint8, device=dev)
            vsb = torch.zeros((tmp_slots, n, k // 16), dtype=torch.uint8, device=dev)
            for _t in (1, 16):
                _kt = torch.zeros((_t, n, k), dtype=torch.bfloat16, device=dev)
                _vt = torch.zeros((_t, n, k), dtype=torch.bfloat16, device=dev)
                _loc = torch.arange(_t, dtype=torch.int64, device=dev)
                nvfp4_kv_quant_store(_kt, _vt, _loc, kb, vb, ksb, vsb)
            _r2t = torch.arange(tmp_slots, dtype=torch.int32, device=dev).view(1, tmp_slots)
            _ri = torch.zeros((1,), dtype=torch.int32, device=dev)
            for _sp, _ln in ((0, 16), (128, 47)):
                _ko = torch.empty((_ln, n, k), dtype=torch.bfloat16, device=dev)
                _vo = torch.empty((_ln, n, k), dtype=torch.bfloat16, device=dev)
                nvfp4_kv_dequant_range(kb, vb, ksb, vsb, _r2t, _ri, _sp, _ln, _ko, _vo)
        except Exception as e:
            print(f"[SM120Nvfp4GlobalKVPool] warmup skipped: {e}", flush=True)

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        for i in range(self.layer_num):
            self.k_buffer[i][tgt_loc] = self.k_buffer[i][src_loc]
            self.v_buffer[i][tgt_loc] = self.v_buffer[i][src_loc]
            self.k_scale_buffer[i][tgt_loc] = self.k_scale_buffer[i][src_loc]
            self.v_scale_buffer[i][tgt_loc] = self.v_scale_buffer[i][src_loc]

    def _clear_buffers(self):
        del self.k_buffer, self.v_buffer, self.k_scale_buffer, self.v_scale_buffer

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        idx = (layer_id_override if layer_id_override is not None else layer.layer_id) - self.start_layer
        nvfp4_kv_quant_store(
            cache_k, cache_v, loc,
            self.k_buffer[idx], self.v_buffer[idx],
            self.k_scale_buffer[idx], self.v_scale_buffer[idx],
        )

    def get_kv_scales_for_layer(self, layer_id_pool: int):
        return (
            self.k_buffer[layer_id_pool],
            self.v_buffer[layer_id_pool],
            self.k_scale_buffer[layer_id_pool],
            self.v_scale_buffer[layer_id_pool],
        )
