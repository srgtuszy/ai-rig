#!/usr/bin/env python3
"""Colab H100 Milestones 3 & 5: 4-Layer Sliding-Window Phase B Routing Concentration & Full 40L Sweep."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from dsv41_pytorch import (
    CpuOffloadMasterAdamW,
    apply_rope_tail,
    build_yarn_thetas,
    dsv41_engram_inject,
    dsv41_hc_apply_pre,
    dsv41_hc_sinkhorn,
    mhc_post_combine,
    mla_swa_comp_attention,
    moe_sqrtsoftplus_gate,
    rmsnorm,
    sparse_topk_kl_loss,
    swiglu_clamped,
)
from gguf_io import (
    GGML_TYPE_MXFP4,
    QUANT_GEOM,
    GgufReader,
    decode_fp8_e4m3_torch,
    dequant_mxfp4_packed_torch,
)

COMPRESS_RATIOS = [0, 0] + [2] * 18 + [1] * 20
KV_SOURCE_LAYERS = [2, 8, 14, 20]


def kv_src_of_layer(il: int) -> int:
    if COMPRESS_RATIOS[il] == 0:
        return il
    cands = [s for s in KV_SOURCE_LAYERS if s <= il]
    return max(cands) if cands else il


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_arex_layer_orders(arex_path: Path, n_layers: int = 40, n_experts: int = 384) -> list[list[int]]:
    """Exact match to `per_layer_expert_order` in `crates/airig-gguf/src/bin/airig-dsv41-quant.rs`."""
    raw = arex_path.read_bytes()
    if len(raw) < 16 or raw[:4] != b"AREX":
        raise ValueError(f"Invalid AREX rank table: {arex_path}")
    ver, nl, _ = struct.unpack_from("<III", raw, 4)
    if ver not in (1, 2) or nl != n_layers:
        raise ValueError(f"Unexpected AREX header ver={ver} nl={nl}")
    per_layer: list[list[int]] = [[] for _ in range(n_layers)]
    seen = [[False] * n_experts for _ in range(n_layers)]
    for off in range(16, len(raw), 4):
        if off + 4 > len(raw):
            break
        l, ex = struct.unpack_from("<HH", raw, off)
        if l < n_layers and ex < n_experts and not seen[l][ex]:
            seen[l][ex] = True
            per_layer[l].append(ex)
    for l in range(n_layers):
        for ex in range(n_experts):
            if not seen[l][ex]:
                per_layer[l].append(ex)
    return per_layer


def probe_hf_gguf_tensor_index(hf_repo: str) -> dict[str, str]:
    """Use HTTP Range requests (`first 2 MiB` per non-Engram shard) to map `tensor_name -> rel_path` in <3s."""
    shard_ids = ["00001", "00002", "00003", "00004", "00005", "00006", "00007", "00009"]
    scalar_fmts = GgufReader._SCALAR_FMTS
    tensor_to_rel: dict[str, str] = {}

    for sid in shard_ids:
        rel = f"UD-Q8_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-{sid}-of-00009.gguf"
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{rel}"
        req = urllib.request.Request(url, headers={"Range": "bytes=0-12582911"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            buf = resp.read()
        if buf[:4] != b"GGUF":
            raise RuntimeError(f"Bad GGUF header from {url}")
        _, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
        pos = 24

        def _rstr(p: int) -> tuple[str, int]:
            n = struct.unpack_from("<Q", buf, p)[0]
            p += 8
            return buf[p : p + n].decode("utf-8", errors="replace"), p + n

        def _skip_val(vt: int, p: int) -> int:
            if vt in scalar_fmts:
                return p + struct.calcsize(scalar_fmts[vt])
            if vt == 8:
                n = struct.unpack_from("<Q", buf, p)[0]
                return p + 8 + n
            if vt == 9:
                et, alen = struct.unpack_from("<IQ", buf, p)
                p += 12
                if et in scalar_fmts:
                    return p + alen * struct.calcsize(scalar_fmts[et])
                for _ in range(alen):
                    p = _skip_val(et, p)
                return p
            raise ValueError(f"Unknown vtype {vt}")

        for _ in range(n_kv):
            _, pos = _rstr(pos)
            vt = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            pos = _skip_val(vt, pos)

        for _ in range(n_tensors):
            tname, pos = _rstr(pos)
            nd = struct.unpack_from("<I", buf, pos)[0]
            pos += 4 + 8 * nd + 12
            tensor_to_rel[tname] = rel

    return tensor_to_rel


class ShardCacheManager:
    """Streams only required HF GGUF shards onto Colab SSD and deletes stale shards to stay <100 GB."""

    def __init__(self, hf_repo: str, cache_dir: Path, tensor_to_rel: dict[str, str]) -> None:
        self.hf_repo = hf_repo
        self.cache_dir = cache_dir
        self.tensor_to_rel = tensor_to_rel
        self.readers: dict[str, GgufReader] = {}
        self.local_paths: dict[str, Path] = {}

    def ensure_tensors(self, names: list[str], keep_rels: set[str] | None = None) -> None:
        needed = {self.tensor_to_rel[n] for n in names}
        keep = needed | (keep_rels or set())
        # Evict no-longer-needed shards before downloading new ones (including orphans from prior runs)
        for rel in list(self.readers.keys()):
            if rel not in keep:
                self.readers.pop(rel).close()
                lp = self.local_paths.pop(rel, None)
                if lp is not None and lp.exists():
                    try:
                        lp.unlink()
                    except OSError:
                        pass
        shard_dir = self.cache_dir / "UD-Q8_K_XL"
        if shard_dir.is_dir():
            for orphan in shard_dir.glob("*.gguf"):
                rel_o = f"UD-Q8_K_XL/{orphan.name}"
                if rel_o not in keep:
                    try:
                        orphan.unlink()
                    except OSError:
                        pass
        for rel in sorted(needed):
            if rel not in self.readers:
                print(f"  [hf] downloading {rel}...")
                p = Path(hf_hub_download(repo_id=self.hf_repo, filename=rel, local_dir=self.cache_dir))
                self.local_paths[rel] = p
                self.readers[rel] = GgufReader(p)

    def reader_for(self, tensor_name: str) -> GgufReader:
        return self.readers[self.tensor_to_rel[tensor_name]]

    def close_all(self) -> None:
        for r in self.readers.values():
            r.close()
        self.readers.clear()


class Mxfp4LinearFn(torch.autograd.Function):
    """Memory-optimal MXFP4 linear op that never retains dequantized 22.5 MiB BF16 expert matrices
    in the autograd graph across 250+ active experts/layer (saving >40 GiB of GPU VRAM during backward).
    """

    @staticmethod
    def forward(ctx, x_bf16: torch.Tensor, packed_u8: torch.Tensor, out_d: int, in_d: int) -> torch.Tensor:
        dt = x_bf16.dtype
        ctx.packed_u8 = packed_u8
        ctx.dims = (out_d, in_d)
        ctx.x_dtype = dt
        p_gpu = packed_u8 if packed_u8.is_cuda else packed_u8.to(x_bf16.device, non_blocking=True)
        w = dequant_mxfp4_packed_torch(p_gpu, (out_d, in_d), dt)
        return F.linear(x_bf16, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        dt = ctx.x_dtype
        p_u8 = ctx.packed_u8
        p_gpu = p_u8 if p_u8.is_cuda else p_u8.to(grad_out.device, non_blocking=True)
        w = dequant_mxfp4_packed_torch(p_gpu, ctx.dims, dt)
        if dt == torch.float16:
            grad_x = ((grad_out.to(torch.float32) * 1024.0).clamp(-60000.0, 60000.0).to(dt) @ w).to(grad_out.dtype) / 1024.0
        else:
            grad_x = (grad_out.to(dt) @ w).to(grad_out.dtype)
        return grad_x, None, None, None


def mxfp4_linear(x_bf16: torch.Tensor, packed_u8: torch.Tensor, out_d: int, in_d: int) -> torch.Tensor:
    return Mxfp4LinearFn.apply(x_bf16, packed_u8, out_d, in_d)


class Mxfp4SwigluExpertFn(torch.autograd.Function):
    """Fused Gate+Up+ClampedSwiGLU+Down MXFP4 frozen expert op (`[3, n_blocks, 17]` stacked buffer):
    - 1 contiguous 18.75 MiB H2D copy instead of 3 separate 6.25 MiB copies (0 copies for GPU-resident warm bank).
    - 1 fused `[2*n_ff, n_embd]` Gate+Up GEMM instead of 2 separate GEMMs.
    - Saves ONLY `x_bf16` (`[M_e, 5120]`), keeping 0 bytes of `g, u, act` intermediate activations across 320 experts.
    """

    @staticmethod
    def forward(ctx, x_bf16: torch.Tensor, gud_u8: torch.Tensor, n_ff: int, n_embd: int) -> torch.Tensor:
        dt = x_bf16.dtype
        ctx.gud_u8 = gud_u8
        ctx.dims = (n_ff, n_embd)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(x_bf16)
        p_gpu = gud_u8 if gud_u8.is_cuda else gud_u8.to(x_bf16.device, non_blocking=True)
        w_gu = dequant_mxfp4_packed_torch(p_gpu[:2], (2 * n_ff, n_embd), dt)
        gu = F.linear(x_bf16, w_gu)
        del w_gu
        g, u = gu.chunk(2, dim=-1)
        act = swiglu_clamped(g, u, 10.0).to(dt)
        del gu, g, u
        w_d = dequant_mxfp4_packed_torch(p_gpu[2], (n_embd, n_ff), dt)
        out = F.linear(act, w_d)
        del w_d, act, p_gpu
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (x_bf16,) = ctx.saved_tensors
        dt = x_bf16.dtype
        n_ff, n_embd = ctx.dims
        gud_u8 = ctx.gud_u8
        p_gpu = gud_u8 if gud_u8.is_cuda else gud_u8.to(grad_out.device, non_blocking=True)
        w_gu = dequant_mxfp4_packed_torch(p_gpu[:2], (2 * n_ff, n_embd), dt)
        w_d = dequant_mxfp4_packed_torch(p_gpu[2], (n_embd, n_ff), dt)
        del p_gpu
        scale = 1024.0 if dt == torch.float16 else 1.0
        g_scaled = (grad_out.to(torch.float32) * scale).clamp(-60000.0, 60000.0).to(dt) if dt == torch.float16 else grad_out.to(dt)
        with torch.enable_grad():
            x_req = x_bf16.detach().requires_grad_(True)
            gu = F.linear(x_req, w_gu)
            g, u = gu.chunk(2, dim=-1)
            act = swiglu_clamped(g, u, 10.0).to(dt)
            y = F.linear(act, w_d)
            (grad_x,) = torch.autograd.grad(y, x_req, g_scaled)
        del w_gu, w_d
        return grad_x.to(grad_out.dtype) / scale, None, None, None


def mxfp4_swiglu_expert(x_bf16: torch.Tensor, gud_u8: torch.Tensor, n_ff: int, n_embd: int) -> torch.Tensor:
    return Mxfp4SwigluExpertFn.apply(x_bf16, gud_u8, n_ff, n_embd)


class SafeCastLinearFn(torch.autograd.Function):
    """Tensor-Core linear op (`FP16` on Turing / `BF16` on Ampere+) returning `FP32` logits with
    `1024x` loss-scaled FP16 backward so `1/N`-averaged KL gradients never underflow in FP16.
    """

    @staticmethod
    def forward(ctx, x_f32: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.w = w
        return F.linear(x_f32.to(w.dtype), w).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        w = ctx.w
        dt = w.dtype
        if dt == torch.float16:
            gx = ((grad_out.to(torch.float32) * 1024.0).clamp(-60000.0, 60000.0).to(dt) @ w).to(torch.float32) / 1024.0
        else:
            gx = (grad_out.to(dt) @ w).to(torch.float32)
        return gx, None


def chunked_lm_head_kl_loss(
    h_fin: torch.Tensor,
    lm_head: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    chunk_rows: int = 512,
) -> torch.Tensor:
    """Compute exact `sparse_topk_kl_loss` in 512-token tiles so `[N, 129280]` logits peak at <=256 MiB."""
    n_tot = h_fin.shape[0]
    h_f32 = h_fin if h_fin.dtype == torch.float32 else h_fin.to(torch.float32)
    if n_tot <= chunk_rows:
        logits = SafeCastLinearFn.apply(h_f32, lm_head)
        return sparse_topk_kl_loss(logits, teacher_topk_ids, teacher_topk_logprobs)

    def _tile_kl(h_c: torch.Tensor, ids_c: torch.Tensor, lps_c: torch.Tensor) -> torch.Tensor:
        logits_c = SafeCastLinearFn.apply(h_c, lm_head)
        return sparse_topk_kl_loss(logits_c, ids_c, lps_c)

    need_ckpt = torch.is_grad_enabled() and h_f32.requires_grad
    acc = torch.zeros((), device=h_fin.device, dtype=torch.float32)
    for i0 in range(0, n_tot, chunk_rows):
        i1 = min(i0 + chunk_rows, n_tot)
        w = float(i1 - i0) / float(n_tot)
        hc = h_f32[i0:i1]
        ic = teacher_topk_ids[i0:i1]
        lc = teacher_topk_logprobs[i0:i1]
        kl_c = grad_checkpoint(_tile_kl, hc, ic, lc, use_reentrant=False) if need_ckpt else _tile_kl(hc, ic, lc)
        acc = acc + kl_c * w
    return acc


@torch.no_grad()
def compute_exact_topk_logprobs(
    h_fin: torch.Tensor,
    lm_head: torch.Tensor,
    top_k: int = 64,
    chunk_rows: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact full-vocabulary log-softmax Top-K `(ids [N, K] int32, logprobs [N, K] float32)`."""
    n_tot = h_fin.shape[0]
    ids_list = []
    lps_list = []
    for i0 in range(0, n_tot, chunk_rows):
        i1 = min(i0 + chunk_rows, n_tot)
        logits_c = F.linear(h_fin[i0:i1].to(lm_head.dtype), lm_head).to(torch.float32)
        logp_c = F.log_softmax(logits_c, dim=-1)
        top_lp, top_id = torch.topk(logp_c, k=top_k, dim=-1, largest=True, sorted=True)
        ids_list.append(top_id.to(torch.int32).cpu())
        lps_list.append(top_lp.to(torch.float32).cpu())
    return torch.cat(ids_list, dim=0), torch.cat(lps_list, dim=0)


class ColdExpertOutputCache:
    """100% bit-exact GPU memoization table for frozen cold experts (`e_id in [hot_experts..384)`)
    when input `cur_f` is invariant across epochs of `_train_single_layer(il)`.
    Eliminates >99.5% of cold MXFP4 dequants and GEMMs after pass 0 (~6-10x layer speedup on L4!).
    """

    def __init__(
        self,
        n_total_toks: int,
        n_cold: int,
        n_embd: int,
        device: torch.device,
        max_entries: int = 262144,
    ) -> None:
        self.slot_table = torch.full((n_total_toks, n_cold), -1, device=device, dtype=torch.int32)
        self.values = torch.empty((max_entries, n_embd), device=device, dtype=torch.bfloat16)
        self.used = 0
        self.max_entries = max_entries


class PhaseBTrunkLayer(nn.Module):
    """Exact DeepSeek-V4.1 trunk layer with frozen attention/cold-MXFP4 experts and trainable
    router + bias + shared expert + rank-64 LoRA on the top-64 AREX VRAM experts.
    """

    def __init__(
        self,
        il: int,
        mgr: ShardCacheManager,
        arex_perm: list[int],
        hot_experts: int,
        lora_rank: int,
        device: torch.device,
        single_layer_mode: bool = False,
    ) -> None:
        super().__init__()
        self.il = il
        self.single_layer_mode = single_layer_mode
        self.n_embd = 5120
        self.n_ff = 2304
        self.n_head = 64
        self.comp_dim = 512
        self.q_lora_rank = 1280
        self.attn_out_groups = 8
        self.attn_out_lora_rank = 1024
        self.rope_dim = 64
        self.rms_norm_eps = 1e-20
        self.hc_eps = 1e-6
        self.hc_iters = 20
        self.n_expert = 384
        self.top_k = 6
        self.hot_experts = hot_experts
        self.lora_rank = lora_rank
        self.lora_scale = 1.0 / math.sqrt(float(lora_rank))
        self.compress_ratio = COMPRESS_RATIOS[il]
        self.gemm_dtype = (
            torch.float16
            if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8)
            else torch.bfloat16
        )

        p = f"blk.{il}"
        perm_t = torch.tensor(arex_perm, device=device, dtype=torch.long)

        def _ld(suffix: str, dt: torch.dtype) -> torch.Tensor:
            nm = f"{p}.{suffix}"
            return mgr.reader_for(nm).load_tensor_torch(nm, device=device, dtype=dt)

        # Frozen mHC & Attention buffers
        self.register_buffer("hc_attn_fn", _ld("hc_attn_fn.weight", torch.float32))
        self.register_buffer("hc_attn_scale", _ld("hc_attn_scale.weight", torch.float32))
        self.register_buffer("hc_attn_base", _ld("hc_attn_base.weight", torch.float32))
        self.register_buffer("attn_norm", _ld("attn_norm.weight", torch.float32))
        self.register_buffer("q_a", _ld("attn_q_a.weight", self.gemm_dtype))
        self.register_buffer("q_a_norm", _ld("attn_q_a_norm.weight", torch.float32))
        self.register_buffer("q_b", _ld("attn_q_b.weight", self.gemm_dtype))
        self.register_buffer("kv", _ld("attn_kv.weight", self.gemm_dtype))
        self.register_buffer("kv_a_norm", _ld("attn_kv_a_norm.weight", torch.float32))
        self.register_buffer("sinks", _ld("attn_sinks.weight", torch.float32))
        self.register_buffer("output_a", _ld("attn_output_a.weight", self.gemm_dtype))
        self.register_buffer("output_b", _ld("attn_output_b.weight", self.gemm_dtype))

        if il in KV_SOURCE_LAYERS:
            self.register_buffer("comp_kv_w", _ld("attn_compressor_kv.weight", self.gemm_dtype))
            self.register_buffer("comp_norm_w", _ld("attn_compressor_norm.weight", torch.float32))
            if self.compress_ratio == 2:
                self.register_buffer("comp_gate_w", _ld("attn_compressor_gate.weight", self.gemm_dtype))
            else:
                self.comp_gate_w = None
        else:
            self.comp_kv_w = None
            self.comp_norm_w = None
            self.comp_gate_w = None

        if il in (1, 14):
            self.register_buffer("engram_kv_w", _ld("engram_kv.weight", torch.bfloat16))
            self.register_buffer("engram_gate_w", _ld("engram_gate.weight", torch.float32))
        else:
            self.engram_kv_w = None
            self.engram_gate_w = None

        self.register_buffer("hc_ffn_fn", _ld("hc_ffn_fn.weight", torch.float32))
        self.register_buffer("hc_ffn_scale", _ld("hc_ffn_scale.weight", torch.float32))
        self.register_buffer("hc_ffn_base", _ld("hc_ffn_base.weight", torch.float32))
        self.register_buffer("ffn_norm", _ld("ffn_norm.weight", torch.float32))

        # Trainable Router (permuted to exact AREX order!)
        gi = _ld("ffn_gate_inp.weight", torch.float32)[perm_t].contiguous()
        eb = _ld("exp_probs_b.bias", torch.float32)[perm_t].contiguous()
        self.gate_inp = nn.Parameter(gi)
        self.exp_probs_b = nn.Parameter(eb)

        # Trainable Shared Expert (`BF16` -> FP32 master parameter for clean AdamW updates)
        self.gate_shexp = nn.Parameter(_ld("ffn_gate_shexp.weight", torch.float32))
        self.up_shexp = nn.Parameter(_ld("ffn_up_shexp.weight", torch.float32))
        self.down_shexp = nn.Parameter(_ld("ffn_down_shexp.weight", torch.float32))

        # Load 384 experts directly from raw MXFP4 bytes in AREX order:
        # Top `hot_experts` dequantized to BF16 in VRAM; cold `[hot_experts..384)` kept as packed MXFP4 uint8 (`5.6 GiB/layer`)!
        self._load_arex_experts(mgr, p, arex_perm, device)

        # Rank-64 LoRA on top `hot_experts` (`B` zero-initialized so Step 0 == untouched base!)
        k = hot_experts
        r = lora_rank
        self.lora_gate_A = nn.Parameter(torch.randn(k, r, self.n_embd, device=device, dtype=torch.float32) * 0.01)
        self.lora_gate_B = nn.Parameter(torch.zeros(k, self.n_ff, r, device=device, dtype=torch.float32))
        self.lora_up_A = nn.Parameter(torch.randn(k, r, self.n_embd, device=device, dtype=torch.float32) * 0.01)
        self.lora_up_B = nn.Parameter(torch.zeros(k, self.n_ff, r, device=device, dtype=torch.float32))
        self.lora_down_A = nn.Parameter(torch.randn(k, r, self.n_ff, device=device, dtype=torch.float32) * 0.01)
        self.lora_down_B = nn.Parameter(torch.zeros(k, self.n_embd, r, device=device, dtype=torch.float32))

        freq_base = 10000.0 if self.compress_ratio == 0 else 160000.0
        yarn_scale = 1.0 if self.compress_ratio == 0 else 16.0
        self.register_buffer(
            "thetas",
            build_yarn_thetas(self.rope_dim, freq_base, yarn_scale, 65536, 32.0, 1.0, device=device),
            persistent=False,
        )

    def _load_arex_experts(
        self,
        mgr: ShardCacheManager,
        prefix: str,
        arex_perm: list[int],
        device: torch.device,
    ) -> None:
        k_hot = self.hot_experts
        n_cold = self.n_expert - k_hot
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        self.pack_hot_mxfp4 = vram_gb < 65.0 and not (self.single_layer_mode and vram_gb >= 20.0)
        if vram_gb >= 65.0 or (self.single_layer_mode and vram_gb >= 14.0):
            # Single-layer mode: ALL 384 MXFP4 experts (7.03 GiB total) live 100% in GPU VRAM even on T4/L4!
            self.n_warm_gpu = n_cold
        elif vram_gb >= 35.0:
            # On 40 GiB A100: `64 + 224 = 288 / 384` AREX experts/layer in 1.55 TB/s HBM2e (~6.2 GiB free margin)!
            self.n_warm_gpu = min(224, n_cold)
        elif vram_gb >= 20.0:
            self.n_warm_gpu = min(80, n_cold)
        else:
            self.n_warm_gpu = 0
        self.n_cold_cpu = n_cold - self.n_warm_gpu
        n_blks = (self.n_ff * self.n_embd) // 32
        exp_bytes = n_blks * 17

        hot_idx = arex_perm[:k_hot]
        warm_idx = arex_perm[k_hot : k_hot + self.n_warm_gpu]
        cold_idx = arex_perm[k_hot + self.n_warm_gpu :]

        warm_parts = []
        cold_parts = []
        for kind, out_d, in_d in (
            ("gate", self.n_ff, self.n_embd),
            ("up", self.n_ff, self.n_embd),
            ("down", self.n_embd, self.n_ff),
        ):
            tname = f"{prefix}.ffn_{kind}_exps.weight"
            rdr = mgr.reader_for(tname)
            info = rdr.tensors[tname]
            if info.qtype != GGML_TYPE_MXFP4:
                raise ValueError(f"Expected MXFP4 (39) for {tname}, got {info.qtype}")
            raw_mv = rdr.raw_tensor_bytes(tname)
            raw_np = np.frombuffer(raw_mv, dtype=np.uint8).reshape(self.n_expert, exp_bytes)

            hot_packed = torch.from_numpy(raw_np[hot_idx].copy()).to(device=device)
            if self.pack_hot_mxfp4:
                setattr(self, f"hot_{kind}_mxfp4", hot_packed.view(k_hot, n_blks, 17))
            else:
                hot_bf16 = dequant_mxfp4_packed_torch(hot_packed, (k_hot, out_d, in_d), dtype=self.gemm_dtype)
                del hot_packed
                setattr(self, f"hot_{kind}_base", hot_bf16)

            if self.n_warm_gpu > 0:
                warm_parts.append(torch.from_numpy(raw_np[warm_idx].copy()).view(self.n_warm_gpu, n_blks, 17))
            if self.n_cold_cpu > 0:
                cold_parts.append(torch.from_numpy(raw_np[cold_idx].copy()).view(self.n_cold_cpu, n_blks, 17))

        # Stack `[gate, up, down]` along dim=1 -> `[E, 3, n_blks, 17]` contiguous per expert!
        self.warm_gpu_gud_mxfp4 = (
            torch.stack(warm_parts, dim=1).contiguous().to(device=device) if self.n_warm_gpu > 0 else None
        )
        self.cold_cpu_gud_mxfp4 = (
            torch.stack(cold_parts, dim=1).contiguous() if self.n_cold_cpu > 0 else None
        )
        del warm_parts, cold_parts

    def _run_frozen_attn(
        self,
        x_hc: torch.Tensor,
        pre_ffn_prev: torch.Tensor | None,
        ext_comp_kv: torch.Tensor | None,
        engram_in: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _, _ = x_hc.shape
        dev = x_hc.device
        pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, seq_len)

        if self.engram_kv_w is not None and engram_in is not None:
            x_hc = dsv41_engram_inject(x_hc, engram_in, self.engram_kv_w, self.engram_gate_w, self.rms_norm_eps)

        x_flat = x_hc.view(bsz, seq_len, 4 * self.n_embd)
        mixes_a = F.linear(rmsnorm(x_flat, None, self.rms_norm_eps), self.hc_attn_fn)
        pre_attn, post_attn, comb_attn = dsv41_hc_sinkhorn(
            mixes_a, self.hc_attn_scale, self.hc_attn_base, self.hc_eps, self.hc_iters
        )
        cur_a = dsv41_hc_apply_pre(x_hc, pre_ffn_prev, self.attn_norm, self.rms_norm_eps).to(self.gemm_dtype)

        qa = rmsnorm(F.linear(cur_a, self.q_a), self.q_a_norm, self.rms_norm_eps).to(self.gemm_dtype)
        qb = F.linear(qa, self.q_b).view(bsz, seq_len, self.n_head, self.comp_dim)
        q_rot = apply_rope_tail(qb, pos_ids, self.thetas, self.rope_dim, inverse=False).to(torch.float32)

        kv_raw = rmsnorm(F.linear(cur_a, self.kv), self.kv_a_norm, self.rms_norm_eps).unsqueeze(2)
        raw_kv = apply_rope_tail(kv_raw, pos_ids, self.thetas, self.rope_dim, inverse=False).squeeze(2)

        new_ckv = x_hc.new_empty(0)
        if self.comp_kv_w is not None:
            ckv = F.linear(cur_a, self.comp_kv_w).to(torch.float32)
            if self.compress_ratio == 2 and self.comp_gate_w is not None:
                cg = F.linear(cur_a, self.comp_gate_w).to(torch.float32)
                ckv_p = ckv.view(bsz, seq_len // 2, 2, self.comp_dim)
                cg_p = cg.view(bsz, seq_len // 2, 2, self.comp_dim)
                w_pool = torch.softmax(cg_p, dim=2)
                pooled = (w_pool * ckv_p).sum(dim=2)
                c_lat = rmsnorm(pooled, self.comp_norm_w, self.rms_norm_eps).unsqueeze(2)
                pos_r2 = (torch.arange(seq_len // 2, device=dev) * 2).unsqueeze(0).expand(bsz, seq_len // 2)
                c_rot = apply_rope_tail(c_lat, pos_r2, self.thetas, self.rope_dim, inverse=False).squeeze(2)
                new_ckv = c_rot.to(torch.float32)
            else:
                c_lat = rmsnorm(ckv, self.comp_norm_w, self.rms_norm_eps).unsqueeze(2)
                c_rot = apply_rope_tail(c_lat, pos_ids, self.thetas, self.rope_dim, inverse=False).squeeze(2)
                new_ckv = c_rot.to(torch.float32)

        comp_kv = (new_ckv if self.comp_kv_w is not None else ext_comp_kv) if self.compress_ratio > 0 else None
        attn_raw = mla_swa_comp_attention(
            q_rot, raw_kv, comp_kv, self.sinks, sliding_window=128, compress_ratio=self.compress_ratio
        )
        attn_derope = apply_rope_tail(attn_raw, pos_ids, self.thetas, self.rope_dim, inverse=True).to(self.gemm_dtype)

        oa_w = self.output_a.view(self.attn_out_groups, self.attn_out_lora_rank, -1)
        attn_g = attn_derope.reshape(bsz * seq_len, self.attn_out_groups, -1)
        attn_mid = torch.einsum("ngi,goi->ngo", attn_g, oa_w).reshape(bsz, seq_len, -1)
        sub_a = F.linear(attn_mid, self.output_b)
        x_hc_out = mhc_post_combine(sub_a, x_hc, post_attn, comb_attn)
        return x_hc_out, pre_attn, new_ckv

    @torch.no_grad()
    def precompute_post_attn_and_mhc_ffn(
        self,
        x_hc: torch.Tensor,  # [B, T, 4, D] float32
        pre_ffn_prev: torch.Tensor | None,  # [B, T, 4] float32
        comp_kv_pool: dict[int, torch.Tensor],
        engram_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact invariant Attention + Pre-FFN mHC pass (`0` trainable parameters inside!).
        Returns `(x_hc_post_attn, pre_ffn, post_ffn, comb_ffn, cur_f)` all in float32.
        """
        bsz, seq_len, _, _ = x_hc.shape
        kv_src = kv_src_of_layer(self.il)
        ext_ckv = comp_kv_pool.get(kv_src) if (self.compress_ratio > 0 and self.comp_kv_w is None) else None
        x_hc_post, pre_attn, new_ckv = self._run_frozen_attn(x_hc, pre_ffn_prev, ext_ckv, engram_in)
        if self.comp_kv_w is not None:
            comp_kv_pool[self.il] = new_ckv
        xf_flat = x_hc_post.view(bsz, seq_len, 4 * self.n_embd)
        mixes_f = F.linear(rmsnorm(xf_flat, None, self.rms_norm_eps), self.hc_ffn_fn)
        pre_ffn, post_ffn, comb_ffn = dsv41_hc_sinkhorn(
            mixes_f, self.hc_ffn_scale, self.hc_ffn_base, self.hc_eps, self.hc_iters
        )
        cur_f = dsv41_hc_apply_pre(x_hc_post, pre_attn, self.ffn_norm, self.rms_norm_eps)
        return x_hc_post, pre_ffn, post_ffn, comb_ffn, cur_f

    def forward_moe_post_combine(
        self,
        cur_f: torch.Tensor,  # [B, T, D] float32
        x_hc_post_attn: torch.Tensor,  # [B, T, 4, D] float32
        post_ffn: torch.Tensor,  # [B, T, 4] float32
        comb_ffn: torch.Tensor,  # [B, T, 4, 4] float32
        use_lora_and_ste: bool = True,
        ste_temp: float = 0.15,
        record_counts: torch.Tensor | None = None,
        cold_cache: ColdExpertOutputCache | None = None,
        g_tok_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trainable MoE FFN + `mhc_post_combine`: returns `(next_x_hc, tier_soft_probs, hard_top_idx)`."""
        bsz, seq_len, _ = cur_f.shape
        n_tok = bsz * seq_len
        cur_flat = cur_f.view(n_tok, self.n_embd)

        r_logits = F.linear(cur_flat, self.gate_inp)
        top_idx, top_wts, soft_probs = moe_sqrtsoftplus_gate(
            r_logits, self.exp_probs_b, self.top_k, True, 1.5, ste_temp=ste_temp
        )
        if not use_lora_and_ste:
            top_wts = top_wts.detach()

        if record_counts is not None:
            ones = torch.ones_like(top_idx.reshape(-1), dtype=torch.float64)
            record_counts.scatter_add_(0, top_idx.reshape(-1), ones)

        cur_bf = cur_flat.to(self.gemm_dtype)
        sh_g = F.linear(cur_bf, self.gate_shexp.to(self.gemm_dtype))
        sh_u = F.linear(cur_bf, self.up_shexp.to(self.gemm_dtype))
        sh_act = swiglu_clamped(sh_g, sh_u, 10.0).to(self.gemm_dtype)
        moe_acc = F.linear(sh_act, self.down_shexp.to(self.gemm_dtype)).to(torch.float32)

        # Single-sync sorted CSR expert dispatch (`1` GPU->CPU `.tolist()` sync instead of `321` `.nonzero()` syncs!)
        flat_e = top_idx.reshape(-1)
        counts_cpu = torch.bincount(flat_e, minlength=self.n_expert).tolist()
        order = torch.argsort(flat_e)
        tok_all = torch.div(order, self.top_k, rounding_mode="floor")
        slot_all = order % self.top_k
        hot_limit_e = self.hot_experts if cold_cache is not None else self.n_expert
        off = 0

        for e_id in range(hot_limit_e):
            cnt = counts_cpu[e_id]
            if cnt == 0:
                continue
            tok_rows = tok_all[off : off + cnt]
            slot_cols = slot_all[off : off + cnt]
            off += cnt
            x_e = cur_bf.index_select(0, tok_rows)

            if e_id < self.hot_experts:
                if self.pack_hot_mxfp4:
                    g_out = mxfp4_linear(x_e, self.hot_gate_mxfp4[e_id], self.n_ff, self.n_embd).to(torch.float32)
                    u_out = mxfp4_linear(x_e, self.hot_up_mxfp4[e_id], self.n_ff, self.n_embd).to(torch.float32)
                else:
                    g_out = F.linear(x_e, self.hot_gate_base[e_id]).to(torch.float32)
                    u_out = F.linear(x_e, self.hot_up_base[e_id]).to(torch.float32)
                if use_lora_and_ste:
                    xf_e = x_e.to(torch.float32)
                    g_out = g_out + F.linear(F.linear(xf_e, self.lora_gate_A[e_id]), self.lora_gate_B[e_id]) * self.lora_scale
                    u_out = u_out + F.linear(F.linear(xf_e, self.lora_up_A[e_id]), self.lora_up_B[e_id]) * self.lora_scale
                act_e = swiglu_clamped(g_out, u_out, 10.0)
                if self.pack_hot_mxfp4:
                    d_out = mxfp4_linear(act_e.to(self.gemm_dtype), self.hot_down_mxfp4[e_id], self.n_embd, self.n_ff).to(torch.float32)
                else:
                    d_out = F.linear(act_e.to(self.gemm_dtype), self.hot_down_base[e_id]).to(torch.float32)
                if use_lora_and_ste:
                    d_out = d_out + F.linear(F.linear(act_e, self.lora_down_A[e_id]), self.lora_down_B[e_id]) * self.lora_scale
            else:
                ce = e_id - self.hot_experts
                if ce < self.n_warm_gpu and self.warm_gpu_gud_mxfp4 is not None:
                    gud = self.warm_gpu_gud_mxfp4[ce]
                else:
                    assert self.cold_cpu_gud_mxfp4 is not None
                    gud = self.cold_cpu_gud_mxfp4[ce - self.n_warm_gpu]
                d_out = mxfp4_swiglu_expert(x_e, gud, self.n_ff, self.n_embd).to(torch.float32)

            w_e = top_wts[tok_rows, slot_cols].unsqueeze(-1)
            moe_acc.index_add_(0, tok_rows, d_out * w_e)

        if cold_cache is not None and off < flat_e.numel():
            l_toks = tok_all[off:]
            s_cols = slot_all[off:]
            g_toks = l_toks + g_tok_offset
            ce_all = flat_e[order[off:]] - self.hot_experts
            w_cold = top_wts[l_toks, s_cols].unsqueeze(-1)
            slots = cold_cache.slot_table[g_toks, ce_all]

            hit_m = slots >= 0
            if hit_m.any():
                hit_l = l_toks[hit_m]
                hit_s = slots[hit_m].to(torch.long)
                hit_w = w_cold[hit_m]
                d_hit = cold_cache.values.index_select(0, hit_s).to(torch.float32)
                moe_acc.index_add_(0, hit_l, d_hit * hit_w)

            miss_m = ~hit_m
            if miss_m.any():
                m_ltoks = l_toks[miss_m]
                m_gtoks = g_toks[miss_m]
                m_ce = ce_all[miss_m]
                m_w = w_cold[miss_m]
                counts_ce = torch.bincount(m_ce, minlength=self.n_expert - self.hot_experts).tolist()
                ord_m = torch.argsort(m_ce)
                off_m = 0
                for ce, cnt in enumerate(counts_ce):
                    if cnt == 0:
                        continue
                    sub = ord_m[off_m : off_m + cnt]
                    off_m += cnt
                    lt_e = m_ltoks.index_select(0, sub)
                    gt_e = m_gtoks.index_select(0, sub)
                    ce_e = m_ce.index_select(0, sub)
                    with torch.no_grad():
                        x_e = cur_bf.index_select(0, lt_e)
                        if ce < self.n_warm_gpu and self.warm_gpu_gud_mxfp4 is not None:
                            gud = self.warm_gpu_gud_mxfp4[ce]
                        else:
                            assert self.cold_cpu_gud_mxfp4 is not None
                            gud = self.cold_cpu_gud_mxfp4[ce - self.n_warm_gpu]
                        d_bf = mxfp4_swiglu_expert(x_e, gud, self.n_ff, self.n_embd).to(torch.bfloat16)
                        room = cold_cache.max_entries - cold_cache.used
                        if room > 0:
                            n_store = min(cnt, room)
                            s_start = cold_cache.used
                            s_end = s_start + n_store
                            cold_cache.values[s_start:s_end].copy_(d_bf[:n_store])
                            new_s = torch.arange(s_start, s_end, device=cur_f.device, dtype=torch.int32)
                            cold_cache.slot_table[gt_e[:n_store], ce_e[:n_store]] = new_s
                            cold_cache.used = s_end
                    # Outside `no_grad()` so STE gradients flow into `m_w` (`router` + `exp_probs_b`)!
                    moe_acc.index_add_(0, lt_e, d_bf.to(torch.float32) * m_w.index_select(0, sub))

        next_hc = mhc_post_combine(moe_acc.view(bsz, seq_len, self.n_embd), x_hc_post_attn, post_ffn, comb_ffn)
        return next_hc, soft_probs, top_idx

    def forward_layer(
        self,
        x_hc: torch.Tensor,  # [B, T, 4, D] float32
        pre_ffn_prev: torch.Tensor | None,  # [B, T, 4] float32
        comp_kv_pool: dict[int, torch.Tensor],  # kv_src_layer -> [B, T_comp, 512] float32
        engram_in: torch.Tensor | None = None,  # [B, T, 6144] bf16
        use_lora_and_ste: bool = True,
        ste_temp: float = 0.15,
        record_counts: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(next_x_hc, pre_ffn, tier_soft_probs [B*T, 384], hard_top_idx [B*T, 6])`."""
        bsz, seq_len, _, _ = x_hc.shape
        kv_src = kv_src_of_layer(self.il)
        ext_ckv = comp_kv_pool.get(kv_src) if (self.compress_ratio > 0 and self.comp_kv_w is None) else None
        any_attn_grad = torch.is_grad_enabled() and (
            x_hc.requires_grad
            or (pre_ffn_prev is not None and pre_ffn_prev.requires_grad)
            or (ext_ckv is not None and ext_ckv.requires_grad)
        )
        if any_attn_grad:
            x_hc, pre_attn, new_ckv = grad_checkpoint(
                self._run_frozen_attn, x_hc, pre_ffn_prev, ext_ckv, engram_in, use_reentrant=False
            )
        else:
            x_hc, pre_attn, new_ckv = self._run_frozen_attn(x_hc, pre_ffn_prev, ext_ckv, engram_in)
        if self.comp_kv_w is not None:
            comp_kv_pool[self.il] = new_ckv

        xf_flat = x_hc.view(bsz, seq_len, 4 * self.n_embd)
        mixes_f = F.linear(rmsnorm(xf_flat, None, self.rms_norm_eps), self.hc_ffn_fn)
        pre_ffn, post_ffn, comb_ffn = dsv41_hc_sinkhorn(
            mixes_f, self.hc_ffn_scale, self.hc_ffn_base, self.hc_eps, self.hc_iters
        )
        cur_f = dsv41_hc_apply_pre(x_hc, pre_attn, self.ffn_norm, self.rms_norm_eps)
        next_hc, soft_probs, top_idx = self.forward_moe_post_combine(
            cur_f, x_hc, post_ffn, comb_ffn, use_lora_and_ste=use_lora_and_ste, ste_temp=ste_temp, record_counts=record_counts
        )
        return next_hc, pre_ffn, soft_probs, top_idx

    @torch.no_grad()
    def load_saved_delta_file(self, fpath: Path, device: torch.device) -> torch.Tensor:
        d = load_file(str(fpath), device="cpu")
        self.gate_inp.data.copy_(d["ffn_gate_inp.weight"].to(device=device, dtype=self.gate_inp.dtype))
        self.exp_probs_b.data.copy_(d["exp_probs_b.bias"].to(device=device, dtype=self.exp_probs_b.dtype))
        self.gate_shexp.data.copy_(d["ffn_gate_shexp.weight"].to(device=device, dtype=self.gate_shexp.dtype))
        self.up_shexp.data.copy_(d["ffn_up_shexp.weight"].to(device=device, dtype=self.up_shexp.dtype))
        self.down_shexp.data.copy_(d["ffn_down_shexp.weight"].to(device=device, dtype=self.down_shexp.dtype))
        self.lora_gate_A.data.copy_(d["lora_gate_A"].to(device=device, dtype=self.lora_gate_A.dtype))
        self.lora_gate_B.data.copy_(d["lora_gate_B"].to(device=device, dtype=self.lora_gate_B.dtype))
        self.lora_up_A.data.copy_(d["lora_up_A"].to(device=device, dtype=self.lora_up_A.dtype))
        self.lora_up_B.data.copy_(d["lora_up_B"].to(device=device, dtype=self.lora_up_B.dtype))
        self.lora_down_A.data.copy_(d["lora_down_A"].to(device=device, dtype=self.lora_down_A.dtype))
        self.lora_down_B.data.copy_(d["lora_down_B"].to(device=device, dtype=self.lora_down_B.dtype))
        return d["expert_hit_counts"].to(device=device, dtype=torch.float64)

    def export_delta_dict(self, hit_counts: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "ffn_gate_inp.weight": self.gate_inp.detach().to(torch.float32).cpu().contiguous(),
            "exp_probs_b.bias": self.exp_probs_b.detach().to(torch.float32).cpu().contiguous(),
            "ffn_gate_shexp.weight": self.gate_shexp.detach().to(torch.bfloat16).cpu().contiguous(),
            "ffn_up_shexp.weight": self.up_shexp.detach().to(torch.bfloat16).cpu().contiguous(),
            "ffn_down_shexp.weight": self.down_shexp.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_gate_A": self.lora_gate_A.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_gate_B": self.lora_gate_B.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_up_A": self.lora_up_A.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_up_B": self.lora_up_B.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_down_A": self.lora_down_A.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_down_B": self.lora_down_B.detach().to(torch.bfloat16).cpu().contiguous(),
            "lora_scale": torch.tensor([self.lora_scale], dtype=torch.float32),
            "expert_hit_counts": hit_counts.detach().to(torch.float32).cpu().contiguous(),
        }


def required_tensor_names_for_window(w_start: int, w_end: int) -> list[str]:
    names: list[str] = []
    for il in range(w_start, w_end):
        p = f"blk.{il}"
        for suf in (
            "hc_attn_fn.weight",
            "hc_attn_scale.weight",
            "hc_attn_base.weight",
            "attn_norm.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv.weight",
            "attn_kv_a_norm.weight",
            "attn_sinks.weight",
            "attn_output_a.weight",
            "attn_output_b.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_scale.weight",
            "hc_ffn_base.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ):
            names.append(f"{p}.{suf}")
        if il in KV_SOURCE_LAYERS:
            names.append(f"{p}.attn_compressor_kv.weight")
            names.append(f"{p}.attn_compressor_norm.weight")
            if COMPRESS_RATIOS[il] == 2:
                names.append(f"{p}.attn_compressor_gate.weight")
        if il in (1, 14):
            names.append(f"{p}.engram_kv.weight")
            names.append(f"{p}.engram_gate.weight")
    if w_end == 40:
        names.extend(["output_norm.weight", "output.weight"])
    if w_start == 0:
        names.append("token_embd.weight")
    return names


def tier_locality_loss(
    soft_probs_list: list[torch.Tensor],
    hot_vram_cap: int = 64,
    warm_ddr_cap: int = 200,
    nvme_mult: float = 5.0,
) -> torch.Tensor:
    loss = torch.zeros((), device=soft_probs_list[0].device, dtype=torch.float32)
    for sp in soft_probs_list:
        ddr_mass = sp[:, hot_vram_cap:warm_ddr_cap].sum(dim=-1).mean()
        nvme_mass = sp[:, warm_ddr_cap:].sum(dim=-1).mean()
        loss = loss + ddr_mass + nvme_mult * nvme_mass
    return loss / len(soft_probs_list)


def snapshot_trainable_params(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: p.detach().cpu().clone() for k, p in module.named_parameters()}


@torch.no_grad()
def restore_trainable_params(module: nn.Module, snap: dict[str, torch.Tensor], device: torch.device) -> None:
    for k, p in module.named_parameters():
        if k in snap:
            p.data.copy_(snap[k].to(device=device, dtype=p.dtype))


PHASE_B_GROUP_MULTS = (1.2, 0.25, 0.20, 1.5)


def make_phase_b_param_groups(layers: nn.ModuleList, base_lr: float) -> list[dict[str, Any]]:
    """Zero weight decay on pretrained router & shared-expert tensors (decaying pretrained weights
    toward zero degrades Step-0 fidelity); gentle 1e-4 weight decay only on zero-centered LoRA deltas.
    """
    m_b, m_g, m_sh, m_lo = PHASE_B_GROUP_MULTS
    groups: list[dict[str, Any]] = []
    for layer in layers:
        groups.extend(
            [
                {"params": [layer.exp_probs_b], "lr": base_lr * m_b, "base_lr": base_lr * m_b, "weight_decay": 0.0},
                {"params": [layer.gate_inp], "lr": base_lr * m_g, "base_lr": base_lr * m_g, "weight_decay": 0.0},
                {
                    "params": [layer.gate_shexp, layer.up_shexp, layer.down_shexp],
                    "lr": base_lr * m_sh,
                    "base_lr": base_lr * m_sh,
                    "weight_decay": 0.0,
                },
                {
                    "params": [
                        layer.lora_gate_A,
                        layer.lora_gate_B,
                        layer.lora_up_A,
                        layer.lora_up_B,
                        layer.lora_down_A,
                        layer.lora_down_B,
                    ],
                    "lr": base_lr * m_lo,
                    "base_lr": base_lr * m_lo,
                    "weight_decay": 1e-4,
                },
            ]
        )
    return groups


def update_phase_b_schedule(
    opt,
    cur_step: int,
    total_steps: int,
    lambda_tier: float,
    lam_scale: float,
) -> tuple[float, float]:
    """Smooth LR warmup (0.15 -> 1.0 over 20% steps) + cosine decay (1.0 -> 0.15) paired with
    simultaneous `lam_now` ramp from step 1 so AdamW never amplifies BF16 noise at `lam=0, KL=0`.
    """
    tot = max(total_steps, 1)
    w_steps = max(2, int(0.20 * tot))
    if cur_step <= w_steps:
        lr_mult = 0.15 + 0.85 * (cur_step / float(w_steps))
    else:
        prog = (cur_step - w_steps) / float(max(tot - w_steps, 1))
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    for pg in opt.param_groups:
        base_lr_pg = float(pg.setdefault("base_lr", pg["lr"]))
        pg["lr"] = base_lr_pg * lr_mult

    lam_ramp_steps = max(3, int(0.35 * tot))
    lam_prog = min(1.0, cur_step / float(lam_ramp_steps))
    lam_now = lambda_tier * lam_scale * (0.25 + 0.75 * 0.5 * (1.0 - math.cos(math.pi * lam_prog)))
    ste_tau = max(0.08, 0.18 - 0.08 * (cur_step / float(tot)))
    return lam_now, ste_tau


def build_phase_b_optimizer(param_groups: list[dict[str, Any]], device: torch.device, force_gpu_adam: bool = False):
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    if force_gpu_adam or vram_gb >= 35.0:
        return torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    return CpuOffloadMasterAdamW(param_groups, betas=(0.9, 0.95), moment_dtype=torch.bfloat16)


def compute_hit_rates(
    top_idx_list: list[torch.Tensor],
    hot_vram_cap: int = 64,
    warm_ddr_cap: int = 200,
) -> tuple[float, float]:
    vram_hits = 0
    vram_ddr_hits = 0
    total = 0
    for ti in top_idx_list:
        vram_hits += int((ti < hot_vram_cap).sum().item())
        vram_ddr_hits += int((ti < warm_ddr_cap).sum().item())
        total += ti.numel()
    denom = max(total, 1)
    return vram_hits / denom, vram_ddr_hits / denom


def run_pilot_l36_l39(args: argparse.Namespace, device: torch.device) -> None:
    with open(args.taps_dir / "manifest.json") as f:
        tap_mf = json.load(f)

    arex_orders = load_arex_layer_orders(args.arex_ranks)
    train_batches: list[dict[str, torch.Tensor]] = []
    val_batches: list[dict[str, torch.Tensor]] = []
    for rec in tap_mf["shards"]:
        if rec["kind"] != "pilot":
            continue
        p = args.taps_dir / rec["filename"]
        if sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {p}")
        loaded = load_file(str(p), device="cpu")
        if rec["split"] == "val":
            val_batches.append(loaded)
        else:
            train_batches.append(loaded)
    print(f"[Pilot] Loaded {len(train_batches)} train + {len(val_batches)} val batches.")

    print(f"[Pilot] Probing GGUF tensor headers from {args.hf_repo}...")
    t2r = probe_hf_gguf_tensor_index(args.hf_repo)
    mgr = ShardCacheManager(args.hf_repo, args.work_dir / "hf_cache", t2r)
    need_names = required_tensor_names_for_window(36, 40)
    mgr.ensure_tensors(need_names)

    output_norm = mgr.reader_for("output_norm.weight").load_tensor_torch(
        "output_norm.weight", device=device, dtype=torch.float32
    )
    lm_head = mgr.reader_for("output.weight").load_tensor_torch(
        "output.weight", device=device, dtype=torch.bfloat16
    )
    layers = nn.ModuleList(
        [
            PhaseBTrunkLayer(il, mgr, arex_orders[il], args.hot_experts, args.lora_rank, device)
            for il in range(36, 40)
        ]
    )
    mgr.close_all()

    # 1. Verify Step-0 Hardware Parity against `ai-rig` R9700 HIP on final slab sequence (`val_batches[-1]` `seq[-1]`),
    # then refresh all `train + val` teacher Top-64 targets from exact untouched `FULL_L39` `UD-Q8_K_XL` (`Q8_0` dense + `MXFP4`).
    with torch.no_grad():
        vb_last = val_batches[-1]
        xhc_chk = vb_last["x_hc_36"].view(-1, 512, 4, 5120)[-1:].to(device=device, dtype=torch.float32)
        pre_chk = vb_last["hc_pre_ffn_35"][-1:].to(device=device, dtype=torch.float32)
        ckv_chk = decode_fp8_e4m3_torch(
            vb_last["comp_kv_20_fp8"][-1:].to(device=device),
            vb_last["comp_kv_20_scale"][-1:].to(device=device),
        )
        pool_chk = {20: ckv_chk}
        for layer in layers:
            xhc_chk, pre_chk, _, _ = layer.forward_layer(xhc_chk, pre_chk, pool_chk, use_lora_and_ste=False)
        h_chk = dsv41_hc_apply_pre(xhc_chk, pre_chk, output_norm, 1e-20).view(-1, 5120).to(torch.bfloat16)
        log_chk = F.linear(h_chk, lm_head).to(torch.float32)
        hip_ids = vb_last["teacher_topk_ids"][-1:].to(device=device, dtype=torch.long).reshape(-1, 64)
        hip_lps = vb_last["teacher_topk_logprobs"][-1:].to(device=device, dtype=torch.float32).reshape(-1, 64)
        hip_kl = float(sparse_topk_kl_loss(log_chk, hip_ids, hip_lps).item())
        hip_t1 = float((log_chk.argmax(dim=-1) == hip_ids[:, 0]).to(torch.float32).mean().item())
        print(
            f"[Pilot Step-0 R9700-HIP Parity Gate] Val tail-seq KL = {hip_kl:.5f} nats | Top-1 Agreement = {hip_t1*100:.2f}%",
            flush=True,
        )
        if hip_t1 < 0.94 or hip_kl > 0.03:
            raise RuntimeError(f"Step-0 R9700-HIP Parity Gate FAILED: Top-1={hip_t1*100:.2f}%, KL={hip_kl:.5f}")

        cache_t64 = args.work_dir / "pilot_full_l39_teacher_top64.pt"
        all_bs = train_batches + val_batches
        if cache_t64.exists():
            saved_t64 = torch.load(cache_t64, map_location="cpu", weights_only=True)
            for idx_b, b in enumerate(all_bs):
                b["teacher_topk_ids"] = saved_t64["ids"][idx_b]
                b["teacher_topk_logprobs"] = saved_t64["lps"][idx_b]
            print(f"[Pilot] Loaded cached FULL_L39 teacher Top-64 targets from {cache_t64}.", flush=True)
        else:
            t_ref0 = time.time()
            step_sz_ref = max(1, args.seqs_per_step)
            all_ids_save = []
            all_lps_save = []
            for b in all_bs:
                xhc_cpu = b["x_hc_36"].view(-1, 512, 4, 5120)
                n_seq = xhc_cpu.shape[0]
                ref_ids_chunks = []
                ref_lps_chunks = []
                for s0 in range(0, n_seq, step_sz_ref):
                    s1 = min(s0 + step_sz_ref, n_seq)
                    xhc = xhc_cpu[s0:s1].to(device=device, dtype=torch.float32)
                    pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                    ckv = decode_fp8_e4m3_torch(
                        b["comp_kv_20_fp8"][s0:s1].to(device=device),
                        b["comp_kv_20_scale"][s0:s1].to(device=device),
                    )
                    pool = {20: ckv}
                    for layer in layers:
                        xhc, pre, _, _ = layer.forward_layer(xhc, pre, pool, use_lora_and_ste=False)
                    h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20).view(-1, 5120).to(torch.bfloat16)
                    t_ids_c, t_lps_c = compute_exact_topk_logprobs(h_fin, lm_head, top_k=64)
                    ref_ids_chunks.append(t_ids_c.view(s1 - s0, 512, 64))
                    ref_lps_chunks.append(t_lps_c.view(s1 - s0, 512, 64))
                ids_cat = torch.cat(ref_ids_chunks, dim=0)
                lps_cat = torch.cat(ref_lps_chunks, dim=0)
                b["teacher_topk_ids"] = ids_cat
                b["teacher_topk_logprobs"] = lps_cat
                all_ids_save.append(ids_cat)
                all_lps_save.append(lps_cat)
            torch.save({"ids": all_ids_save, "lps": all_lps_save}, cache_t64)
            print(f"[Pilot] Computed & cached exact FULL_L39 Q8_0-dense teacher Top-64 targets across 64 seqs in {time.time()-t_ref0:.1f}s.", flush=True)

    @torch.no_grad()
    def eval_pilot_val(use_lora: bool) -> tuple[float, float, float, float]:
        tot_kl = 0.0
        tot_t1 = 0.0
        vram_h = 0.0
        ddr_h = 0.0
        n_b = 0
        step_sz = max(1, args.seqs_per_step)
        for b in val_batches:
            xhc_cpu = b["x_hc_36"].view(-1, 512, 4, 5120)
            n_seq = xhc_cpu.shape[0]
            for s0 in range(0, n_seq, step_sz):
                s1 = min(s0 + step_sz, n_seq)
                xhc = xhc_cpu[s0:s1].to(device=device, dtype=torch.float32)
                pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                ckv = decode_fp8_e4m3_torch(
                    b["comp_kv_20_fp8"][s0:s1].to(device=device),
                    b["comp_kv_20_scale"][s0:s1].to(device=device),
                )
                tk_ids = b["teacher_topk_ids"][s0:s1].to(device=device, dtype=torch.long).reshape(-1, 64)
                tk_lps = b["teacher_topk_logprobs"][s0:s1].to(device=device, dtype=torch.float32).reshape(-1, 64)

                pool = {20: ckv}
                t_idxs = []
                for layer in layers:
                    xhc, pre, _, ti = layer.forward_layer(xhc, pre, pool, use_lora_and_ste=use_lora)
                    t_idxs.append(ti)
                h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20).view(-1, 5120).to(torch.bfloat16)
                kl = chunked_lm_head_kl_loss(h_fin, lm_head, tk_ids, tk_lps)
                t1_hits = 0
                for r0 in range(0, h_fin.shape[0], 512):
                    r1 = min(r0 + 512, h_fin.shape[0])
                    lg_c = F.linear(h_fin[r0:r1], lm_head)
                    t1_hits += int((lg_c.argmax(dim=-1) == tk_ids[r0:r1, 0]).sum().item())
                t1 = float(t1_hits) / float(max(h_fin.shape[0], 1))
                vh, dh = compute_hit_rates(t_idxs, args.hot_experts, args.warm_ddr_cap)
                tot_kl += float(kl.item())
                tot_t1 += t1
                vram_h += vh
                ddr_h += dh
                n_b += 1
        return tot_kl / n_b, tot_t1 / n_b, vram_h / n_b, ddr_h / n_b

    kl0, t1_0, vh0, dh0 = eval_pilot_val(use_lora=False)
    print(
        f"[Pilot Step-0 Teacher Anchor] Val KL = {kl0:.5f} nats | Top-1 Agreement = {t1_0*100:.2f}% | "
        f"Init VRAM@{args.hot_experts} hit = {vh0*100:.2f}% | VRAM+DDR@{args.warm_ddr_cap} hit = {dh0*100:.2f}%",
        flush=True,
    )

    param_groups = make_phase_b_param_groups(layers, args.lr)
    opt = build_phase_b_optimizer(param_groups, device)

    best_score = vh0 + 0.5 * dh0
    best_val_kl = kl0
    best_vh = vh0
    best_dh = dh0
    best_state = snapshot_trainable_params(layers)

    grad_accum = max(1, args.grad_accum)
    micro_per_batch = 8 // args.seqs_per_step
    opt_steps_per_ep = (len(train_batches) * micro_per_batch + grad_accum - 1) // grad_accum
    total_steps = args.epochs * opt_steps_per_ep
    lam_scale = 1.0
    step = 0
    rng = np.random.default_rng(123)
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ep_opt_steps = 0
        micro_in_acc = 0
        opt.zero_grad(set_to_none=True)
        for bi in rng.permutation(len(train_batches)):
            b = train_batches[int(bi)]
            xhc_cpu = b["x_hc_36"].view(8, 512, 4, 5120)

            for s0 in range(0, 8, args.seqs_per_step):
                s1 = min(s0 + args.seqs_per_step, 8)
                cur_opt_step = step + 1
                lam_now, ste_tau = update_phase_b_schedule(
                    opt, cur_opt_step, total_steps, args.lambda_tier, lam_scale
                )

                xhc = xhc_cpu[s0:s1].to(device=device, dtype=torch.float32)
                pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                ckv_s = decode_fp8_e4m3_torch(
                    b["comp_kv_20_fp8"][s0:s1].to(device=device),
                    b["comp_kv_20_scale"][s0:s1].to(device=device),
                )
                pool = {20: ckv_s}
                s_probs = []
                for layer in layers:
                    xhc, pre, sp, _ = layer.forward_layer(
                        xhc, pre, pool, use_lora_and_ste=True, ste_temp=ste_tau
                    )
                    s_probs.append(sp)

                h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20).view(-1, 5120).to(torch.bfloat16)
                tk_ids_s = b["teacher_topk_ids"][s0:s1].to(device=device, dtype=torch.long).reshape(-1, 64)
                tk_lps_s = b["teacher_topk_logprobs"][s0:s1].to(device=device, dtype=torch.float32).reshape(-1, 64)
                kl_loss = chunked_lm_head_kl_loss(h_fin, lm_head, tk_ids_s, tk_lps_s)
                loc_loss = tier_locality_loss(s_probs, args.hot_experts, args.warm_ddr_cap)
                loss = (kl_loss + lam_now * loc_loss) / float(grad_accum)
                loss.backward()
                micro_in_acc += 1

                if micro_in_acc >= grad_accum:
                    step += 1
                    ep_opt_steps += 1
                    micro_in_acc = 0
                    torch.nn.utils.clip_grad_norm_(layers.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if ep_opt_steps % 4 == 0 or ep_opt_steps == 1:
                        print(
                            f"    [Pilot ep {ep} opt_step {ep_opt_steps}/{opt_steps_per_ep} +{time.time()-t0:.1f}s] kl={kl_loss.item():.5f} tier={loc_loss.item():.4f} lam={lam_now:.4f}",
                            flush=True,
                        )
        if micro_in_acc > 0:
            step += 1
            ep_opt_steps += 1
            torch.nn.utils.clip_grad_norm_(layers.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        v_kl, v_t1, v_vh, v_dh = eval_pilot_val(use_lora=True)
        delta_kl = v_kl - kl0
        qual_ok = delta_kl <= args.max_delta_kl
        score = v_vh + 0.5 * v_dh
        saved_tag = ""
        if qual_ok and score > best_score:
            best_score = score
            best_val_kl = v_kl
            best_vh = v_vh
            best_dh = v_dh
            best_state = snapshot_trainable_params(layers)
            saved_tag = "*SAVED*"
        elif not qual_ok:
            lam_scale *= 0.65
            saved_tag = f"(KL guard +{delta_kl:.4f} > {args.max_delta_kl}, backoff lam_scale={lam_scale:.2f})"

        print(
            f"  [Pilot Ep {ep}/{args.epochs} {time.time()-t0:.1f}s] val_kl={v_kl:.5f} (Δ={delta_kl:+.5f}) | "
            f"Top-1={v_t1*100:.2f}% | VRAM@{args.hot_experts}={v_vh*100:.2f}% | VRAM+DDR={v_dh*100:.2f}% {saved_tag}"
        )

    restore_trainable_params(layers, best_state, device)
    # Record post-training empirical routing counts across all train+val batches
    hit_counts = [torch.zeros(384, device=device, dtype=torch.float64) for _ in range(4)]
    step_sz = max(1, args.seqs_per_step)
    with torch.no_grad():
        for b in train_batches + val_batches:
            xhc_cpu = b["x_hc_36"].view(-1, 512, 4, 5120)
            for s0 in range(0, xhc_cpu.shape[0], step_sz):
                s1 = min(s0 + step_sz, xhc_cpu.shape[0])
                xhc = xhc_cpu[s0:s1].to(device=device, dtype=torch.float32)
                pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                ckv = decode_fp8_e4m3_torch(
                    b["comp_kv_20_fp8"][s0:s1].to(device=device),
                    b["comp_kv_20_scale"][s0:s1].to(device=device),
                )
                pool = {20: ckv}
                for idx_l, layer in enumerate(layers):
                    xhc, pre, _, _ = layer.forward_layer(
                        xhc, pre, pool, use_lora_and_ste=True, record_counts=hit_counts[idx_l]
                    )

    out_dir = args.work_dir / "pilot_deltas"
    out_dir.mkdir(parents=True, exist_ok=True)
    delta_files = []
    for idx_l, il in enumerate(range(36, 40)):
        fname = f"layer_{il:02d}_delta.safetensors"
        fpath = out_dir / fname
        save_file(layers[idx_l].export_delta_dict(hit_counts[idx_l]), str(fpath))
        delta_files.append({"layer": il, "filename": fname, "bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)})

    rep = {
        "mode": "pilot_l36_l39",
        "step0_val_kl": kl0,
        "step0_top1_pct": round(t1_0 * 100, 3),
        "step0_vram_hit_pct": round(vh0 * 100, 3),
        "step0_vram_ddr_hit_pct": round(dh0 * 100, 3),
        "best_val_kl": best_val_kl,
        "best_vram_hit_pct": round(best_vh * 100, 3),
        "best_vram_ddr_hit_pct": round(best_dh * 100, 3),
        "hot_experts": args.hot_experts,
        "lora_rank": args.lora_rank,
        "wall_seconds": round(time.time() - t0, 2),
        "deltas": delta_files,
    }
    with open(out_dir / "window_report.json", "w") as rf:
        json.dump(rep, rf, indent=2)
    print("PILOT_WINDOW_DONE:", json.dumps(rep))


def run_full_40_layers(args: argparse.Namespace, device: torch.device) -> None:
    with open(args.taps_dir / "manifest.json") as f:
        tap_mf = json.load(f)

    arex_orders = load_arex_layer_orders(args.arex_ranks)
    batches_all: list[tuple[str, dict[str, torch.Tensor]]] = []
    for rec in tap_mf["shards"]:
        if rec["kind"] != "full40":
            continue
        p = args.taps_dir / rec["filename"]
        if sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {p}")
        batches_all.append((rec["split"], load_file(str(p), device="cpu")))

    n_batches = len(batches_all)
    train_idxs = [i for i, (sp, _) in enumerate(batches_all) if sp != "val"]
    val_idxs = [i for i, (sp, _) in enumerate(batches_all) if sp == "val"]
    print(f"[Full40] Loaded {len(train_idxs)} train + {len(val_idxs)} val full40 batches.")

    t2r = probe_hf_gguf_tensor_index(args.hf_repo)
    mgr = ShardCacheManager(args.hf_repo, args.work_dir / "hf_cache", t2r)

    out_dir = args.work_dir / "full40_deltas"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "resume_ckpt.pt"
    start_layer = 0
    window_reports: list[dict[str, Any]] = []
    delta_files: list[dict[str, Any]] = []
    t_global = time.time()

    # Initialize teacher & student stream states in host RAM (`~2.6 GiB` total)
    t_xhc_ram: list[torch.Tensor] = []
    s_xhc_ram: list[torch.Tensor] = []
    t_pre_ram: list[torch.Tensor | None] = [None] * n_batches
    s_pre_ram: list[torch.Tensor | None] = [None] * n_batches
    t_ckv_ram: list[dict[int, torch.Tensor]] = [{} for _ in range(n_batches)]
    s_ckv_ram: list[dict[int, torch.Tensor]] = [{} for _ in range(n_batches)]

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        start_layer = int(ck.get("next_layer", ck.get("next_w_start", 0)))
        window_reports = list(ck["window_reports"])
        delta_files = list(ck["delta_files"])
        t_xhc_ram = ck["t_xhc_ram"]
        s_xhc_ram = ck["s_xhc_ram"]
        t_pre_ram = ck["t_pre_ram"]
        s_pre_ram = ck["s_pre_ram"]
        t_ckv_ram = ck["t_ckv_ram"]
        s_ckv_ram = ck["s_ckv_ram"]
        print(f"[Full40] Resuming from checkpoint at L{start_layer:02d} ({len(delta_files)} layers already done).", flush=True)
    else:
        l0_keep = {
            t2r[nm]
            for nm in required_tensor_names_for_window(0, 1)
            if nm not in ("token_embd.weight", "output_norm.weight", "output.weight")
        }
        mgr.ensure_tensors(["token_embd.weight"], keep_rels=l0_keep)
        tok_embd_cpu = mgr.reader_for("token_embd.weight").load_tensor_torch(
            "token_embd.weight", device="cpu", dtype=torch.bfloat16
        )
        for _, b in batches_all:
            tids = b["token_ids"].to(torch.long)  # [8, 512]
            emb = F.embedding(tids, tok_embd_cpu).unsqueeze(2).expand(8, 512, 4, 5120).contiguous()
            t_xhc_ram.append(emb.clone())
            s_xhc_ram.append(emb.clone())
        del tok_embd_cpu

    def _train_single_layer(il: int) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, Any], dict[str, Any], bool]:
        """100%-GPU-Resident Sequential Student->Teacher Layer Cascade:
        Loads ONLY Layer `il` (`384/384` MXFP4 experts = 7.03 GiB in GPU VRAM, 0 bytes of PCIe expert copies!),
        precomputes invariant post-Attention + Pre-FFN mHC states once (~3s), trains full epochs of
        on-GPU `torch.optim.AdamW` against the untouched 40-layer teacher stream `t_out_xhc` (or `FULL_L39`
        Top-64 `lm_head` KL on `L39`), and frees 100% of GPU VRAM upon return.
        """
        t_l0 = time.time()
        is_final = il == 39
        next_keep = set()
        if il + 1 < 40:
            for nm in required_tensor_names_for_window(il + 1, il + 2):
                if nm != "token_embd.weight":
                    next_keep.add(t2r[nm])
        skip_globals = ("token_embd.weight",) if is_final else ("token_embd.weight", "output_norm.weight", "output.weight")
        need_names = [
            nm
            for nm in required_tensor_names_for_window(il, il + 1)
            if nm not in skip_globals
        ]
        mgr.ensure_tensors(need_names, keep_rels=next_keep)

        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        layer = PhaseBTrunkLayer(
            il, mgr, arex_orders[il], args.hot_experts, args.lora_rank, device, single_layer_mode=True
        )
        layers_wrap = nn.ModuleList([layer])
        output_norm_gpu = (
            mgr.reader_for("output_norm.weight").load_tensor_torch("output_norm.weight", device=device, dtype=torch.float32)
            if is_final
            else None
        )
        lm_head_gpu = (
            mgr.reader_for("output.weight").load_tensor_torch("output.weight", device=device, dtype=layer.gemm_dtype)
            if is_final
            else None
        )

        step_sz = max(2, args.seqs_per_step)
        eval_step_sz = 4 if vram_gb < 18.0 else 8
        t_out_xhc: list[torch.Tensor] = []
        t_out_pre: list[torch.Tensor] = []

        # 1. Exact Untouched 40-Layer Teacher Pass for Layer `il`
        with torch.no_grad():
            for bi in range(n_batches):
                b_dict = batches_all[bi][1]
                out_xhc_chunks = []
                out_pre_chunks = []
                new_pool_chunks: dict[int, list[torch.Tensor]] = {}
                for s0 in range(0, 8, eval_step_sz):
                    s1 = min(s0 + eval_step_sz, 8)
                    xhc = t_xhc_ram[bi][s0:s1].to(device=device, dtype=torch.float32)
                    pre = t_pre_ram[bi][s0:s1].to(device=device, dtype=torch.float32) if t_pre_ram[bi] is not None else None
                    pool = {k: v[s0:s1].to(device, dtype=torch.float32) for k, v in t_ckv_ram[bi].items()}
                    eng = None
                    if il == 1:
                        eng = b_dict["engram_in_l1"][s0:s1].to(device=device, dtype=torch.bfloat16)
                    elif il == 14:
                        eng = b_dict["engram_in_l14"][s0:s1].to(device=device, dtype=torch.bfloat16)
                    xhc, pre, _, _ = layer.forward_layer(xhc, pre, pool, engram_in=eng, use_lora_and_ste=False)
                    out_xhc_chunks.append(xhc.to(torch.bfloat16).cpu())
                    out_pre_chunks.append(pre.to(torch.float32).cpu())
                    for k, v in pool.items():
                        if k not in t_ckv_ram[bi]:
                            new_pool_chunks.setdefault(k, []).append(v.to(torch.bfloat16).cpu())
                t_out_xhc.append(torch.cat(out_xhc_chunks, dim=0))
                t_out_pre.append(torch.cat(out_pre_chunks, dim=0))
                for k, clist in new_pool_chunks.items():
                    t_ckv_ram[bi][k] = torch.cat(clist, dim=0)

                if is_final and lm_head_gpu is not None:
                    if bi == val_idxs[-1]:
                        h_hip = dsv41_hc_apply_pre(
                            t_out_xhc[bi][-1:].to(device=device, dtype=torch.float32),
                            t_out_pre[bi][-1:].to(device=device, dtype=torch.float32),
                            output_norm_gpu,
                            1e-20,
                        ).view(-1, 5120).to(lm_head_gpu.dtype)
                        lg_hip = F.linear(h_hip, lm_head_gpu).to(torch.float32)
                        hip_ids = b_dict["teacher_topk_ids"][-1:].to(device=device, dtype=torch.long).reshape(-1, 64)
                        hip_lps = b_dict["teacher_topk_logprobs"][-1:].to(device=device, dtype=torch.float32).reshape(-1, 64)
                        h_kl = float(sparse_topk_kl_loss(lg_hip, hip_ids, hip_lps).item())
                        h_t1 = float((lg_hip.argmax(dim=-1) == hip_ids[:, 0]).to(torch.float32).mean().item())
                        print(f"  [Full40 40-Layer R9700-HIP Parity Check] tail-seq KL={h_kl:.5f} | Top-1={h_t1*100:.2f}%", flush=True)
                    h_t_all = dsv41_hc_apply_pre(
                        t_out_xhc[bi].to(device=device, dtype=torch.float32),
                        t_out_pre[bi].to(device=device, dtype=torch.float32),
                        output_norm_gpu,
                        1e-20,
                    ).view(-1, 5120).to(lm_head_gpu.dtype)
                    t_ids_b, t_lps_b = compute_exact_topk_logprobs(h_t_all, lm_head_gpu, top_k=64)
                    b_dict["teacher_topk_ids"] = t_ids_b.view(8, 512, 64)
                    b_dict["teacher_topk_logprobs"] = t_lps_b.view(8, 512, 64)

        # 2. Precompute Student Invariant Post-Attn & Pre-FFN mHC States Once for Layer `il`!
        s_post_xhc: list[torch.Tensor] = []
        s_pre_ffn_next: list[torch.Tensor] = []
        s_post_ffn_l: list[torch.Tensor] = []
        s_comb_ffn_l: list[torch.Tensor] = []
        s_cur_f_l: list[torch.Tensor] = []
        with torch.no_grad():
            for bi in range(n_batches):
                b_dict = batches_all[bi][1]
                px_c, pr_c, po_c, co_c, cf_c = [], [], [], [], []
                new_pool_chunks = {}
                for s0 in range(0, 8, eval_step_sz):
                    s1 = min(s0 + eval_step_sz, 8)
                    xhc = s_xhc_ram[bi][s0:s1].to(device=device, dtype=torch.float32)
                    pre = s_pre_ram[bi][s0:s1].to(device=device, dtype=torch.float32) if s_pre_ram[bi] is not None else None
                    pool = {k: v[s0:s1].to(device, dtype=torch.float32) for k, v in s_ckv_ram[bi].items()}
                    eng = None
                    if il == 1:
                        eng = b_dict["engram_in_l1"][s0:s1].to(device=device, dtype=torch.bfloat16)
                    elif il == 14:
                        eng = b_dict["engram_in_l14"][s0:s1].to(device=device, dtype=torch.bfloat16)
                    xhc_pa, pre_f, post_f, comb_f, cur_f = layer.precompute_post_attn_and_mhc_ffn(
                        xhc, pre, pool, engram_in=eng
                    )
                    px_c.append(xhc_pa.cpu())
                    pr_c.append(pre_f.cpu())
                    po_c.append(post_f.cpu())
                    co_c.append(comb_f.cpu())
                    cf_c.append(cur_f.cpu())
                    for k, v in pool.items():
                        if k not in s_ckv_ram[bi]:
                            new_pool_chunks.setdefault(k, []).append(v.to(torch.bfloat16).cpu())
                s_post_xhc.append(torch.cat(px_c, dim=0))
                s_pre_ffn_next.append(torch.cat(pr_c, dim=0))
                s_post_ffn_l.append(torch.cat(po_c, dim=0))
                s_comb_ffn_l.append(torch.cat(co_c, dim=0))
                s_cur_f_l.append(torch.cat(cf_c, dim=0))
                for k, clist in new_pool_chunks.items():
                    s_ckv_ram[bi][k] = torch.cat(clist, dim=0)

        fname = f"layer_{il:02d}_delta.safetensors"
        fpath = out_dir / fname

        if fpath.exists() and fpath.stat().st_size > 1_000_000:
            saved_hc = layer.load_saved_delta_file(fpath, device)
            with torch.no_grad():
                for bi in range(n_batches):
                    out_xhc_chunks = []
                    for s0 in range(0, 8, eval_step_sz):
                        s1 = min(s0 + eval_step_sz, 8)
                        cf = s_cur_f_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                        px = s_post_xhc[bi][s0:s1].to(device=device, dtype=torch.float32)
                        pof = s_post_ffn_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                        cof = s_comb_ffn_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                        nxt_hc, _, _ = layer.forward_moe_post_combine(cf, px, pof, cof, use_lora_and_ste=True)
                        out_xhc_chunks.append(nxt_hc.to(torch.bfloat16).cpu())
                    s_xhc_ram[bi] = torch.cat(out_xhc_chunks, dim=0)
                    s_pre_ram[bi] = s_pre_ffn_next[bi]
            del saved_hc
            d_info = {"layer": il, "filename": fname, "bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)}
            l_rep = {
                "window": f"L{il:02d}",
                "init_fid": 0.0,
                "best_fid": 0.0,
                "init_vram_hit_pct": 0.0,
                "best_vram_hit_pct": 0.0,
                "best_vram_ddr_hit_pct": 0.0,
                "wall_s": round(time.time() - t_l0, 2),
            }
            print(f"[Layer L{il:02d}/39 FAST-FORWARDED from saved delta in {l_rep['wall_s']:.1f}s]", flush=True)
            return t_out_xhc, t_out_pre, l_rep, d_info, True

        cache_max_entries = (163840 if is_final else 196608) if vram_gb < 18.0 else 262144
        cold_cache = ColdExpertOutputCache(
            n_total_toks=n_batches * 8 * 512,
            n_cold=layer.n_expert - args.hot_experts,
            n_embd=layer.n_embd,
            device=device,
            max_entries=cache_max_entries,
        )

        @torch.no_grad()
        def eval_layer_val(use_lora: bool) -> tuple[float, float, float]:
            tot_fid = 0.0
            vh_s = 0.0
            dh_s = 0.0
            n_chunks = 0
            for bi in val_idxs:
                b_dict = batches_all[bi][1]
                for s0 in range(0, 8, eval_step_sz):
                    s1 = min(s0 + eval_step_sz, 8)
                    g_off = (bi * 8 + s0) * 512
                    cf = s_cur_f_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                    px = s_post_xhc[bi][s0:s1].to(device=device, dtype=torch.float32)
                    pof = s_post_ffn_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                    cof = s_comb_ffn_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                    nxt_hc, _, ti = layer.forward_moe_post_combine(
                        cf, px, pof, cof, use_lora_and_ste=use_lora, cold_cache=cold_cache, g_tok_offset=g_off
                    )
                    if is_final and lm_head_gpu is not None:
                        prf = s_pre_ffn_next[bi][s0:s1].to(device=device, dtype=torch.float32)
                        h_fin = dsv41_hc_apply_pre(nxt_hc, prf, output_norm_gpu, 1e-20).view(-1, 5120)
                        tk_ids = b_dict["teacher_topk_ids"][s0:s1].to(device=device, dtype=torch.long).reshape(-1, 64)
                        tk_lps = b_dict["teacher_topk_logprobs"][s0:s1].to(device=device, dtype=torch.float32).reshape(-1, 64)
                        fid = float(chunked_lm_head_kl_loss(h_fin, lm_head_gpu, tk_ids, tk_lps).item())
                    else:
                        tgt = t_out_xhc[bi][s0:s1].to(device=device, dtype=torch.float32)
                        rel_mse = (nxt_hc - tgt).pow(2).mean() / tgt.pow(2).mean().clamp(min=1e-8)
                        cos_d = 1.0 - F.cosine_similarity(nxt_hc.view(-1, 5120), tgt.view(-1, 5120), dim=-1).mean()
                        fid = float((rel_mse + cos_d).item())
                    vh, dh = compute_hit_rates([ti], args.hot_experts, args.warm_ddr_cap)
                    tot_fid += fid
                    vh_s += vh
                    dh_s += dh
                    n_chunks += 1
            nb = max(n_chunks, 1)
            return tot_fid / nb, vh_s / nb, dh_s / nb

        fid0, vh0, dh0 = eval_layer_val(use_lora=False)
        param_groups = make_phase_b_param_groups(layers_wrap, args.lr)
        opt = build_phase_b_optimizer(param_groups, device, force_gpu_adam=not (is_final and vram_gb < 18.0))

        best_score = vh0 + 0.5 * dh0
        best_fid = fid0
        best_vh = vh0
        best_dh = dh0
        best_state = snapshot_trainable_params(layer)

        max_guard = fid0 + (args.max_delta_kl if is_final else 0.0008)
        opt_steps_per_ep = len(train_idxs) * ((8 + step_sz - 1) // step_sz)
        total_steps = args.epochs * opt_steps_per_ep
        lam_scale = 1.0
        step = 0
        rng = np.random.default_rng(1000 + il)

        for ep in range(1, args.epochs + 1):
            for bi in rng.permutation(train_idxs):
                bi_i = int(bi)
                b_dict = batches_all[bi_i][1]
                for s0 in range(0, 8, step_sz):
                    s1 = min(s0 + step_sz, 8)
                    g_off = (bi_i * 8 + s0) * 512
                    step += 1
                    lam_now, ste_tau = update_phase_b_schedule(
                        opt, step, total_steps, args.lambda_tier, lam_scale
                    )
                    opt.zero_grad(set_to_none=True)
                    cf = s_cur_f_l[bi_i][s0:s1].to(device=device, dtype=torch.float32)
                    px = s_post_xhc[bi_i][s0:s1].to(device=device, dtype=torch.float32)
                    pof = s_post_ffn_l[bi_i][s0:s1].to(device=device, dtype=torch.float32)
                    cof = s_comb_ffn_l[bi_i][s0:s1].to(device=device, dtype=torch.float32)
                    nxt_hc, sp, _ = layer.forward_moe_post_combine(
                        cf,
                        px,
                        pof,
                        cof,
                        use_lora_and_ste=True,
                        ste_temp=ste_tau,
                        cold_cache=cold_cache,
                        g_tok_offset=g_off,
                    )
                    if is_final and lm_head_gpu is not None:
                        prf = s_pre_ffn_next[bi_i][s0:s1].to(device=device, dtype=torch.float32)
                        h_fin = dsv41_hc_apply_pre(nxt_hc, prf, output_norm_gpu, 1e-20).view(-1, 5120)
                        tk_ids = b_dict["teacher_topk_ids"][s0:s1].to(device=device, dtype=torch.long).reshape(-1, 64)
                        tk_lps = b_dict["teacher_topk_logprobs"][s0:s1].to(device=device, dtype=torch.float32).reshape(-1, 64)
                        fid_loss = chunked_lm_head_kl_loss(h_fin, lm_head_gpu, tk_ids, tk_lps)
                    else:
                        tgt_s = t_out_xhc[bi_i][s0:s1].to(device=device, dtype=torch.float32)
                        rel_mse = (nxt_hc - tgt_s).pow(2).mean() / tgt_s.pow(2).mean().clamp(min=1e-8)
                        cos_d = 1.0 - F.cosine_similarity(nxt_hc.view(-1, 5120), tgt_s.view(-1, 5120), dim=-1).mean()
                        fid_loss = 6.0 * (rel_mse + cos_d)
                        del tgt_s

                    loc_loss = tier_locality_loss([sp], args.hot_experts, args.warm_ddr_cap)
                    loss = fid_loss + lam_now * loc_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
                    opt.step()
                    del cf, px, pof, cof, nxt_hc, sp, fid_loss, loc_loss, loss

            v_fid, v_vh, v_dh = eval_layer_val(use_lora=True)
            qual_ok = v_fid <= max_guard
            score = v_vh + 0.5 * v_dh
            if qual_ok and score > best_score:
                best_score = score
                best_fid = v_fid
                best_vh = v_vh
                best_dh = v_dh
                best_state = snapshot_trainable_params(layer)
            elif not qual_ok:
                lam_scale *= 0.65

        restore_trainable_params(layer, best_state, device)
        hit_counts = torch.zeros(384, device=device, dtype=torch.float64)

        # Propagate student stream `(s_xhc_ram, s_pre_ram)` to `il + 1` in <0.5s via `cold_cache`!
        with torch.no_grad():
            for bi in range(n_batches):
                out_xhc_chunks = []
                for s0 in range(0, 8, eval_step_sz):
                    s1 = min(s0 + eval_step_sz, 8)
                    g_off = (bi * 8 + s0) * 512
                    cf = s_cur_f_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                    px = s_post_xhc[bi][s0:s1].to(device=device, dtype=torch.float32)
                    pof = s_post_ffn_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                    cof = s_comb_ffn_l[bi][s0:s1].to(device=device, dtype=torch.float32)
                    nxt_hc, _, _ = layer.forward_moe_post_combine(
                        cf,
                        px,
                        pof,
                        cof,
                        use_lora_and_ste=True,
                        record_counts=hit_counts,
                        cold_cache=cold_cache,
                        g_tok_offset=g_off,
                    )
                    out_xhc_chunks.append(nxt_hc.to(torch.bfloat16).cpu())
                s_xhc_ram[bi] = torch.cat(out_xhc_chunks, dim=0)
                s_pre_ram[bi] = s_pre_ffn_next[bi]
        del cold_cache

        fname = f"layer_{il:02d}_delta.safetensors"
        fpath = out_dir / fname
        save_file(layer.export_delta_dict(hit_counts), str(fpath))
        d_info = {"layer": il, "filename": fname, "bytes": fpath.stat().st_size, "sha256": sha256_file(fpath)}
        l_rep = {
            "window": f"L{il:02d}",
            "init_fid": fid0,
            "best_fid": best_fid,
            "init_vram_hit_pct": round(vh0 * 100, 3),
            "best_vram_hit_pct": round(best_vh * 100, 3),
            "best_vram_ddr_hit_pct": round(best_dh * 100, 3),
            "wall_s": round(time.time() - t_l0, 2),
        }
        print(
            f"[Layer L{il:02d}/39 DONE in {l_rep['wall_s']:.1f}s] fid: {fid0:.5f}->{best_fid:.5f} | "
            f"VRAM@{args.hot_experts}: {vh0*100:.2f}%->{best_vh*100:.2f}% | VRAM+DDR: {dh0*100:.2f}%->{best_dh*100:.2f}%",
            flush=True,
        )
        return t_out_xhc, t_out_pre, l_rep, d_info, False

    for il in range(start_layer, 40):
        t_out_xhc, t_out_pre, l_rep, d_info, was_ff = _train_single_layer(il)
        t_xhc_ram = t_out_xhc
        t_pre_ram = t_out_pre  # type: ignore[assignment]
        del t_out_xhc, t_out_pre
        window_reports.append(l_rep)
        delta_files.append(d_info)
        gc.collect()
        torch.cuda.empty_cache()
        if (not was_ff) or ((il + 1) % 4 == 0):
            ckpt_tmp = out_dir / "resume_ckpt.pt.tmp"
            torch.save(
                {
                    "next_layer": il + 1,
                    "window_reports": window_reports,
                    "delta_files": delta_files,
                    "t_xhc_ram": t_xhc_ram,
                    "s_xhc_ram": s_xhc_ram,
                    "t_pre_ram": t_pre_ram,
                    "s_pre_ram": s_pre_ram,
                    "t_ckv_ram": t_ckv_ram,
                    "s_ckv_ram": s_ckv_ram,
                },
                ckpt_tmp,
            )
            ckpt_tmp.replace(ckpt_path)
            print(
                f"  [Checkpoint L00..L{il:02d} saved] GPU allocated={torch.cuda.memory_allocated()/1e9:.3f} GB",
                flush=True,
            )

    ckpt_path.unlink(missing_ok=True)
    mgr.close_all()
    rep = {
        "mode": "full40",
        "hot_experts": args.hot_experts,
        "lora_rank": args.lora_rank,
        "wall_seconds": round(time.time() - t_global, 2),
        "windows": window_reports,
        "deltas": delta_files,
    }
    with open(out_dir / "window_report.json", "w") as rf:
        json.dump(rep, rf, indent=2)
    print("FULL40_DONE:", json.dumps(rep))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full40"], required=True)
    ap.add_argument("--taps-dir", type=Path, required=True)
    ap.add_argument("--arex-ranks", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/phase_b_forge"))
    ap.add_argument("--hf-repo", type=str, default="unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
    ap.add_argument("--hot-experts", type=int, default=64)
    ap.add_argument("--warm-ddr-cap", type=int, default=200)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seqs-per-step", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lambda-tier", type=float, default=0.06)
    ap.add_argument("--max-delta-kl", type=float, default=0.015)
    args = ap.parse_args()

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
    if args.mode == "pilot" and vram_gb < 45.0 and args.seqs_per_step > 2:
        args.grad_accum = max(args.grad_accum, args.seqs_per_step // 2)
        print(
            f"[PhaseB] GPU VRAM={vram_gb:.1f} GiB -> auto-tuning pilot seqs_per_step={args.seqs_per_step} -> 2 (grad_accum={args.grad_accum})",
            flush=True,
        )
        args.seqs_per_step = 2
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "pilot":
        run_pilot_l36_l39(args, device)
    else:
        run_full_40_layers(args, device)


if __name__ == "__main__":
    main()
