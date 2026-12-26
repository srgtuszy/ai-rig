#!/usr/bin/env python3
"""Colab H100 Last-4-Layer (`L36..L39` + optional `output.weight`) GRPO / SFT+DPO KL-Anchored LoRA Trainer.

Loads `rl_batch_*.safetensors` taps captured by `airig-ctl forge dsv41-tap --rollouts-jsonl`,
streams only layers `36..40` + `output_norm` + `output.weight` from HF `UD-Q8_K_XL` (~45 GiB VRAM on 1x H100),
optimizes either clipped on-policy GRPO (`--mode grpo`) or length-normalized SFT+DPO (`--mode sft-dpo`,
for OpenFrontier-10K + Pi DSML replay) with Schulman k3 KL penalty + sparse Top-64 replay KL anchoring
on standard LoRA modules matching `crates/airig-models/src/lora.rs`, and exports a standard `.safetensors`
LoRA file hot-loadable by `airig-serve`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from safetensors.torch import load_file, save_file

from dsv41_pytorch import (
    apply_rope_tail,
    build_yarn_thetas,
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
    decode_fp8_e4m3_torch,
)
from train_phase_b_window_h100 import (
    SafeCastLinearFn,
    ShardCacheManager,
    load_arex_layer_orders,
    mxfp4_swiglu_expert,
    probe_hf_gguf_tensor_index,
    required_tensor_names_for_window,
    sha256_file,
)


class LoraLinearDelta(nn.Module):
    """BF16-exportable LoRA pair (`A: [rank, in_features]`, `B: [out_features, rank]`, zero-init B)."""

    def __init__(self, target_tensor: str, in_features: int, out_features: int, rank: int, alpha: float, device: torch.device) -> None:
        super().__init__()
        self.target_tensor = target_tensor
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(max(rank, 1))
        self.lora_A = nn.Parameter(torch.randn(rank, in_features, device=device, dtype=torch.float32) * (1.0 / math.sqrt(in_features)))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # `x`: [..., in_features] -> [..., out_features] in FP32
        xf = x.to(torch.float32)
        h = F.linear(xf, self.lora_A)
        return F.linear(h, self.lora_B) * self.scale

    def load_from_dict(self, tensors: dict[str, torch.Tensor], device: torch.device) -> bool:
        ka = f"{self.target_tensor}.lora_A"
        kb = f"{self.target_tensor}.lora_B"
        if ka in tensors and kb in tensors:
            self.lora_A.data.copy_(tensors[ka].to(device=device, dtype=torch.float32))
            self.lora_B.data.copy_(tensors[kb].to(device=device, dtype=torch.float32))
            return True
        return False


class FrozenDsv41LayerWithLora(nn.Module):
    """Exact frozen `DeepSeek-V4.1` layer (`L36..L39`) with runtime-compatible LoRA hooks:
    - `blk.{il}.attn_output_b.weight` (`8192 -> 5120`)
    - `blk.{il}.ffn_gate_inp.weight` (`5120 -> 384`)
    - `blk.{il}.ffn_down_shexp.weight` (`2304 -> 5120`)
    - `blk.{il}.ffn_res.weight` (`5120 -> 5120`)
    """

    def __init__(
        self,
        il: int,
        mgr: ShardCacheManager,
        arex_order: list[int],
        rank: int,
        alpha: float,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.il = il
        self.n_embd = 5120
        self.n_head = 64
        self.comp_dim = 512
        self.q_lora_rank = 1280
        self.attn_out_groups = 8
        self.attn_out_lora_rank = 1024
        self.rope_dim = 64
        self.n_ff = 2304
        self.n_expert = 384
        self.top_k = 6
        self.routed_scale = 1.5
        self.compress_ratio = 1
        self.sliding_window = 128
        self.rms_eps = 1e-20
        self.hc_eps = 1e-6
        self.hc_iters = 20
        self.clamp_exp = 10.0
        self.clamp_sh = 10.0
        self.dev = device

        p = f"blk.{il}"
        compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.compute_dt = compute_dt

        def _ld(suffix: str, dt: torch.dtype) -> torch.Tensor:
            name = f"{p}.{suffix}"
            return mgr.reader_for(name).load_tensor_torch(name, device=device, dtype=dt)

        self.register_buffer("hc_attn_fn", _ld("hc_attn_fn.weight", torch.float32), persistent=False)
        self.register_buffer("hc_attn_scale", _ld("hc_attn_scale.weight", torch.float32), persistent=False)
        self.register_buffer("hc_attn_base", _ld("hc_attn_base.weight", torch.float32), persistent=False)
        self.register_buffer("attn_norm", _ld("attn_norm.weight", torch.float32), persistent=False)
        self.register_buffer("q_a", _ld("attn_q_a.weight", compute_dt), persistent=False)
        self.register_buffer("q_a_norm", _ld("attn_q_a_norm.weight", torch.float32), persistent=False)
        self.register_buffer("q_b", _ld("attn_q_b.weight", compute_dt), persistent=False)
        self.register_buffer("kv", _ld("attn_kv.weight", compute_dt), persistent=False)
        self.register_buffer("kv_a_norm", _ld("attn_kv_a_norm.weight", torch.float32), persistent=False)
        self.register_buffer("sinks", _ld("attn_sinks.weight", torch.float32), persistent=False)
        self.register_buffer("output_a", _ld("attn_output_a.weight", compute_dt), persistent=False)
        self.register_buffer("output_b", _ld("attn_output_b.weight", compute_dt), persistent=False)

        self.register_buffer("hc_ffn_fn", _ld("hc_ffn_fn.weight", torch.float32), persistent=False)
        self.register_buffer("hc_ffn_scale", _ld("hc_ffn_scale.weight", torch.float32), persistent=False)
        self.register_buffer("hc_ffn_base", _ld("hc_ffn_base.weight", torch.float32), persistent=False)
        self.register_buffer("ffn_norm", _ld("ffn_norm.weight", torch.float32), persistent=False)
        self.register_buffer("gate_inp", _ld("ffn_gate_inp.weight", torch.float32), persistent=False)
        self.register_buffer("exp_probs_b", _ld("exp_probs_b.bias", torch.float32), persistent=False)
        self.register_buffer("gate_shexp", _ld("ffn_gate_shexp.weight", compute_dt), persistent=False)
        self.register_buffer("up_shexp", _ld("ffn_up_shexp.weight", compute_dt), persistent=False)
        self.register_buffer("down_shexp", _ld("ffn_down_shexp.weight", compute_dt), persistent=False)
        self.register_buffer(
            "thetas",
            build_yarn_thetas(self.rope_dim, 160000.0, 16.0, 65536, 32.0, 1.0, device=device),
            persistent=False,
        )

        # Permute router to AREX order and load packed MXFP4 routed experts (kept on CPU/GPU)
        perm = torch.tensor(arex_order, device=device, dtype=torch.long)
        self.gate_inp.copy_(self.gate_inp[perm])
        self.exp_probs_b.copy_(self.exp_probs_b[perm])
        self.gpu_gud_mxfp4, self.cpu_gud_mxfp4, self.n_gpu_exps = self._load_mxfp4_experts(mgr, p, arex_order, device)

        # Trainable LoRA modules matching `crates/airig-models/src/lora.rs`
        self.lora_attn_out = LoraLinearDelta(f"{p}.attn_output_b.weight", self.attn_out_groups * self.attn_out_lora_rank, self.n_embd, rank, alpha, device)
        self.lora_router = LoraLinearDelta(f"{p}.ffn_gate_inp.weight", self.n_embd, self.n_expert, max(8, rank // 2), alpha, device)
        self.lora_ffn_down = LoraLinearDelta(f"{p}.ffn_down_shexp.weight", self.n_ff, self.n_embd, rank, alpha, device)
        self.lora_ffn_res = LoraLinearDelta(f"{p}.ffn_res.weight", self.n_embd, self.n_embd, rank, alpha, device)

    def _load_mxfp4_experts(self, mgr: ShardCacheManager, p: str, arex_order: list[int], device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        n_blks = (self.n_ff * self.n_embd) // 32
        exp_bytes = n_blks * 17
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3) if device.type == "cuda" else 0.0
        gpu_cap = self.n_expert if vram_gb >= 65.0 else (192 if vram_gb >= 38.0 else (128 if vram_gb >= 20.0 else 48))
        gpu_idx = arex_order[:gpu_cap]
        cpu_idx = arex_order[gpu_cap:]

        gpu_parts = []
        cpu_parts = []
        for kind in ("gate", "up", "down"):
            tname = f"{p}.ffn_{kind}_exps.weight"
            rdr = mgr.reader_for(tname)
            info = rdr.tensors[tname]
            if info.qtype != GGML_TYPE_MXFP4:
                raise RuntimeError(f"Expected MXFP4 experts for {tname}, got qtype={info.qtype}")
            raw_mv = rdr.raw_tensor_bytes(tname)
            raw_np = np.frombuffer(raw_mv, dtype=np.uint8).reshape(self.n_expert, exp_bytes)
            if gpu_idx:
                gpu_parts.append(torch.from_numpy(raw_np[gpu_idx].copy()).view(len(gpu_idx), n_blks, 17))
            if cpu_idx:
                cpu_parts.append(torch.from_numpy(raw_np[cpu_idx].copy()).view(len(cpu_idx), n_blks, 17))

        gpu_gud = torch.stack(gpu_parts, dim=1).contiguous().to(device=device) if gpu_parts else None
        cpu_gud = torch.stack(cpu_parts, dim=1).contiguous() if cpu_parts else None
        return gpu_gud, cpu_gud, gpu_cap

    def lora_modules(self) -> list[LoraLinearDelta]:
        return [self.lora_attn_out, self.lora_router, self.lora_ffn_down, self.lora_ffn_res]

    def forward_layer(
        self,
        x_hc: torch.Tensor,
        hc_pre_prev: torch.Tensor,
        comp_kv_20: torch.Tensor,
        use_lora: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _, _ = x_hc.shape
        dev = x_hc.device
        pos_ids = torch.arange(seq_len, device=dev).unsqueeze(0).expand(bsz, seq_len)

        # 1. Pre-Attn mHC + MLA/SWA Attention
        x_flat = x_hc.view(bsz, seq_len, 4 * self.n_embd)
        mixes_a = F.linear(rmsnorm(x_flat, None, self.rms_eps), self.hc_attn_fn)
        hc_pre_attn, hc_post_attn, hc_comb_attn = dsv41_hc_sinkhorn(
            mixes_a, self.hc_attn_scale, self.hc_attn_base, self.hc_eps, self.hc_iters
        )
        cur_a = dsv41_hc_apply_pre(x_hc, hc_pre_prev, self.attn_norm, self.rms_eps).to(self.compute_dt)
        qa = rmsnorm(F.linear(cur_a, self.q_a), self.q_a_norm, self.rms_eps).to(self.compute_dt)
        q_full = F.linear(qa, self.q_b).view(bsz, seq_len, self.n_head, self.comp_dim)
        q_rot = apply_rope_tail(q_full, pos_ids, self.thetas, self.rope_dim, inverse=False).to(torch.float32)

        kv_raw = rmsnorm(F.linear(cur_a, self.kv), self.kv_a_norm, self.rms_eps).unsqueeze(2)
        raw_kv = apply_rope_tail(kv_raw, pos_ids, self.thetas, self.rope_dim, inverse=False).squeeze(2)
        attn_raw = mla_swa_comp_attention(
            q_rot, raw_kv, comp_kv_20, self.sinks, sliding_window=self.sliding_window, compress_ratio=self.compress_ratio
        )
        attn_raw = apply_rope_tail(attn_raw, pos_ids, self.thetas, self.rope_dim, inverse=True).to(self.compute_dt)

        # Grouped output_a -> output_b (+ optional attn_out LoRA)
        heads_per_g = self.n_head // self.attn_out_groups
        ar_g = attn_raw.view(bsz, seq_len, self.attn_out_groups, heads_per_g * self.comp_dim)
        oa_w = self.output_a.view(self.attn_out_groups, self.attn_out_lora_rank, heads_per_g * self.comp_dim)
        attn_mid = torch.einsum("btgi,gri->btgr", ar_g, oa_w).reshape(bsz, seq_len, self.attn_out_groups * self.attn_out_lora_rank)
        sub_attn = SafeCastLinearFn.apply(attn_mid, self.output_b)
        if use_lora:
            sub_attn = sub_attn + self.lora_attn_out(attn_mid)
        x_hc = mhc_post_combine(sub_attn, x_hc, hc_post_attn, hc_comb_attn)

        # 2. Pre-FFN mHC + Router + Shared Expert + Frozen MXFP4 Routed Experts (+ LoRA)
        xf_flat = x_hc.view(bsz, seq_len, 4 * self.n_embd)
        mixes_f = F.linear(rmsnorm(xf_flat, None, self.rms_eps), self.hc_ffn_fn)
        hc_pre_ffn, hc_post_ffn, hc_comb_ffn = dsv41_hc_sinkhorn(
            mixes_f, self.hc_ffn_scale, self.hc_ffn_base, self.hc_eps, self.hc_iters
        )
        cur_f = dsv41_hc_apply_pre(x_hc, hc_pre_attn, self.ffn_norm, self.rms_eps)
        cur_f_flat = cur_f.reshape(-1, self.n_embd)
        r_logits = F.linear(cur_f_flat.to(torch.float32), self.gate_inp)
        if use_lora:
            r_logits = r_logits + self.lora_router(cur_f_flat)
        top_idx, top_wts, _ = moe_sqrtsoftplus_gate(
            r_logits, self.exp_probs_b, self.top_k, True, self.routed_scale
        )

        # Shared expert (+ ffn_down LoRA)
        cur_dt = cur_f_flat.to(self.compute_dt)
        sh_act = swiglu_clamped(F.linear(cur_dt, self.gate_shexp), F.linear(cur_dt, self.up_shexp), self.clamp_sh)
        sub_ffn = SafeCastLinearFn.apply(sh_act, self.down_shexp)
        if use_lora:
            sub_ffn = sub_ffn + self.lora_ffn_down(sh_act)

        # Routed MXFP4 experts (single-sync CSR dispatch; frozen weights, exact grad through cur_dt & top_wts)
        flat_e = top_idx.reshape(-1)
        counts_cpu = torch.bincount(flat_e, minlength=self.n_expert).tolist()
        order = torch.argsort(flat_e)
        tok_all = torch.div(order, self.top_k, rounding_mode="floor")
        slot_all = order % self.top_k
        off = 0
        for e_id in range(self.n_expert):
            cnt = counts_cpu[e_id]
            if cnt == 0:
                continue
            tok_ids_e = tok_all[off : off + cnt]
            slot_cols = slot_all[off : off + cnt]
            off += cnt
            w_e = top_wts[tok_ids_e, slot_cols].unsqueeze(-1)
            gud = self.gpu_gud_mxfp4[e_id] if (e_id < self.n_gpu_exps and self.gpu_gud_mxfp4 is not None) else self.cpu_gud_mxfp4[e_id - self.n_gpu_exps]
            y_e = mxfp4_swiglu_expert(cur_dt.index_select(0, tok_ids_e), gud, self.n_ff, self.n_embd).to(torch.float32)
            sub_ffn.index_add_(0, tok_ids_e, y_e * w_e)

        if use_lora:
            sub_ffn = sub_ffn + self.lora_ffn_res(cur_f_flat)
        x_hc = mhc_post_combine(sub_ffn.view(bsz, seq_len, self.n_embd), x_hc, hc_post_ffn, hc_comb_ffn)
        return x_hc, hc_pre_ffn


def export_standard_lora_safetensors(
    out_path: Path,
    name: str,
    rank: int,
    alpha: float,
    modules: list[LoraLinearDelta],
) -> tuple[str, int]:
    tensors: dict[str, torch.Tensor] = {}
    tensor_scales: dict[str, float] = {}
    for mod in modules:
        tensors[f"{mod.target_tensor}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
        tensors[f"{mod.target_tensor}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        tensor_scales[mod.target_tensor] = float(mod.scale)

    metadata = {
        "format": "pt",
        "name": name,
        "arch": "deepseek41",
        "default_rank": str(rank),
        "default_alpha": str(alpha),
        "tensor_scales": json.dumps(tensor_scales, sort_keys=True),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=metadata)
    return sha256_file(out_path), out_path.stat().st_size


def gather_next_token_logprobs(
    h_final: torch.Tensor,  # [B, T, D]
    lm_head: torch.Tensor,  # [V, D]
    token_ids: torch.Tensor,  # [B, T]
    head_lora: LoraLinearDelta | None,
    chunk_toks: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact full-vocab logprob of `token_ids[:, t+1]` at position `t` with chunked VRAM footprint.
    Returns `(target_logprobs [B, T-1], full_logits_chunks_or_none)` where only needed logprobs are retained.
    """
    bsz, seq_len, dim = h_final.shape
    h_pred = h_final[:, :-1, :].reshape(-1, dim)
    targets = token_ids[:, 1:].reshape(-1)
    n_pos = h_pred.shape[0]
    out_lps: list[torch.Tensor] = []
    dt = lm_head.dtype
    for s0 in range(0, n_pos, chunk_toks):
        s1 = min(s0 + chunk_toks, n_pos)
        hc = h_pred[s0:s1]
        logits = SafeCastLinearFn.apply(hc, lm_head)
        if head_lora is not None:
            logits = logits + head_lora(hc)
        log_probs = F.log_softmax(logits, dim=-1)
        tgt_c = targets[s0:s1].unsqueeze(-1)
        out_lps.append(log_probs.gather(-1, tgt_c).squeeze(-1))
    return torch.cat(out_lps, dim=0).view(bsz, seq_len - 1), h_pred


DPO_PAIR_REWARD_BASE = 1000.0


def classify_batch_rows_sft_dpo(
    rewards: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Split a tap batch's rows into paired DPO `(chosen_idx, rejected_idx)` tuples and single (SFT/replay) indices.
    DPO pairs are encoded by `build_datasets.py` with `reward = 1000.0 + pair_id` and `advantage = +1.0 / -1.0`.
    """
    n_seq = int(rewards.shape[0])
    dpo_groups: dict[int, dict[str, int]] = {}
    singles: list[int] = []
    for i in range(n_seq):
        rew = float(rewards[i].item())
        adv = float(advantages[i].item())
        if rew >= DPO_PAIR_REWARD_BASE - 0.5:
            pid = int(round(rew))
            grp = dpo_groups.setdefault(pid, {})
            if adv >= 0.0:
                grp["c"] = i
            else:
                grp["r"] = i
        else:
            singles.append(i)

    dpo_pairs: list[tuple[int, int]] = []
    for pid in sorted(dpo_groups.keys()):
        grp = dpo_groups[pid]
        if "c" in grp and "r" in grp:
            dpo_pairs.append((grp["c"], grp["r"]))
    return dpo_pairs, singles


def compute_sft_step_loss(
    cur_lp: torch.Tensor,  # [B, T-1]
    ref_lp: torch.Tensor,  # [B, T-1]
    amask: torch.Tensor,   # [B, T-1] (1=<think>, 2=answer, 3=replay)
    think_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Weighted SFT NLL on `amask in {1, 2}` plus unbiased Schulman k3 KL across all active tokens (`amask > 0`)."""
    sft_w = torch.where(amask == 2, 1.0, torch.where(amask == 1, think_weight, 0.0))
    w_sum = sft_w.sum()
    has_sft = bool(w_sum.item() > 0.5)
    if has_sft:
        sft_nll = -(cur_lp * sft_w).sum() / w_sum.clamp(min=1.0)
    else:
        sft_nll = cur_lp.new_zeros(())

    any_act = (amask > 0).to(torch.float32)
    delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
    kl_k3 = ((torch.exp(delta) - delta - 1.0) * any_act).sum() / any_act.sum().clamp(min=1.0)
    return sft_nll, kl_k3, has_sft


def compute_dpo_seq_logratio(
    cur_lp: torch.Tensor,  # [T-1]
    ref_lp: torch.Tensor,  # [T-1]
    amask: torch.Tensor,   # [T-1]
    think_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Length-normalized weighted log-ratio, chosen NLL, and active-token Schulman k3 KL for one sequence."""
    w = torch.where(amask == 2, 1.0, torch.where(amask == 1, think_weight, 0.0))
    denom = w.sum().clamp(min=1.0)
    lr = ((cur_lp - ref_lp).clamp(-10.0, 10.0) * w).sum() / denom
    nll = -(cur_lp * w).sum() / denom
    act = (amask > 0).to(torch.float32)
    delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
    kl_k3 = ((torch.exp(delta) - delta - 1.0) * act).sum() / act.sum().clamp(min=1.0)
    return lr, nll, kl_k3


def compute_dpo_pair_loss(
    cur_lp_c: torch.Tensor,  # [T-1]
    ref_lp_c: torch.Tensor,  # [T-1]
    amask_c: torch.Tensor,   # [T-1]
    cur_lp_r: torch.Tensor,  # [T-1]
    ref_lp_r: torch.Tensor,  # [T-1]
    amask_r: torch.Tensor,   # [T-1]
    think_weight: float,
    beta_dpo: float,
    dpo_nll_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Length-normalized DPO loss with CPO/RPO chosen-NLL anchor and chosen-only Schulman k3 KL.
    Length normalization prevents long `loop_detected` rejected traces from swamping concise chosen traces.
    """
    lr_c, chosen_nll, kl_k3_c = compute_dpo_seq_logratio(cur_lp_c, ref_lp_c, amask_c, think_weight)
    lr_r, _, _ = compute_dpo_seq_logratio(cur_lp_r, ref_lp_r, amask_r, think_weight)
    margin = beta_dpo * (lr_c - lr_r)
    dpo_obj = -F.logsigmoid(margin)
    total_dpo = dpo_obj + dpo_nll_weight * chosen_nll
    pref_acc = (lr_c > lr_r).to(torch.float32).detach()
    return total_dpo, kl_k3_c, margin.detach(), pref_acc


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DeepSeek-V4.1 L36..L39 GRPO or SFT+DPO LoRA (.safetensors) on Colab H100.")
    ap.add_argument("--mode", choices=["grpo", "sft-dpo"], default="grpo")
    ap.add_argument("--taps-dir", type=Path, required=True)
    ap.add_argument("--arex-ranks", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/rl_lora_work"))
    ap.add_argument("--out-adapter", type=Path, default=Path("/content/rl_lora_work/adapter_model.safetensors"))
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--hf-repo", type=str, default="unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
    ap.add_argument("--adapter-name", type=str, default="dsv41-pi-tool-rl")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--beta-dpo", type=float, default=0.15)
    ap.add_argument("--dpo-nll-weight", type=float, default=0.10)
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--dpo-weight", type=float, default=1.0)
    ap.add_argument("--think-weight", type=float, default=0.35)
    ap.add_argument("--replay-kl-weight", type=float, default=1.0)
    ap.add_argument("--max-val-kl", type=float, default=0.025)
    ap.add_argument("--seqs-per-step", type=int, default=2)
    ap.add_argument("--effective-batch-size", type=int, default=4)
    ap.add_argument("--train-lm-head", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3) if device.type == "cuda" else 0.0
    if vram_gb > 0.0 and vram_gb < 20.0 and args.seqs_per_step > 1:
        print(f"[rl-lora] VRAM={vram_gb:.1f} GiB < 20 GiB; clamping seqs_per_step {args.seqs_per_step} -> 1 for T4 safety.", flush=True)
        args.seqs_per_step = 1
    args.work_dir.mkdir(parents=True, exist_ok=True)
    tap_mf = json.loads((args.taps_dir / "manifest.json").read_text())
    arex_orders = load_arex_layer_orders(args.arex_ranks)

    train_batches: list[dict[str, torch.Tensor]] = []
    val_batches: list[dict[str, torch.Tensor]] = []
    for rec in tap_mf["shards"]:
        if rec["kind"] != "rl_pilot":
            continue
        p = args.taps_dir / rec["filename"]
        if sha256_file(p) != rec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {p}")
        loaded = load_file(str(p), device="cpu")
        if rec["split"] == "val":
            val_batches.append(loaded)
        else:
            train_batches.append(loaded)
    if not train_batches:
        raise RuntimeError("No `rl_pilot` training shards found in taps manifest.")
    if not val_batches:
        val_batches = [train_batches[-1]]
    print(f"[rl-lora] Loaded {len(train_batches)} train + {len(val_batches)} val RL tap shards.", flush=True)

    t2r = probe_hf_gguf_tensor_index(args.hf_repo)
    mgr = ShardCacheManager(args.hf_repo, args.work_dir / "hf_cache", t2r)
    mgr.ensure_tensors(required_tensor_names_for_window(36, 40))

    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    output_norm = mgr.reader_for("output_norm.weight").load_tensor_torch("output_norm.weight", device=device, dtype=torch.float32)
    lm_head = mgr.reader_for("output.weight").load_tensor_torch("output.weight", device=device, dtype=compute_dt)
    layers = nn.ModuleList(
        [FrozenDsv41LayerWithLora(il, mgr, arex_orders[il], args.rank, args.alpha, device) for il in range(36, 40)]
    )
    mgr.close_all()

    head_lora = (
        LoraLinearDelta("output.weight", 5120, lm_head.shape[0], args.rank, args.alpha, device)
        if args.train_lm_head
        else None
    )
    all_loras: list[LoraLinearDelta] = []
    for lyr in layers:
        all_loras.extend(lyr.lora_modules())
    if head_lora is not None:
        all_loras.append(head_lora)

    if args.init_adapter and args.init_adapter.is_file():
        init_tensors = load_file(str(args.init_adapter), device="cpu")
        loaded_cnt = sum(1 for m in all_loras if m.load_from_dict(init_tensors, device))
        print(f"[rl-lora] Warm-started {loaded_cnt}/{len(all_loras)} LoRA modules from {args.init_adapter}", flush=True)

    # Precompute exact base-model reference logprobs (`use_lora=False`) + Step-0 parity vs local R9700 taps!
    # Cache to disk keyed by taps manifest SHA-256 so resume/re-run skips recomputation.
    t_ref = time.time()
    ref_cache_key = hashlib.sha256((args.taps_dir / "manifest.json").read_bytes()).hexdigest()[:16]
    ref_cache_path = args.work_dir / f"ref_logprobs_{ref_cache_key}.pt"
    if ref_cache_path.is_file():
        cached = torch.load(str(ref_cache_path), map_location="cpu", weights_only=False)
        for idx_b, b in enumerate(train_batches + val_batches):
            b["ref_logprobs"] = cached["ref_logprobs"][idx_b]
        step0_top1_pct = float(cached["step0_top1_pct"])
        step0_teacher_kl = float(cached["step0_teacher_kl"])
        print(
            f"[rl-lora] Loaded cached L36..L39 reference logprobs ({ref_cache_path.name}) | "
            f"Step-0 parity vs R9700 taps: Top-1={step0_top1_pct:.2f}% KL={step0_teacher_kl:.5f} nats",
            flush=True,
        )
    else:
        s0_t1_hits = 0
        s0_t1_tot = 0
        s0_kl_sum = 0.0
        s0_kl_cnt = 0
        val_ids_set = {id(vb) for vb in val_batches}
        with torch.no_grad():
            for b in train_batches + val_batches:
                n_seq = b["token_ids"].shape[0]
                seq_len = b["token_ids"].shape[1]
                xhc_all = b["x_hc_36"].view(n_seq, seq_len, 4, 5120)
                ref_chunks = []
                is_val = id(b) in val_ids_set
                for s0 in range(0, n_seq, args.seqs_per_step):
                    s1 = min(s0 + args.seqs_per_step, n_seq)
                    xhc = xhc_all[s0:s1].to(device=device, dtype=torch.float32)
                    pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                    ckv = decode_fp8_e4m3_torch(b["comp_kv_20_fp8"][s0:s1].to(device), b["comp_kv_20_scale"][s0:s1].to(device))
                    for lyr in layers:
                        xhc, pre = lyr.forward_layer(xhc, pre, ckv, use_lora=False)
                    h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20)
                    tids = b["token_ids"][s0:s1].to(device=device, dtype=torch.long)
                    ref_lp, h_pred = gather_next_token_logprobs(h_fin, lm_head, tids, None)
                    ref_chunks.append(ref_lp.cpu())
                    if is_val:
                        tk_ids = b["teacher_topk_ids"][s0:s1, :-1].to(device=device, dtype=torch.long).reshape(-1, 64)
                        tk_lps = b["teacher_topk_logprobs"][s0:s1, :-1].to(device=device, dtype=torch.float32).reshape(-1, 64)
                        for r0 in range(0, h_pred.shape[0], 256):
                            r1 = min(r0 + 256, h_pred.shape[0])
                            lg_c = F.linear(h_pred[r0:r1].to(compute_dt), lm_head).to(torch.float32)
                            s0_t1_hits += int((lg_c.argmax(dim=-1) == tk_ids[r0:r1, 0]).sum().item())
                            s0_t1_tot += (r1 - r0)
                            s0_kl_sum += float(sparse_topk_kl_loss(lg_c, tk_ids[r0:r1], tk_lps[r0:r1]).item()) * (r1 - r0)
                            s0_kl_cnt += (r1 - r0)
                b["ref_logprobs"] = torch.cat(ref_chunks, dim=0)
        step0_top1_pct = 100.0 * s0_t1_hits / max(s0_t1_tot, 1)
        step0_teacher_kl = s0_kl_sum / max(s0_kl_cnt, 1)
        torch.save(
            {
                "ref_logprobs": [b["ref_logprobs"] for b in train_batches + val_batches],
                "step0_top1_pct": step0_top1_pct,
                "step0_teacher_kl": step0_teacher_kl,
            },
            str(ref_cache_path),
        )
        print(
            f"[rl-lora] Precomputed exact L36..L39 reference logprobs in {time.time() - t_ref:.1f}s | "
            f"Step-0 parity vs R9700 taps: Top-1={step0_top1_pct:.2f}% KL={step0_teacher_kl:.5f} nats",
            flush=True,
        )
    if step0_top1_pct < 70.0:
        raise RuntimeError(
            f"Step-0 R9700 tap parity check failed (Top-1={step0_top1_pct:.2f}% < 70%); aborting before training."
        )

    opt = torch.optim.AdamW([p for m in all_loras for p in m.parameters()], lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)

    def _eval_val_kl() -> float:
        tot_kl = 0.0
        tot_tok = 0
        with torch.no_grad():
            for b in val_batches:
                n_seq, seq_len = b["token_ids"].shape
                xhc_all = b["x_hc_36"].view(n_seq, seq_len, 4, 5120)
                for s0 in range(0, n_seq, args.seqs_per_step):
                    s1 = min(s0 + args.seqs_per_step, n_seq)
                    xhc = xhc_all[s0:s1].to(device=device, dtype=torch.float32)
                    pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                    ckv = decode_fp8_e4m3_torch(b["comp_kv_20_fp8"][s0:s1].to(device), b["comp_kv_20_scale"][s0:s1].to(device))
                    for lyr in layers:
                        xhc, pre = lyr.forward_layer(xhc, pre, ckv, use_lora=True)
                    h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20)
                    tids = b["token_ids"][s0:s1].to(device=device, dtype=torch.long)
                    cur_lp, _ = gather_next_token_logprobs(h_fin, lm_head, tids, head_lora)
                    ref_lp = b["ref_logprobs"][s0:s1].to(device=device)
                    mask = (b["action_mask"][s0:s1, 1:].to(device=device) > 0).to(torch.float32)
                    # Exclude DPO rejected rows if any ever appear in a custom validation shard
                    rew_sl = b["reward"][s0:s1].to(device=device)
                    adv_sl = b["advantage"][s0:s1].to(device=device)
                    keep_row = ~((rew_sl >= DPO_PAIR_REWARD_BASE - 0.5) & (adv_sl < 0.0))
                    mask = mask * keep_row.to(torch.float32).unsqueeze(-1)
                    delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    k3 = torch.exp(delta) - delta - 1.0
                    tot_kl += float((k3 * mask).sum().item())
                    tot_tok += int(mask.sum().item())
        return tot_kl / max(tot_tok, 1)

    use_ckpt = vram_gb > 0.0 and vram_gb < 24.0
    if use_ckpt:
        print(f"[rl-lora] Enabling per-layer gradient checkpointing + 2-pass exact DPO for {vram_gb:.1f} GiB VRAM safety.", flush=True)

    def _forward_subset(
        b: dict[str, torch.Tensor],
        xhc_all: torch.Tensor,
        idx_list: list[int],
        use_lora: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx_cpu = torch.tensor(idx_list, dtype=torch.long)
        xhc = xhc_all.index_select(0, idx_cpu).to(device=device, dtype=torch.float32)
        pre = b["hc_pre_ffn_35"].index_select(0, idx_cpu).to(device=device, dtype=torch.float32)
        ckv = decode_fp8_e4m3_torch(
            b["comp_kv_20_fp8"].index_select(0, idx_cpu).to(device),
            b["comp_kv_20_scale"].index_select(0, idx_cpu).to(device),
        )
        for lyr in layers:
            if use_ckpt and torch.is_grad_enabled():
                xhc, pre = grad_checkpoint(
                    lambda x_, p_, c_, _lyr=lyr: _lyr.forward_layer(x_, p_, c_, use_lora=use_lora),
                    xhc,
                    pre,
                    ckv,
                    use_reentrant=False,
                )
            else:
                xhc, pre = lyr.forward_layer(xhc, pre, ckv, use_lora=use_lora)
        h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20)
        tids = b["token_ids"].index_select(0, idx_cpu).to(device=device, dtype=torch.long)
        return gather_next_token_logprobs(h_fin, lm_head, tids, head_lora)

    best_state = {m.target_tensor: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for m in all_loras}
    best_obj = float("inf")
    has_nonzero_best = False
    grad_accum = max(1, (args.effective_batch_size + args.seqs_per_step - 1) // args.seqs_per_step)
    print(
        f"[rl-lora] Training config: mode={args.mode} epochs={args.epochs} lr={args.lr} "
        f"seqs_per_step={args.seqs_per_step} grad_accum={grad_accum} max_val_kl={args.max_val_kl} "
        f"beta_kl={args.beta_kl} beta_dpo={args.beta_dpo} dpo_nll_w={args.dpo_nll_weight}",
        flush=True,
    )
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        ep_pg = 0.0
        ep_sft = 0.0
        ep_sft_steps = 0
        ep_dpo = 0.0
        ep_dpo_acc = 0.0
        ep_dpo_steps = 0
        ep_rep = 0.0
        ep_rep_steps = 0
        ep_kl = 0.0
        ep_steps = 0
        micro_in_acc = 0
        opt.zero_grad(set_to_none=True)

        def _maybe_step() -> None:
            nonlocal micro_in_acc
            micro_in_acc += 1
            if micro_in_acc >= grad_accum:
                torch.nn.utils.clip_grad_norm_([p for m in all_loras for p in m.parameters()], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro_in_acc = 0

        for b in train_batches:
            n_seq, seq_len = b["token_ids"].shape
            xhc_all = b["x_hc_36"].view(n_seq, seq_len, 4, 5120)

            if args.mode == "grpo":
                for s0 in range(0, n_seq, args.seqs_per_step):
                    s1 = min(s0 + args.seqs_per_step, n_seq)
                    cur_lp, h_pred = _forward_subset(b, xhc_all, list(range(s0, s1)), use_lora=True)
                    ref_lp = b["ref_logprobs"][s0:s1].to(device=device)
                    amask = b["action_mask"][s0:s1, 1:].to(device=device)
                    adv = b["advantage"][s0:s1].to(device=device).unsqueeze(-1)  # [b, 1]

                    # Action weights: 0.35 on <think> (mask==1), 1.0 on DSML/answer (mask==2)
                    rl_w = torch.where(amask == 2, 1.0, torch.where(amask == 1, args.think_weight, 0.0))
                    rl_denom = rl_w.sum().clamp(min=1.0)
                    log_ratio = (cur_lp - ref_lp).clamp(-5.0, 5.0)
                    ratio = torch.exp(log_ratio)
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    pg_loss = -(torch.minimum(surr1, surr2) * rl_w).sum() / rl_denom

                    # Schulman k3 unbiased KL penalty across all active RL + replay tokens
                    any_act = (amask > 0).to(torch.float32)
                    delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    kl_k3 = ((torch.exp(delta) - delta - 1.0) * any_act).sum() / any_act.sum().clamp(min=1.0)

                    # Replay exact sparse Top-64 KL anchor (mask==3)
                    rep_mask = (amask == 3).reshape(-1)
                    rep_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if rep_mask.any():
                        tk_ids = b["teacher_topk_ids"][s0:s1, :-1].to(device=device, dtype=torch.long).reshape(-1, 64)[rep_mask]
                        tk_lps = b["teacher_topk_logprobs"][s0:s1, :-1].to(device=device, dtype=torch.float32).reshape(-1, 64)[rep_mask]
                        h_rep = h_pred[rep_mask]
                        logits_rep = SafeCastLinearFn.apply(h_rep, lm_head)
                        if head_lora is not None:
                            logits_rep = logits_rep + head_lora(h_rep)
                        rep_loss = sparse_topk_kl_loss(logits_rep, tk_ids, tk_lps)
                        ep_rep += float(rep_loss.item())
                        ep_rep_steps += 1

                    loss = (pg_loss + args.beta_kl * kl_k3 + args.replay_kl_weight * rep_loss) / float(grad_accum)
                    loss.backward()
                    _maybe_step()

                    ep_pg += float(pg_loss.item())
                    ep_kl += float(kl_k3.item())
                    ep_steps += 1
            else:
                # `--mode sft-dpo`: length-normalized DPO on paired rows + weighted SFT NLL + sparse Top-64 replay KL
                dpo_pairs, single_indices = classify_batch_rows_sft_dpo(b["reward"], b["advantage"])

                for ic, ir in dpo_pairs:
                    ref_lp_c = b["ref_logprobs"][ic].to(device=device)
                    ref_lp_r = b["ref_logprobs"][ir].to(device=device)
                    amask_c = b["action_mask"][ic, 1:].to(device=device)
                    amask_r = b["action_mask"][ir, 1:].to(device=device)
                    if args.seqs_per_step >= 2:
                        pair_lp, _ = _forward_subset(b, xhc_all, [ic, ir], use_lora=True)
                        dpo_loss, kl_k3, _, pref_acc = compute_dpo_pair_loss(
                            pair_lp[0],
                            ref_lp_c,
                            amask_c,
                            pair_lp[1],
                            ref_lp_r,
                            amask_r,
                            think_weight=args.think_weight,
                            beta_dpo=args.beta_dpo,
                            dpo_nll_weight=args.dpo_nll_weight,
                        )
                        loss = (args.dpo_weight * dpo_loss + args.beta_kl * kl_k3) / float(grad_accum)
                        loss.backward()
                        dpo_val = float(dpo_loss.item())
                        kl_val = float(kl_k3.item())
                        acc_val = float(pref_acc.item())
                    else:
                        # Exact 2-pass chain-rule DPO backward: 1-sequence peak activation VRAM!
                        with torch.no_grad():
                            r_lp_ng, _ = _forward_subset(b, xhc_all, [ir], use_lora=True)
                            lr_r_val, _, _ = compute_dpo_seq_logratio(r_lp_ng[0], ref_lp_r, amask_r, args.think_weight)
                            lr_r_det = lr_r_val.detach()
                            del r_lp_ng

                        c_lp, _ = _forward_subset(b, xhc_all, [ic], use_lora=True)
                        lr_c, chosen_nll, kl_k3 = compute_dpo_seq_logratio(c_lp[0], ref_lp_c, amask_c, args.think_weight)
                        lr_c_det = lr_c.detach()
                        dpo_c = -F.logsigmoid(args.beta_dpo * (lr_c - lr_r_det)) + args.dpo_nll_weight * chosen_nll
                        ((args.dpo_weight * dpo_c + args.beta_kl * kl_k3) / float(grad_accum)).backward()
                        dpo_val = float(dpo_c.item())
                        kl_val = float(kl_k3.item())
                        acc_val = float((lr_c_det > lr_r_det).item())
                        del c_lp, lr_c, chosen_nll, kl_k3, dpo_c

                        r_lp, _ = _forward_subset(b, xhc_all, [ir], use_lora=True)
                        lr_r, _, _ = compute_dpo_seq_logratio(r_lp[0], ref_lp_r, amask_r, args.think_weight)
                        dpo_r = -F.logsigmoid(args.beta_dpo * (lr_c_det - lr_r))
                        ((args.dpo_weight * dpo_r) / float(grad_accum)).backward()
                        del r_lp, lr_r, dpo_r

                    _maybe_step()

                    ep_dpo += dpo_val
                    ep_dpo_acc += acc_val
                    ep_dpo_steps += 1
                    ep_pg += float(args.dpo_weight * dpo_val)
                    ep_kl += kl_val
                    ep_steps += 1

                for k0 in range(0, len(single_indices), args.seqs_per_step):
                    sub_idx = single_indices[k0 : k0 + args.seqs_per_step]
                    idx_cpu = torch.tensor(sub_idx, dtype=torch.long)
                    cur_lp, h_pred = _forward_subset(b, xhc_all, sub_idx, use_lora=True)
                    ref_lp = b["ref_logprobs"].index_select(0, idx_cpu).to(device=device)
                    amask = b["action_mask"].index_select(0, idx_cpu)[:, 1:].to(device=device)

                    sft_nll, kl_k3, has_sft = compute_sft_step_loss(cur_lp, ref_lp, amask, args.think_weight)

                    rep_mask = (amask == 3).reshape(-1)
                    rep_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if rep_mask.any():
                        tk_ids = (
                            b["teacher_topk_ids"].index_select(0, idx_cpu)[:, :-1]
                            .to(device=device, dtype=torch.long)
                            .reshape(-1, 64)[rep_mask]
                        )
                        tk_lps = (
                            b["teacher_topk_logprobs"].index_select(0, idx_cpu)[:, :-1]
                            .to(device=device, dtype=torch.float32)
                            .reshape(-1, 64)[rep_mask]
                        )
                        h_rep = h_pred[rep_mask]
                        logits_rep = SafeCastLinearFn.apply(h_rep, lm_head)
                        if head_lora is not None:
                            logits_rep = logits_rep + head_lora(h_rep)
                        rep_loss = sparse_topk_kl_loss(logits_rep, tk_ids, tk_lps)
                        ep_rep += float(rep_loss.item())
                        ep_rep_steps += 1

                    primary_obj = args.sft_weight * sft_nll + args.replay_kl_weight * rep_loss
                    loss = (primary_obj + args.beta_kl * kl_k3) / float(grad_accum)
                    loss.backward()
                    _maybe_step()

                    if has_sft:
                        ep_sft += float(sft_nll.item())
                        ep_sft_steps += 1
                    ep_pg += float(primary_obj.item())
                    ep_kl += float(kl_k3.item())
                    ep_steps += 1

        if micro_in_acc > 0:
            torch.nn.utils.clip_grad_norm_([p for m in all_loras for p in m.parameters()], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        val_kl = _eval_val_kl()
        avg_pg = ep_pg / max(ep_steps, 1)
        avg_kl = ep_kl / max(ep_steps, 1)
        shrunk = False
        if val_kl > args.max_val_kl:
            # Trust-region backtracking: quadratic KL(s * dW) ~ s^2 * KL(dW), shrink lora_B toward best_state
            for bt_try in range(3):
                shrink_s = min(0.92, 0.82 * math.sqrt(args.max_val_kl / max(val_kl, 1e-8)))
                with torch.no_grad():
                    for m in all_loras:
                        _, prev_b = best_state[m.target_tensor]
                        prev_b_gpu = prev_b.to(device)
                        m.lora_B.data.copy_(prev_b_gpu + shrink_s * (m.lora_B.data - prev_b_gpu))
                val_kl = _eval_val_kl()
                shrunk = True
                print(
                    f"[rl-lora] Trust-region backtrack {bt_try + 1}/3 (s={shrink_s:.3f}) -> val_kl={val_kl:.5f}",
                    flush=True,
                )
                if val_kl <= args.max_val_kl:
                    break
            for pg in opt.param_groups:
                pg["lr"] *= 0.5

        rec_ep: dict[str, Any] = {
            "epoch": ep,
            "pg_loss": round(avg_pg, 5),
            "train_kl": round(avg_kl, 5),
            "val_kl": round(val_kl, 5),
            "backtracked": shrunk,
        }
        if args.mode == "sft-dpo":
            rec_ep["sft_loss"] = round(ep_sft / max(ep_sft_steps, 1), 5) if ep_sft_steps else None
            rec_ep["dpo_loss"] = round(ep_dpo / max(ep_dpo_steps, 1), 5) if ep_dpo_steps else None
            rec_ep["dpo_acc"] = round(ep_dpo_acc / max(ep_dpo_steps, 1), 4) if ep_dpo_steps else None
            rec_ep["rep_kl"] = round(ep_rep / max(ep_rep_steps, 1), 5) if ep_rep_steps else None
        history.append(rec_ep)
        if args.mode == "sft-dpo":
            print(
                f"[rl-lora] Epoch {ep}/{args.epochs} | obj={avg_pg:.5f} | sft={rec_ep['sft_loss']} | "
                f"dpo={rec_ep['dpo_loss']} (acc={rec_ep['dpo_acc']}) | rep_kl={rec_ep['rep_kl']} | "
                f"train_kl={avg_kl:.5f} | val_kl={val_kl:.5f}",
                flush=True,
            )
        else:
            print(f"[rl-lora] Epoch {ep}/{args.epochs} | pg={avg_pg:.5f} | train_kl={avg_kl:.5f} | val_kl={val_kl:.5f}", flush=True)

        if val_kl <= args.max_val_kl and (not has_nonzero_best or avg_pg <= best_obj):
            best_obj = avg_pg
            has_nonzero_best = True
            best_state = {m.target_tensor: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for m in all_loras}
        elif val_kl > args.max_val_kl:
            print(f"[rl-lora] val_kl={val_kl:.5f} still > max_val_kl={args.max_val_kl:.5f}; stopping early & restoring best checkpoint.", flush=True)
            break

    # Restore best KL-safe checkpoint before export
    for m in all_loras:
        a_cpu, b_cpu = best_state[m.target_tensor]
        m.lora_A.data.copy_(a_cpu.to(device))
        m.lora_B.data.copy_(b_cpu.to(device))

    max_abs_b = max(float(m.lora_B.detach().abs().max().item()) for m in all_loras)
    if max_abs_b <= 1e-12:
        raise RuntimeError("Best checkpoint has max|lora_B| == 0 (all-zero identity adapter); refusing to export.")

    final_val_kl = _eval_val_kl()
    sha, n_bytes = export_standard_lora_safetensors(
        args.out_adapter, args.adapter_name, args.rank, args.alpha, all_loras
    )
    report = {
        "mode": args.mode,
        "adapter_path": str(args.out_adapter),
        "adapter_name": args.adapter_name,
        "sha256": sha,
        "bytes": n_bytes,
        "rank": args.rank,
        "alpha": args.alpha,
        "step0_top1_pct": round(step0_top1_pct, 3),
        "step0_teacher_kl": round(step0_teacher_kl, 6),
        "final_val_kl": round(final_val_kl, 6),
        "max_abs_lora_b": round(max_abs_b, 6),
        "n_lora_modules": len(all_loras),
        "history": history,
    }
    rep_path = args.out_adapter.parent / "rl_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[rl-lora] Exported {args.out_adapter} ({n_bytes / 1048576:.2f} MiB, sha256={sha[:12]}, val_kl={final_val_kl:.5f})", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
