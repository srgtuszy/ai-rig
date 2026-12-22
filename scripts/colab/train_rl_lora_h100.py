#!/usr/bin/env python3
"""Colab H100 Last-4-Layer (`L36..L39` + optional `output.weight`) GRPO + KL-Anchored LoRA Trainer.

Loads `rl_batch_*.safetensors` taps captured by `airig-ctl forge dsv41-tap --rollouts-jsonl`,
streams only layers `36..40` + `output_norm` + `output.weight` from HF `UD-Q8_K_XL` (~45 GiB VRAM on 1x H100),
optimizes clipped GRPO + Schulman k3 KL penalty + replay KL on standard LoRA modules matching
`crates/airig-models/src/lora.rs`, and exports a standard `.safetensors` LoRA file loadable by `airig-serve`.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        self.routed_scale = 2.5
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
        self.register_buffer("thetas", build_yarn_thetas(self.rope_dim, 10000.0, 64.0, 4096.0, 32.0, 1.0, device=device), persistent=False)

        # Permute router to AREX order and load packed MXFP4 routed experts (kept on CPU/GPU)
        perm = torch.tensor(arex_order, device=device, dtype=torch.long)
        self.gate_inp.copy_(self.gate_inp[perm])
        self.exp_probs_b.copy_(self.exp_probs_b[perm])
        self.experts_mxfp4 = self._load_mxfp4_experts(mgr, p, arex_order, device)

        # Trainable LoRA modules matching `crates/airig-models/src/lora.rs`
        self.lora_attn_out = LoraLinearDelta(f"{p}.attn_output_b.weight", self.attn_out_groups * self.attn_out_lora_rank, self.n_embd, rank, alpha, device)
        self.lora_router = LoraLinearDelta(f"{p}.ffn_gate_inp.weight", self.n_embd, self.n_expert, max(8, rank // 2), alpha, device)
        self.lora_ffn_down = LoraLinearDelta(f"{p}.ffn_down_shexp.weight", self.n_ff, self.n_embd, rank, alpha, device)
        self.lora_ffn_res = LoraLinearDelta(f"{p}.ffn_res.weight", self.n_embd, self.n_embd, rank, alpha, device)

    def _load_mxfp4_experts(self, mgr: ShardCacheManager, p: str, arex_order: list[int], device: torch.device) -> list[torch.Tensor]:
        g_name, u_name, d_name = f"{p}.ffn_gate_exps.weight", f"{p}.ffn_up_exps.weight", f"{p}.ffn_down_exps.weight"
        g_r, u_r, d_r = mgr.reader_for(g_name), mgr.reader_for(u_name), mgr.reader_for(d_name)
        g_t, u_t, d_t = g_r.tensors[g_name], u_r.tensors[u_name], d_r.tensors[d_name]
        if g_t.qtype != GGML_TYPE_MXFP4:
            raise RuntimeError(f"Expected MXFP4 experts for {g_name}, got qtype={g_t.qtype}")
        exp_bytes = (self.n_ff * self.n_embd // 32) * 17
        packed: list[torch.Tensor] = []
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        gpu_cap = 96 if vram_gb >= 70.0 else 24
        for new_i, orig_e in enumerate(arex_order):
            gb = g_r.read_tensor_slice_bytes(g_name, orig_e * exp_bytes, exp_bytes)
            ub = u_r.read_tensor_slice_bytes(u_name, orig_e * exp_bytes, exp_bytes)
            db = d_r.read_tensor_slice_bytes(d_name, orig_e * exp_bytes, exp_bytes)
            stacked = torch.empty((3, exp_bytes // 17, 17), dtype=torch.uint8)
            stacked[0].copy_(torch.frombuffer(bytearray(gb), dtype=torch.uint8).view(-1, 17))
            stacked[1].copy_(torch.frombuffer(bytearray(ub), dtype=torch.uint8).view(-1, 17))
            stacked[2].copy_(torch.frombuffer(bytearray(db), dtype=torch.uint8).view(-1, 17))
            if new_i < gpu_cap:
                packed.append(stacked.to(device=device, non_blocking=True))
            else:
                packed.append(stacked.pin_memory())
        return packed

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
        hc_pre_attn, hc_post_attn, hc_comb_attn = dsv41_hc_sinkhorn(
            x_hc, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.hc_eps, self.hc_iters
        )
        cur_a = dsv41_hc_apply_pre(x_hc, hc_pre_prev, self.attn_norm, self.rms_eps).to(self.compute_dt)
        qa = rmsnorm(F.linear(cur_a, self.q_a), self.q_a_norm, self.rms_eps).to(self.compute_dt)
        q_full = F.linear(qa, self.q_b).view(bsz, seq_len, self.n_head, self.comp_dim)
        q_rot = apply_rope_tail(q_full, pos_ids, self.thetas, self.rope_dim, inverse=False)

        kv_raw = rmsnorm(F.linear(cur_a, self.kv), self.kv_a_norm, self.rms_eps)
        k_rot = apply_rope_tail(kv_raw.unsqueeze(2), pos_ids, self.thetas, self.rope_dim, inverse=False).squeeze(2)
        attn_raw = mla_swa_comp_attention(q_rot, k_rot, kv_raw, comp_kv_20, self.sinks, swa_win=256)
        attn_raw = apply_rope_tail(attn_raw, pos_ids, self.thetas, self.rope_dim, inverse=True).to(self.compute_dt)

        # Grouped output_a -> output_b (+ optional attn_out LoRA)
        heads_per_g = self.n_head // self.attn_out_groups
        ar_g = attn_raw.view(bsz, seq_len, self.attn_out_groups, heads_per_g * self.comp_dim)
        oa_w = self.output_a.view(self.attn_out_groups, self.attn_out_lora_rank, heads_per_g * self.comp_dim)
        attn_mid = torch.einsum("btgi,gri->btgr", ar_g, oa_w).reshape(bsz, seq_len, self.attn_out_groups * self.attn_out_lora_rank)
        sub_attn = F.linear(attn_mid, self.output_b).to(torch.float32)
        if use_lora:
            sub_attn = sub_attn + self.lora_attn_out(attn_mid)
        x_hc = mhc_post_combine(sub_attn, x_hc, hc_post_attn, hc_comb_attn)

        # 2. Pre-FFN mHC + Router + Shared Expert + Frozen MXFP4 Routed Experts (+ LoRA)
        hc_pre_ffn, hc_post_ffn, hc_comb_ffn = dsv41_hc_sinkhorn(
            x_hc, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.hc_eps, self.hc_iters
        )
        cur_f = dsv41_hc_apply_pre(x_hc, hc_pre_attn, self.ffn_norm, self.rms_eps)
        cur_f_flat = cur_f.reshape(-1, self.n_embd)
        r_logits = F.linear(cur_f_flat.to(torch.float32), self.gate_inp)
        if use_lora:
            r_logits = r_logits + self.lora_router(cur_f_flat)
        top_idx, top_wts = moe_sqrtsoftplus_gate(
            r_logits, self.exp_probs_b, self.top_k, True, self.routed_scale
        )

        # Shared expert (+ ffn_down LoRA)
        cur_dt = cur_f_flat.to(self.compute_dt)
        sh_act = swiglu_clamped(F.linear(cur_dt, self.gate_shexp), F.linear(cur_dt, self.up_shexp), self.clamp_sh).to(self.compute_dt)
        sub_ffn = F.linear(sh_act, self.down_shexp).to(torch.float32)
        if use_lora:
            sub_ffn = sub_ffn + self.lora_ffn_down(sh_act)

        # Routed MXFP4 experts (frozen weights, exact gradient through `cur_dt` and `top_wts`)
        flat_e = top_idx.reshape(-1)
        flat_w = top_wts.reshape(-1)
        flat_tok = torch.arange(cur_f_flat.shape[0], device=dev).repeat_interleave(self.top_k)
        for e_id in torch.unique(flat_e).tolist():
            mask = flat_e == e_id
            tok_ids_e = flat_tok[mask]
            w_e = flat_w[mask].unsqueeze(-1)
            y_e = mxfp4_swiglu_expert(cur_dt[tok_ids_e], self.experts_mxfp4[e_id], self.n_ff, self.n_embd).to(torch.float32)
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
        logits = F.linear(hc.to(dt), lm_head).to(torch.float32)
        if head_lora is not None:
            logits = logits + head_lora(hc)
        log_probs = F.log_softmax(logits, dim=-1)
        tgt_c = targets[s0:s1].unsqueeze(-1)
        out_lps.append(log_probs.gather(-1, tgt_c).squeeze(-1))
    return torch.cat(out_lps, dim=0).view(bsz, seq_len - 1), h_pred


def main() -> None:
    ap = argparse.ArgumentParser(description="Train DeepSeek-V4.1 L36..L39 GRPO LoRA (.safetensors) on Colab H100.")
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
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--think-weight", type=float, default=0.35)
    ap.add_argument("--replay-kl-weight", type=float, default=1.0)
    ap.add_argument("--max-val-kl", type=float, default=0.025)
    ap.add_argument("--seqs-per-step", type=int, default=2)
    ap.add_argument("--train-lm-head", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # Precompute exact base-model reference logprobs (`use_lora=False`) across all batches once!
    t_ref = time.time()
    with torch.no_grad():
        for b in train_batches + val_batches:
            n_seq = b["token_ids"].shape[0]
            seq_len = b["token_ids"].shape[1]
            xhc_all = b["x_hc_36"].view(n_seq, seq_len, 4, 5120)
            ref_chunks = []
            for s0 in range(0, n_seq, args.seqs_per_step):
                s1 = min(s0 + args.seqs_per_step, n_seq)
                xhc = xhc_all[s0:s1].to(device=device, dtype=torch.float32)
                pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                ckv = decode_fp8_e4m3_torch(b["comp_kv_20_fp8"][s0:s1].to(device), b["comp_kv_20_scale"][s0:s1].to(device))
                for lyr in layers:
                    xhc, pre = lyr.forward_layer(xhc, pre, ckv, use_lora=False)
                h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20)
                tids = b["token_ids"][s0:s1].to(device=device, dtype=torch.long)
                ref_lp, _ = gather_next_token_logprobs(h_fin, lm_head, tids, None)
                ref_chunks.append(ref_lp.cpu())
            b["ref_logprobs"] = torch.cat(ref_chunks, dim=0)
    print(f"[rl-lora] Precomputed exact L36..L39 reference logprobs in {time.time() - t_ref:.1f}s.", flush=True)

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
                    delta = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    k3 = torch.exp(delta) - delta - 1.0
                    tot_kl += float((k3 * mask).sum().item())
                    tot_tok += int(mask.sum().item())
        return tot_kl / max(tot_tok, 1)

    best_state = {m.target_tensor: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for m in all_loras}
    best_obj = float("inf")
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        ep_pg = 0.0
        ep_kl = 0.0
        ep_steps = 0
        for b in train_batches:
            n_seq, seq_len = b["token_ids"].shape
            xhc_all = b["x_hc_36"].view(n_seq, seq_len, 4, 5120)
            for s0 in range(0, n_seq, args.seqs_per_step):
                s1 = min(s0 + args.seqs_per_step, n_seq)
                opt.zero_grad(set_to_none=True)
                xhc = xhc_all[s0:s1].to(device=device, dtype=torch.float32)
                pre = b["hc_pre_ffn_35"][s0:s1].to(device=device, dtype=torch.float32)
                ckv = decode_fp8_e4m3_torch(b["comp_kv_20_fp8"][s0:s1].to(device), b["comp_kv_20_scale"][s0:s1].to(device))
                for lyr in layers:
                    xhc, pre = lyr.forward_layer(xhc, pre, ckv, use_lora=True)
                h_fin = dsv41_hc_apply_pre(xhc, pre, output_norm, 1e-20)
                tids = b["token_ids"][s0:s1].to(device=device, dtype=torch.long)
                cur_lp, h_pred = gather_next_token_logprobs(h_fin, lm_head, tids, head_lora)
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
                    logits_rep = F.linear(h_rep.to(compute_dt), lm_head).to(torch.float32)
                    if head_lora is not None:
                        logits_rep = logits_rep + head_lora(h_rep)
                    rep_loss = sparse_topk_kl_loss(logits_rep, tk_ids, tk_lps)

                loss = pg_loss + args.beta_kl * kl_k3 + args.replay_kl_weight * rep_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for m in all_loras for p in m.parameters()], 1.0)
                opt.step()

                ep_pg += float(pg_loss.item())
                ep_kl += float(kl_k3.item())
                ep_steps += 1

        val_kl = _eval_val_kl()
        avg_pg = ep_pg / max(ep_steps, 1)
        avg_kl = ep_kl / max(ep_steps, 1)
        rec_ep = {"epoch": ep, "pg_loss": round(avg_pg, 5), "train_kl": round(avg_kl, 5), "val_kl": round(val_kl, 5)}
        history.append(rec_ep)
        print(f"[rl-lora] Epoch {ep}/{args.epochs} | pg={avg_pg:.5f} | train_kl={avg_kl:.5f} | val_kl={val_kl:.5f}", flush=True)

        if val_kl <= args.max_val_kl and avg_pg <= best_obj:
            best_obj = avg_pg
            best_state = {m.target_tensor: (m.lora_A.detach().cpu().clone(), m.lora_B.detach().cpu().clone()) for m in all_loras}
        elif val_kl > args.max_val_kl:
            print(f"[rl-lora] val_kl={val_kl:.5f} > max_val_kl={args.max_val_kl:.5f}; stopping early & restoring best checkpoint.", flush=True)
            break

    # Restore best KL-safe checkpoint before export
    for m in all_loras:
        a_cpu, b_cpu = best_state[m.target_tensor]
        m.lora_A.data.copy_(a_cpu.to(device))
        m.lora_B.data.copy_(b_cpu.to(device))

    final_val_kl = _eval_val_kl()
    sha, n_bytes = export_standard_lora_safetensors(
        args.out_adapter, args.adapter_name, args.rank, args.alpha, all_loras
    )
    report = {
        "adapter_path": str(args.out_adapter),
        "adapter_name": args.adapter_name,
        "sha256": sha,
        "bytes": n_bytes,
        "rank": args.rank,
        "alpha": args.alpha,
        "final_val_kl": round(final_val_kl, 6),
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
