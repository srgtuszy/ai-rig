#!/usr/bin/env python3
"""Colab H100 Milestone 2: Carve + REAM-Merge + Block-Diffusion KL-Distill `DSpark-24E-MXFP4`."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from dsv41_pytorch import (
    CpuOffloadMasterAdamW,
    apply_rope_tail,
    build_yarn_thetas,
    dsv41_hc_apply_pre,
    dsv41_hc_sinkhorn,
    mhc_post_combine,
    moe_sqrtsoftplus_gate,
    rmsnorm,
    sparse_topk_kl_loss,
    swiglu_clamped,
)
from gguf_io import (
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
    GGML_TYPE_MXFP4,
    GGML_TYPE_Q8_0,
    GgufMetaEntry,
    GgufReader,
    encode_tensor_gguf_bytes,
    write_gguf_v3,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class DSparkLayerModule(nn.Module):
    def __init__(
        self,
        reader: GgufReader,
        dl: int,
        device: torch.device,
        moe_device: torch.device | None = None,
    ) -> None:
        super().__init__()
        mdev = moe_device if moe_device is not None else device
        p = f"blk.{dl}"
        self.hc_attn_fn = nn.Parameter(reader.load_tensor_torch(f"{p}.hc_attn_fn.weight", device, torch.float32))
        self.hc_attn_scale = nn.Parameter(reader.load_tensor_torch(f"{p}.hc_attn_scale.weight", device, torch.float32))
        self.hc_attn_base = nn.Parameter(reader.load_tensor_torch(f"{p}.hc_attn_base.weight", device, torch.float32))
        self.attn_norm = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_norm.weight", device, torch.float32))

        self.q_a = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_q_a.weight", device, torch.bfloat16))
        self.q_a_norm = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_q_a_norm.weight", device, torch.float32))
        self.q_b = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_q_b.weight", device, torch.bfloat16))
        self.kv = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_kv.weight", device, torch.bfloat16))
        self.kv_a_norm = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_kv_a_norm.weight", device, torch.float32))
        self.sinks = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_sinks.weight", device, torch.float32))
        self.output_a = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_output_a.weight", device, torch.bfloat16))
        self.output_b = nn.Parameter(reader.load_tensor_torch(f"{p}.attn_output_b.weight", device, torch.bfloat16))

        self.hc_ffn_fn = nn.Parameter(reader.load_tensor_torch(f"{p}.hc_ffn_fn.weight", device, torch.float32))
        self.hc_ffn_scale = nn.Parameter(reader.load_tensor_torch(f"{p}.hc_ffn_scale.weight", device, torch.float32))
        self.hc_ffn_base = nn.Parameter(reader.load_tensor_torch(f"{p}.hc_ffn_base.weight", device, torch.float32))
        self.ffn_norm = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_norm.weight", device, torch.float32))

        self.gate_inp = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_gate_inp.weight", device, torch.float32))
        self.exp_probs_b = nn.Parameter(reader.load_tensor_torch(f"{p}.exp_probs_b.bias", device, torch.float32))

        self.gate_shexp = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_gate_shexp.weight", device, torch.bfloat16))
        self.up_shexp = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_up_shexp.weight", device, torch.bfloat16))
        self.down_shexp = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_down_shexp.weight", device, torch.bfloat16))

        # Routed MoE: [E, 2304, 5120], [E, 2304, 5120], [E, 5120, 2304]
        self.gate_exps = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_gate_exps.weight", mdev, torch.bfloat16))
        self.up_exps = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_up_exps.weight", mdev, torch.bfloat16))
        self.down_exps = nn.Parameter(reader.load_tensor_torch(f"{p}.ffn_down_exps.weight", mdev, torch.bfloat16))
        self.lora_rank = 0
        self.lora_scale = 0.0
        self.lora_gate_A: nn.Parameter | None = None
        self.lora_gate_B: nn.Parameter | None = None
        self.lora_up_A: nn.Parameter | None = None
        self.lora_up_B: nn.Parameter | None = None
        self.lora_down_A: nn.Parameter | None = None
        self.lora_down_B: nn.Parameter | None = None


class DSparkBlockDiffusionModel(nn.Module):
    def __init__(
        self,
        dspark_reader: GgufReader,
        device: torch.device,
        moe_device: torch.device | None = None,
    ) -> None:
        super().__init__()
        m = dspark_reader.meta
        self.n_layer = int(m.get("dflash.block_count", 3))
        self.n_embd = int(m.get("dflash.embedding_length", 5120))
        self.n_head = int(m.get("dflash.attention.head_count", 64))
        self.comp_dim = int(m.get("dflash.attention.key_length", 512))
        self.q_lora_rank = int(m.get("dflash.attention.q_lora_rank", 1280))
        self.attn_out_groups = int(m.get("dflash.attention.output_group_count", 8))
        self.attn_out_lora_rank = int(m.get("dflash.attention.output_lora_rank", 1024))
        self.rope_dim = int(m.get("dflash.rope.dimension_count", 64))
        self.rope_freq_base = float(m.get("dflash.rope.freq_base", 10000.0))
        self.rms_norm_eps = float(m.get("dflash.attention.layer_norm_rms_epsilon", 1e-20))
        self.sliding_window = int(m.get("dflash.attention.sliding_window", 128))
        self.n_ff_exp = int(m.get("dflash.expert_feed_forward_length", 2304))
        self.n_expert = int(m.get("dflash.expert_count", 128))
        self.top_k = int(m.get("dflash.expert_used_count", 3))
        self.routed_scale = float(m.get("dflash.expert_weights_scale", 1.5))
        self.norm_weights = bool(m.get("dflash.expert_weights_norm", True))
        self.hc_eps = float(m.get("dflash.hyper_connection.epsilon", 1e-6))
        self.hc_iters = int(m.get("dflash.hyper_connection.sinkhorn_iterations", 20))
        self.block_size = int(m.get("dflash.block_size", 5))
        self.noise_token_id = int(m.get("dflash.noise_token_id", 128799))

        self.fc = nn.Parameter(dspark_reader.load_tensor_torch("fc.weight", device, torch.bfloat16))
        self.enc_output_norm = nn.Parameter(
            dspark_reader.load_tensor_torch("enc.output_norm.weight", device, torch.float32)
        )
        self.output_norm = nn.Parameter(
            dspark_reader.load_tensor_torch("output_norm.weight", device, torch.float32)
        )
        self.markov_w1 = nn.Parameter(dspark_reader.load_tensor_torch("markov_w1.weight", device, torch.bfloat16))
        self.markov_w2 = nn.Parameter(dspark_reader.load_tensor_torch("markov_w2.weight", device, torch.bfloat16))
        if "conf_proj.weight" in dspark_reader.tensors:
            self.conf_proj = nn.Parameter(
                dspark_reader.load_tensor_torch("conf_proj.weight", device, torch.float32)
            )
        else:
            self.conf_proj = None

        self.layers = nn.ModuleList(
            [DSparkLayerModule(dspark_reader, dl, device, moe_device=moe_device) for dl in range(self.n_layer)]
        )
        self.register_buffer(
            "thetas",
            build_yarn_thetas(self.rope_dim, self.rope_freq_base, 1.0, device=device),
            persistent=False,
        )

    def compute_injected_kv(
        self,
        tap_l37: torch.Tensor,  # [B, T, D]
        tap_l38: torch.Tensor,
        tap_l39: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Exact match to `DSparkDraftEngine::inject_target_features` (`deepseek41.rs:4910`)."""
        bsz, seq_len, _ = tap_l37.shape
        cat_taps = torch.cat([tap_l37, tap_l38, tap_l39], dim=-1).to(torch.bfloat16)
        inj_acc = F.linear(cat_taps, self.fc.to(torch.bfloat16))
        inj_norm = rmsnorm(inj_acc, self.enc_output_norm, self.rms_norm_eps).to(torch.bfloat16)
        pos_ids = torch.arange(seq_len, device=tap_l37.device).unsqueeze(0).expand(bsz, seq_len)

        kv_list: list[torch.Tensor] = []
        for layer in self.layers:
            kv_raw = F.linear(inj_norm, layer.kv.to(torch.bfloat16))
            kv_n = rmsnorm(kv_raw, layer.kv_a_norm, self.rms_norm_eps).unsqueeze(2)  # [B, T, 1, 512]
            kv_rot = apply_rope_tail(kv_n, pos_ids, self.thetas, self.rope_dim, inverse=False).squeeze(2)
            # Match FP16 storage in `slot.dspark_kv_inj`
            kv_list.append(kv_rot.to(torch.float16).to(torch.float32))
        return kv_list

    @torch.no_grad()
    def capture_128e_ffn_targets_and_saliency(
        self,
        batches: list[dict[str, torch.Tensor]],
        tok_embd: torch.Tensor,
        device: torch.device,
        anchors_per_seq: int = 32,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Run uncarved `DSpark-128E-Q8_0` teacher across `batches` and capture exact per-layer
        `(cur_f_128e [N_tot, 5120] bf16, moe_out_128e [N_tot, 5120] bf16)` on CPU plus routing `saliency [n_expert]`.
        """
        mass = [torch.zeros(self.n_expert, device=device, dtype=torch.float64) for _ in range(self.n_layer)]
        in_chunks: list[list[torch.Tensor]] = [[] for _ in range(self.n_layer)]
        out_chunks: list[list[torch.Tensor]] = [[] for _ in range(self.n_layer)]

        for batch in batches:
            tids = batch["token_ids"].to(device=device, dtype=torch.long)
            t37 = batch["dspark_tap_l37"].to(device=device, dtype=torch.bfloat16)
            t38 = batch["dspark_tap_l38"].to(device=device, dtype=torch.bfloat16)
            t39 = batch["dspark_tap_l39"].to(device=device, dtype=torch.bfloat16)
            seq_len = tids.shape[1]
            stride = max(1, (seq_len - self.block_size - 8) // anchors_per_seq)
            anchors = torch.arange(6, seq_len - self.block_size - 1, stride, device=device)[:anchors_per_seq]
            _ = self.forward_anchor_blocks(
                tids,
                t37,
                t38,
                t39,
                anchors,
                tok_embd,
                record_mass=mass,
                record_ffn_io=(in_chunks, out_chunks),
            )

        saliency = [m / m.sum().clamp(min=1e-12) for m in mass]
        ffn_ins = [torch.cat(c, dim=0) for c in in_chunks]
        ffn_outs = [torch.cat(c, dim=0) for c in out_chunks]
        return saliency, ffn_ins, ffn_outs

    @torch.no_grad()
    def carve_and_ream_merge(
        self,
        saliency: list[torch.Tensor],
        keep_experts: int = 24,
        ream_min_cos: float = 0.70,
    ) -> dict[str, list[int]]:
        """Carve `128 -> keep_experts` experts/layer and cosine-REAM-merge pruned specialists into kept neighbors."""
        report: dict[str, list[int]] = {"kept_counts": [], "ream_folded": []}
        for dl, layer in enumerate(self.layers):
            target_dev = layer.gate_inp.device
            exp_dev = layer.down_exps.device
            scores = saliency[dl].to(exp_dev)  # [E]
            _, top_idx = torch.topk(scores, k=keep_experts, largest=True, sorted=True)
            kept = top_idx.sort().values  # preserve relative order
            kept_mask = torch.zeros(self.n_expert, device=exp_dev, dtype=torch.bool)
            kept_mask[kept] = True
            pruned = (~kept_mask).nonzero(as_tuple=False).squeeze(-1)

            # Compute normalized `down_exps` signatures for cosine similarity (`[E, 5120*2304]`)
            dn_f = layer.down_exps.data.to(torch.float32)
            flat = dn_f.view(self.n_expert, -1)
            flat_n = F.normalize(flat, dim=-1)
            sim = flat_n[pruned] @ flat_n[kept].T  # [P, K]
            best_cos, best_k_local = sim.max(dim=-1)

            new_gate = layer.gate_exps.data[kept].to(torch.float32).clone()
            new_up = layer.up_exps.data[kept].to(torch.float32).clone()
            new_down = dn_f[kept].clone()
            kept_mass = scores[kept].clone()
            folded_mass = kept_mass.clone()

            folded_cnt = 0
            for pi_idx in range(pruned.numel()):
                cos_val = float(best_cos[pi_idx].item())
                p_orig = int(pruned[pi_idx].item())
                k_loc = int(best_k_local[pi_idx].item())
                p_m = float(scores[p_orig].item())
                if cos_val >= ream_min_cos and p_m > 0.0:
                    w_old = float(folded_mass[k_loc].item())
                    w_tot = max(w_old + p_m, 1e-12)
                    alpha = p_m / w_tot
                    new_gate[k_loc] = (1.0 - alpha) * new_gate[k_loc] + alpha * layer.gate_exps.data[p_orig].to(torch.float32)
                    new_up[k_loc] = (1.0 - alpha) * new_up[k_loc] + alpha * layer.up_exps.data[p_orig].to(torch.float32)
                    new_down[k_loc] = (1.0 - alpha) * new_down[k_loc] + alpha * dn_f[p_orig]
                    folded_mass[k_loc] = w_tot
                    folded_cnt += 1

            # Mild log-mass router bias correction where mass was folded
            ratio = (folded_mass / kept_mass.clamp(min=1e-9)).to(device=target_dev, dtype=torch.float32)
            bias_boost = 0.05 * torch.log(ratio.clamp(min=1.0, max=4.0))
            kept_tgt = kept.to(target_dev)

            # Promote carved 24 experts (`~1.58 GiB/layer`) directly into GPU VRAM for training!
            layer.gate_exps = nn.Parameter(new_gate.to(device=target_dev, dtype=torch.bfloat16))
            layer.up_exps = nn.Parameter(new_up.to(device=target_dev, dtype=torch.bfloat16))
            layer.down_exps = nn.Parameter(new_down.to(device=target_dev, dtype=torch.bfloat16))
            layer.gate_inp = nn.Parameter(layer.gate_inp.data[kept_tgt].clone())
            layer.exp_probs_b = nn.Parameter(layer.exp_probs_b.data[kept_tgt].clone() + bias_boost)

            report["kept_counts"].append(keep_experts)
            report["ream_folded"].append(folded_cnt)
        self.n_expert = keep_experts
        return report

    def enable_frozen_attn_markov_moe_healing(self, lora_rank: int = 64) -> None:
        """Freeze 100% of `fc`, `1M`-context MLA RoPE attention, `mHC`, norms, `conf_proj`, and
        `129,280`-vocab `markov_w1/w2` so long-context (`pos > 512..1M`), `<think>` reasoning vocabulary,
        and `OASD-5`/`conf_proj` calibration remain 100% bit-identical to upstream `DSpark-128E-Q8_0`.
        Train ONLY each layer's MoE FFN (`gate_inp`, `exp_probs_b`, FP32 `shexp`, and FP32 Rank-64 LoRA
        across all `keep_experts` routed experts).
        """
        for p in self.parameters():
            p.requires_grad_(False)
        k = self.n_expert
        r = lora_rank
        sc = 1.0 / math.sqrt(float(r))
        for layer in self.layers:
            dev = layer.gate_inp.device
            layer.gate_inp.requires_grad_(True)
            layer.exp_probs_b.requires_grad_(True)
            for attr in ("gate_shexp", "up_shexp", "down_shexp"):
                old_p = getattr(layer, attr)
                setattr(layer, attr, nn.Parameter(old_p.data.to(torch.float32), requires_grad=True))
            layer.lora_rank = r
            layer.lora_scale = sc
            layer.lora_gate_A = nn.Parameter(torch.randn(k, r, self.n_embd, device=dev, dtype=torch.float32) * 0.01)
            layer.lora_gate_B = nn.Parameter(torch.zeros(k, self.n_ff_exp, r, device=dev, dtype=torch.float32))
            layer.lora_up_A = nn.Parameter(torch.randn(k, r, self.n_embd, device=dev, dtype=torch.float32) * 0.01)
            layer.lora_up_B = nn.Parameter(torch.zeros(k, self.n_ff_exp, r, device=dev, dtype=torch.float32))
            layer.lora_down_A = nn.Parameter(torch.randn(k, r, self.n_ff_exp, device=dev, dtype=torch.float32) * 0.01)
            layer.lora_down_B = nn.Parameter(torch.zeros(k, self.n_embd, r, device=dev, dtype=torch.float32))

    def eval_layer_moe_ffn(self, dl: int, cur_flat: torch.Tensor, ste_temp: float = 0.15) -> torch.Tensor:
        """Evaluate layer `dl`'s MoE FFN (`shared + Top-3 routed + LoRA`) on `[N, 5120]` float32 `cur_flat`."""
        layer = self.layers[dl]
        dev = cur_flat.device
        r_logits = F.linear(cur_flat, layer.gate_inp)
        top_idx, top_wts, _ = moe_sqrtsoftplus_gate(
            r_logits, layer.exp_probs_b, self.top_k, self.norm_weights, self.routed_scale, ste_temp=ste_temp
        )
        cur_bf = cur_flat.to(torch.bfloat16)
        sh_act = swiglu_clamped(
            F.linear(cur_bf, layer.gate_shexp.to(torch.bfloat16)),
            F.linear(cur_bf, layer.up_shexp.to(torch.bfloat16)),
            10.0,
        ).to(torch.bfloat16)
        moe_acc = F.linear(sh_act, layer.down_shexp.to(torch.bfloat16)).to(torch.float32)

        exps_on_cpu = layer.gate_exps.device != dev
        use_lora = layer.lora_rank > 0 and layer.lora_gate_A is not None
        active_e = torch.unique(top_idx).tolist() if exps_on_cpu else list(range(self.n_expert))
        for e_id in active_e:
            hit_mask = top_idx == e_id
            if not hit_mask.any():
                continue
            tok_rows, slot_cols = hit_mask.nonzero(as_tuple=True)
            x_e = cur_bf.index_select(0, tok_rows)
            g_w = layer.gate_exps[e_id].to(dev, non_blocking=True) if exps_on_cpu else layer.gate_exps[e_id]
            u_w = layer.up_exps[e_id].to(dev, non_blocking=True) if exps_on_cpu else layer.up_exps[e_id]
            d_w = layer.down_exps[e_id].to(dev, non_blocking=True) if exps_on_cpu else layer.down_exps[e_id]
            g_out = F.linear(x_e, g_w).to(torch.float32)
            u_out = F.linear(x_e, u_w).to(torch.float32)
            if use_lora:
                assert layer.lora_gate_A is not None and layer.lora_gate_B is not None
                assert layer.lora_up_A is not None and layer.lora_up_B is not None
                xf_e = x_e.to(torch.float32)
                g_out = g_out + F.linear(F.linear(xf_e, layer.lora_gate_A[e_id]), layer.lora_gate_B[e_id]) * layer.lora_scale
                u_out = u_out + F.linear(F.linear(xf_e, layer.lora_up_A[e_id]), layer.lora_up_B[e_id]) * layer.lora_scale
            act_e_f = swiglu_clamped(g_out, u_out, 10.0)
            out_e = F.linear(act_e_f.to(torch.bfloat16), d_w).to(torch.float32)
            if use_lora:
                assert layer.lora_down_A is not None and layer.lora_down_B is not None
                out_e = out_e + F.linear(F.linear(act_e_f, layer.lora_down_A[e_id]), layer.lora_down_B[e_id]) * layer.lora_scale
            w_e = top_wts[tok_rows, slot_cols].unsqueeze(-1)
            moe_acc.index_add_(0, tok_rows, out_e * w_e)
        return moe_acc

    @torch.no_grad()
    def fold_moe_lora_into_base(self) -> None:
        for layer in self.layers:
            if layer.lora_rank <= 0 or layer.lora_gate_A is None or layer.lora_gate_B is None:
                continue
            assert layer.lora_up_A is not None and layer.lora_up_B is not None
            assert layer.lora_down_A is not None and layer.lora_down_B is not None
            sc = layer.lora_scale
            for e in range(self.n_expert):
                dg = (layer.lora_gate_B[e] @ layer.lora_gate_A[e]) * sc
                du = (layer.lora_up_B[e] @ layer.lora_up_A[e]) * sc
                dd = (layer.lora_down_B[e] @ layer.lora_down_A[e]) * sc
                layer.gate_exps.data[e] = (layer.gate_exps.data[e].to(torch.float32) + dg).to(torch.bfloat16)
                layer.up_exps.data[e] = (layer.up_exps.data[e].to(torch.float32) + du).to(torch.bfloat16)
                layer.down_exps.data[e] = (layer.down_exps.data[e].to(torch.float32) + dd).to(torch.bfloat16)
            layer.lora_rank = 0
            layer.lora_gate_A = None
            layer.lora_gate_B = None
            layer.lora_up_A = None
            layer.lora_up_B = None
            layer.lora_down_A = None
            layer.lora_down_B = None

    def forward_anchor_blocks(
        self,
        token_ids: torch.Tensor,  # [B, T] long
        tap_l37: torch.Tensor,  # [B, T, D] bf16
        tap_l38: torch.Tensor,
        tap_l39: torch.Tensor,
        anchors: torch.Tensor,  # [M] long anchor indices in `[0 .. T - block_size)`
        tok_embd: torch.Tensor,  # [V, D] bf16 frozen
        record_mass: list[torch.Tensor] | None = None,
        record_ffn_io: tuple[list[list[torch.Tensor]], list[list[torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        """Vectorized block-diffusion forward pass over `B * M` anchor blocks of size `K = 5`.
        Returns post-`output_norm` hidden states `[B, M, K, D]` float32.
        """
        bsz, seq_len = token_ids.shape
        n_anc = anchors.numel()
        k_blk = self.block_size
        dev = token_ids.device

        kv_inj_all = self.compute_injected_kv(tap_l37, tap_l38, tap_l39)  # 3 x [B, T, 512]

        # Draft input tokens: slot 0 = anchor token_ids[:, t], slots 1..K-1 = noise_token_id
        anc_toks = token_ids[:, anchors]  # [B, M]
        blk_toks = torch.full((bsz, n_anc, k_blk), self.noise_token_id, device=dev, dtype=torch.long)
        blk_toks[:, :, 0] = anc_toks

        # Draft positions: [1, M, K] -> [B*M, K]
        offsets_k = torch.arange(k_blk, device=dev).view(1, k_blk)
        blk_pos = (anchors.view(n_anc, 1) + offsets_k).unsqueeze(0).expand(bsz, n_anc, k_blk)  # [B, M, K]
        bm = bsz * n_anc
        blk_pos_flat = blk_pos.reshape(bm, k_blk)

        # Pre-gather up to `W - 1 = 127` injected history KV positions `[t - 127 .. t - 1]` per anchor `t`
        hist_cap = self.sliding_window - 1  # 127
        hist_rel = torch.arange(-hist_cap, 0, device=dev).view(1, hist_cap)  # [-127 .. -1]
        hist_pos = anchors.view(n_anc, 1) + hist_rel  # [M, 127]
        hist_pos_clamped = hist_pos.clamp(min=0, max=seq_len - 1)  # [M, 127]

        # Attention mask for each query slot `i in 0..K` at `q_pos = t + i`:
        # `raw_start = max(0, t + i - 127)`: history key at `hist_pos` (`< t`) is valid iff `hist_pos >= 0` and `hist_pos >= q_pos - 127`
        q_pos_mk = anchors.view(n_anc, 1, 1) + torch.arange(k_blk, device=dev).view(1, k_blk, 1)  # [M, K, 1]
        hist_valid = (hist_pos.unsqueeze(1) >= 0) & (
            hist_pos.unsqueeze(1) >= (q_pos_mk - self.sliding_window + 1)
        )  # [M, K, 127]
        # All `K` draft block positions `[t .. t + K - 1]` are valid bidirectionally (`bidir_batch = True`!)
        blk_valid = torch.ones((n_anc, k_blk, k_blk), device=dev, dtype=torch.bool)
        full_valid = torch.cat([hist_valid, blk_valid], dim=-1)  # [M, K, 132]
        full_valid_bm = full_valid.unsqueeze(0).expand(bsz, n_anc, k_blk, hist_cap + k_blk).reshape(
            bm, 1, k_blk, hist_cap + k_blk
        )

        # Initial embedding + 4-stream HC repeat: [BM, K, 4, D]
        tok_flat = blk_toks.reshape(bm, k_blk)
        if tok_embd.device != dev:
            emb = F.embedding(tok_flat.cpu(), tok_embd).to(device=dev, dtype=torch.float32)
        else:
            emb = F.embedding(tok_flat, tok_embd).to(torch.float32)
        x_hc = emb.unsqueeze(2).expand(bm, k_blk, 4, self.n_embd).contiguous()
        pre_ffn_prev: torch.Tensor | None = None
        kq_scale = 1.0 / math.sqrt(float(self.comp_dim))
        neg_inf = torch.tensor(-1e30, device=dev, dtype=torch.float32)

        for dl, layer in enumerate(self.layers):
            # 1. Pre-Attn mHC
            x_flat = x_hc.view(bm, k_blk, 4 * self.n_embd)
            x_norm = rmsnorm(x_flat, None, self.rms_norm_eps)
            mixes_a = F.linear(x_norm, layer.hc_attn_fn)
            pre_attn, post_attn, comb_attn = dsv41_hc_sinkhorn(
                mixes_a, layer.hc_attn_scale, layer.hc_attn_base, self.hc_eps, self.hc_iters
            )
            cur_a = dsv41_hc_apply_pre(x_hc, pre_ffn_prev, layer.attn_norm, self.rms_norm_eps).to(torch.bfloat16)

            # 2. MLA + Bidirectional Block Attention
            qa = rmsnorm(F.linear(cur_a, layer.q_a.to(torch.bfloat16)), layer.q_a_norm, self.rms_norm_eps).to(torch.bfloat16)
            qb = F.linear(qa, layer.q_b.to(torch.bfloat16)).view(bm, k_blk, self.n_head, self.comp_dim)
            q_rot = apply_rope_tail(qb, blk_pos_flat, self.thetas, self.rope_dim, inverse=False).to(torch.float32)

            kv_b = rmsnorm(F.linear(cur_a, layer.kv.to(torch.bfloat16)), layer.kv_a_norm, self.rms_norm_eps).unsqueeze(2)
            kv_b_rot = (
                apply_rope_tail(kv_b, blk_pos_flat, self.thetas, self.rope_dim, inverse=False)
                .squeeze(2)
                .to(torch.float16)
                .to(torch.float32)
            )  # [BM, K, 512]

            kv_hist = kv_inj_all[dl][:, hist_pos_clamped, :].reshape(bm, hist_cap, self.comp_dim)
            kv_cat = torch.cat([kv_hist, kv_b_rot], dim=1)  # [BM, 132, 512]

            scores = torch.einsum("bkhd,bsd->bhks", q_rot, kv_cat) * kq_scale
            scores = torch.where(full_valid_bm, scores, neg_inf)
            sinks = layer.sinks.to(torch.float32).view(1, self.n_head, 1, 1).expand(bm, self.n_head, k_blk, 1)
            probs = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1]
            attn_raw = torch.einsum("bhks,bsd->bkhd", probs, kv_cat)
            attn_derope = apply_rope_tail(
                attn_raw, blk_pos_flat, self.thetas, self.rope_dim, inverse=True
            ).to(torch.bfloat16)

            oa_w = layer.output_a.to(torch.bfloat16).view(self.attn_out_groups, self.attn_out_lora_rank, -1)
            attn_g = attn_derope.reshape(bm * k_blk, self.attn_out_groups, -1)
            attn_mid = torch.einsum("ngi,goi->ngo", attn_g, oa_w).reshape(bm, k_blk, -1)
            sub_a = F.linear(attn_mid, layer.output_b.to(torch.bfloat16))
            x_hc = mhc_post_combine(sub_a, x_hc, post_attn, comb_attn)

            # 3. Pre-FFN mHC + MoE
            xf_flat = x_hc.view(bm, k_blk, 4 * self.n_embd)
            xf_norm = rmsnorm(xf_flat, None, self.rms_norm_eps)
            mixes_f = F.linear(xf_norm, layer.hc_ffn_fn)
            pre_ffn, post_ffn, comb_ffn = dsv41_hc_sinkhorn(
                mixes_f, layer.hc_ffn_scale, layer.hc_ffn_base, self.hc_eps, self.hc_iters
            )
            cur_f = dsv41_hc_apply_pre(x_hc, pre_attn, layer.ffn_norm, self.rms_norm_eps)  # [BM, K, D] f32
            n_tok = bm * k_blk
            cur_flat = cur_f.view(n_tok, self.n_embd)

            if record_mass is not None:
                r_logits = F.linear(cur_flat, layer.gate_inp)
                top_idx, top_wts, _ = moe_sqrtsoftplus_gate(
                    r_logits, layer.exp_probs_b, self.top_k, self.norm_weights, self.routed_scale
                )
                record_mass[dl].scatter_add_(
                    0, top_idx.reshape(-1), top_wts.detach().to(torch.float64).reshape(-1)
                )

            moe_acc = self.eval_layer_moe_ffn(dl, cur_flat)
            if record_ffn_io is not None:
                record_ffn_io[0][dl].append(cur_flat.detach().to(torch.bfloat16).cpu())
                record_ffn_io[1][dl].append(moe_acc.detach().to(torch.bfloat16).cpu())

            x_hc = mhc_post_combine(moe_acc.view(bm, k_blk, self.n_embd), x_hc, post_ffn, comb_ffn)
            pre_ffn_prev = pre_ffn

        out_h = dsv41_hc_apply_pre(x_hc, pre_ffn_prev, self.output_norm, self.rms_norm_eps)
        return out_h.view(bsz, n_anc, k_blk, self.n_embd)

    def block_kl_loss_and_metrics(
        self,
        out_h: torch.Tensor,  # [B, M, K, D]
        token_ids: torch.Tensor,  # [B, T]
        t_topk_ids: torch.Tensor,  # [B, T, 64]
        t_topk_lps: torch.Tensor,  # [B, T, 64]
        anchors: torch.Tensor,  # [M]
        lm_head: torch.Tensor,  # [V, D] bf16 frozen
        sched_student_prev_prob: float = 0.0,
    ) -> tuple[torch.Tensor, list[float]]:
        """Compute weighted 5-slot block-diffusion KL loss and per-slot Top-1 agreement vs teacher."""
        bsz, n_anc, k_blk, _ = out_h.shape
        slot_weights = [1.0, 0.90, 0.80, 0.70, 0.60]
        total_loss = torch.zeros((), device=out_h.device, dtype=torch.float32)
        w_sum = 0.0
        slot_acc: list[float] = []

        prev_tok = token_ids[:, anchors]  # [B, M] slot 0 conditioned on exact anchor token
        for s in range(k_blk):
            pos_s = anchors + s  # target distribution at position `t + s` predicts token `t + s + 1`
            h_s = out_h[:, :, s, :].reshape(bsz * n_anc, self.n_embd).to(torch.bfloat16)
            base_logits = F.linear(h_s, lm_head).to(torch.float32)
            m_lat = F.embedding(prev_tok.reshape(-1), self.markov_w1.to(torch.bfloat16))  # [BM, 256] bf16
            markov_logits = F.linear(m_lat, self.markov_w2.to(torch.bfloat16)).to(torch.float32)
            logits_s = base_logits + markov_logits

            tgt_ids = t_topk_ids[:, pos_s, :].reshape(bsz * n_anc, -1)
            tgt_lps = t_topk_lps[:, pos_s, :].reshape(bsz * n_anc, -1)
            kl_s = sparse_topk_kl_loss(logits_s, tgt_ids, tgt_lps)
            sw = slot_weights[s] if s < len(slot_weights) else 0.5
            total_loss = total_loss + sw * kl_s
            w_sum += sw

            with torch.no_grad():
                pred_top1 = logits_s.argmax(dim=-1)
                agree = (pred_top1 == tgt_ids[:, 0].to(torch.long)).to(torch.float32).mean().item()
                slot_acc.append(agree)
                if s + 1 < k_blk:
                    gt_next = token_ids[:, anchors + s + 1]
                    if sched_student_prev_prob > 0.0:
                        use_stu = torch.rand_like(gt_next.to(torch.float32)) < sched_student_prev_prob
                        prev_tok = torch.where(use_stu, pred_top1.view(bsz, n_anc), gt_next)
                    else:
                        prev_tok = gt_next

        return total_loss / max(w_sum, 1e-6), slot_acc


@torch.no_grad()
def evaluate_val(
    model: DSparkBlockDiffusionModel,
    val_batches: list[dict[str, torch.Tensor]],
    tok_embd: torch.Tensor,
    lm_head: torch.Tensor,
    device: torch.device,
) -> tuple[float, list[float]]:
    total_kl = 0.0
    acc_sums = [0.0] * model.block_size
    n_steps = 0
    for batch in val_batches:
        # Evaluate against exact `FULL_L39` tail slab sequence (`seq[-1]`) from `ai-rig` R9700 HIP
        tids = batch["token_ids"][-1:].to(device=device, dtype=torch.long)
        t37 = batch["dspark_tap_l37"][-1:].to(device=device, dtype=torch.bfloat16)
        t38 = batch["dspark_tap_l38"][-1:].to(device=device, dtype=torch.bfloat16)
        t39 = batch["dspark_tap_l39"][-1:].to(device=device, dtype=torch.bfloat16)
        tk_ids = batch["teacher_topk_ids"][-1:].to(device=device, dtype=torch.long)
        tk_lps = batch["teacher_topk_logprobs"][-1:].to(device=device, dtype=torch.float32)
        seq_len = tids.shape[1]
        for off in (4, 20):
            anchors = torch.arange(off, seq_len - model.block_size - 1, 32, device=device)
            out_h = model.forward_anchor_blocks(tids, t37, t38, t39, anchors, tok_embd)
            kl, s_acc = model.block_kl_loss_and_metrics(
                out_h, tids, tk_ids, tk_lps, anchors, lm_head, sched_student_prev_prob=1.0
            )
            total_kl += float(kl.item())
            for i, a in enumerate(s_acc):
                acc_sums[i] += a
            n_steps += 1
    return total_kl / max(n_steps, 1), [a / max(n_steps, 1) for a in acc_sums]


def export_dspark_gguf(
    model: DSparkBlockDiffusionModel,
    orig_reader: GgufReader,
    out_gguf: Path,
    chunk_dir: Path,
    chunk_mb: int,
    device: torch.device,
) -> dict:
    meta_out: list[GgufMetaEntry] = []
    for me in orig_reader.meta_list:
        if me.key == "dflash.expert_count":
            meta_out.append(GgufMetaEntry(me.key, me.vtype, model.n_expert, me.elem_type))
        elif me.key == "general.size_label":
            meta_out.append(GgufMetaEntry(me.key, me.vtype, f"{model.n_expert}x742M-H100-MXFP4", me.elem_type))
        else:
            meta_out.append(me)

    state: dict[str, tuple[torch.Tensor, int]] = {
        "fc.weight": (model.fc.data, GGML_TYPE_Q8_0),
        "enc.output_norm.weight": (model.enc_output_norm.data, GGML_TYPE_F32),
        "output_norm.weight": (model.output_norm.data, GGML_TYPE_F32),
        "markov_w1.weight": (model.markov_w1.data, GGML_TYPE_BF16),
        "markov_w2.weight": (model.markov_w2.data, GGML_TYPE_BF16),
    }
    if model.conf_proj is not None:
        state["conf_proj.weight"] = (model.conf_proj.data, GGML_TYPE_F32)

    for dl, layer in enumerate(model.layers):
        p = f"blk.{dl}"
        state[f"{p}.hc_attn_fn.weight"] = (layer.hc_attn_fn.data, GGML_TYPE_F32)
        state[f"{p}.hc_attn_scale.weight"] = (layer.hc_attn_scale.data, GGML_TYPE_F32)
        state[f"{p}.hc_attn_base.weight"] = (layer.hc_attn_base.data, GGML_TYPE_F32)
        state[f"{p}.attn_norm.weight"] = (layer.attn_norm.data, GGML_TYPE_F32)
        state[f"{p}.attn_q_a.weight"] = (layer.q_a.data, GGML_TYPE_Q8_0)
        state[f"{p}.attn_q_a_norm.weight"] = (layer.q_a_norm.data, GGML_TYPE_F32)
        state[f"{p}.attn_q_b.weight"] = (layer.q_b.data, GGML_TYPE_Q8_0)
        state[f"{p}.attn_kv.weight"] = (layer.kv.data, GGML_TYPE_Q8_0)
        state[f"{p}.attn_kv_a_norm.weight"] = (layer.kv_a_norm.data, GGML_TYPE_F32)
        state[f"{p}.attn_sinks.weight"] = (layer.sinks.data, GGML_TYPE_F32)
        state[f"{p}.attn_output_a.weight"] = (layer.output_a.data, GGML_TYPE_Q8_0)
        state[f"{p}.attn_output_b.weight"] = (layer.output_b.data, GGML_TYPE_Q8_0)
        state[f"{p}.hc_ffn_fn.weight"] = (layer.hc_ffn_fn.data, GGML_TYPE_F32)
        state[f"{p}.hc_ffn_scale.weight"] = (layer.hc_ffn_scale.data, GGML_TYPE_F32)
        state[f"{p}.hc_ffn_base.weight"] = (layer.hc_ffn_base.data, GGML_TYPE_F32)
        state[f"{p}.ffn_norm.weight"] = (layer.ffn_norm.data, GGML_TYPE_F32)
        state[f"{p}.ffn_gate_inp.weight"] = (layer.gate_inp.data, GGML_TYPE_F32)
        state[f"{p}.exp_probs_b.bias"] = (layer.exp_probs_b.data, GGML_TYPE_F32)
        state[f"{p}.ffn_gate_shexp.weight"] = (layer.gate_shexp.data, GGML_TYPE_Q8_0)
        state[f"{p}.ffn_up_shexp.weight"] = (layer.up_shexp.data, GGML_TYPE_Q8_0)
        state[f"{p}.ffn_down_shexp.weight"] = (layer.down_shexp.data, GGML_TYPE_Q8_0)
        state[f"{p}.ffn_gate_exps.weight"] = (layer.gate_exps.data, GGML_TYPE_MXFP4)
        state[f"{p}.ffn_up_exps.weight"] = (layer.up_exps.data, GGML_TYPE_MXFP4)
        state[f"{p}.ffn_down_exps.weight"] = (layer.down_exps.data, GGML_TYPE_MXFP4)

    encoded_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for name in orig_reader.tensor_order:
        if name not in state:
            raise KeyError(f"Missing expected DSpark tensor during export: {name}")
        t, qt = state[name]
        gguf_dims = tuple(reversed(t.shape))
        payload = encode_tensor_gguf_bytes(t, qt, device=device)
        encoded_tensors.append((name, gguf_dims, qt, payload))

    write_gguf_v3(out_gguf, meta_out, encoded_tensors, alignment=orig_reader.alignment)
    full_sha = sha256_file(out_gguf)
    full_size = out_gguf.stat().st_size

    # Split into SHA-256 verified parts for reliable `colab download`
    chunk_dir.mkdir(parents=True, exist_ok=True)
    part_bytes = chunk_mb * 1024 * 1024
    parts = []
    with open(out_gguf, "rb") as f:
        idx = 0
        while buf := f.read(part_bytes):
            pname = f"{out_gguf.name}.part{idx:02d}"
            ppath = chunk_dir / pname
            with open(ppath, "wb") as pf:
                pf.write(buf)
            parts.append({"filename": pname, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
            idx += 1

    export_manifest = {
        "gguf_name": out_gguf.name,
        "total_bytes": full_size,
        "sha256": full_sha,
        "n_expert": model.n_expert,
        "parts": parts,
    }
    with open(chunk_dir / "export_manifest.json", "w") as mf:
        json.dump(export_manifest, mf, indent=2)
    return export_manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taps-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/dspark_forge"))
    ap.add_argument("--hf-repo", type=str, default="unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
    ap.add_argument("--keep-experts", type=int, default=36)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--anchors-per-step", type=int, default=24)
    ap.add_argument("--seqs-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--chunk-mb", type=int, default=200)
    args = ap.parse_args()

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.work_dir.mkdir(parents=True, exist_ok=True)

    with open(args.taps_dir / "manifest.json") as f:
        tap_mf = json.load(f)

    train_batches: list[dict[str, torch.Tensor]] = []
    val_batches: list[dict[str, torch.Tensor]] = []
    for rec in tap_mf["shards"]:
        if rec["kind"] != "dspark":
            continue
        p = args.taps_dir / rec["filename"]
        actual = sha256_file(p)
        if actual != rec["sha256"]:
            raise RuntimeError(f"Checksum mismatch on {p}: {actual} != {rec['sha256']}")
        loaded = load_file(str(p), device="cpu")
        if rec["split"] == "val":
            val_batches.append(loaded)
        else:
            train_batches.append(loaded)
    print(f"[1/6] Verified {len(train_batches)} train + {len(val_batches)} val DSpark tap batches.")

    hf_cache = args.work_dir / "hf_cache"
    print(f"[2/6] Fetching DSpark Q8_0 (7.43 GiB) + Trunk Shard 00009 (embd/lm_head) from {args.hf_repo}...")
    dspark_q8_path = Path(
        hf_hub_download(repo_id=args.hf_repo, filename="dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", local_dir=hf_cache)
    )
    shared_s9 = Path("/content/phase_b_forge/hf_cache/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00009-of-00009.gguf")
    if shared_s9.exists():
        print(f"  [hf] reusing cached Shard 00009 at {shared_s9}")
        shard9_path = shared_s9
    else:
        shard9_path = Path(
            hf_hub_download(
                repo_id=args.hf_repo,
                filename="UD-Q8_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00009-of-00009.gguf",
                local_dir=hf_cache,
            )
        )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    embd_dev = device if vram_gb >= 45.0 else torch.device("cpu")
    moe_init_dev = device if vram_gb >= 45.0 else torch.device("cpu")

    with GgufReader(shard9_path) as s9:
        tok_embd = s9.load_tensor_torch("token_embd.weight", device=embd_dev, dtype=torch.bfloat16)
        lm_head = s9.load_tensor_torch("output.weight", device=device, dtype=torch.bfloat16)

    orig_reader = GgufReader(dspark_q8_path)
    model = DSparkBlockDiffusionModel(orig_reader, device=device, moe_device=moe_init_dev)

    kl_128, acc_128 = evaluate_val(model, val_batches, tok_embd, lm_head, device)
    print(
        f"[3/6] Uncarved DSpark-128E-Q8_0 Val KL = {kl_128:.4f} | Rollout Top-1 d1..d5 = {[round(a*100, 1) for a in acc_128]}%"
    )

    print("  Capturing exact uncarved DSpark-128E-Q8_0 per-layer MoE FFN targets & routing saliency...")
    saliency, ffn_ins_train, ffn_outs_train = model.capture_128e_ffn_targets_and_saliency(
        train_batches, tok_embd, device, anchors_per_seq=32
    )
    _, ffn_ins_val, ffn_outs_val = model.capture_128e_ffn_targets_and_saliency(
        val_batches, tok_embd, device, anchors_per_seq=32
    )
    carve_rep = model.carve_and_ream_merge(saliency, keep_experts=args.keep_experts, ream_min_cos=0.25)
    torch.cuda.empty_cache()

    kl_init, acc_init = evaluate_val(model, val_batches, tok_embd, lm_head, device)
    print(
        f"[4/6] Post-Carve+REAM DSpark-{args.keep_experts}E (0 steps) Val KL = {kl_init:.4f} (folded={carve_rep['ream_folded']}) | "
        f"Rollout Top-1 d1..d5 = {[round(a*100, 1) for a in acc_init]}%"
    )

    print(
        f"  [Frozen-Attn/RoPE/Markov] Healing ONLY MoE FFN (routers + FP32 shexp + FP32 Rank-64 LoRA on {3*args.keep_experts} experts) against exact DSpark-128E-Q8_0 FFN outputs!"
    )
    model.enable_frozen_attn_markov_moe_healing(lora_rank=64)
    t0 = time.time()
    rng = np.random.default_rng(42)
    ffn_bsz = 512

    for dl in range(model.n_layer):
        layer = model.layers[dl]
        x_tr = ffn_ins_train[dl]
        y_tr = ffn_outs_train[dl]
        x_va = ffn_ins_val[dl].to(device=device, dtype=torch.float32)
        y_va = ffn_outs_val[dl].to(device=device, dtype=torch.float32)
        n_tr = x_tr.shape[0]

        def eval_layer_fid() -> tuple[float, float]:
            with torch.no_grad():
                pred = model.eval_layer_moe_ffn(dl, x_va)
                rmse = ((pred - y_va).pow(2).mean() / y_va.pow(2).mean().clamp(min=1e-8)).item()
                cosv = F.cosine_similarity(pred, y_va, dim=-1).mean().item()
                return rmse, cosv

        r0, c0 = eval_layer_fid()
        l_params = [p for p in layer.parameters() if p.requires_grad]
        l_opt = torch.optim.AdamW(
            [
                {"params": [layer.exp_probs_b], "lr": args.lr * 3.0, "weight_decay": 0.0},
                {"params": [layer.gate_inp], "lr": args.lr * 1.5, "weight_decay": 1e-4},
                {"params": [layer.gate_shexp, layer.up_shexp, layer.down_shexp], "lr": args.lr * 1.0, "weight_decay": 1e-4},
                {
                    "params": [
                        layer.lora_gate_A,
                        layer.lora_gate_B,
                        layer.lora_up_A,
                        layer.lora_up_B,
                        layer.lora_down_A,
                        layer.lora_down_B,
                    ],
                    "lr": args.lr * 2.0,
                    "weight_decay": 1e-4,
                },
            ],
            betas=(0.9, 0.95),
        )
        best_lfid = r0 + (1.0 - c0)
        best_lstate = {k: p.detach().cpu().clone() for k, p in layer.named_parameters() if p.requires_grad}
        n_steps_l = args.epochs * ((n_tr + ffn_bsz - 1) // ffn_bsz)
        st_l = 0
        for ep in range(1, args.epochs + 1):
            perm = rng.permutation(n_tr)
            for i0 in range(0, n_tr, ffn_bsz):
                st_l += 1
                prog = st_l / max(n_steps_l, 1)
                lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                base_mults = [3.0, 1.5, 1.0, 2.0]
                for pg, bm_lr in zip(l_opt.param_groups, base_mults):
                    pg["lr"] = args.lr * bm_lr * lr_mult
                idx_b = torch.from_numpy(perm[i0 : i0 + ffn_bsz]).to(torch.long)
                xb = x_tr.index_select(0, idx_b).to(device=device, dtype=torch.float32)
                yb = y_tr.index_select(0, idx_b).to(device=device, dtype=torch.float32)

                l_opt.zero_grad(set_to_none=True)
                pred = model.eval_layer_moe_ffn(dl, xb, ste_temp=max(0.08, 0.18 - 0.08 * prog))
                rel_mse = (pred - yb).pow(2).mean() / yb.pow(2).mean().clamp(min=1e-8)
                cos_d = 1.0 - F.cosine_similarity(pred, yb, dim=-1).mean()
                loss = rel_mse + cos_d
                loss.backward()
                torch.nn.utils.clip_grad_norm_(l_params, 1.0)
                l_opt.step()
            rv, cv = eval_layer_fid()
            lfid = rv + (1.0 - cv)
            if lfid < best_lfid:
                best_lfid = lfid
                best_lstate = {k: p.detach().cpu().clone() for k, p in layer.named_parameters() if p.requires_grad}
        with torch.no_grad():
            for k, p in layer.named_parameters():
                if k in best_lstate:
                    p.data.copy_(best_lstate[k].to(device=device, dtype=p.dtype))
        rf, cf = eval_layer_fid()
        print(
            f"  [5/6 Layer {dl} FFN Healed +{time.time()-t0:.1f}s] rel_mse: {r0:.4f} -> {rf:.4f} | cosine_vs_128E: {c0:.4f} -> {cf:.4f}",
            flush=True,
        )
        del x_va, y_va
        torch.cuda.empty_cache()

    best_val_kl, val_acc = evaluate_val(model, val_batches, tok_embd, lm_head, device)
    print(
        f"  [Post-FFN-Heal End-to-End Check] Val KL = {best_val_kl:.4f} (vs 128E={kl_128:.4f}, 0-step={kl_init:.4f}) | "
        f"Rollout Top-1 d1..d5 = {[round(a*100, 1) for a in val_acc]}% (100% frozen RoPE/Attn/Markov!)",
        flush=True,
    )
    model.fold_moe_lora_into_base()
    out_name = f"dspark-DeepSeek-V4.1-Flash-1214-H100-{args.keep_experts}E-MXFP4.gguf"
    out_gguf = args.work_dir / out_name
    chunk_dir = args.work_dir / "export_chunks"
    print(f"[6/6] Quantizing best checkpoint (val_kl={best_val_kl:.4f}) -> {out_gguf}...")
    exp_mf = export_dspark_gguf(model, orig_reader, out_gguf, chunk_dir, args.chunk_mb, device)
    orig_reader.close()

    report = {
        "uncarved_128e_val_kl": kl_128,
        "uncarved_128e_top1_pct": [round(a * 100, 2) for a in acc_128],
        "post_carve_0step_val_kl": kl_init,
        "post_carve_0step_top1_pct": [round(a * 100, 2) for a in acc_init],
        "best_distilled_val_kl": best_val_kl,
        "carve_report": carve_rep,
        "wall_seconds": round(time.time() - t0, 2),
        "export": exp_mf,
    }
    with open(chunk_dir / "train_report.json", "w") as rf:
        json.dump(report, rf, indent=2)
    print("DSPARK_FORGE_DONE:", json.dumps(report))


if __name__ == "__main__":
    main()
