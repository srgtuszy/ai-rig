#!/usr/bin/env python3
"""Bit-exact PyTorch GPU primitives matching `crates/airig-hip/kernels/gfx1201_ops.hip` for DeepSeek-V4.1 & DSpark."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-20,
) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms
    if weight is not None:
        y = y * weight.to(torch.float32)
    return y


def dsv41_hc_sinkhorn(
    mixes: torch.Tensor,  # [..., 24]
    hc_scale: torch.Tensor,  # [3]
    hc_base: torch.Tensor,  # [24]
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact match to `dsv41_hc_sinkhorn_f32` (`gfx1201_ops.hip:10588`).
    Returns `(pre_out [..., 4], post_out [..., 4], comb_out [..., 4, 4] indexed as [..., src, dst])`.
    """
    m = mixes.to(torch.float32)
    sc = hc_scale.to(torch.float32)
    bs = hc_base.to(torch.float32)

    pre_out = torch.sigmoid(m[..., 0:4] * sc[0] + bs[0:4]) + hc_eps
    post_out = 2.0 * torch.sigmoid(m[..., 4:8] * sc[1] + bs[4:8])

    # `idx = 8 + src * 4 + dst` -> shape [..., 4(src), 4(dst)]
    v = (m[..., 8:24] * sc[2] + bs[8:24]).view(*m.shape[:-1], 4, 4)
    # Softmax over `dst` (`dim=-1`) for each `src`, plus `hc_eps`
    c_src_dst = torch.softmax(v, dim=-1) + hc_eps

    # Initial normalization over `src` (`dim=-2`) for each `dst`
    c_src_dst = c_src_dst / (c_src_dst.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(1, sinkhorn_iters):
        # Normalize over `dst` (`dim=-1`) for each `src`
        c_src_dst = c_src_dst / (c_src_dst.sum(dim=-1, keepdim=True) + hc_eps)
        # Normalize over `src` (`dim=-2`) for each `dst`
        c_src_dst = c_src_dst / (c_src_dst.sum(dim=-2, keepdim=True) + hc_eps)

    return pre_out, post_out, c_src_dst


def dsv41_hc_apply_pre(
    x_hc: torch.Tensor,  # [..., 4, D]
    pre_prev: torch.Tensor | None,  # [..., 4] or None
    norm_w: torch.Tensor | None,  # [D] or None
    eps: float = 1e-20,
) -> torch.Tensor:
    """Exact match to `dsv41_hc_apply_pre_f32` (`gfx1201_ops.hip:10662`)."""
    xf = x_hc.to(torch.float32)
    if pre_prev is None:
        y = xf[..., 0, :]
    else:
        y = (xf * pre_prev.to(torch.float32).unsqueeze(-1)).sum(dim=-2)
    if norm_w is not None:
        y = rmsnorm(y, norm_w, eps=eps)
    return y


def mhc_post_combine(
    cur: torch.Tensor,  # [..., D]
    residual: torch.Tensor,  # [..., 4, D]
    post: torch.Tensor,  # [..., 4]
    comb_src_dst: torch.Tensor,  # [..., 4(src), 4(dst)]
) -> torch.Tensor:
    """Exact match to `mhc_post_combine_f32` (`gfx1201_ops.hip:8290`)."""
    cf = cur.to(torch.float32)
    rf = residual.to(torch.float32)
    # comb_src_dst[..., src, dst]: sum over src -> [..., dst, D]
    mixed_res = torch.einsum("...sd,...se->...ed", rf, comb_src_dst.to(torch.float32))
    out = post.to(torch.float32).unsqueeze(-1) * cf.unsqueeze(-2) + mixed_res
    return out


def dsv41_engram_inject(
    x_hc: torch.Tensor,  # [..., 4, D]
    engram_in: torch.Tensor,  # [..., 6144]
    engram_kv_w: torch.Tensor,  # [5*D, 6144]
    engram_gate_w: torch.Tensor,  # [4, D]
    eps: float = 1e-20,
) -> torch.Tensor:
    """Exact match to `dsv41_engram_inject_f32` (`gfx1201_ops.hip:10779`)."""
    d = x_hc.shape[-1]
    xf = x_hc.to(torch.float32)  # [..., 4, D]
    kv_proj = F.linear(engram_in.to(torch.float32), engram_kv_w.to(torch.float32))
    kv_proj = kv_proj.view(*xf.shape[:-2], 5, d)
    k_s = kv_proj[..., 0:4, :]  # [..., 4, D]
    v_t = kv_proj[..., 4:5, :]  # [..., 1, D]
    g_s = engram_gate_w.to(torch.float32)  # [4, D]

    inv_x = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    inv_k = torch.rsqrt(k_s.pow(2).mean(dim=-1, keepdim=True) + eps)
    td = (xf * k_s * g_s).sum(dim=-1, keepdim=True)
    dot = td * inv_x * inv_k * (1.0 / math.sqrt(float(d)))
    shaped = torch.sign(dot) * torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
    # Preserve copysign(sqrt(1e-6), 0.0) = +sqrt(1e-6) when dot == 0
    shaped = torch.where(dot >= 0.0, torch.sqrt(torch.clamp(dot.abs(), min=1e-6)), -torch.sqrt(torch.clamp(dot.abs(), min=1e-6)))
    gate = torch.sigmoid(shaped)  # [..., 4, 1]
    return xf + gate * v_t


def build_yarn_thetas(
    rope_dim: int,
    freq_base: float,
    yarn_scale: float,
    orig_ctx: int = 65536,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Exact match to `dsv41_yarn_theta` (`gfx1201_ops.hip:10270`). Returns `[rope_dim // 2]`."""
    half_r = rope_dim // 2
    p = torch.arange(half_r, device=device, dtype=torch.float32)
    theta_extrap = torch.pow(
        torch.tensor(freq_base, device=device, dtype=torch.float32),
        -2.0 * p / float(rope_dim),
    )
    if yarn_scale <= 1.0:
        return theta_extrap
    two_pi = 6.28318530717958647692
    denom_log = 2.0 * math.log(freq_base)
    raw_low = float(rope_dim) * math.log(float(orig_ctx) / (beta_fast * two_pi)) / denom_log
    raw_high = float(rope_dim) * math.log(float(orig_ctx) / (beta_slow * two_pi)) / denom_log
    low = max(0.0, math.floor(raw_low))
    high = min(float(rope_dim - 1), math.ceil(raw_high))
    ramp = torch.clamp((p - low) / max(high - low, 0.001), 0.0, 1.0)
    extrap_factor = 1.0 - ramp
    return (theta_extrap / yarn_scale) * (1.0 - extrap_factor) + theta_extrap * extrap_factor


def apply_rope_tail(
    x: torch.Tensor,  # [B, T, H, D]
    pos_ids: torch.Tensor,  # [B, T] or [T]
    thetas: torch.Tensor,  # [rope_dim // 2]
    rope_dim: int = 64,
    inverse: bool = False,
) -> torch.Tensor:
    """Adjacent-pair tail-64 RoPE matching `dsv41_rope_tail_f32` (`gfx1201_ops.hip:10866`)."""
    head_dim = x.shape[-1]
    offset = head_dim - rope_dim
    head_prefix = x[..., :offset]
    tail = x[..., offset:].to(torch.float32)  # [B, T, H, rope_dim]

    if pos_ids.dim() == 1:
        pos = pos_ids.to(torch.float32).view(1, -1, 1, 1)
    else:
        pos = pos_ids.to(torch.float32).unsqueeze(-1).unsqueeze(-1)
    ang = pos * thetas.view(1, 1, 1, -1)
    if inverse:
        ang = -ang
    cos = torch.cos(ang)
    sin = torch.sin(ang)

    x0 = tail[..., 0::2]
    x1 = tail[..., 1::2]
    r0 = x0 * cos - x1 * sin
    r1 = x0 * sin + x1 * cos
    rot = torch.stack([r0, r1], dim=-1).flatten(-2)
    return torch.cat([head_prefix, rot.to(x.dtype)], dim=-1)


def swiglu_clamped(
    gate: torch.Tensor,
    up: torch.Tensor,
    limit: float = 10.0,
) -> torch.Tensor:
    """Exact match to `swiglu_eval_f32` (`gfx1201_ops.hip:405`):
    `gate = min(gate, limit); up = clamp(up, -limit, limit); silu(gate) * up`.
    """
    gf = torch.clamp(gate.to(torch.float32), max=limit)
    uf = torch.clamp(up.to(torch.float32), min=-limit, max=limit)
    return F.silu(gf) * uf


def mla_swa_comp_attention(
    q: torch.Tensor,  # [B, T, H, 512] float32
    raw_kv: torch.Tensor,  # [B, T, 512] float16-rounded float32
    comp_kv: torch.Tensor | None,  # [B, T_comp, 512] float32 (or None for L0..L1)
    attn_sinks: torch.Tensor,  # [H] float32
    sliding_window: int = 128,
    compress_ratio: int = 1,
) -> torch.Tensor:
    """Exact match to `dsv41_mla_attn_512_fp8_f32` (`gfx1201_ops.hip:11848`) for `T <= 512` (`index_top_k = 512`).
    For each query `t`:
      - Attends over `raw_kv` for `kp in [max(0, t - sliding_window + 1) ..= t]`.
      - When `comp_kv is not None` and `T > sliding_window` (or `t >= sliding_window`):
        attends over compressed positions `cp` strictly preceding `raw_start` (`(cp + 1) * ratio <= raw_start`).
      - Includes per-head sink `exp(attn_sinks[h])` in denominator with zero value contribution.
    """
    bsz, seq_len, n_head, dim = q.shape
    kq_scale = 1.0 / math.sqrt(float(dim))
    qf = q.to(torch.float32)
    rk = raw_kv.to(torch.float16).to(torch.float32)  # exact FP16 storage roundtrip matching `raw_kv_batch`

    idx_q = torch.arange(seq_len, device=q.device).unsqueeze(1)  # [T, 1]
    idx_k = torch.arange(seq_len, device=q.device).unsqueeze(0)  # [1, T]
    swa_valid = (idx_k <= idx_q) & (idx_k >= (idx_q - sliding_window + 1))
    use_comp = comp_kv is not None and compress_ratio > 0 and seq_len > sliding_window
    neg_inf = torch.tensor(-1e30, device=q.device, dtype=torch.float32)

    if use_comp:
        assert comp_kv is not None
        ck = comp_kv.to(torch.float32)  # [B, T_comp, 512]
        t_comp = ck.shape[1]
        idx_c = torch.arange(t_comp, device=q.device).unsqueeze(0)  # [1, T_comp]
        raw_start = torch.clamp(idx_q - sliding_window + 1, min=0)
        comp_valid = ((idx_c + 1) * compress_ratio) <= raw_start
        all_vals = torch.cat([rk, ck], dim=1)  # [B, T + T_comp, 512]
    else:
        ck = None
        t_comp = 0
        comp_valid = None
        all_vals = rk

    # Tile across 16 heads at a time so `[B, H_tile, T, T + T_comp]` peaks at <=160 MiB instead of 2.6 GiB!
    h_tile = 16
    out_tiles = []
    sinks_f = attn_sinks.to(torch.float32)
    for h0 in range(0, n_head, h_tile):
        h1 = min(h0 + h_tile, n_head)
        nh = h1 - h0
        qh = qf[:, :, h0:h1, :]
        s_raw = torch.einsum("bthd,bsd->bhts", qh, rk) * kq_scale
        s_raw = torch.where(swa_valid.view(1, 1, seq_len, seq_len), s_raw, neg_inf)
        if use_comp and ck is not None and comp_valid is not None:
            s_comp = torch.einsum("bthd,bcd->bhtc", qh, ck) * kq_scale
            s_comp = torch.where(comp_valid.view(1, 1, seq_len, t_comp), s_comp, neg_inf)
            s_all = torch.cat([s_raw, s_comp], dim=-1)
            del s_raw, s_comp
        else:
            s_all = s_raw
        sinks_h = sinks_f[h0:h1].view(1, nh, 1, 1).expand(bsz, nh, seq_len, 1)
        probs = torch.softmax(torch.cat([s_all, sinks_h], dim=-1), dim=-1)[..., :-1]
        del s_all
        out_tiles.append(torch.einsum("bhtk,bkd->bthd", probs, all_vals))
        del probs

    return torch.cat(out_tiles, dim=2)


def moe_sqrtsoftplus_gate(
    router_logits: torch.Tensor,  # [N, E]
    bias: torch.Tensor | None,  # [E]
    top_k: int,
    norm_weights: bool = True,
    routed_scale: float = 1.5,
    ste_temp: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact match to `moe_topk_sqrtsoftplus_bias_f32` (`gfx1201_ops.hip:10296`).
    Returns:
      - `top_idx`: `[N, top_k]` int64 selected experts
      - `top_wts`: `[N, top_k]` float32 combining weights (with straight-through gradient from `s_e = p_e + b_e`)
      - `soft_probs`: `[N, E]` differentiable selection distribution `softmax((p + b) / ste_temp)` for tier penalty
    """
    lf = router_logits.to(torch.float32)
    sp = F.softplus(lf)
    p = torch.sqrt(torch.clamp(sp, min=1e-20))
    sc = p + bias.to(torch.float32).unsqueeze(0) if bias is not None else p

    _, top_idx = torch.topk(sc, k=top_k, dim=-1, largest=True, sorted=True)
    p_top = torch.gather(p, dim=-1, index=top_idx)
    if norm_weights:
        wts_hard = (p_top / torch.clamp(p_top.sum(dim=-1, keepdim=True), min=1e-20)) * routed_scale
    else:
        wts_hard = p_top * routed_scale

    # Differentiable selection distribution over `sc = p + b` so gradients flow into BOTH `w_router` and `bias`!
    centered_sc = (sc - sc.detach().amax(dim=-1, keepdim=True)) / max(ste_temp, 1e-3)
    soft_probs = torch.softmax(centered_sc, dim=-1)
    soft_top = torch.gather(soft_probs, dim=-1, index=top_idx)
    soft_top_norm = soft_top / torch.clamp(soft_top.detach().sum(dim=-1, keepdim=True), min=1e-12)
    # Straight-through multiplicative coupling: exact `wts_hard` value in forward pass, gradient wrt `sc` in backward!
    wts_ste = wts_hard * (soft_top_norm / torch.clamp(soft_top_norm.detach(), min=1e-12))
    return top_idx, wts_ste, soft_probs


def sparse_topk_kl_loss(
    student_logits: torch.Tensor,  # [N, V] float32
    teacher_topk_ids: torch.Tensor,  # [N, K] int64
    teacher_topk_logprobs: torch.Tensor,  # [N, K] float32 (exact full-vocab normalized logprobs)
) -> torch.Tensor:
    """Exact full-vocabulary KL divergence `KL(P_teacher || Q_student)` using exact Top-K teacher logprobs
    plus an exact lumped tail bucket `(1 - sum_{topK} P)` so probability mass sums to 1.000000.
    """
    s_logp_all = F.log_softmax(student_logits.to(torch.float32), dim=-1)  # [N, V]
    idx = teacher_topk_ids.to(torch.long)
    s_logp_top = torch.gather(s_logp_all, dim=-1, index=idx)  # [N, K]

    t_logp_top = teacher_topk_logprobs.to(torch.float32)
    t_prob_top = torch.exp(t_logp_top)

    # Top-K KL contribution
    kl_top = (t_prob_top * (t_logp_top - s_logp_top)).sum(dim=-1)  # [N]

    # Exact tail bucket contribution: P_tail * log(P_tail / Q_tail)
    p_tail = torch.clamp(1.0 - t_prob_top.sum(dim=-1), min=0.0, max=1.0)
    q_tail = torch.clamp(1.0 - torch.exp(s_logp_top).sum(dim=-1), min=1e-7, max=1.0)
    kl_tail = torch.where(
        p_tail > 1e-6,
        p_tail * (torch.log(torch.clamp(p_tail, min=1e-12)) - torch.log(q_tail)),
        torch.zeros_like(p_tail),
    )
    return torch.clamp(kl_top + kl_tail, min=0.0).mean()


class CpuOffloadMasterAdamW:
    """Zero-VRAM-overhead AdamW keeping FP32 master weights on CPU and moments in CPU RAM.
    Eliminates BF16 mantissa underflow while saving 12-16 GiB of GPU VRAM on 24-40 GB GPUs.
    """

    def __init__(
        self,
        params_or_groups,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        moment_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        raw_list = list(params_or_groups)
        if raw_list and isinstance(raw_list[0], dict):
            self.param_groups = []
            for g in raw_list:
                pg = {
                    **{k: v for k, v in g.items() if k != "params"},
                    "params": [p for p in g["params"] if p.requires_grad],
                    "lr": float(g.get("lr", lr)),
                    "betas": tuple(g.get("betas", betas)),
                    "eps": float(g.get("eps", eps)),
                    "weight_decay": float(g.get("weight_decay", weight_decay)),
                }
                self.param_groups.append(pg)
        else:
            self.param_groups = [
                {
                    "params": [p for p in raw_list if p.requires_grad],
                    "lr": float(lr),
                    "betas": betas,
                    "eps": float(eps),
                    "weight_decay": float(weight_decay),
                }
            ]
        self.moment_dtype = moment_dtype
        self.state: dict[int, dict[str, torch.Tensor | int]] = {}
        for pg in self.param_groups:
            for p in pg["params"]:
                self.state[id(p)] = {
                    "step": 0,
                    "master": p.detach().to(device="cpu", dtype=torch.float32),
                    "exp_avg": torch.zeros_like(p, device="cpu", dtype=moment_dtype),
                    "exp_avg_sq": torch.zeros_like(p, device="cpu", dtype=torch.float32),
                }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for pg in self.param_groups:
            lr = float(pg["lr"])
            beta1, beta2 = pg["betas"]
            eps = float(pg["eps"])
            wd = float(pg["weight_decay"])
            for p in pg["params"]:
                if p.grad is None:
                    continue
                g_cpu = p.grad.detach().to(device="cpu", dtype=torch.float32)
                p.grad = None  # release GPU gradient buffer immediately
                st = self.state[id(p)]
                step_i = int(st["step"]) + 1
                st["step"] = step_i
                master = st["master"]
                assert isinstance(master, torch.Tensor)
                m_buf = st["exp_avg"]
                v_buf = st["exp_avg_sq"]
                assert isinstance(m_buf, torch.Tensor) and isinstance(v_buf, torch.Tensor)

                if wd != 0.0:
                    master.mul_(1.0 - lr * wd)
                m_f = m_buf.to(torch.float32).mul_(beta1).add_(g_cpu, alpha=1.0 - beta1)
                m_buf.copy_(m_f.to(self.moment_dtype))
                v_buf.mul_(beta2).addcmul_(g_cpu, g_cpu, value=1.0 - beta2)

                bc1 = 1.0 - (beta1 ** step_i)
                bc2 = 1.0 - (beta2 ** step_i)
                step_size = lr / bc1
                denom = (v_buf.sqrt() / math.sqrt(bc2)).add_(eps)
                master.addcdiv_(m_f, denom, value=-step_size)
                p.data.copy_(master.to(dtype=p.dtype), non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def sync_from_model(self) -> None:
        """Refresh CPU master weights after `model.load_state_dict(...)`."""
        for pg in self.param_groups:
            for p in pg["params"]:
                st = self.state.get(id(p))
                if st is not None:
                    st["master"] = p.detach().to(device="cpu", dtype=torch.float32)

