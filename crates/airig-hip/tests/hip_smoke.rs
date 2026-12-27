use airig_cpu::{PinnedPool, vec_dot_f32_ref};
use airig_gguf::{GgufModelSet, QuantType, discover_model_shards, discover_mtp_path};
use airig_hip::{DeviceBuffer, HipContext, HipKernels, HipStream, PinnedHostBuffer};
use std::path::PathBuf;
use std::time::Instant;

fn test_shards() -> Vec<PathBuf> {
    discover_model_shards()
}

fn try_open_qwen_model() -> Option<GgufModelSet> {
    let shards = test_shards();
    if shards.is_empty() {
        return None;
    }
    GgufModelSet::open(&shards).ok()
}

/// Deterministic valid quantized matrix generator so every `QuantType` (including Qwen3.8-only
/// `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`Q2_0` when running with `Qwen4-35B-A3B` `UD-Q5_K_XL`) retains full
/// GPU parity coverage without hardcoding a single model's quant mix.
fn synth_quant_matrix(qt: QuantType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let rb = qt.row_bytes(cols);
    let mut out = vec![0u8; rows * rb];
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_u8 = || -> u8 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((st >> 24) & 0xff) as u8
    };
    let d_small = half::f16::from_f32(0.015625).to_le_bytes();
    let d_min = half::f16::from_f32(0.0078125).to_le_bytes();
    match qt {
        QuantType::F32 => {
            for i in 0..rows * cols {
                let v = 0.15 * (((i as u64).wrapping_add(seed) as f32) * 0.013).sin();
                out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        QuantType::F16 => {
            for i in 0..rows * cols {
                let v = half::f16::from_f32(0.15 * (((i as u64).wrapping_add(seed) as f32) * 0.019).cos());
                out[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        QuantType::BF16 => {
            for i in 0..rows * cols {
                let v = half::bf16::from_f32(0.15 * (((i as u64).wrapping_add(seed) as f32) * 0.017).sin());
                out[i * 2..(i + 1) * 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        QuantType::Q8_0 => {
            for blk in out.chunks_exact_mut(34) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..34] {
                    *b = ((next_u8() % 63) as i8 - 31) as u8;
                }
            }
        }
        QuantType::Q2_0 => {
            for blk in out.chunks_exact_mut(18) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..18] {
                    *b = next_u8();
                }
            }
        }
        QuantType::Q4_K => {
            for blk in out.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&d_small);
                blk[2..4].copy_from_slice(&d_min);
                for b in &mut blk[4..16] {
                    *b = next_u8() & 0x3f;
                }
                for b in &mut blk[16..144] {
                    *b = next_u8();
                }
            }
        }
        QuantType::Q5_K => {
            for blk in out.chunks_exact_mut(176) {
                blk[0..2].copy_from_slice(&d_small);
                blk[2..4].copy_from_slice(&d_min);
                for b in &mut blk[4..16] {
                    *b = next_u8() & 0x3f;
                }
                for b in &mut blk[16..176] {
                    *b = next_u8();
                }
            }
        }
        QuantType::Q6_K => {
            for blk in out.chunks_exact_mut(210) {
                for b in &mut blk[0..192] {
                    *b = next_u8();
                }
                for b in &mut blk[192..208] {
                    *b = ((next_u8() % 31) as i8 - 15) as u8;
                }
                blk[208..210].copy_from_slice(&d_small);
            }
        }
        QuantType::IQ4_NL => {
            for blk in out.chunks_exact_mut(18) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..18] {
                    *b = next_u8();
                }
            }
        }
        QuantType::IQ4_XS => {
            for blk in out.chunks_exact_mut(136) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..136] {
                    *b = next_u8();
                }
            }
        }
        QuantType::IQ3_XXS => {
            for blk in out.chunks_exact_mut(98) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..98] {
                    *b = next_u8();
                }
            }
        }
        QuantType::IQ3_S => {
            for blk in out.chunks_exact_mut(110) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..110] {
                    *b = next_u8();
                }
            }
        }
        QuantType::IQ2_S => {
            for blk in out.chunks_exact_mut(82) {
                blk[0..2].copy_from_slice(&d_small);
                for b in &mut blk[2..82] {
                    *b = next_u8();
                }
            }
        }
        _ => {
            let bs = qt.type_size();
            for blk in out.chunks_exact_mut(bs) {
                if blk.len() >= 2 {
                    blk[0..2].copy_from_slice(&d_small);
                }
                for b in blk.iter_mut().skip(2) {
                    *b = next_u8();
                }
            }
        }
    }
    out
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x - y) as f64).powi(2))
        .sum();
    let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-9)) as f32
}

#[test]
fn test_r9700_device_bandwidth_and_hip_graph() {
    let ctx = HipContext::init(0).expect("init GPU 0");
    let info = ctx.info().expect("device info");
    println!(
        "GPU 0: {} | total={:.2} GiB | free={:.2} GiB",
        info.name,
        info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    assert!(info.total_vram_bytes > 24 * 1024 * 1024 * 1024);

    let stream = HipStream::new_non_blocking().unwrap();
    let kernels = HipKernels::load(ctx.clone()).expect("load HSACO kernels");

    // Pinned H2D bandwidth test (64 MiB)
    let len = 16 * 1024 * 1024;
    let mut h_pinned = PinnedHostBuffer::<f32>::alloc(len).unwrap();
    h_pinned.as_mut_slice().fill(1.25);
    let d_buf = DeviceBuffer::<f32>::alloc(len).unwrap();
    d_buf
        .copy_from_host(h_pinned.as_slice(), &stream)
        .unwrap();
    stream.synchronize().unwrap();

    let t0 = Instant::now();
    for _ in 0..8 {
        d_buf
            .copy_from_host(h_pinned.as_slice(), &stream)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let h2d_gb_s = (8.0 * (len * 4) as f64 / 1e9) / t0.elapsed().as_secs_f64();
    println!("Pinned H2D bandwidth (64 MiB x8): {h2d_gb_s:.2} GB/s");
    assert!(h2d_gb_s > 15.0, "Unexpectedly low PCIe H2D bandwidth: {h2d_gb_s}");

    // HIP Graph capture + replay benchmark
    let n = 2560i32;
    let d_a = DeviceBuffer::from_slice(&vec![1.0f32; n as usize], &stream).unwrap();
    let d_b = DeviceBuffer::from_slice(&vec![2.0f32; n as usize], &stream).unwrap();
    let mut d_c = DeviceBuffer::<f32>::alloc(n as usize).unwrap();

    stream.begin_capture().unwrap();
    kernels
        .add(&stream, d_a.as_ptr(), d_b.as_ptr(), d_c.as_mut_ptr(), n)
        .unwrap();
    let exec = stream.end_capture().unwrap();
    exec.launch(&stream).unwrap();
    stream.synchronize().unwrap();

    let t1 = Instant::now();
    for _ in 0..1000 {
        exec.launch(&stream).unwrap();
    }
    stream.synchronize().unwrap();
    let graph_us = t1.elapsed().as_secs_f64() * 1e6 / 1000.0;
    println!("HIP Graph launch+exec overhead (1-node avg over 1000 runs): {graph_us:.2} us");
    assert!(graph_us < 50.0, "HIP Graph replay slow: {graph_us} us");

    let mut out = vec![0.0f32; n as usize];
    d_c.copy_to_host(&mut out, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!((out[0] - 3.0).abs() < 1e-6);
}

#[test]
fn test_gfx1201_kernel_groups_a_b_c_d_parity() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    // --- Group A: Grouped RMSNorm + hc_pre_gated + hc_post_combine ---
    let n_embd = 2560usize;
    let hc = 4usize;
    let eps = 1e-6f32;
    let x_hc: Vec<f32> = (0..hc * n_embd).map(|i| ((i as f32) * 0.017).sin()).collect();
    let w_norm: Vec<f32> = (0..hc * n_embd)
        .map(|i| 0.8 + 0.3 * ((i as f32) * 0.011).cos())
        .collect();
    let gate_hc: Vec<f32> = (0..hc * n_embd).map(|i| ((i as f32) * 0.023).cos()).collect();
    let inject_hc = vec![0.25f32, -0.5, 1.0, 0.0];

    let mut cpu_xn = vec![0.0f32; hc * n_embd];
    for c in 0..hc {
        let xr = &x_hc[c * n_embd..(c + 1) * n_embd];
        let wr = &w_norm[c * n_embd..(c + 1) * n_embd];
        let ss: f32 = xr.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / n_embd as f32 + eps).sqrt();
        for d in 0..n_embd {
            cpu_xn[c * n_embd + d] = xr[d] * inv * wr[d];
        }
    }
    let mut cpu_mixed = vec![0.0f32; n_embd];
    for d in 0..n_embd {
        let mut s = 0.0f32;
        for c in 0..hc {
            let sig = 1.0 / (1.0 + (-gate_hc[c * n_embd + d]).exp());
            s += cpu_xn[c * n_embd + d] * sig;
        }
        cpu_mixed[d] = s / hc as f32;
    }
    let mut cpu_comb = vec![0.0f32; hc * n_embd];
    for c in 0..hc {
        let w = 2.0 / (1.0 + (-(inject_hc[c] / hc as f32)).exp());
        for d in 0..n_embd {
            cpu_comb[c * n_embd + d] = x_hc[c * n_embd + d] + cpu_mixed[d] * w;
        }
    }

    let d_x = DeviceBuffer::from_slice(&x_hc, &stream).unwrap();
    let d_wn = DeviceBuffer::from_slice(&w_norm, &stream).unwrap();
    let d_gate = DeviceBuffer::from_slice(&gate_hc, &stream).unwrap();
    let d_inj = DeviceBuffer::from_slice(&inject_hc, &stream).unwrap();
    let mut d_xn = DeviceBuffer::<f32>::alloc(hc * n_embd).unwrap();
    let mut d_mixed = DeviceBuffer::<f32>::alloc(n_embd).unwrap();
    let mut d_comb = DeviceBuffer::<f32>::alloc(hc * n_embd).unwrap();

    k.rmsnorm_grouped(&stream, d_x.as_ptr(), d_wn.as_ptr(), d_xn.as_mut_ptr(), 4, 2560, 4, eps)
        .unwrap();
    k.hc_pre_gated(&stream, d_xn.as_ptr(), d_gate.as_ptr(), d_mixed.as_mut_ptr(), 2560, 4, 1)
        .unwrap();
    k.hc_post_combine(
        &stream,
        d_x.as_ptr(),
        d_mixed.as_ptr(),
        d_inj.as_ptr(),
        d_comb.as_mut_ptr(),
        2560,
        4,
        1,
    )
    .unwrap();
    let mut gpu_mixed = vec![0.0f32; n_embd];
    let mut gpu_comb = vec![0.0f32; hc * n_embd];
    d_mixed.copy_to_host(&mut gpu_mixed, &stream).unwrap();
    d_comb.copy_to_host(&mut gpu_comb, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&gpu_mixed, &cpu_mixed) < 1e-5);
    assert!(rel_l2(&gpu_comb, &cpu_comb) < 1e-5);

    // --- Group B: ssm_conv1d_silu + Gated DeltaNet step ---
    let s_v = 128usize;
    let h_k = 16usize;
    let h_v = 48usize;
    let conv_ch = 2 * h_k * s_v + h_v * s_v; // 10240
    let cpu_conv_state = vec![0.01f32; 3 * conv_ch];
    let qkv: Vec<f32> = (0..conv_ch).map(|i| 0.1 * ((i as f32) * 0.05).sin()).collect();
    let conv_w: Vec<f32> = (0..conv_ch * 4).map(|i| 0.25 * ((i as f32) * 0.03).cos()).collect();
    let mut cpu_conv_out = vec![0.0f32; conv_ch];
    for c in 0..conv_ch {
        let dot = cpu_conv_state[c] * conv_w[c * 4]
            + cpu_conv_state[conv_ch + c] * conv_w[c * 4 + 1]
            + cpu_conv_state[2 * conv_ch + c] * conv_w[c * 4 + 2]
            + qkv[c] * conv_w[c * 4 + 3];
        cpu_conv_out[c] = dot / (1.0 + (-dot).exp());
    }
    let d_conv_state = DeviceBuffer::from_slice(&cpu_conv_state, &stream).unwrap();
    let d_qkv = DeviceBuffer::from_slice(&qkv, &stream).unwrap();
    let d_cw = DeviceBuffer::from_slice(&conv_w, &stream).unwrap();
    let mut d_conv_out = DeviceBuffer::<f32>::alloc(conv_ch).unwrap();
    k.ssm_conv1d_silu(
        &stream,
        d_conv_state.as_ptr() as *mut f32,
        d_qkv.as_ptr(),
        d_cw.as_ptr(),
        d_conv_out.as_mut_ptr(),
        conv_ch as i32,
        4,
        1,
    )
    .unwrap();

    let alpha_proj = vec![0.2f32; h_v];
    let dt_bias = vec![0.1f32; h_v];
    let ssm_a = vec![-0.5f32; h_v];
    let beta_proj = vec![0.4f32; h_v];
    let mut cpu_gdn_state: Vec<f32> = (0..h_v * s_v * s_v).map(|i| 0.01 * ((i as f32) * 0.11).sin()).collect();
    let mut cpu_gdn_out = vec![0.0f32; h_v * s_v];
    for head in 0..h_v {
        let qk_h = head % h_k;
        let q_raw = &cpu_conv_out[qk_h * s_v..(qk_h + 1) * s_v];
        let k_raw = &cpu_conv_out[h_k * s_v + qk_h * s_v..h_k * s_v + (qk_h + 1) * s_v];
        let v_raw = &cpu_conv_out[2 * h_k * s_v + head * s_v..2 * h_k * s_v + (head + 1) * s_v];
        let q_inv = 1.0 / q_raw.iter().map(|x| x * x).sum::<f32>().max(1e-12).sqrt();
        let k_inv = 1.0 / k_raw.iter().map(|x| x * x).sum::<f32>().max(1e-12).sqrt();
        let qn: Vec<f32> = q_raw.iter().map(|x| x * q_inv).collect();
        let kn: Vec<f32> = k_raw.iter().map(|x| x * k_inv).collect();
        let decay = ((alpha_proj[head] + dt_bias[head]).exp().ln_1p() * ssm_a[head]).exp();
        let beta = 1.0 / (1.0 + (-beta_proj[head]).exp());
        let st = &mut cpu_gdn_state[head * s_v * s_v..(head + 1) * s_v * s_v];
        for j in 0..s_v {
            let mut dot_sk = 0.0f32;
            for i in 0..s_v {
                st[j * s_v + i] *= decay;
                dot_sk += st[j * s_v + i] * kn[i];
            }
            let delta = (v_raw[j] - dot_sk) * beta;
            let mut out_j = 0.0f32;
            for i in 0..s_v {
                st[j * s_v + i] += delta * kn[i];
                out_j += st[j * s_v + i] * qn[i];
            }
            cpu_gdn_out[head * s_v + j] = out_j / (s_v as f32).sqrt();
        }
    }

    let d_ap = DeviceBuffer::from_slice(&alpha_proj, &stream).unwrap();
    let d_dt = DeviceBuffer::from_slice(&dt_bias, &stream).unwrap();
    let d_sa = DeviceBuffer::from_slice(&ssm_a, &stream).unwrap();
    let d_bp = DeviceBuffer::from_slice(&beta_proj, &stream).unwrap();
    let mut d_gdn_state = DeviceBuffer::from_slice(
        &(0..h_v * s_v * s_v).map(|i| 0.01 * ((i as f32) * 0.11).sin()).collect::<Vec<_>>(),
        &stream,
    )
    .unwrap();
    let mut d_gdn_out = DeviceBuffer::<f32>::alloc(h_v * s_v).unwrap();
    k.gdn_step(
        &stream,
        d_conv_out.as_ptr(),
        d_ap.as_ptr(),
        d_dt.as_ptr(),
        d_sa.as_ptr(),
        d_bp.as_ptr(),
        d_gdn_state.as_mut_ptr(),
        d_gdn_out.as_mut_ptr(),
        s_v as i32,
        h_k as i32,
        h_v as i32,
        1,
        1e-6,
    )
    .unwrap();
    let mut gpu_gdn_out = vec![0.0f32; h_v * s_v];
    d_gdn_out.copy_to_host(&mut gpu_gdn_out, &stream).unwrap();
    stream.synchronize().unwrap();
    let gdn_err = rel_l2(&gpu_gdn_out, &cpu_gdn_out);
    println!("Group B GDN step rel L2: {gdn_err:.3e}");
    assert!(gdn_err < 1e-4);

    // --- Group C: IMRoPE + FP8 KV Append + DKQ=256 GQA Attention ---
    let n_head = 24usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let page_size = 16usize;
    let seq_len = 24usize;

    let mut q_host: Vec<f32> = (0..n_head * head_dim)
        .map(|i| 0.5 + 0.5 * ((i as f32) * 0.019).sin())
        .collect();
    let k_seq: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
        .map(|i| 0.4 + 0.4 * ((i as f32) * 0.013).cos())
        .collect();
    let v_seq: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
        .map(|i| 0.5 + 0.3 * ((i as f32) * 0.029).sin())
        .collect();

    // Exact FP32 CPU attention reference (with pre-rotated inputs tested separately too)
    let kq_scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut cpu_attn = vec![0.0f32; n_head * head_dim];
    for qh in 0..n_head {
        let kh = qh / (n_head / n_head_kv);
        let qv = &q_host[qh * head_dim..(qh + 1) * head_dim];
        let mut scores = vec![0.0f32; seq_len];
        let mut max_s = -1e30f32;
        for pos in 0..seq_len {
            let kv = &k_seq[(pos * n_head_kv + kh) * head_dim..(pos * n_head_kv + kh + 1) * head_dim];
            let s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
            scores[pos] = s;
            max_s = max_s.max(s);
        }
        let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for pos in 0..seq_len {
            let p = exps[pos] / sum_e;
            let vv = &v_seq[(pos * n_head_kv + kh) * head_dim..(pos * n_head_kv + kh + 1) * head_dim];
            for d in 0..head_dim {
                cpu_attn[qh * head_dim + d] += p * vv[d];
            }
        }
    }

    let d_q = DeviceBuffer::from_slice(&q_host, &stream).unwrap();
    let d_ks = DeviceBuffer::from_slice(&k_seq, &stream).unwrap();
    let d_vs = DeviceBuffer::from_slice(&v_seq, &stream).unwrap();
    let mut d_k_pages = DeviceBuffer::<u8>::alloc(4 * page_size * n_head_kv * head_dim).unwrap();
    let mut d_v_pages = DeviceBuffer::<u8>::alloc(4 * page_size * n_head_kv * head_dim).unwrap();
    let mut d_k_sc = DeviceBuffer::<f32>::alloc(4 * page_size * n_head_kv).unwrap();
    let mut d_v_sc = DeviceBuffer::<f32>::alloc(4 * page_size * n_head_kv).unwrap();
    let page_ids: Vec<i32> = (0..seq_len).map(|p| (p / page_size) as i32).collect();
    let page_offs: Vec<i32> = (0..seq_len).map(|p| (p % page_size) as i32).collect();
    let block_tbl = vec![0i32, 1];
    let d_pids = DeviceBuffer::from_slice(&page_ids, &stream).unwrap();
    let d_poffs = DeviceBuffer::from_slice(&page_offs, &stream).unwrap();
    let d_bt = DeviceBuffer::from_slice(&block_tbl, &stream).unwrap();
    let mut d_attn_out = DeviceBuffer::<f32>::alloc(n_head * head_dim).unwrap();

    k.kv_fp8_append(
        &stream,
        d_ks.as_ptr(),
        d_vs.as_ptr(),
        d_k_pages.as_mut_ptr(),
        d_v_pages.as_mut_ptr(),
        d_k_sc.as_mut_ptr(),
        d_v_sc.as_mut_ptr(),
        d_pids.as_ptr(),
        d_poffs.as_ptr(),
        n_head_kv as i32,
        head_dim as i32,
        page_size as i32,
        seq_len as i32,
    )
    .unwrap();

    k.attn_dkq256_fp8(
        &stream,
        d_q.as_ptr(),
        d_k_pages.as_ptr(),
        d_v_pages.as_ptr(),
        d_k_sc.as_ptr(),
        d_v_sc.as_ptr(),
        d_bt.as_ptr(),
        std::ptr::null(),
        seq_len as i32,
        page_size as i32,
        n_head as i32,
        n_head_kv as i32,
        head_dim as i32,
        kq_scale,
        (seq_len - 1) as i32,
        1,
        d_attn_out.as_mut_ptr(),
    )
    .unwrap();
    let mut gpu_attn = vec![0.0f32; n_head * head_dim];
    d_attn_out.copy_to_host(&mut gpu_attn, &stream).unwrap();
    stream.synchronize().unwrap();
    let attn_err = rel_l2(&gpu_attn, &cpu_attn);
    println!("Group C Paged FP8 E4M3 DKQ=256 Attn rel L2 vs F32: {attn_err:.3e}");
    assert!(attn_err < 2e-2, "FP8 attention error too large: {attn_err}");

    // Test IMRoPE parity
    let pos_host = vec![7i32];
    let mut cpu_rot = q_host.clone();
    for h in 0..n_head {
        for p in 0..32 {
            let theta = 7.0f32 * 10_000_000.0f32.powf(-2.0 * (p as f32) / 64.0);
            let (s, c) = theta.sin_cos();
            let base = h * head_dim;
            let x0 = cpu_rot[base + p];
            let x1 = cpu_rot[base + p + 32];
            cpu_rot[base + p] = x0 * c - x1 * s;
            cpu_rot[base + p + 32] = x0 * s + x1 * c;
        }
    }
    let d_pos = DeviceBuffer::from_slice(&pos_host, &stream).unwrap();
    let mut d_q_rot = DeviceBuffer::from_slice(&q_host, &stream).unwrap();
    k.imrope_neox(&stream, d_q_rot.as_mut_ptr(), d_pos.as_ptr(), n_head as i32, head_dim as i32, 64, 10_000_000.0, 1)
        .unwrap();
    d_q_rot.copy_to_host(&mut q_host, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&q_host, &cpu_rot) < 1e-5);

    // --- Group D: Real Shard 1 quantized GPU GEMV + MoE router ---
    let Some(model) = try_open_qwen_model() else {
        eprintln!("Skipping Group D real-shard GEMV checks (no model shards found)");
        return;
    };
    let pool = PinnedPool::default_ryzen7700();
    let _ = &pool;
    let quant_tensors: &[&str] = if model.tensor("blk.0.attn_gate.weight").is_some() {
        &[
            "blk.0.ffn_gate_inp.weight",    // BF16 [2560, 512]
            "blk.0.attn_gate.weight",       // Q4_K [2560, 6144]
            "blk.1.attn_qkv.weight",        // Q5_K [2560, 10240]
            "blk.0.ssm_out.weight",         // Q8_0 [6144, 2560]
            "blk.3.attn_q.weight",          // IQ4_XS [2560, 12288]
            "blk.0.ffn_down_exps.weight",   // IQ4_NL (slice 1st expert)
            "blk.0.ffn_gate_exps.weight",   // IQ3_XXS (slice 1st expert)
            "blk.1.ffn_gate_exps.weight",   // IQ2_S (slice 1st expert)
            "blk.1.ffn_down_exps.weight",   // Q2_0 (slice 1st expert)
            "blk.17.ffn_gate_exps.weight",  // IQ3_S (slice 1st expert)
        ]
    } else {
        // Qwen4-35B-A3B (`40` layers, fused `attn_qkv_gate.weight`)
        &[
            "blk.0.ffn_gate_inp.weight",
            "blk.0.attn_qkv_gate.weight",
            "blk.1.attn_qkv_gate.weight",
            "blk.0.ssm_out.weight",
            "blk.3.attn_q.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.1.ffn_gate_exps.weight",
            "blk.1.ffn_down_exps.weight",
            "blk.17.ffn_gate_exps.weight",
        ]
    };

    for tname in quant_tensors {
        let tref = model.req_tensor(tname).unwrap();
        let n_cols = tref.desc.ne0();
        let n_rows = tref.desc.ne1().min(64);
        let rb = tref.desc.quant.row_bytes(n_cols);
        let bytes = &tref.as_bytes()[..n_rows * rb];
        let x: Vec<f32> = (0..n_cols).map(|i| ((i as f32) * 0.017).cos()).collect();
        let mut cpu_y = vec![0.0f32; n_rows];
        for r in 0..n_rows {
            cpu_y[r] = vec_dot_f32_ref(tref.desc.quant, &bytes[r * rb..(r + 1) * rb], &x);
        }
        let d_w = DeviceBuffer::from_slice(bytes, &stream).unwrap();
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let mut d_y = DeviceBuffer::<f32>::alloc(n_rows).unwrap();
        k.gemm_quant(
            &stream,
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            tref.desc.quant,
            1,
        )
        .unwrap();
        let mut gpu_y = vec![0.0f32; n_rows];
        d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
        stream.synchronize().unwrap();
        let err = rel_l2(&gpu_y, &cpu_y);
        println!("  GPU GEMV {tname:30} ({:?}): rel_l2={err:.3e}", tref.desc.quant);
        assert!(err < 1e-4, "GPU GEMV mismatch on {tname} ({:?}): {err}", tref.desc.quant);
    }

    // Also test output.weight (subset 64 rows, Q6_K on Qwen3.8/Qwen4-35B-A3B)
    let out_t = model.req_tensor("output.weight").unwrap();
    let out_cols = out_t.desc.ne0();
    let out_qt = out_t.desc.quant;
    let rb = out_qt.row_bytes(out_cols);
    let bytes = &out_t.as_bytes()[..64 * rb];
    let x: Vec<f32> = (0..out_cols).map(|i| ((i as f32) * 0.031).sin()).collect();
    let cpu_y: Vec<f32> = (0..64)
        .map(|r| vec_dot_f32_ref(out_qt, &bytes[r * rb..(r + 1) * rb], &x))
        .collect();
    let d_w = DeviceBuffer::from_slice(bytes, &stream).unwrap();
    let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
    let mut d_y = DeviceBuffer::<f32>::alloc(64).unwrap();
    k.gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), 64, out_cols as i32, out_qt, 1)
        .unwrap();
    let mut gpu_y = vec![0.0f32; 64];
    d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&gpu_y, &cpu_y) < 1e-4);
}

#[test]
fn test_wave2_wmma_all_13_quants_and_mt_gemm() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();
    let model = try_open_qwen_model();

    // Prepare test cases across all 13 QuantTypes (F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, BF16, Q2_0),
    // preferring real tensors from the installed Qwen GGUF and synthesizing any quant types absent from the active quant mix.
    let mut cases: Vec<(String, QuantType, usize, usize, Vec<u8>)> = Vec::new();
    let mut seen_quants: Vec<QuantType> = Vec::new();
    if let Some(ref m) = model {
        let candidate_names: &[&str] = if m.tensor("blk.0.attn_gate.weight").is_some() {
            &[
                "blk.0.ffn_gate_inp.weight",
                "blk.0.attn_gate.weight",
                "blk.1.attn_qkv.weight",
                "output.weight",
                "blk.0.ssm_out.weight",
                "blk.3.attn_q.weight",
                "blk.0.ffn_down_exps.weight",
                "blk.0.ffn_gate_exps.weight",
                "blk.1.ffn_gate_exps.weight",
                "blk.1.ffn_down_exps.weight",
                "blk.17.ffn_gate_exps.weight",
            ]
        } else {
            &[
                "blk.0.ffn_gate_inp.weight",
                "blk.0.attn_qkv_gate.weight",
                "blk.1.attn_qkv_gate.weight",
                "output.weight",
                "blk.0.ssm_out.weight",
                "blk.3.attn_q.weight",
                "blk.0.ffn_down_exps.weight",
                "blk.0.ffn_gate_exps.weight",
                "blk.1.ffn_gate_exps.weight",
                "blk.1.ffn_down_exps.weight",
                "blk.17.ffn_gate_exps.weight",
                "blk.0.hc_attn_down.weight",
            ]
        };
        for &tname in candidate_names {
            if let Some(tr) = m.tensor(tname) {
                let qt = tr.desc.quant;
                if seen_quants.contains(&qt) {
                    continue;
                }
                let cols = tr.desc.ne0();
                let max_r = tr.desc.ne1().min(64);
                let rb = qt.row_bytes(cols);
                if tr.as_bytes().len() >= max_r * rb {
                    seen_quants.push(qt);
                    cases.push((tname.to_owned(), qt, max_r, cols, tr.as_bytes()[..max_r * rb].to_vec()));
                }
            }
        }
    }

    let required_quants = [
        QuantType::F32,
        QuantType::F16,
        QuantType::BF16,
        QuantType::Q8_0,
        QuantType::Q4_K,
        QuantType::Q5_K,
        QuantType::Q6_K,
        QuantType::IQ3_XXS,
        QuantType::IQ4_NL,
        QuantType::IQ3_S,
        QuantType::IQ2_S,
        QuantType::IQ4_XS,
        QuantType::Q2_0,
    ];
    for (idx, &qt) in required_quants.iter().enumerate() {
        if !seen_quants.contains(&qt) {
            let cols = 512usize;
            let bytes = synth_quant_matrix(qt, 64, cols, 1000 + idx as u64);
            seen_quants.push(qt);
            cases.push((format!("synthetic_{qt:?}"), qt, 64, cols, bytes));
        }
    }
    assert!(cases.len() >= 13);

    for (name, qt, n_rows, n_cols, w_bytes) in &cases {
        let rb = qt.row_bytes(*n_cols);
        let d_w = DeviceBuffer::from_slice(w_bytes, &stream).unwrap();

        for &nt in &[5usize, 11, 19, 55] {
            let x: Vec<f32> = (0..nt * n_cols)
                .map(|i| 0.3 * ((i as f32) * 0.021).sin() + 0.1 * ((i as f32) * 0.007).cos())
                .collect();
            let mut cpu_y = vec![0.0f32; nt * n_rows];
            for t in 0..nt {
                let xt = &x[t * n_cols..(t + 1) * n_cols];
                for r in 0..*n_rows {
                    cpu_y[t * n_rows + r] = vec_dot_f32_ref(*qt, &w_bytes[r * rb..(r + 1) * rb], xt);
                }
            }
            let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
            let mut d_y = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
            k.gemm_quant(
                &stream,
                d_w.as_ptr(),
                d_x.as_ptr(),
                d_y.as_mut_ptr(),
                *n_rows as i32,
                *n_cols as i32,
                *qt,
                nt as u32,
            )
            .unwrap();
            let mut gpu_y = vec![0.0f32; nt * n_rows];
            d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
            stream.synchronize().unwrap();
            let err = rel_l2(&gpu_y, &cpu_y);
            let tol = if nt <= 16 { 1e-4 } else { 8e-3 };
            assert!(
                err < tol,
                "GEMM mismatch on {name} ({qt:?}) nt={nt}: rel_l2={err:.3e} >= {tol}"
            );
        }
        println!("  13-quant MT + WMMA verified: {name:30} ({qt:?})");
    }

    // Explicit 64x64 WMMA test at nt=64 (verifies N_SUB=2 path)
    let (bm_qt, full_rows, n_cols, bm_bytes): (QuantType, usize, usize, Vec<u8>) =
        if let Some(ref m) = model {
            let tr = m
                .tensor("blk.0.attn_gate.weight")
                .or_else(|| m.tensor("blk.0.attn_qkv_gate.weight"))
                .expect("blk.0.attn_gate or blk.0.attn_qkv_gate");
            let cols = tr.desc.ne0();
            let rows = tr.desc.ne1();
            let rb = tr.desc.quant.row_bytes(cols);
            (tr.desc.quant, rows, cols, tr.as_bytes()[..rows * rb].to_vec())
        } else {
            (QuantType::Q4_K, 4096, 2048, synth_quant_matrix(QuantType::Q4_K, 4096, 2048, 4242))
        };
    let n_rows = full_rows.min(2048);
    let nt = 64usize;
    let rb = bm_qt.row_bytes(n_cols);
    let w_bytes = &bm_bytes[..n_rows * rb];
    let x: Vec<f32> = (0..nt * n_cols).map(|i| ((i as f32) * 0.011).sin()).collect();
    let d_w = DeviceBuffer::from_slice(w_bytes, &stream).unwrap();
    let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
    let mut d_y_wmma = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
    let mut d_y_ref = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
    k.gemm_quant_simt(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y_ref.as_mut_ptr(), n_rows as i32, n_cols as i32, bm_qt, nt as u32).unwrap();
    k.gemm_quant_wmma(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y_wmma.as_mut_ptr(), n_rows as i32, n_cols as i32, bm_qt, nt as u32).unwrap();
    stream.synchronize().unwrap();

    let mut y_ref = vec![0.0f32; nt * n_rows];
    let mut y_wmma = vec![0.0f32; nt * n_rows];
    d_y_ref.copy_to_host(&mut y_ref, &stream).unwrap();
    d_y_wmma.copy_to_host(&mut y_wmma, &stream).unwrap();
    stream.synchronize().unwrap();
    let err64 = rel_l2(&y_wmma, &y_ref);
    assert!(err64 < 6e-3, "WMMA 64x64 rel_l2={err64}");

    // Benchmark SIMT vs WMMA on 128 tokens x [full_rows, n_cols]
    let nt_b = 128usize;
    let d_xb = DeviceBuffer::from_slice(&vec![0.1f32; nt_b * n_cols], &stream).unwrap();
    let mut d_yb = DeviceBuffer::<f32>::alloc(nt_b * full_rows).unwrap();
    let d_wb = DeviceBuffer::from_slice(&bm_bytes[..full_rows * rb], &stream).unwrap();
    k.gemm_quant(&stream, d_wb.as_ptr(), d_xb.as_ptr(), d_yb.as_mut_ptr(), full_rows as i32, n_cols as i32, bm_qt, nt_b as u32).unwrap();
    stream.synchronize().unwrap();
    let t_w = Instant::now();
    for _ in 0..10 {
        k.gemm_quant(&stream, d_wb.as_ptr(), d_xb.as_ptr(), d_yb.as_mut_ptr(), full_rows as i32, n_cols as i32, bm_qt, nt_b as u32).unwrap();
    }
    stream.synchronize().unwrap();
    let wmma_ms = t_w.elapsed().as_secs_f64() * 100.0;
    let t_s = Instant::now();
    for _ in 0..3 {
        k.gemm_quant_simt(&stream, d_wb.as_ptr(), d_xb.as_ptr(), d_yb.as_mut_ptr(), full_rows as i32, n_cols as i32, bm_qt, nt_b as u32).unwrap();
    }
    stream.synchronize().unwrap();
    let simt_ms = t_s.elapsed().as_secs_f64() * 1000.0 / 3.0;
    println!("  WMMA 64x64 rel_l2={err64:.3e} | [{full_rows}x{n_cols} @ 128 tok, {bm_qt:?}]: WMMA={wmma_ms:.3} ms vs SIMT={simt_ms:.3} ms ({:.1}x faster)", simt_ms / wmma_ms);
    assert!(wmma_ms < simt_ms * 0.25);

    // Explicit 2-tile BN=128 WMMA parity check (`n_tokens = 195 > 128`, covers full + partial subtiles).
    let nt195 = 195usize;
    let x195: Vec<f32> = (0..nt195 * n_cols)
        .map(|i| 0.2 * ((i as f32) * 0.017).sin() - 0.1 * ((i as f32) * 0.009).cos())
        .collect();
    let d_x195 = DeviceBuffer::from_slice(&x195, &stream).unwrap();
    let mut d_y195_wmma = DeviceBuffer::<f32>::alloc(nt195 * n_rows).unwrap();
    let mut d_y195_ref = DeviceBuffer::<f32>::alloc(nt195 * n_rows).unwrap();
    k.gemm_quant_simt(
        &stream,
        d_w.as_ptr(),
        d_x195.as_ptr(),
        d_y195_ref.as_mut_ptr(),
        n_rows as i32,
        n_cols as i32,
        bm_qt,
        nt195 as u32,
    )
    .unwrap();
    k.gemm_quant(
        &stream,
        d_w.as_ptr(),
        d_x195.as_ptr(),
        d_y195_wmma.as_mut_ptr(),
        n_rows as i32,
        n_cols as i32,
        bm_qt,
        nt195 as u32,
    )
    .unwrap();
    let mut y195_ref = vec![0.0f32; nt195 * n_rows];
    let mut y195_wmma = vec![0.0f32; nt195 * n_rows];
    d_y195_ref.copy_to_host(&mut y195_ref, &stream).unwrap();
    d_y195_wmma.copy_to_host(&mut y195_wmma, &stream).unwrap();
    stream.synchronize().unwrap();
    let err195 = rel_l2(&y195_wmma, &y195_ref);
    println!("  WMMA 2-tile BN=128 (nt=195, {bm_qt:?}) rel_l2={err195:.3e}");
    assert!(err195 < 1.5e-2, "WMMA 2-tile BN=128 rel_l2={err195}");
}

#[test]
fn test_wave2_bucketed_moe_and_merged_q2_0() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();
    let model = try_open_qwen_model();

    // 1. Test bucketed split MoE on blk.0 with misses + hot bucket m >= 16 WMMA path!
    let (n_embd, n_ff, n_exp, g_qt, u_qt, d_qt, g_raw, u_raw, d_raw) = if let Some(ref m) = model {
        let g_exp = m.req_tensor("blk.0.ffn_gate_exps.weight").unwrap();
        let u_exp = m.req_tensor("blk.0.ffn_up_exps.weight").unwrap();
        let d_exp = m.req_tensor("blk.0.ffn_down_exps.weight").unwrap();
        let ne = g_exp.desc.ne0();
        let nf = g_exp.desc.ne1();
        let nx = g_exp.desc.dims.get(2).copied().unwrap_or(512) as usize;
        let gs = nf * g_exp.desc.quant.row_bytes(ne);
        let us = nf * u_exp.desc.quant.row_bytes(ne);
        let ds = ne * d_exp.desc.quant.row_bytes(nf);
        (
            ne,
            nf,
            nx,
            g_exp.desc.quant,
            u_exp.desc.quant,
            d_exp.desc.quant,
            g_exp.as_bytes()[..8 * gs].to_vec(),
            u_exp.as_bytes()[..8 * us].to_vec(),
            d_exp.as_bytes()[..8 * ds].to_vec(),
        )
    } else {
        let (ne, nf, nx) = (2048usize, 512usize, 256usize);
        (
            ne,
            nf,
            nx,
            QuantType::Q4_K,
            QuantType::Q4_K,
            QuantType::Q5_K,
            synth_quant_matrix(QuantType::Q4_K, 8 * nf, ne, 101),
            synth_quant_matrix(QuantType::Q4_K, 8 * nf, ne, 102),
            synth_quant_matrix(QuantType::Q5_K, 8 * ne, nf, 103),
        )
    };
    let top_k = if n_exp <= 256 { 8usize } else { 10usize };
    let n_res = 8usize; // upload 8 experts into compact GPU slots 0..7!
    let g_stride = n_ff * g_qt.row_bytes(n_embd);
    let u_stride = n_ff * u_qt.row_bytes(n_embd);
    let d_stride = n_embd * d_qt.row_bytes(n_ff);

    let d_w_g = DeviceBuffer::from_slice(&g_raw, &stream).unwrap();
    let d_w_u = DeviceBuffer::from_slice(&u_raw, &stream).unwrap();
    let d_w_d = DeviceBuffer::from_slice(&d_raw, &stream).unwrap();

    // Even 0..14 mapped to GPU slots 0..7, all others -1 (CPU misses!)
    let mut exp_to_slot = vec![-1i32; n_exp];
    for s in 0..n_res {
        exp_to_slot[s * 2] = s as i32;
    }
    let d_e2s = DeviceBuffer::from_slice(&exp_to_slot, &stream).unwrap();

    for &nt in &[5usize, 24] {
        let mut x = vec![0.0f32; nt * n_embd];
        let mut top_idx = vec![0i32; nt * top_k];
        let mut top_wts = vec![0.0f32; nt * top_k];
        for t in 0..nt {
            for d in 0..n_embd {
                x[t * n_embd + d] = 0.2 * (((t * 13 + d) as f32) * 0.017).sin();
            }
            for ki in 0..top_k {
                // Force expert 0 on ALL tokens (`m = nt`) so nt=24 hits WMMA >= 16 path, plus mix hits and misses!
                top_idx[t * top_k + ki] = if ki == 0 { 0 } else { ((t + ki * 2) % 20) as i32 };
                top_wts[t * top_k + ki] = 0.05 + 0.01 * (ki as f32);
            }
        }
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let d_ti = DeviceBuffer::from_slice(&top_idx, &stream).unwrap();
        let d_tw = DeviceBuffer::from_slice(&top_wts, &stream).unwrap();
        let mut d_hid_ref = DeviceBuffer::<f32>::alloc(nt * top_k * n_ff).unwrap();
        let mut d_hid_bkt = DeviceBuffer::<f32>::alloc(nt * top_k * n_ff).unwrap();
        let mut d_out_ref = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_out_bkt = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_out_tmp = DeviceBuffer::<f32>::alloc(nt * top_k * n_embd).unwrap();

        let mut d_act_slots = DeviceBuffer::<i32>::alloc(n_exp).unwrap();
        let mut d_bkt_offs = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
        let mut d_bkt_assigns = DeviceBuffer::<i32>::alloc(nt * top_k).unwrap();
        let mut d_n_act = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_miss = DeviceBuffer::<i32>::alloc(1).unwrap();

        d_out_ref.zero_async(&stream).unwrap();
        d_out_bkt.zero_async(&stream).unwrap();

        k.moe_gate_up_resident(
            &stream, d_w_g.as_ptr(), d_w_u.as_ptr(), d_e2s.as_ptr(), d_ti.as_ptr(), d_x.as_ptr(),
            d_hid_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
            g_qt, u_qt, nt as u32,
        ).unwrap();
        k.moe_down_resident_accum(
            &stream, d_w_d.as_ptr(), d_e2s.as_ptr(), d_ti.as_ptr(), d_tw.as_ptr(), d_hid_ref.as_ptr(),
            d_out_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
            d_qt, nt as u32,
        ).unwrap();

        let max_b = n_exp.min(nt * top_k) as u32;
        k.moe_build_buckets(
            &stream, d_ti.as_ptr(), d_e2s.as_ptr(), d_act_slots.as_mut_ptr(),
            d_bkt_offs.as_mut_ptr(), d_bkt_assigns.as_mut_ptr(), d_n_act.as_mut_ptr(),
            d_miss.as_mut_ptr(), (nt * top_k) as i32, n_exp as i32,
        ).unwrap();

        if nt >= 16 {
            k.moe_gate_up_bucketed(
                &stream, d_w_g.as_ptr(), g_stride, d_w_u.as_ptr(), u_stride,
                d_act_slots.as_ptr(), d_bkt_offs.as_ptr(), d_bkt_assigns.as_ptr(), d_n_act.as_ptr(),
                d_x.as_ptr(), d_hid_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
                g_qt, u_qt, max_b, 15,
            ).unwrap();
            k.moe_wmma_gate_up_bucketed(
                &stream, d_w_g.as_ptr(), g_stride, d_w_u.as_ptr(), u_stride,
                d_act_slots.as_ptr(), d_bkt_offs.as_ptr(), d_bkt_assigns.as_ptr(), d_n_act.as_ptr(),
                d_x.as_ptr(), d_hid_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
                g_qt, u_qt, max_b, 16, nt as u32,
            ).unwrap();
            k.moe_down_bucketed_atomic(
                &stream, d_w_d.as_ptr(), d_stride, d_act_slots.as_ptr(), d_bkt_offs.as_ptr(),
                d_bkt_assigns.as_ptr(), d_n_act.as_ptr(), d_tw.as_ptr(), d_hid_bkt.as_ptr(),
                d_out_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
                d_qt, max_b, 7,
            ).unwrap();
            k.moe_wmma_down_bucketed_atomic(
                &stream, d_w_d.as_ptr(), d_stride, d_act_slots.as_ptr(), d_bkt_offs.as_ptr(),
                d_bkt_assigns.as_ptr(), d_n_act.as_ptr(), d_tw.as_ptr(), d_hid_bkt.as_ptr(),
                d_out_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
                d_qt, max_b, 8, nt as u32,
            ).unwrap();
        } else {
            k.moe_gate_up_bucketed(
                &stream, d_w_g.as_ptr(), g_stride, d_w_u.as_ptr(), u_stride,
                d_act_slots.as_ptr(), d_bkt_offs.as_ptr(), d_bkt_assigns.as_ptr(), d_n_act.as_ptr(),
                d_x.as_ptr(), d_hid_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
                g_qt, u_qt, max_b, i32::MAX,
            ).unwrap();
            k.moe_down_bucketed_write(
                &stream, d_w_d.as_ptr(), d_stride, d_act_slots.as_ptr(), d_bkt_offs.as_ptr(),
                d_bkt_assigns.as_ptr(), d_n_act.as_ptr(), d_tw.as_ptr(), d_hid_bkt.as_ptr(),
                d_out_tmp.as_mut_ptr(), n_embd as i32, n_ff as i32, d_qt, max_b,
            ).unwrap();
            k.moe_reduce_topk(
                &stream, d_out_tmp.as_ptr(), d_ti.as_ptr(), d_e2s.as_ptr(),
                d_out_bkt.as_mut_ptr(), n_embd as i32, top_k as i32, nt as u32,
            ).unwrap();
        }

        let mut miss_h = [0i32; 1];
        let mut out_ref = vec![0.0f32; nt * n_embd];
        let mut out_bkt = vec![0.0f32; nt * n_embd];
        d_miss.copy_to_host(&mut miss_h, &stream).unwrap();
        d_out_ref.copy_to_host(&mut out_ref, &stream).unwrap();
        d_out_bkt.copy_to_host(&mut out_bkt, &stream).unwrap();
        stream.synchronize().unwrap();

        let expected_miss = top_idx.iter().filter(|&&e| exp_to_slot[e as usize] < 0).count() as i32;
        assert_eq!(miss_h[0], expected_miss);
        let err = rel_l2(&out_bkt, &out_ref);
        let uses_fp8_wmma = |qt| matches!(qt, QuantType::MXFP4 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K);
        let tol = if nt >= 16 {
            if uses_fp8_wmma(g_qt) || uses_fp8_wmma(d_qt) { 6.5e-2 } else { 6e-3 }
        } else {
            1e-4
        };
        println!("  Bucketed MoE nt={nt} miss={expected_miss} ({g_qt:?}/{d_qt:?}): rel_l2={err:.3e}");
        assert!(err < tol, "Bucketed MoE mismatch nt={nt}: {err}");
        if nt >= 16 && (uses_fp8_wmma(g_qt) || uses_fp8_wmma(d_qt)) {
            let cos = cosine_sim(&out_bkt, &out_ref);
            assert!(cos > 0.997, "Bucketed MoE FP8 WMMA cosine too low nt={nt}: {cos}");
        }
    }

    // 1b. Verify 64x64 multi-tile (m=72 > 64) + coalesced SIMT atomic (m=1..8) on blk.1 & blk.17
    for (idx, (label, g_name, u_name, d_name, fb_gq, fb_dq)) in [
        ("blk.1", "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight", QuantType::IQ2_S, QuantType::Q2_0),
        ("blk.17", "blk.17.ffn_gate_exps.weight", "blk.17.ffn_up_exps.weight", "blk.17.ffn_down_exps.weight", QuantType::IQ3_S, QuantType::IQ4_NL),
    ].iter().enumerate() {
        let (gq, uq, dq, gw, uw, dw) = if let Some(ref m) = model {
            let gt = m.req_tensor(g_name).unwrap();
            let ut = m.req_tensor(u_name).unwrap();
            let dt = m.req_tensor(d_name).unwrap();
            let gs = n_ff * gt.desc.quant.row_bytes(n_embd);
            let us = n_ff * ut.desc.quant.row_bytes(n_embd);
            let ds = n_embd * dt.desc.quant.row_bytes(n_ff);
            (
                gt.desc.quant,
                ut.desc.quant,
                dt.desc.quant,
                gt.as_bytes()[..n_res * gs].to_vec(),
                ut.as_bytes()[..n_res * us].to_vec(),
                dt.as_bytes()[..n_res * ds].to_vec(),
            )
        } else {
            (
                *fb_gq,
                *fb_gq,
                *fb_dq,
                synth_quant_matrix(*fb_gq, n_res * n_ff, n_embd, 200 + idx as u64 * 3),
                synth_quant_matrix(*fb_gq, n_res * n_ff, n_embd, 201 + idx as u64 * 3),
                synth_quant_matrix(*fb_dq, n_res * n_embd, n_ff, 202 + idx as u64 * 3),
            )
        };
        let gs = n_ff * gq.row_bytes(n_embd);
        let us = n_ff * uq.row_bytes(n_embd);
        let ds = n_embd * dq.row_bytes(n_ff);
        let d_wg = DeviceBuffer::from_slice(&gw, &stream).unwrap();
        let d_wu = DeviceBuffer::from_slice(&uw, &stream).unwrap();
        let d_wd = DeviceBuffer::from_slice(&dw, &stream).unwrap();
        let nt_m = 72usize;
        let x: Vec<f32> = (0..nt_m * n_embd).map(|i| 0.2 * ((i as f32) * 0.013).sin()).collect();
        let mut ti = vec![0i32; nt_m * top_k];
        let mut tw = vec![0.0f32; nt_m * top_k];
        for t in 0..nt_m {
            for ki in 0..top_k {
                // slot 0 gets m=72 (>64), slot 1 gets m=4 (<=8), slot 2 gets m=1, slot 3 gets m=2
                ti[t * top_k + ki] = match (ki, t) {
                    (0, _) => 0,
                    (1, 0..=3) => 2,
                    (2, 0) => 4,
                    (3, 0..=1) => 6,
                    _ => 1, // miss
                };
                tw[t * top_k + ki] = 0.04 + 0.01 * (ki as f32);
            }
        }
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let d_ti = DeviceBuffer::from_slice(&ti, &stream).unwrap();
        let d_tw = DeviceBuffer::from_slice(&tw, &stream).unwrap();
        let mut d_hr = DeviceBuffer::<f32>::alloc(nt_m * top_k * n_ff).unwrap();
        let mut d_hb = DeviceBuffer::<f32>::alloc(nt_m * top_k * n_ff).unwrap();
        let mut d_or = DeviceBuffer::<f32>::alloc(nt_m * n_embd).unwrap();
        let mut d_ob = DeviceBuffer::<f32>::alloc(nt_m * n_embd).unwrap();
        let mut d_as = DeviceBuffer::<i32>::alloc(n_exp).unwrap();
        let mut d_bo = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
        let mut d_ba = DeviceBuffer::<i32>::alloc(nt_m * top_k).unwrap();
        let mut d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_mc = DeviceBuffer::<i32>::alloc(1).unwrap();
        d_or.zero_async(&stream).unwrap();
        d_ob.zero_async(&stream).unwrap();

        k.moe_gate_up_resident(&stream, d_wg.as_ptr(), d_wu.as_ptr(), d_e2s.as_ptr(), d_ti.as_ptr(), d_x.as_ptr(), d_hr.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, gq, uq, nt_m as u32).unwrap();
        k.moe_down_resident_accum(&stream, d_wd.as_ptr(), d_e2s.as_ptr(), d_ti.as_ptr(), d_tw.as_ptr(), d_hr.as_ptr(), d_or.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, dq, nt_m as u32).unwrap();

        let max_b = n_exp as u32;
        k.moe_build_buckets(&stream, d_ti.as_ptr(), d_e2s.as_ptr(), d_as.as_mut_ptr(), d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(), d_mc.as_mut_ptr(), (nt_m * top_k) as i32, n_exp as i32).unwrap();
        k.moe_gate_up_bucketed(&stream, d_wg.as_ptr(), gs, d_wu.as_ptr(), us, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_x.as_ptr(), d_hb.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, gq, uq, max_b, 8).unwrap();
        k.moe_wmma_gate_up_bucketed(&stream, d_wg.as_ptr(), gs, d_wu.as_ptr(), us, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_x.as_ptr(), d_hb.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, gq, uq, max_b, 9, nt_m as u32).unwrap();
        k.moe_down_bucketed_atomic(&stream, d_wd.as_ptr(), ds, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_tw.as_ptr(), d_hb.as_ptr(), d_ob.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, dq, max_b, 8).unwrap();
        k.moe_wmma_down_bucketed_atomic(&stream, d_wd.as_ptr(), ds, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_tw.as_ptr(), d_hb.as_ptr(), d_ob.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, dq, max_b, 9, nt_m as u32).unwrap();

        let mut o_ref = vec![0.0f32; nt_m * n_embd];
        let mut o_bkt = vec![0.0f32; nt_m * n_embd];
        d_or.copy_to_host(&mut o_ref, &stream).unwrap();
        d_ob.copy_to_host(&mut o_bkt, &stream).unwrap();
        stream.synchronize().unwrap();
        let e64 = rel_l2(&o_bkt, &o_ref);
        let uses_fp8_wmma = |qt| matches!(qt, QuantType::MXFP4 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K);
        let tol64 = if uses_fp8_wmma(gq) || uses_fp8_wmma(dq) { 6.5e-2 } else { 6e-3 };
        println!("  64x64 WMMA+SIMT MoE {label} ({gq:?}/{dq:?}, m=72,4,2,1): rel_l2={e64:.3e}");
        assert!(e64 < tol64, "64x64 MoE mismatch {label}: {e64}");
        if uses_fp8_wmma(gq) || uses_fp8_wmma(dq) {
            let cos = cosine_sim(&o_bkt, &o_ref);
            assert!(cos > 0.997, "64x64 MoE FP8 WMMA cosine too low {label}: {cos}");
        }
    }

    // 2. Test merged gate_up_proj stride (live mtp-q2_0.gguf if present, else synthetic Q2_0 merged experts)
    let (mtp_cols, mtp_ff, m_gu_bytes): (usize, usize, Vec<u8>) = if let Some(mtp_path) = discover_mtp_path() {
        let mtp = GgufModelSet::open(&[mtp_path]).expect("open mtp");
        let m_gu = mtp.req_tensor("mtp.layers.0.mlp.experts.gate_up_proj").unwrap();
        let cols = 2560usize;
        let ff = 640usize;
        let rb = QuantType::Q2_0.row_bytes(cols);
        let exp_bytes_gu = 2 * ff * rb;
        (cols, ff, m_gu.as_bytes()[..4 * exp_bytes_gu].to_vec())
    } else {
        let cols = 2048usize;
        let ff = 512usize;
        (cols, ff, synth_quant_matrix(QuantType::Q2_0, 4 * 2 * ff, cols, 2222))
    };
    let rb = QuantType::Q2_0.row_bytes(mtp_cols);
    let exp_bytes_gu = (2 * mtp_ff) * rb;
    let half_bytes = mtp_ff * rb;
    let d_gu = DeviceBuffer::from_slice(&m_gu_bytes[..4 * exp_bytes_gu], &stream).unwrap();
    let e2s = [0i32, 1, 2, 3];
    let d_e2s4 = DeviceBuffer::from_slice(&e2s, &stream).unwrap();
    let x_m: Vec<f32> = (0..mtp_cols).map(|i| ((i as f32) * 0.015).sin()).collect();
    let ti = [2i32];
    let d_xm = DeviceBuffer::from_slice(&x_m, &stream).unwrap();
    let d_tim = DeviceBuffer::from_slice(&ti, &stream).unwrap();
    let mut d_hidm = DeviceBuffer::<f32>::alloc(mtp_ff).unwrap();
    let mut d_as = DeviceBuffer::<i32>::alloc(4).unwrap();
    let mut d_bo = DeviceBuffer::<i32>::alloc(5).unwrap();
    let mut d_ba = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_mc = DeviceBuffer::<i32>::alloc(1).unwrap();
    k.moe_build_buckets(&stream, d_tim.as_ptr(), d_e2s4.as_ptr(), d_as.as_mut_ptr(), d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(), d_mc.as_mut_ptr(), 1, 4).unwrap();
    k.moe_gate_up_bucketed(
        &stream,
        d_gu.as_ptr(),
        exp_bytes_gu,
        unsafe { d_gu.as_ptr().add(half_bytes) },
        exp_bytes_gu,
        d_as.as_ptr(),
        d_bo.as_ptr(),
        d_ba.as_ptr(),
        d_na.as_ptr(),
        d_xm.as_ptr(),
        d_hidm.as_mut_ptr(),
        mtp_cols as i32,
        mtp_ff as i32,
        1,
        QuantType::Q2_0,
        QuantType::Q2_0,
        1,
        i32::MAX,
    ).unwrap();
    let mut gpu_hidm = vec![0.0f32; mtp_ff];
    d_hidm.copy_to_host(&mut gpu_hidm, &stream).unwrap();
    stream.synchronize().unwrap();
    let mut cpu_hidm = vec![0.0f32; mtp_ff];
    let exp2_raw = &m_gu_bytes[2 * exp_bytes_gu..3 * exp_bytes_gu];
    for r in 0..mtp_ff {
        let g = vec_dot_f32_ref(QuantType::Q2_0, &exp2_raw[r * rb..(r + 1) * rb], &x_m);
        let u = vec_dot_f32_ref(QuantType::Q2_0, &exp2_raw[(mtp_ff + r) * rb..(mtp_ff + r + 1) * rb], &x_m);
        cpu_hidm[r] = (g / (1.0 + (-g).exp())) * u;
    }
    let merr = rel_l2(&gpu_hidm, &cpu_hidm);
    println!("  Merged MTP gate_up_proj (Q2_0) parity rel_l2={merr:.3e}");
    assert!(merr < 1e-4);
}

#[test]
fn test_wave2_fusions_wave32_attn_and_snap_rollback() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();
    let model = try_open_qwen_model();

    // 1. Wave32 DKQ=256 FP8 Attention parity (seq_len=512, nt=5) vs reference FP32
    let nh = 24usize;
    let nh_kv = 2usize;
    let hd = 256usize;
    let ps = 16usize;
    let seq_len = 512usize;
    let nt = 5usize;
    let q_h: Vec<f32> = (0..nt * nh * hd).map(|i| 0.3 + 0.4 * ((i as f32) * 0.017).sin()).collect();
    let k_seq: Vec<f32> = (0..seq_len * nh_kv * hd).map(|i| 0.3 + 0.4 * ((i as f32) * 0.011).cos()).collect();
    let v_seq: Vec<f32> = (0..seq_len * nh_kv * hd).map(|i| 0.4 + 0.3 * ((i as f32) * 0.023).sin()).collect();
    let pids: Vec<i32> = (0..seq_len).map(|p| (p / ps) as i32).collect();
    let poffs: Vec<i32> = (0..seq_len).map(|p| (p % ps) as i32).collect();
    let bt: Vec<i32> = (0..seq_len / ps).map(|p| p as i32).collect();
    let d_q = DeviceBuffer::from_slice(&q_h, &stream).unwrap();
    let d_ks = DeviceBuffer::from_slice(&k_seq, &stream).unwrap();
    let d_vs = DeviceBuffer::from_slice(&v_seq, &stream).unwrap();
    let mut d_kp = DeviceBuffer::<u8>::alloc((seq_len / ps) * ps * nh_kv * hd).unwrap();
    let mut d_vp = DeviceBuffer::<u8>::alloc((seq_len / ps) * ps * nh_kv * hd).unwrap();
    let mut d_ksc = DeviceBuffer::<f32>::alloc((seq_len / ps) * ps * nh_kv).unwrap();
    let mut d_vsc = DeviceBuffer::<f32>::alloc((seq_len / ps) * ps * nh_kv).unwrap();
    let d_pi = DeviceBuffer::from_slice(&pids, &stream).unwrap();
    let d_po = DeviceBuffer::from_slice(&poffs, &stream).unwrap();
    let d_bt = DeviceBuffer::from_slice(&bt, &stream).unwrap();
    k.kv_fp8_append(&stream, d_ks.as_ptr(), d_vs.as_ptr(), d_kp.as_mut_ptr(), d_vp.as_mut_ptr(), d_ksc.as_mut_ptr(), d_vsc.as_mut_ptr(), d_pi.as_ptr(), d_po.as_ptr(), nh_kv as i32, hd as i32, ps as i32, seq_len as i32).unwrap();

    let mut d_o_w32 = DeviceBuffer::<f32>::alloc(nt * nh * hd).unwrap();
    k.attn_dkq256_fp8(&stream, d_q.as_ptr(), d_kp.as_ptr(), d_vp.as_ptr(), d_ksc.as_ptr(), d_vsc.as_ptr(), d_bt.as_ptr(), std::ptr::null(), seq_len as i32, ps as i32, nh as i32, nh_kv as i32, hd as i32, 1.0 / 16.0, (seq_len - nt) as i32, nt as u32, d_o_w32.as_mut_ptr()).unwrap();
    // Run legacy kernel directly via function handle to compare bit parity!
    let mut d_o_ref = DeviceBuffer::<f32>::alloc(nt * nh * hd).unwrap();
    {
        let sl_i = seq_len as i32;
        let ps_i = ps as i32;
        let nh_i = nh as i32;
        let nkv_i = nh_kv as i32;
        let hd_i = hd as i32;
        let kq_s = 1.0f32 / 16.0;
        let sp = (seq_len - nt) as i32;
        let null_u8: *const u8 = std::ptr::null();
        let qp = d_q.as_ptr();
        let kpp = d_kp.as_ptr();
        let vpp = d_vp.as_ptr();
        let ksp = d_ksc.as_ptr();
        let vsp = d_vsc.as_ptr();
        let btp = d_bt.as_ptr();
        let op = d_o_ref.as_mut_ptr();
        let mut args: [*mut libc::c_void; 15] = [
            &qp as *const _ as *mut _, &kpp as *const _ as *mut _, &vpp as *const _ as *mut _,
            &ksp as *const _ as *mut _, &vsp as *const _ as *mut _, &btp as *const _ as *mut _,
            &null_u8 as *const _ as *mut _, &sl_i as *const _ as *mut _, &ps_i as *const _ as *mut _,
            &nh_i as *const _ as *mut _, &nkv_i as *const _ as *mut _, &hd_i as *const _ as *mut _,
            &kq_s as *const _ as *mut _, &sp as *const _ as *mut _, &op as *const _ as *mut _,
        ];
        unsafe { k.attn_dkq256_fp8_f32.launch((nh as u32, nt as u32, 1), (hd as u32, 1, 1), 0, &stream, &mut args).unwrap(); }
    }
    let mut o_w32 = vec![0.0f32; nt * nh * hd];
    let mut o_ref = vec![0.0f32; nt * nh * hd];
    d_o_w32.copy_to_host(&mut o_w32, &stream).unwrap();
    d_o_ref.copy_to_host(&mut o_ref, &stream).unwrap();
    stream.synchronize().unwrap();
    let attn_err = rel_l2(&o_w32, &o_ref);
    println!("  Wave32 DKQ=256 Attn (seq=512, nt=5) rel_l2={attn_err:.3e}");
    assert!(attn_err < 1e-5);

    // GQA FlashAttention-2 WMMA parity (nh=24, nh_kv=2, hd=256, seq=256, nt=96)
    let p_seq = 256usize;
    let p_nt = 96usize;
    let p_q: Vec<f32> = (0..p_nt * nh * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
    let p_k: Vec<f32> = (0..p_seq * nh_kv * hd).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let p_v: Vec<f32> = (0..p_seq * nh_kv * hd).map(|i| ((i % 19) as f32 - 9.0) * 0.06).collect();
    let p_pids: Vec<i32> = (0..p_seq).map(|p| (p / ps) as i32).collect();
    let p_poffs: Vec<i32> = (0..p_seq).map(|p| (p % ps) as i32).collect();
    let p_bt: Vec<i32> = (0..p_seq / ps).map(|p| p as i32).collect();
    let dp_q = DeviceBuffer::from_slice(&p_q, &stream).unwrap();
    let dp_ks = DeviceBuffer::from_slice(&p_k, &stream).unwrap();
    let dp_vs = DeviceBuffer::from_slice(&p_v, &stream).unwrap();
    let mut dp_kp = DeviceBuffer::<u8>::alloc((p_seq / ps) * ps * nh_kv * hd).unwrap();
    let mut dp_vp = DeviceBuffer::<u8>::alloc((p_seq / ps) * ps * nh_kv * hd).unwrap();
    let mut dp_ksc = DeviceBuffer::<f32>::alloc((p_seq / ps) * ps * nh_kv).unwrap();
    let mut dp_vsc = DeviceBuffer::<f32>::alloc((p_seq / ps) * ps * nh_kv).unwrap();
    let dp_pi = DeviceBuffer::from_slice(&p_pids, &stream).unwrap();
    let dp_po = DeviceBuffer::from_slice(&p_poffs, &stream).unwrap();
    let dp_bt = DeviceBuffer::from_slice(&p_bt, &stream).unwrap();
    k.kv_fp8_append(&stream, dp_ks.as_ptr(), dp_vs.as_ptr(), dp_kp.as_mut_ptr(), dp_vp.as_mut_ptr(), dp_ksc.as_mut_ptr(), dp_vsc.as_mut_ptr(), dp_pi.as_ptr(), dp_po.as_ptr(), nh_kv as i32, hd as i32, ps as i32, p_seq as i32).unwrap();

    let mut dp_o_wmma = DeviceBuffer::<f32>::alloc(p_nt * nh * hd).unwrap();
    k.attn_dkq256_fp8(&stream, dp_q.as_ptr(), dp_kp.as_ptr(), dp_vp.as_ptr(), dp_ksc.as_ptr(), dp_vsc.as_ptr(), dp_bt.as_ptr(), std::ptr::null(), p_seq as i32, ps as i32, nh as i32, nh_kv as i32, hd as i32, 1.0 / 16.0, (p_seq - p_nt) as i32, p_nt as u32, dp_o_wmma.as_mut_ptr()).unwrap();
    let mut dp_o_w32 = DeviceBuffer::<f32>::alloc(p_nt * nh * hd).unwrap();
    {
        let sl_i = p_seq as i32;
        let ps_i = ps as i32;
        let nh_i = nh as i32;
        let nkv_i = nh_kv as i32;
        let hd_i = hd as i32;
        let kq_s = 1.0f32 / 16.0;
        let sp = (p_seq - p_nt) as i32;
        let null_u8: *const u8 = std::ptr::null();
        let qp = dp_q.as_ptr();
        let kpp = dp_kp.as_ptr();
        let vpp = dp_vp.as_ptr();
        let ksp = dp_ksc.as_ptr();
        let vsp = dp_vsc.as_ptr();
        let btp = dp_bt.as_ptr();
        let op = dp_o_w32.as_mut_ptr();
        let mut args: [*mut libc::c_void; 15] = [
            &qp as *const _ as *mut _, &kpp as *const _ as *mut _, &vpp as *const _ as *mut _,
            &ksp as *const _ as *mut _, &vsp as *const _ as *mut _, &btp as *const _ as *mut _,
            &null_u8 as *const _ as *mut _, &sl_i as *const _ as *mut _, &ps_i as *const _ as *mut _,
            &nh_i as *const _ as *mut _, &nkv_i as *const _ as *mut _, &hd_i as *const _ as *mut _,
            &kq_s as *const _ as *mut _, &sp as *const _ as *mut _, &op as *const _ as *mut _,
        ];
        unsafe { k.attn_dkq256_fp8_wave32.launch((nh as u32, p_nt as u32, 1), (128, 1, 1), 0, &stream, &mut args).unwrap(); }
    }
    let mut po_wmma = vec![0.0f32; p_nt * nh * hd];
    let mut po_w32 = vec![0.0f32; p_nt * nh * hd];
    dp_o_wmma.copy_to_host(&mut po_wmma, &stream).unwrap();
    dp_o_w32.copy_to_host(&mut po_w32, &stream).unwrap();
    stream.synchronize().unwrap();
    let wmma_attn_err = rel_l2(&po_wmma, &po_w32);
    println!("  GQA WMMA FA DKQ=256 (seq={p_seq}, nt={p_nt}) rel_l2={wmma_attn_err:.3e}");
    assert!(wmma_attn_err < 5e-3);

    // 2. Fused qkv_prep_rope_kv_fp8 vs split kernels
    let q_full: Vec<f32> = (0..nt * nh * 2 * hd).map(|i| 0.3 * ((i as f32) * 0.019).sin()).collect();
    let k_proj: Vec<f32> = (0..nt * nh_kv * hd).map(|i| 0.3 * ((i as f32) * 0.029).cos()).collect();
    let v_proj: Vec<f32> = (0..nt * nh_kv * hd).map(|i| 0.3 * ((i as f32) * 0.037).sin()).collect();
    let q_nw = vec![1.2f32; hd];
    let k_nw = vec![0.9f32; hd];
    let pos_v: Vec<i32> = (0..nt as i32).map(|i| 10 + i).collect();
    let p_ids: Vec<i32> = vec![0i32; nt];
    let p_offs: Vec<i32> = (0..nt as i32).collect();

    let d_qf = DeviceBuffer::from_slice(&q_full, &stream).unwrap();
    let d_kpj = DeviceBuffer::from_slice(&k_proj, &stream).unwrap();
    let d_vpj = DeviceBuffer::from_slice(&v_proj, &stream).unwrap();
    let d_qnw = DeviceBuffer::from_slice(&q_nw, &stream).unwrap();
    let d_knw = DeviceBuffer::from_slice(&k_nw, &stream).unwrap();
    let d_pos = DeviceBuffer::from_slice(&pos_v, &stream).unwrap();
    let d_pid = DeviceBuffer::from_slice(&p_ids, &stream).unwrap();
    let d_pof = DeviceBuffer::from_slice(&p_offs, &stream).unwrap();

    let mut d_q1 = DeviceBuffer::<f32>::alloc(nt * nh * hd).unwrap();
    let mut d_g1 = DeviceBuffer::<f32>::alloc(nt * nh * hd).unwrap();
    let mut d_k1 = DeviceBuffer::<f32>::alloc(nt * nh_kv * hd).unwrap();
    let mut d_kp1 = DeviceBuffer::<u8>::alloc(ps * nh_kv * hd).unwrap();
    let mut d_vp1 = DeviceBuffer::<u8>::alloc(ps * nh_kv * hd).unwrap();
    let mut d_ks1 = DeviceBuffer::<f32>::alloc(ps * nh_kv).unwrap();
    let mut d_vs1 = DeviceBuffer::<f32>::alloc(ps * nh_kv).unwrap();
    k.split_q_gate(&stream, d_qf.as_ptr(), d_q1.as_mut_ptr(), d_g1.as_mut_ptr(), nh as i32, hd as i32, nt as i32).unwrap();
    k.rmsnorm_grouped(&stream, d_q1.as_ptr(), d_qnw.as_ptr(), d_q1.as_mut_ptr(), (nt * nh) as u32, hd as i32, 1, 1e-6).unwrap();
    k.rmsnorm_grouped(&stream, d_kpj.as_ptr(), d_knw.as_ptr(), d_k1.as_mut_ptr(), (nt * nh_kv) as u32, hd as i32, 1, 1e-6).unwrap();
    k.imrope_neox(&stream, d_q1.as_mut_ptr(), d_pos.as_ptr(), nh as i32, hd as i32, 64, 10_000_000.0, nt as i32).unwrap();
    k.imrope_neox(&stream, d_k1.as_mut_ptr(), d_pos.as_ptr(), nh_kv as i32, hd as i32, 64, 10_000_000.0, nt as i32).unwrap();
    k.kv_fp8_append(&stream, d_k1.as_ptr(), d_vpj.as_ptr(), d_kp1.as_mut_ptr(), d_vp1.as_mut_ptr(), d_ks1.as_mut_ptr(), d_vs1.as_mut_ptr(), d_pid.as_ptr(), d_pof.as_ptr(), nh_kv as i32, hd as i32, ps as i32, nt as i32).unwrap();

    let mut d_q2 = DeviceBuffer::<f32>::alloc(nt * nh * hd).unwrap();
    let mut d_g2 = DeviceBuffer::<f32>::alloc(nt * nh * hd).unwrap();
    let mut d_kp2 = DeviceBuffer::<u8>::alloc(ps * nh_kv * hd).unwrap();
    let mut d_vp2 = DeviceBuffer::<u8>::alloc(ps * nh_kv * hd).unwrap();
    let mut d_ks2 = DeviceBuffer::<f32>::alloc(ps * nh_kv).unwrap();
    let mut d_vs2 = DeviceBuffer::<f32>::alloc(ps * nh_kv).unwrap();
    k.qkv_prep_rope_kv_fp8(&stream, d_qf.as_ptr(), d_kpj.as_ptr(), d_vpj.as_ptr(), d_qnw.as_ptr(), d_knw.as_ptr(), d_pos.as_ptr(), d_pid.as_ptr(), d_pof.as_ptr(), d_q2.as_mut_ptr(), d_g2.as_mut_ptr(), d_kp2.as_mut_ptr(), d_vp2.as_mut_ptr(), d_ks2.as_mut_ptr(), d_vs2.as_mut_ptr(), nh as i32, nh_kv as i32, hd as i32, 64, ps as i32, 10_000_000.0, 1e-6, nt as i32).unwrap();
    let mut q1 = vec![0.0f32; nt * nh * hd];
    let mut q2 = vec![0.0f32; nt * nh * hd];
    let mut kp1 = vec![0u8; nt * nh_kv * hd];
    let mut kp2 = vec![0u8; nt * nh_kv * hd];
    d_q1.copy_to_host(&mut q1, &stream).unwrap();
    d_q2.copy_to_host(&mut q2, &stream).unwrap();
    d_kp1.copy_to_host(&mut kp1, &stream).unwrap();
    d_kp2.copy_to_host(&mut kp2, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&q1, &q2) < 1e-5);
    assert_eq!(kp1, kp2);

    // 3. Fused hc_up_pregated_mt & shexp_gate_up_glu_mt on real weights (when Qwen shards present)
    if let Some(ref model) = model {
        let w_up = model.req_tensor("blk.0.hc_attn_up.weight").unwrap();
        let hc_lr = w_up.desc.ne0();
        let hc_out = w_up.desc.ne1();
        let hc = 4usize;
        let hc_ne = hc_out / hc;
        let d_wu = DeviceBuffer::from_slice(w_up.as_bytes(), &stream).unwrap();
        let lo_h: Vec<f32> = (0..nt * hc_lr).map(|i| ((i as f32) * 0.023).sin()).collect();
        let xn_h: Vec<f32> = (0..nt * hc_out).map(|i| ((i as f32) * 0.011).cos()).collect();
        let d_lo = DeviceBuffer::from_slice(&lo_h, &stream).unwrap();
        let d_xn = DeviceBuffer::from_slice(&xn_h, &stream).unwrap();
        let mut d_gate_u = DeviceBuffer::<f32>::alloc(nt * hc_out).unwrap();
        let mut d_cur_r = DeviceBuffer::<f32>::alloc(nt * hc_ne).unwrap();
        let mut d_cur_f = DeviceBuffer::<f32>::alloc(nt * hc_ne).unwrap();
        k.gemm_quant(&stream, d_wu.as_ptr(), d_lo.as_ptr(), d_gate_u.as_mut_ptr(), hc_out as i32, hc_lr as i32, w_up.desc.quant, nt as u32).unwrap();
        k.hc_pre_gated(&stream, d_xn.as_ptr(), d_gate_u.as_ptr(), d_cur_r.as_mut_ptr(), hc_ne as i32, hc as i32, nt as i32).unwrap();
        k.hc_up_pregated_mt(&stream, d_wu.as_ptr(), d_lo.as_ptr(), d_xn.as_ptr(), d_cur_f.as_mut_ptr(), hc_ne as i32, hc as i32, hc_lr as i32, w_up.desc.quant, nt as i32).unwrap();
        let mut cur_r = vec![0.0f32; nt * hc_ne];
        let mut cur_f = vec![0.0f32; nt * hc_ne];
        d_cur_r.copy_to_host(&mut cur_r, &stream).unwrap();
        d_cur_f.copy_to_host(&mut cur_f, &stream).unwrap();
        stream.synchronize().unwrap();
        let hce = rel_l2(&cur_f, &cur_r);
        println!("  Fused hc_up_pregated_mt ({:?} [{hc_lr}->{hc_out}]) rel_l2={hce:.3e}", w_up.desc.quant);
        assert!(hce < 1e-4);

        let sg = model.req_tensor("blk.0.ffn_gate_shexp.weight").unwrap();
        let su = model.req_tensor("blk.0.ffn_up_shexp.weight").unwrap();
        let sg_ne = sg.desc.ne0();
        let sg_ff = sg.desc.ne1();
        let d_sg = DeviceBuffer::from_slice(sg.as_bytes(), &stream).unwrap();
        let d_su = DeviceBuffer::from_slice(su.as_bytes(), &stream).unwrap();
        let cur_h: Vec<f32> = (0..nt * sg_ne).map(|i| 0.2 * ((i as f32) * 0.017).sin()).collect();
        let d_c = DeviceBuffer::from_slice(&cur_h, &stream).unwrap();
        let mut d_g_r = DeviceBuffer::<f32>::alloc(nt * sg_ff).unwrap();
        let mut d_u_r = DeviceBuffer::<f32>::alloc(nt * sg_ff).unwrap();
        let mut d_h_f = DeviceBuffer::<f32>::alloc(nt * sg_ff).unwrap();
        k.gemm_quant(&stream, d_sg.as_ptr(), d_c.as_ptr(), d_g_r.as_mut_ptr(), sg_ff as i32, sg_ne as i32, sg.desc.quant, nt as u32).unwrap();
        k.gemm_quant(&stream, d_su.as_ptr(), d_c.as_ptr(), d_u_r.as_mut_ptr(), sg_ff as i32, sg_ne as i32, su.desc.quant, nt as u32).unwrap();
        k.silu_glu(&stream, d_g_r.as_ptr(), d_u_r.as_ptr(), d_g_r.as_mut_ptr(), (nt * sg_ff) as i32).unwrap();
        k.shexp_gate_up_glu_mt(&stream, d_sg.as_ptr(), d_su.as_ptr(), d_c.as_ptr(), d_h_f.as_mut_ptr(), sg_ff as i32, sg_ne as i32, sg.desc.quant, su.desc.quant, nt as i32).unwrap();
        let mut hr = vec![0.0f32; nt * sg_ff];
        let mut hf = vec![0.0f32; nt * sg_ff];
        d_g_r.copy_to_host(&mut hr, &stream).unwrap();
        d_h_f.copy_to_host(&mut hf, &stream).unwrap();
        stream.synchronize().unwrap();
        let she = rel_l2(&hf, &hr);
        println!("  Fused shexp_gate_up_glu_mt ({:?} [{sg_ne}->{sg_ff}]) rel_l2={she:.3e}", sg.desc.quant);
        assert!(she < 1e-4);
    }

    // 4. Snapshot rollback parity on GDN + conv1d (`t=2` out of 5 == fresh 3-token run `[0,1,2]`)
    let s_v = 128usize;
    let h_k = 16usize;
    let h_v = 48usize;
    let conv_ch = 2 * h_k * s_v + h_v * s_v;
    let gdn_len = h_v * s_v * s_v;
    let conv_len = 3 * conv_ch;
    let init_conv: Vec<f32> = (0..conv_len).map(|i| 0.01 * ((i as f32) * 0.07).sin()).collect();
    let init_gdn: Vec<f32> = (0..gdn_len).map(|i| 0.01 * ((i as f32) * 0.03).cos()).collect();
    let qkv5: Vec<f32> = (0..5 * conv_ch).map(|i| 0.05 * ((i as f32) * 0.02).sin()).collect();
    let cw: Vec<f32> = (0..conv_ch * 4).map(|i| 0.2 * ((i as f32) * 0.05).cos()).collect();
    let ap5 = vec![0.15f32; 5 * h_v];
    let dtb = vec![0.1f32; h_v];
    let sa = vec![-0.4f32; h_v];
    let bp5 = vec![0.3f32; 5 * h_v];

    let d_qkv5 = DeviceBuffer::from_slice(&qkv5, &stream).unwrap();
    let d_cw = DeviceBuffer::from_slice(&cw, &stream).unwrap();
    let d_ap5 = DeviceBuffer::from_slice(&ap5, &stream).unwrap();
    let d_dtb = DeviceBuffer::from_slice(&dtb, &stream).unwrap();
    let d_sa = DeviceBuffer::from_slice(&sa, &stream).unwrap();
    let d_bp5 = DeviceBuffer::from_slice(&bp5, &stream).unwrap();

    // Run 5 tokens with snapshot buffer (`4` snapshot slots for t = 0,1,2,3)
    let mut d_cs5 = DeviceBuffer::from_slice(&init_conv, &stream).unwrap();
    let mut d_gs5 = DeviceBuffer::from_slice(&init_gdn, &stream).unwrap();
    let mut d_co5 = DeviceBuffer::<f32>::alloc(5 * conv_ch).unwrap();
    let mut d_go5 = DeviceBuffer::<f32>::alloc(5 * h_v * s_v).unwrap();
    let mut d_snap_c = DeviceBuffer::<f32>::alloc(4 * conv_len).unwrap();
    let mut d_snap_g = DeviceBuffer::<f32>::alloc(4 * gdn_len).unwrap();

    k.ssm_conv1d_silu_with_snap(&stream, d_cs5.as_mut_ptr(), d_qkv5.as_ptr(), d_cw.as_ptr(), d_co5.as_mut_ptr(), conv_ch as i32, 4, 5, d_snap_c.as_mut_ptr(), conv_len, 0).unwrap();
    k.gdn_step_with_snap(&stream, d_co5.as_ptr(), d_ap5.as_ptr(), d_dtb.as_ptr(), d_sa.as_ptr(), d_bp5.as_ptr(), d_gs5.as_mut_ptr(), d_go5.as_mut_ptr(), s_v as i32, h_k as i32, h_v as i32, 5, 1e-6, d_snap_g.as_mut_ptr(), gdn_len, 0).unwrap();

    // Run only 3 tokens (`[0,1,2]`) from same initial state
    let mut d_cs3 = DeviceBuffer::from_slice(&init_conv, &stream).unwrap();
    let mut d_gs3 = DeviceBuffer::from_slice(&init_gdn, &stream).unwrap();
    k.ssm_conv1d_silu(&stream, d_cs3.as_mut_ptr(), d_qkv5.as_ptr(), d_cw.as_ptr(), d_co5.as_mut_ptr(), conv_ch as i32, 4, 3).unwrap();
    k.gdn_step(&stream, d_co5.as_ptr(), d_ap5.as_ptr(), d_dtb.as_ptr(), d_sa.as_ptr(), d_bp5.as_ptr(), d_gs3.as_mut_ptr(), d_go5.as_mut_ptr(), s_v as i32, h_k as i32, h_v as i32, 3, 1e-6).unwrap();

    let mut snap_c2 = vec![0.0f32; conv_len];
    let mut ref_c3 = vec![0.0f32; conv_len];
    let mut snap_g2 = vec![0.0f32; gdn_len];
    let mut ref_g3 = vec![0.0f32; gdn_len];
    d_snap_c.copy_slice_to_host(2 * conv_len, &mut snap_c2, &stream).unwrap();
    d_cs3.copy_to_host(&mut ref_c3, &stream).unwrap();
    d_snap_g.copy_slice_to_host(2 * gdn_len, &mut snap_g2, &stream).unwrap();
    d_gs3.copy_to_host(&mut ref_g3, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&snap_c2, &ref_c3) < 1e-7);
    assert!(rel_l2(&snap_g2, &ref_g3) < 1e-7);
    println!("  GDN + Conv1d snapshot rollback exact parity at t=2 verified!");

    // 5. argmax_mapped_prob parity
    let map_ids: Vec<i32> = (0..1024).map(|i| i * 7 + 3).collect();
    let mut logits = vec![-2.0f32; 2 * 1024];
    logits[123] = 5.0;
    logits[1024 + 777] = 10.0;
    let d_log = DeviceBuffer::from_slice(&logits, &stream).unwrap();
    let d_map = DeviceBuffer::from_slice(&map_ids, &stream).unwrap();
    let mut d_ids = DeviceBuffer::<i32>::alloc(2).unwrap();
    let mut d_probs = DeviceBuffer::<f32>::alloc(2).unwrap();
    k.argmax_mapped_prob(&stream, d_log.as_ptr(), d_map.as_ptr(), d_ids.as_mut_ptr(), d_probs.as_mut_ptr(), 1024, 2).unwrap();
    let mut got_ids = [0i32; 2];
    let mut got_probs = [0.0f32; 2];
    d_ids.copy_to_host(&mut got_ids, &stream).unwrap();
    d_probs.copy_to_host(&mut got_probs, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(got_ids, [123 * 7 + 3, 777 * 7 + 3]);
    let exp_p0 = 1.0f32 / (1.0 + 1023.0 * (-7.0f32).exp());
    assert!((got_probs[0] - exp_p0).abs() < 1e-4);

    // 6. Full-vocab null-map argmax_mapped_prob (`248320`, 1024-thread block) + moe_pack_d2h parity
    let mut full_logits = vec![-5.0f32; 248_320];
    full_logits[248_068] = 7.5;
    let d_full = DeviceBuffer::from_slice(&full_logits, &stream).unwrap();
    k.argmax_mapped_prob(
        &stream,
        d_full.as_ptr(),
        std::ptr::null(),
        d_ids.as_mut_ptr(),
        d_probs.as_mut_ptr(),
        248_320,
        1,
    )
    .unwrap();
    d_ids.copy_to_host(&mut got_ids, &stream).unwrap();
    d_probs.copy_to_host(&mut got_probs, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(got_ids[0], 248_068);
    assert!(got_probs[0] > 0.45 && got_probs[0] < 0.60);

    // 6b. 2-stage GPU topk_logits parity over full 248,320 vocab (`nt = 5, top_k = 40`)
    let nt_tk = 5usize;
    let k_tk = 40usize;
    let vocab_tk = 248_320usize;
    let mut tk_host = vec![-12.0f32; nt_tk * vocab_tk];
    for r in 0..nt_tk {
        for j in 0..60usize {
            // Deliberately place several winners on the same mod-256 lane (`base + j * 256`)!
            let idx = (17 + r * 131 + j * 256) % vocab_tk;
            tk_host[r * vocab_tk + idx] = 20.0 - (j as f32) * 0.25 + (r as f32) * 0.1;
        }
    }
    let d_tk_in = DeviceBuffer::from_slice(&tk_host, &stream).unwrap();
    let mut d_tk_ids = DeviceBuffer::<i32>::alloc(nt_tk * k_tk).unwrap();
    let mut d_tk_vals = DeviceBuffer::<f32>::alloc(nt_tk * k_tk).unwrap();
    k.topk_logits(
        &stream,
        d_tk_in.as_ptr(),
        d_tk_ids.as_mut_ptr(),
        d_tk_vals.as_mut_ptr(),
        vocab_tk as i32,
        k_tk as i32,
        nt_tk as u32,
    )
    .unwrap();
    let mut h_tk_ids = vec![0i32; nt_tk * k_tk];
    let mut h_tk_vals = vec![0.0f32; nt_tk * k_tk];
    d_tk_ids.copy_to_host(&mut h_tk_ids, &stream).unwrap();
    d_tk_vals.copy_to_host(&mut h_tk_vals, &stream).unwrap();
    stream.synchronize().unwrap();
    for r in 0..nt_tk {
        for j in 0..k_tk {
            let exp_idx = ((17 + r * 131 + j * 256) % vocab_tk) as i32;
            let exp_val = 20.0 - (j as f32) * 0.25 + (r as f32) * 0.1;
            assert_eq!(h_tk_ids[r * k_tk + j], exp_idx, "row {r} rank {j} id mismatch");
            assert!(
                (h_tk_vals[r * k_tk + j] - exp_val).abs() < 1e-6,
                "row {r} rank {j} val mismatch"
            );
        }
    }

    let d_pm = DeviceBuffer::from_slice(&[7i32], &stream).unwrap();
    let d_pi = DeviceBuffer::from_slice(&[11i32, 22, 33, 44], &stream).unwrap();
    let d_pw = DeviceBuffer::from_slice(&[0.25f32, 0.5, 0.75, -1.25], &stream).unwrap();
    let d_pc = DeviceBuffer::from_slice(&[1.5f32, -2.5, 3.25], &stream).unwrap();
    let mut d_out_pk = DeviceBuffer::<u32>::alloc(12).unwrap();
    k.moe_pack_d2h(
        &stream,
        d_pm.as_ptr(),
        d_pi.as_ptr(),
        d_pw.as_ptr(),
        d_pc.as_ptr(),
        d_out_pk.as_mut_ptr(),
        4,
        3,
    )
    .unwrap();
    let mut pk_h = [0u32; 12];
    d_out_pk.copy_to_host(&mut pk_h, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(pk_h[0], 7);
    assert_eq!(&pk_h[1..5], &[11, 22, 33, 44]);
    assert_eq!(f32::from_bits(pk_h[8]), -1.25f32);
    assert_eq!(f32::from_bits(pk_h[9]), 1.5f32);
    assert_eq!(f32::from_bits(pk_h[11]), 3.25f32);

    // Step 4E-1 parity: specialized 2-rows/warp GEMM, Split-K, hc_down_silu_inject_bf16, shared-LUT MoE & 512-expert topk
    // A. Specialized 2-rows/warp GEMM (n_rows=520 > 512, n_cols=2048..12288) across 6 quants x nt in [1, 4, 8]
    if let Some(ref full_model) = model {
        let tnames: &[&str] = if full_model.tensor("blk.0.attn_gate.weight").is_some() {
            &[
                "blk.0.attn_gate.weight",    // Q4_K
                "blk.1.attn_qkv.weight",     // Q5_K
                "output.weight",             // Q6_K
                "blk.0.ssm_out.weight",      // Q8_0
                "blk.3.attn_q.weight",       // IQ4_XS
                "blk.0.ffn_gate_inp.weight", // BF16 (512 rows -> tile 13x40=520 rows via repeat)
            ]
        } else {
            &[
                "blk.0.attn_qkv_gate.weight",
                "blk.1.attn_qkv_gate.weight",
                "output.weight",
                "blk.0.ssm_out.weight",
                "blk.3.attn_q.weight",
                "blk.0.ffn_gate_inp.weight",
            ]
        };
        for &tname in tnames {
            let tr = full_model.req_tensor(tname).unwrap();
            let qt = tr.desc.quant;
            let cols = tr.desc.ne0();
            let rb = qt.row_bytes(cols);
            let n_rows = 520usize;
            let avail_rows = tr.desc.ne1();
            let mut w_bytes = Vec::with_capacity(n_rows * rb);
            for r in 0..n_rows {
                let sr = r % avail_rows;
                w_bytes.extend_from_slice(&tr.as_bytes()[sr * rb..(sr + 1) * rb]);
            }
            let d_w = DeviceBuffer::from_slice(&w_bytes, &stream).unwrap();
            for &nt_s in &[1usize, 4, 8] {
                let x_s: Vec<f32> = (0..nt_s * cols)
                    .map(|i| 0.25 * ((i as f32) * 0.019).sin() - 0.1 * ((i as f32) * 0.007).cos())
                    .collect();
                let mut cpu_y = vec![0.0f32; nt_s * n_rows];
                for t in 0..nt_s {
                    let xt = &x_s[t * cols..(t + 1) * cols];
                    for r in 0..n_rows {
                        cpu_y[t * n_rows + r] = vec_dot_f32_ref(qt, &w_bytes[r * rb..(r + 1) * rb], xt);
                    }
                }
                let d_x = DeviceBuffer::from_slice(&x_s, &stream).unwrap();
                let mut d_y = DeviceBuffer::<f32>::alloc(nt_s * n_rows).unwrap();
                k.gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), n_rows as i32, cols as i32, qt, nt_s as u32).unwrap();
                let mut gpu_y = vec![0.0f32; nt_s * n_rows];
                d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
                stream.synchronize().unwrap();
                let err = rel_l2(&gpu_y, &cpu_y);
                println!("  2-rows/warp {qt:?} ({tname}) nt={nt_s}: rel_l2={err:.3e}");
                assert!(err < 2e-4, "2-rows/warp GEMM mismatch {qt:?} nt={nt_s}: {err}");
            }
        }

        // B. Specialized Split-K GEMM (n_rows=16 <= 512, n_cols >= 2048) for BF16 & Q8_0
        for &(tname, rows) in &[("blk.0.ffn_gate_inp.weight", 32usize), ("blk.0.ssm_out.weight", 32usize)] {
            let tr = full_model.req_tensor(tname).unwrap();
            let qt = tr.desc.quant;
            let cols = tr.desc.ne0();
            let rb = qt.row_bytes(cols);
            let w_slice = &tr.as_bytes()[..rows * rb];
            let d_w = DeviceBuffer::from_slice(w_slice, &stream).unwrap();
            for &nt_s in &[1usize, 5] {
                let x_s: Vec<f32> = (0..nt_s * cols).map(|i| 0.2 * ((i as f32) * 0.013).cos()).collect();
                let mut cpu_y = vec![0.0f32; nt_s * rows];
                for t in 0..nt_s {
                    for r in 0..rows {
                        cpu_y[t * rows + r] = vec_dot_f32_ref(qt, &w_slice[r * rb..(r + 1) * rb], &x_s[t * cols..(t + 1) * cols]);
                    }
                }
                let d_x = DeviceBuffer::from_slice(&x_s, &stream).unwrap();
                let mut d_y = DeviceBuffer::<f32>::alloc(nt_s * rows).unwrap();
                k.gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), rows as i32, cols as i32, qt, nt_s as u32).unwrap();
                let mut gpu_y = vec![0.0f32; nt_s * rows];
                d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
                stream.synchronize().unwrap();
                let err = rel_l2(&gpu_y, &cpu_y);
                println!("  Split-K {qt:?} nt={nt_s}: rel_l2={err:.3e}");
                assert!(err < 2e-4, "Split-K mismatch {qt:?} nt={nt_s}: {err}");
            }
        }
    }

    // C. Fused hc_down_silu_inject_bf16 (with & without inject, nt=1 and nt=4) vs gemm_quant_simt + silu_scale
    {
        let n_cols = 2048usize;
        let hc_lr = 16usize;
        let hc = 4usize;
        let w_down_b: Vec<u8> = (0..hc_lr * n_cols)
            .flat_map(|i| half::bf16::from_f32(0.15 * ((i as f32) * 0.011).sin()).to_le_bytes())
            .collect();
        let w_inj_b: Vec<u8> = (0..hc * n_cols)
            .flat_map(|i| half::bf16::from_f32(0.2 * ((i as f32) * 0.017).cos()).to_le_bytes())
            .collect();
        let d_wd = DeviceBuffer::from_slice(&w_down_b, &stream).unwrap();
        let d_wi = DeviceBuffer::from_slice(&w_inj_b, &stream).unwrap();
        for &nt_s in &[1usize, 4] {
            let xn_h: Vec<f32> = (0..nt_s * n_cols).map(|i| 0.3 * ((i as f32) * 0.029).sin()).collect();
            let d_xn = DeviceBuffer::from_slice(&xn_h, &stream).unwrap();
            let mut d_lo_ref = DeviceBuffer::<f32>::alloc(nt_s * hc_lr).unwrap();
            let mut d_inj_ref = DeviceBuffer::<f32>::alloc(nt_s * hc).unwrap();
            let mut d_lo_fused = DeviceBuffer::<f32>::alloc(nt_s * hc_lr).unwrap();
            let mut d_inj_fused = DeviceBuffer::<f32>::alloc(nt_s * hc).unwrap();
            let scale = 1.0f32 / (hc as f32);
            k.gemm_quant_simt(&stream, d_wd.as_ptr(), d_xn.as_ptr(), d_lo_ref.as_mut_ptr(), hc_lr as i32, n_cols as i32, QuantType::BF16, nt_s as u32).unwrap();
            k.silu_scale_inplace(&stream, d_lo_ref.as_mut_ptr(), scale, (nt_s * hc_lr) as i32).unwrap();
            k.gemm_quant_simt(&stream, d_wi.as_ptr(), d_xn.as_ptr(), d_inj_ref.as_mut_ptr(), hc as i32, n_cols as i32, QuantType::BF16, nt_s as u32).unwrap();

            k.hc_down_silu_inject_bf16(&stream, d_wd.as_ptr(), d_wi.as_ptr(), d_xn.as_ptr(), d_lo_fused.as_mut_ptr(), d_inj_fused.as_mut_ptr(), hc_lr as i32, hc as i32, n_cols as i32, scale, nt_s as i32).unwrap();
            let mut lo_ref = vec![0.0f32; nt_s * hc_lr];
            let mut lo_fused = vec![0.0f32; nt_s * hc_lr];
            let mut inj_ref = vec![0.0f32; nt_s * hc];
            let mut inj_fused = vec![0.0f32; nt_s * hc];
            d_lo_ref.copy_to_host(&mut lo_ref, &stream).unwrap();
            d_lo_fused.copy_to_host(&mut lo_fused, &stream).unwrap();
            d_inj_ref.copy_to_host(&mut inj_ref, &stream).unwrap();
            d_inj_fused.copy_to_host(&mut inj_fused, &stream).unwrap();

            k.hc_down_silu_inject_bf16(&stream, d_wd.as_ptr(), std::ptr::null(), d_xn.as_ptr(), d_lo_fused.as_mut_ptr(), std::ptr::null_mut(), hc_lr as i32, hc as i32, n_cols as i32, scale, nt_s as i32).unwrap();
            let mut lo_noinj = vec![0.0f32; nt_s * hc_lr];
            d_lo_fused.copy_to_host(&mut lo_noinj, &stream).unwrap();
            stream.synchronize().unwrap();
            assert!(rel_l2(&lo_fused, &lo_ref) < 1e-5);
            assert!(rel_l2(&inj_fused, &inj_ref) < 1e-5);
            assert!(rel_l2(&lo_noinj, &lo_ref) < 1e-5);
        }
    }

    // C2. Fused Q8_0 hc_down_silu_inject, hc_up_pregated_mt, and hc_up_pregated_wmma parity
    {
        let n_cols = 2048usize;
        let hc_lr = 256usize;
        let hc = 4usize;
        let n_embd = 512usize;
        let rb_down = QuantType::Q8_0.row_bytes(n_cols);
        let rb_up = QuantType::Q8_0.row_bytes(hc_lr);
        let need_bytes = ((hc_lr + hc) * rb_down).max(hc * n_embd * rb_up);
        let q8_owned: Vec<u8> = model
            .as_ref()
            .and_then(|m| m.tensor("blk.0.ssm_out.weight"))
            .filter(|t| t.desc.quant == QuantType::Q8_0 && t.as_bytes().len() >= need_bytes)
            .map(|t| t.as_bytes()[..need_bytes].to_vec())
            .unwrap_or_else(|| synth_quant_matrix(QuantType::Q8_0, hc_lr + hc, n_cols, 7777));
        let q8_bytes = q8_owned.as_slice();
        let d_wd = DeviceBuffer::from_slice(&q8_bytes[..hc_lr * rb_down], &stream).unwrap();
        let d_wi = DeviceBuffer::from_slice(&q8_bytes[hc_lr * rb_down..(hc_lr + hc) * rb_down], &stream).unwrap();
        let d_wu = DeviceBuffer::from_slice(&q8_bytes[..hc * n_embd * rb_up], &stream).unwrap();
        let scale = 1.0f32 / (hc as f32);

        for nt_s in [1usize, 5, 8] {
            let xn_h: Vec<f32> = (0..nt_s * n_cols).map(|i| 0.25 * ((i as f32) * 0.017).cos()).collect();
            let d_xn = DeviceBuffer::from_slice(&xn_h, &stream).unwrap();
            let mut d_lo_ref = DeviceBuffer::<f32>::alloc(nt_s * hc_lr).unwrap();
            let mut d_inj_ref = DeviceBuffer::<f32>::alloc(nt_s * hc).unwrap();
            let mut d_lo_fused = DeviceBuffer::<f32>::alloc(nt_s * hc_lr).unwrap();
            let mut d_inj_fused = DeviceBuffer::<f32>::alloc(nt_s * hc).unwrap();

            k.gemm_quant_simt(&stream, d_wd.as_ptr(), d_xn.as_ptr(), d_lo_ref.as_mut_ptr(), hc_lr as i32, n_cols as i32, QuantType::Q8_0, nt_s as u32).unwrap();
            k.silu_scale_inplace(&stream, d_lo_ref.as_mut_ptr(), scale, (nt_s * hc_lr) as i32).unwrap();
            k.gemm_quant_simt(&stream, d_wi.as_ptr(), d_xn.as_ptr(), d_inj_ref.as_mut_ptr(), hc as i32, n_cols as i32, QuantType::Q8_0, nt_s as u32).unwrap();
            k.hc_down_silu_inject(&stream, d_wd.as_ptr(), d_wi.as_ptr(), d_xn.as_ptr(), d_lo_fused.as_mut_ptr(), d_inj_fused.as_mut_ptr(), hc_lr as i32, hc as i32, n_cols as i32, QuantType::Q8_0, scale, nt_s as i32).unwrap();

            let mut d_gate_ref = DeviceBuffer::<f32>::alloc(nt_s * hc * n_embd).unwrap();
            let mut d_cur_ref = DeviceBuffer::<f32>::alloc(nt_s * n_embd).unwrap();
            let mut d_cur_fused = DeviceBuffer::<f32>::alloc(nt_s * n_embd).unwrap();
            k.gemm_quant_simt(&stream, d_wu.as_ptr(), d_lo_ref.as_ptr(), d_gate_ref.as_mut_ptr(), (hc * n_embd) as i32, hc_lr as i32, QuantType::Q8_0, nt_s as u32).unwrap();
            k.hc_pre_gated(&stream, d_xn.as_ptr(), d_gate_ref.as_ptr(), d_cur_ref.as_mut_ptr(), n_embd as i32, hc as i32, nt_s as i32).unwrap();
            k.hc_up_pregated_mt(&stream, d_wu.as_ptr(), d_lo_ref.as_ptr(), d_xn.as_ptr(), d_cur_fused.as_mut_ptr(), n_embd as i32, hc as i32, hc_lr as i32, QuantType::Q8_0, nt_s as i32).unwrap();

            let mut lo_ref = vec![0.0f32; nt_s * hc_lr];
            let mut lo_fused = vec![0.0f32; nt_s * hc_lr];
            let mut inj_ref = vec![0.0f32; nt_s * hc];
            let mut inj_fused = vec![0.0f32; nt_s * hc];
            let mut cur_ref = vec![0.0f32; nt_s * n_embd];
            let mut cur_fused = vec![0.0f32; nt_s * n_embd];
            d_lo_ref.copy_to_host(&mut lo_ref, &stream).unwrap();
            d_lo_fused.copy_to_host(&mut lo_fused, &stream).unwrap();
            d_inj_ref.copy_to_host(&mut inj_ref, &stream).unwrap();
            d_inj_fused.copy_to_host(&mut inj_fused, &stream).unwrap();
            d_cur_ref.copy_to_host(&mut cur_ref, &stream).unwrap();
            d_cur_fused.copy_to_host(&mut cur_fused, &stream).unwrap();
            stream.synchronize().unwrap();
            assert!(rel_l2(&lo_fused, &lo_ref) < 1e-5, "Q8_0 hc_down lo mismatch nt={nt_s}");
            assert!(rel_l2(&inj_fused, &inj_ref) < 1e-5, "Q8_0 hc_down inj mismatch nt={nt_s}");
            assert!(rel_l2(&cur_fused, &cur_ref) < 1e-5, "Q8_0 hc_up_mt cur mismatch nt={nt_s}");
        }

        // Prefill WMMA hc_up_pregated_wmma Q8_0 (nt=72)
        let nt_w = 72usize;
        let xn_w: Vec<f32> = (0..nt_w * hc * n_embd).map(|i| 0.25 * ((i as f32) * 0.013).sin()).collect();
        let lo_w: Vec<f32> = (0..nt_w * hc_lr).map(|i| 0.2 * ((i as f32) * 0.023).cos()).collect();
        let d_xn_w = DeviceBuffer::from_slice(&xn_w, &stream).unwrap();
        let d_lo_w = DeviceBuffer::from_slice(&lo_w, &stream).unwrap();
        let mut d_gate_ref = DeviceBuffer::<f32>::alloc(nt_w * hc * n_embd).unwrap();
        let mut d_cur_ref = DeviceBuffer::<f32>::alloc(nt_w * n_embd).unwrap();
        let mut d_cur_wmma = DeviceBuffer::<f32>::alloc(nt_w * n_embd).unwrap();
        k.gemm_quant_simt(&stream, d_wu.as_ptr(), d_lo_w.as_ptr(), d_gate_ref.as_mut_ptr(), (hc * n_embd) as i32, hc_lr as i32, QuantType::Q8_0, nt_w as u32).unwrap();
        k.hc_pre_gated(&stream, d_xn_w.as_ptr(), d_gate_ref.as_ptr(), d_cur_ref.as_mut_ptr(), n_embd as i32, hc as i32, nt_w as i32).unwrap();
        k.hc_up_pregated_wmma(&stream, d_wu.as_ptr(), d_lo_w.as_ptr(), d_xn_w.as_ptr(), d_cur_wmma.as_mut_ptr(), n_embd as i32, hc_lr as i32, QuantType::Q8_0, nt_w as i32).unwrap();
        let mut cur_ref = vec![0.0f32; nt_w * n_embd];
        let mut cur_wmma = vec![0.0f32; nt_w * n_embd];
        d_cur_ref.copy_to_host(&mut cur_ref, &stream).unwrap();
        d_cur_wmma.copy_to_host(&mut cur_wmma, &stream).unwrap();
        stream.synchronize().unwrap();
        let err_wmma = rel_l2(&cur_wmma, &cur_ref);
        println!("  Fused Q8_0 hc_down_silu_inject + hc_up_mt + hc_up_wmma(nt=72) rel_l2={err_wmma:.3e}");
        assert!(err_wmma < 2e-3, "Q8_0 hc_up_wmma mismatch: {err_wmma}");
    }

    // D. Specialized __shared__ LUT MoE gate_up & down_write across blk.0, blk.1, blk.17
    if let Some(ref full_model) = model {
        for layer_idx in [0usize, 1, 17] {
            let g_t = full_model.req_tensor(&format!("blk.{layer_idx}.ffn_gate_exps.weight")).unwrap();
            let u_t = full_model.req_tensor(&format!("blk.{layer_idx}.ffn_up_exps.weight")).unwrap();
            let d_t = full_model.req_tensor(&format!("blk.{layer_idx}.ffn_down_exps.weight")).unwrap();
            let n_embd = g_t.desc.ne0();
            let n_ff = g_t.desc.ne1();
            let n_exp = g_t.desc.dims.get(2).copied().unwrap_or(512) as usize;
            let top_k = 4usize;
            let n_res = 4usize;
            let gs = n_ff * g_t.desc.quant.row_bytes(n_embd);
            let us = n_ff * u_t.desc.quant.row_bytes(n_embd);
            let ds = n_embd * d_t.desc.quant.row_bytes(n_ff);
            let d_wg = DeviceBuffer::from_slice(&g_t.as_bytes()[..n_res * gs], &stream).unwrap();
            let d_wu = DeviceBuffer::from_slice(&u_t.as_bytes()[..n_res * us], &stream).unwrap();
            let d_wd = DeviceBuffer::from_slice(&d_t.as_bytes()[..n_res * ds], &stream).unwrap();
            let mut e2s = vec![-1i32; n_exp];
            for s in 0..n_res {
                e2s[s] = s as i32;
            }
            let d_e2s = DeviceBuffer::from_slice(&e2s, &stream).unwrap();
            let nt_m = 4usize;
            let x_m: Vec<f32> = (0..nt_m * n_embd).map(|i| 0.2 * ((i as f32) * 0.015).sin()).collect();
            // Mix of m=1, m=3, and m=2 buckets
            let top_idx = [
                0i32, 1, 2, 3,
                0, 1, 2, 3,
                0, 1, 9, 10,
                2, 9, 10, 11,
            ];
            let top_wts: Vec<f32> = (0..nt_m * top_k).map(|i| 0.1 + 0.02 * (i as f32)).collect();
            let d_xm = DeviceBuffer::from_slice(&x_m, &stream).unwrap();
            let d_tim = DeviceBuffer::from_slice(&top_idx, &stream).unwrap();
            let d_twm = DeviceBuffer::from_slice(&top_wts, &stream).unwrap();
            let mut d_hid_ref = DeviceBuffer::<f32>::alloc(nt_m * top_k * n_ff).unwrap();
            let mut d_hid_bkt = DeviceBuffer::<f32>::alloc(nt_m * top_k * n_ff).unwrap();
            let mut d_out_tmp = DeviceBuffer::<f32>::alloc(nt_m * top_k * n_embd).unwrap();
            let mut d_out_ref = DeviceBuffer::<f32>::alloc(nt_m * n_embd).unwrap();
            let mut d_out_bkt = DeviceBuffer::<f32>::alloc(nt_m * n_embd).unwrap();
            d_out_ref.zero_async(&stream).unwrap();
            d_out_bkt.zero_async(&stream).unwrap();
            let mut d_as = DeviceBuffer::<i32>::alloc(n_exp).unwrap();
            let mut d_bo = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
            let mut d_ba = DeviceBuffer::<i32>::alloc(nt_m * top_k).unwrap();
            let mut d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
            let mut d_mc = DeviceBuffer::<i32>::alloc(1).unwrap();

            k.moe_gate_up_resident(&stream, d_wg.as_ptr(), d_wu.as_ptr(), d_e2s.as_ptr(), d_tim.as_ptr(), d_xm.as_ptr(), d_hid_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, g_t.desc.quant, u_t.desc.quant, nt_m as u32).unwrap();
            k.moe_down_resident_accum(&stream, d_wd.as_ptr(), d_e2s.as_ptr(), d_tim.as_ptr(), d_twm.as_ptr(), d_hid_ref.as_ptr(), d_out_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, d_t.desc.quant, nt_m as u32).unwrap();

            k.moe_build_buckets(&stream, d_tim.as_ptr(), d_e2s.as_ptr(), d_as.as_mut_ptr(), d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(), d_mc.as_mut_ptr(), (nt_m * top_k) as i32, n_exp as i32).unwrap();
            k.moe_gate_up_bucketed(&stream, d_wg.as_ptr(), gs, d_wu.as_ptr(), us, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_xm.as_ptr(), d_hid_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, g_t.desc.quant, u_t.desc.quant, 4, i32::MAX).unwrap();
            k.moe_down_bucketed_write(&stream, d_wd.as_ptr(), ds, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_twm.as_ptr(), d_hid_bkt.as_ptr(), d_out_tmp.as_mut_ptr(), n_embd as i32, n_ff as i32, d_t.desc.quant, 4).unwrap();
            k.moe_reduce_topk(&stream, d_out_tmp.as_ptr(), d_tim.as_ptr(), d_e2s.as_ptr(), d_out_bkt.as_mut_ptr(), n_embd as i32, top_k as i32, nt_m as u32).unwrap();

            let mut out_ref = vec![0.0f32; nt_m * n_embd];
            let mut out_bkt = vec![0.0f32; nt_m * n_embd];
            d_out_ref.copy_to_host(&mut out_ref, &stream).unwrap();
            d_out_bkt.copy_to_host(&mut out_bkt, &stream).unwrap();
            stream.synchronize().unwrap();
            let err = rel_l2(&out_bkt, &out_ref);
            println!("  Shared-LUT MoE blk.{layer_idx} ({:?}/{:?}): rel_l2={err:.3e}", g_t.desc.quant, d_t.desc.quant);
            assert!(err < 1e-4, "Shared-LUT MoE mismatch blk.{layer_idx}: {err}");
        }
    }

    // E. 512-expert unrolled moe_topk_softmax_f32 fast path parity vs CPU sort+softmax
    {
        let nt_r = 5usize;
        let ne = 512usize;
        let tk = 10usize;
        let logits: Vec<f32> = (0..nt_r * ne)
            .map(|i| 3.0 * ((i as f32) * 0.037).sin() + 1.5 * ((i as f32) * 0.113).cos())
            .collect();
        let d_logits = DeviceBuffer::from_slice(&logits, &stream).unwrap();
        let mut d_ti = DeviceBuffer::<i32>::alloc(nt_r * tk).unwrap();
        let mut d_tw = DeviceBuffer::<f32>::alloc(nt_r * tk).unwrap();
        k.moe_topk_softmax(&stream, d_logits.as_ptr(), d_ti.as_mut_ptr(), d_tw.as_mut_ptr(), ne as i32, tk as i32, nt_r as u32).unwrap();
        let mut gpu_ti = vec![0i32; nt_r * tk];
        let mut gpu_tw = vec![0.0f32; nt_r * tk];
        d_ti.copy_to_host(&mut gpu_ti, &stream).unwrap();
        d_tw.copy_to_host(&mut gpu_tw, &stream).unwrap();
        stream.synchronize().unwrap();
        for t in 0..nt_r {
            let row = &logits[t * ne..(t + 1) * ne];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
            let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let cpu_idx: Vec<i32> = ranked[..tk].iter().map(|(i, _)| *i as i32).collect();
            let raw_wt: Vec<f32> = ranked[..tk].iter().map(|(_, p)| *p).collect();
            let wt_sum: f32 = raw_wt.iter().sum();
            let cpu_wt: Vec<f32> = raw_wt.iter().map(|&w| w / wt_sum).collect();
            assert_eq!(&gpu_ti[t * tk..(t + 1) * tk], cpu_idx.as_slice(), "topk idx mismatch t={t}");
            assert!(rel_l2(&gpu_tw[t * tk..(t + 1) * tk], &cpu_wt) < 1e-5, "topk wt mismatch t={t}");
        }
    }

    // F. Fused hc_post_combine_rmsnorm (bitwise parity vs separate kernels)
    {
        let nt_f = 5usize;
        let hc_f = 4usize;
        let ne_f = 2560usize;
        let res_h: Vec<f32> = (0..nt_f * hc_f * ne_f).map(|i| 0.3 * ((i as f32) * 0.017).sin()).collect();
        let blk_h: Vec<f32> = (0..nt_f * ne_f).map(|i| 0.4 * ((i as f32) * 0.023).cos()).collect();
        let inj_h: Vec<f32> = (0..nt_f * hc_f).map(|i| 0.5 * ((i as f32) * 0.13).sin()).collect();
        let nw_h: Vec<f32> = (0..hc_f * ne_f).map(|i| 0.8 + 0.2 * ((i as f32) * 0.011).sin()).collect();

        let d_res = DeviceBuffer::from_slice(&res_h, &stream).unwrap();
        let mut d_res_fused = DeviceBuffer::from_slice(&res_h, &stream).unwrap();
        let d_blk = DeviceBuffer::from_slice(&blk_h, &stream).unwrap();
        let d_inj = DeviceBuffer::from_slice(&inj_h, &stream).unwrap();
        let d_nw = DeviceBuffer::from_slice(&nw_h, &stream).unwrap();
        let mut d_res_ref = DeviceBuffer::<f32>::alloc(res_h.len()).unwrap();
        let mut d_xn_ref = DeviceBuffer::<f32>::alloc(res_h.len()).unwrap();
        let mut d_xn_fused = DeviceBuffer::<f32>::alloc(res_h.len()).unwrap();

        k.hc_post_combine(&stream, d_res.as_ptr(), d_blk.as_ptr(), d_inj.as_ptr(), d_res_ref.as_mut_ptr(), ne_f as i32, hc_f as i32, nt_f as i32).unwrap();
        k.rmsnorm_grouped(&stream, d_res_ref.as_ptr(), d_nw.as_ptr(), d_xn_ref.as_mut_ptr(), (nt_f * hc_f) as u32, ne_f as i32, hc_f as i32, 1e-6).unwrap();
        k.hc_post_combine_rmsnorm(&stream, d_res_fused.as_ptr(), d_blk.as_ptr(), d_inj.as_ptr(), d_nw.as_ptr(), d_res_fused.as_mut_ptr(), d_xn_fused.as_mut_ptr(), ne_f as i32, hc_f as i32, nt_f as i32, 1e-6).unwrap();

        let mut rr = vec![0.0f32; res_h.len()];
        let mut rf = vec![0.0f32; res_h.len()];
        let mut xr = vec![0.0f32; res_h.len()];
        let mut xf = vec![0.0f32; res_h.len()];
        d_res_ref.copy_to_host(&mut rr, &stream).unwrap();
        d_res_fused.copy_to_host(&mut rf, &stream).unwrap();
        d_xn_ref.copy_to_host(&mut xr, &stream).unwrap();
        d_xn_fused.copy_to_host(&mut xf, &stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(rf, rr, "hc_post_combine_rmsnorm res mismatch");
        assert_eq!(xf, xr, "hc_post_combine_rmsnorm xn mismatch");
    }

    // G. Fused shexp_gate_up_glu_mt_with_gate + shexp_down_sigmoid_acc_mt (blk.0 + BF16 synthetic, nt=1 vs nt=5 bit-identical)
    {
        if let Some(ref full_model) = model {
            let wg_t = full_model.req_tensor("blk.0.ffn_gate_shexp.weight").unwrap();
            let wu_t = full_model.req_tensor("blk.0.ffn_up_shexp.weight").unwrap();
            let wd_t = full_model.req_tensor("blk.0.ffn_down_shexp.weight").unwrap();
            let gi_t = full_model.req_tensor("blk.0.ffn_gate_inp_shexp.weight").unwrap();
            let n_embd = wg_t.desc.ne0();
            let n_ff = wg_t.desc.ne1();
            let nt_s = 5usize;
            let x_s: Vec<f32> = (0..nt_s * n_embd).map(|i| 0.25 * ((i as f32) * 0.013).sin()).collect();
            let init_out: Vec<f32> = (0..nt_s * n_embd).map(|i| 0.05 * ((i as f32) * 0.019).cos()).collect();
            let d_wg = DeviceBuffer::from_slice(wg_t.as_bytes(), &stream).unwrap();
            let d_wu = DeviceBuffer::from_slice(wu_t.as_bytes(), &stream).unwrap();
            let d_wd = DeviceBuffer::from_slice(wd_t.as_bytes(), &stream).unwrap();
            let d_gi = DeviceBuffer::from_slice(gi_t.as_bytes(), &stream).unwrap();
            let d_x = DeviceBuffer::from_slice(&x_s, &stream).unwrap();

            let mut d_hid_ref = DeviceBuffer::<f32>::alloc(nt_s * n_ff).unwrap();
            let mut d_g_ref = DeviceBuffer::<f32>::alloc(nt_s).unwrap();
            let mut d_o_ref = DeviceBuffer::<f32>::alloc(nt_s * n_embd).unwrap();
            let mut d_moe_ref = DeviceBuffer::from_slice(&init_out, &stream).unwrap();
            k.shexp_gate_up_glu_mt(&stream, d_wg.as_ptr(), d_wu.as_ptr(), d_x.as_ptr(), d_hid_ref.as_mut_ptr(), n_ff as i32, n_embd as i32, wg_t.desc.quant, wu_t.desc.quant, nt_s as i32).unwrap();
            k.gemm_quant(&stream, d_gi.as_ptr(), d_x.as_ptr(), d_g_ref.as_mut_ptr(), 1, n_embd as i32, gi_t.desc.quant, nt_s as u32).unwrap();
            k.gemm_quant(&stream, d_wd.as_ptr(), d_hid_ref.as_ptr(), d_o_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, wd_t.desc.quant, nt_s as u32).unwrap();
            k.scale_sigmoid_mul_acc(&stream, d_o_ref.as_ptr(), d_g_ref.as_ptr(), d_moe_ref.as_mut_ptr(), n_embd as i32, nt_s as i32).unwrap();

            let mut d_hid_fused = DeviceBuffer::<f32>::alloc(nt_s * n_ff).unwrap();
            let mut d_g_fused = DeviceBuffer::<f32>::alloc(nt_s).unwrap();
            let mut d_moe_fused = DeviceBuffer::from_slice(&init_out, &stream).unwrap();
            k.shexp_gate_up_glu_mt_with_gate(&stream, d_wg.as_ptr(), d_wu.as_ptr(), d_x.as_ptr(), d_hid_fused.as_mut_ptr(), n_ff as i32, n_embd as i32, wg_t.desc.quant, wu_t.desc.quant, nt_s as i32, d_gi.as_ptr(), gi_t.desc.quant, d_g_fused.as_mut_ptr()).unwrap();
            k.shexp_down_sigmoid_acc_mt(&stream, d_wd.as_ptr(), d_hid_fused.as_ptr(), d_g_fused.as_ptr(), d_moe_fused.as_mut_ptr(), n_embd as i32, n_ff as i32, wd_t.desc.quant, nt_s as i32).unwrap();

            // Also run nt=1 slice to confirm exact bitwise identity with row 0 of nt=5
            let mut d_hid_1 = DeviceBuffer::<f32>::alloc(n_ff).unwrap();
            let mut d_g_1 = DeviceBuffer::<f32>::alloc(1).unwrap();
            let mut d_moe_1 = DeviceBuffer::from_slice(&init_out[..n_embd], &stream).unwrap();
            k.shexp_gate_up_glu_mt_with_gate(&stream, d_wg.as_ptr(), d_wu.as_ptr(), d_x.as_ptr(), d_hid_1.as_mut_ptr(), n_ff as i32, n_embd as i32, wg_t.desc.quant, wu_t.desc.quant, 1, d_gi.as_ptr(), gi_t.desc.quant, d_g_1.as_mut_ptr()).unwrap();
            k.shexp_down_sigmoid_acc_mt(&stream, d_wd.as_ptr(), d_hid_1.as_ptr(), d_g_1.as_ptr(), d_moe_1.as_mut_ptr(), n_embd as i32, n_ff as i32, wd_t.desc.quant, 1).unwrap();

            let mut moe_ref = vec![0.0f32; nt_s * n_embd];
            let mut moe_fused = vec![0.0f32; nt_s * n_embd];
            let mut moe_1 = vec![0.0f32; n_embd];
            d_moe_ref.copy_to_host(&mut moe_ref, &stream).unwrap();
            d_moe_fused.copy_to_host(&mut moe_fused, &stream).unwrap();
            d_moe_1.copy_to_host(&mut moe_1, &stream).unwrap();
            stream.synchronize().unwrap();
            let err = rel_l2(&moe_fused, &moe_ref);
            println!("  Fused shexp {:?} rel_l2={err:.3e}", wd_t.desc.quant);
            assert!(err < 1e-5, "Fused shexp mismatch: {err}");
            assert_eq!(&moe_fused[..n_embd], moe_1.as_slice(), "shexp nt=1 vs nt=5 bitwise parity mismatch");
        }

        // Also check BF16 & Q6_K variants of shexp_down_sigmoid_acc_mt
        let bf16_w: Vec<u8> = (0..64 * 256)
            .flat_map(|i| half::bf16::from_f32(0.1 * ((i as f32) * 0.017).sin()).to_le_bytes())
            .collect();
        let x256: Vec<f32> = (0..256).map(|i| 0.2 * ((i as f32) * 0.023).cos()).collect();
        let d_bw = DeviceBuffer::from_slice(&bf16_w, &stream).unwrap();
        let d_x256 = DeviceBuffer::from_slice(&x256, &stream).unwrap();
        let d_g256 = DeviceBuffer::from_slice(&[0.35f32], &stream).unwrap();
        let mut d_o256 = DeviceBuffer::<f32>::alloc(64).unwrap();
        d_o256.zero_async(&stream).unwrap();
        k.shexp_down_sigmoid_acc_mt(&stream, d_bw.as_ptr(), d_x256.as_ptr(), d_g256.as_ptr(), d_o256.as_mut_ptr(), 64, 256, QuantType::BF16, 1).unwrap();
        let mut gpu_bf = vec![0.0f32; 64];
        d_o256.copy_to_host(&mut gpu_bf, &stream).unwrap();
        stream.synchronize().unwrap();
        let sig = 1.0f32 / (1.0f32 + (-0.35f32).exp());
        let rb_bf = QuantType::BF16.row_bytes(256);
        let cpu_bf: Vec<f32> = (0..64).map(|r| vec_dot_f32_ref(QuantType::BF16, &bf16_w[r * rb_bf..(r + 1) * rb_bf], &x256) * sig).collect();
        assert!(rel_l2(&gpu_bf, &cpu_bf) < 1e-5, "shexp_down_sigmoid_acc_mt BF16 mismatch");
    }

    // H. Fused moe_topk_buckets_pack_f32 parity vs moe_topk_softmax + moe_build_buckets + moe_pack_meta_d2h (nt=5)
    {
        let n_experts = 512usize;
        let top_k = 10usize;
        let nt_m = 5usize;
        let topk_len = nt_m * top_k;
        let xfer_len = 1 + 2 * topk_len;

        let logits: Vec<f32> = (0..nt_m * n_experts)
            .map(|i| (((i * 37) % 193) as f32 - 96.0) * 0.05)
            .collect();
        let exp_to_slot: Vec<i32> = (0..n_experts)
            .map(|e| if e % 2 == 0 { (e / 2) as i32 } else { -1 })
            .collect();

        let d_logits = DeviceBuffer::from_slice(&logits, &stream).unwrap();
        let d_e2s = DeviceBuffer::from_slice(&exp_to_slot, &stream).unwrap();

        let mut d_idx_ref = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
        let mut d_wts_ref = DeviceBuffer::<f32>::alloc(topk_len).unwrap();
        let mut d_as_ref = DeviceBuffer::<i32>::alloc(n_experts).unwrap();
        let mut d_bo_ref = DeviceBuffer::<i32>::alloc(n_experts + 1).unwrap();
        let mut d_ba_ref = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
        let mut d_na_ref = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_dm_ref = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_xf_ref = DeviceBuffer::<u32>::alloc(xfer_len).unwrap();

        k.moe_topk_softmax(&stream, d_logits.as_ptr(), d_idx_ref.as_mut_ptr(), d_wts_ref.as_mut_ptr(), n_experts as i32, top_k as i32, nt_m as u32).unwrap();
        k.moe_build_buckets(&stream, d_idx_ref.as_ptr(), d_e2s.as_ptr(), d_as_ref.as_mut_ptr(), d_bo_ref.as_mut_ptr(), d_ba_ref.as_mut_ptr(), d_na_ref.as_mut_ptr(), d_dm_ref.as_mut_ptr(), topk_len as i32, n_experts as i32).unwrap();
        k.moe_pack_meta_d2h(&stream, d_dm_ref.as_ptr(), d_idx_ref.as_ptr(), d_wts_ref.as_ptr(), d_xf_ref.as_mut_ptr(), topk_len as i32).unwrap();

        let mut d_idx_f = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
        let mut d_wts_f = DeviceBuffer::<f32>::alloc(topk_len).unwrap();
        let mut d_as_f = DeviceBuffer::<i32>::alloc(n_experts).unwrap();
        let mut d_bo_f = DeviceBuffer::<i32>::alloc(n_experts + 1).unwrap();
        let mut d_ba_f = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
        let mut d_na_f = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_dm_f = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_xf_f = DeviceBuffer::<u32>::alloc(xfer_len).unwrap();

        k.moe_topk_buckets_pack(
            &stream,
            d_logits.as_ptr(),
            d_e2s.as_ptr(),
            d_idx_f.as_mut_ptr(),
            d_wts_f.as_mut_ptr(),
            d_as_f.as_mut_ptr(),
            d_bo_f.as_mut_ptr(),
            d_ba_f.as_mut_ptr(),
            d_na_f.as_mut_ptr(),
            d_dm_f.as_mut_ptr(),
            d_xf_f.as_mut_ptr(),
            n_experts as i32,
            top_k as i32,
            nt_m as i32,
        )
        .unwrap();

        let mut h_na_r = vec![0i32; 1];
        let mut h_na_f = vec![0i32; 1];
        let mut h_dm_r = vec![0i32; 1];
        let mut h_dm_f = vec![0i32; 1];
        let mut h_idx_r = vec![0i32; topk_len];
        let mut h_idx_f = vec![0i32; topk_len];
        let mut h_wts_r = vec![0.0f32; topk_len];
        let mut h_wts_f = vec![0.0f32; topk_len];
        let mut h_as_r = vec![0i32; n_experts];
        let mut h_as_f = vec![0i32; n_experts];
        let mut h_bo_r = vec![0i32; n_experts + 1];
        let mut h_bo_f = vec![0i32; n_experts + 1];
        let mut h_xf_r = vec![0u32; xfer_len];
        let mut h_xf_f = vec![0u32; xfer_len];
        d_na_ref.copy_to_host(&mut h_na_r, &stream).unwrap();
        d_na_f.copy_to_host(&mut h_na_f, &stream).unwrap();
        d_dm_ref.copy_to_host(&mut h_dm_r, &stream).unwrap();
        d_dm_f.copy_to_host(&mut h_dm_f, &stream).unwrap();
        d_idx_ref.copy_to_host(&mut h_idx_r, &stream).unwrap();
        d_idx_f.copy_to_host(&mut h_idx_f, &stream).unwrap();
        d_wts_ref.copy_to_host(&mut h_wts_r, &stream).unwrap();
        d_wts_f.copy_to_host(&mut h_wts_f, &stream).unwrap();
        d_as_ref.copy_to_host(&mut h_as_r, &stream).unwrap();
        d_as_f.copy_to_host(&mut h_as_f, &stream).unwrap();
        d_bo_ref.copy_to_host(&mut h_bo_r, &stream).unwrap();
        d_bo_f.copy_to_host(&mut h_bo_f, &stream).unwrap();
        d_xf_ref.copy_to_host(&mut h_xf_r, &stream).unwrap();
        d_xf_f.copy_to_host(&mut h_xf_f, &stream).unwrap();
        stream.synchronize().unwrap();

        let na = h_na_r[0] as usize;
        assert_eq!(h_na_f, h_na_r, "n_active mismatch");
        assert_eq!(h_dm_f, h_dm_r, "miss_count mismatch");
        assert_eq!(h_idx_f, h_idx_r, "top_idx mismatch");
        assert!(rel_l2(&h_wts_f, &h_wts_r) < 1e-6, "top_wts mismatch");
        assert_eq!(h_as_f[..na], h_as_r[..na], "active_slots mismatch");
        assert_eq!(h_bo_f[..=na], h_bo_r[..=na], "bucket_offsets mismatch");
        assert_eq!(h_xf_f[0], h_xf_r[0], "packed miss_count mismatch");
        assert_eq!(h_xf_f[1..1 + topk_len], h_xf_r[1..1 + topk_len], "packed top_idx mismatch");

        // Also verify nullable out_u32 mode (MTP path)
        k.moe_topk_buckets_pack(
            &stream,
            d_logits.as_ptr(),
            d_e2s.as_ptr(),
            d_idx_f.as_mut_ptr(),
            d_wts_f.as_mut_ptr(),
            d_as_f.as_mut_ptr(),
            d_bo_f.as_mut_ptr(),
            d_ba_f.as_mut_ptr(),
            d_na_f.as_mut_ptr(),
            d_dm_f.as_mut_ptr(),
            std::ptr::null_mut(),
            n_experts as i32,
            top_k as i32,
            nt_m as i32,
        )
        .unwrap();
        d_na_f.copy_to_host(&mut h_na_f, &stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(h_na_f, h_na_r, "nullable moe_topk_buckets_pack mismatch");

        // Verify direct UVA pinned-host out_u32 write + HipEvent sync + direct pinned-host k.add read
        let mut h_pinned = PinnedHostBuffer::<u32>::alloc(xfer_len).unwrap();
        let ev = airig_hip::HipEvent::new_disable_timing().unwrap();
        k.moe_topk_buckets_pack(
            &stream,
            d_logits.as_ptr(),
            d_e2s.as_ptr(),
            d_idx_f.as_mut_ptr(),
            d_wts_f.as_mut_ptr(),
            d_as_f.as_mut_ptr(),
            d_bo_f.as_mut_ptr(),
            d_ba_f.as_mut_ptr(),
            d_na_f.as_mut_ptr(),
            d_dm_f.as_mut_ptr(),
            h_pinned.as_mut_ptr(),
            n_experts as i32,
            top_k as i32,
            nt_m as i32,
        )
        .unwrap();
        ev.record(&stream).unwrap();
        ev.synchronize().unwrap();
        assert_eq!(h_pinned.as_slice(), h_xf_r.as_slice(), "direct UVA pinned out_u32 mismatch");

        let mut h_add_in = PinnedHostBuffer::<f32>::alloc(64).unwrap();
        for (i, v) in h_add_in.as_mut_slice().iter_mut().enumerate() {
            *v = (i as f32) * 0.5;
        }
        let d_add_base = DeviceBuffer::from_slice(&vec![2.0f32; 64], &stream).unwrap();
        let mut d_add_out = DeviceBuffer::<f32>::alloc(64).unwrap();
        k.add(&stream, d_add_base.as_ptr(), h_add_in.as_ptr(), d_add_out.as_mut_ptr(), 64).unwrap();
        let mut h_add_out = vec![0.0f32; 64];
        d_add_out.copy_to_host(&mut h_add_out, &stream).unwrap();
        stream.synchronize().unwrap();
        for (i, &v) in h_add_out.iter().enumerate() {
            assert!((v - (2.0 + (i as f32) * 0.5)).abs() < 1e-6);
        }

        // Verify scatter_add_rows_f32 with PinnedHostBuffer compact inputs -> DeviceBuffer
        let mut h_toks = PinnedHostBuffer::<i32>::alloc(2).unwrap();
        h_toks.as_mut_slice().copy_from_slice(&[3, 1]);
        let mut h_rows = PinnedHostBuffer::<f32>::alloc(2 * 64).unwrap();
        for i in 0..64 {
            h_rows.as_mut_slice()[i] = 10.0 + i as f32;
            h_rows.as_mut_slice()[64 + i] = -5.0 + i as f32;
        }
        let mut d_dst = DeviceBuffer::from_slice(&vec![1.0f32; 5 * 64], &stream).unwrap();
        k.scatter_add_rows(&stream, d_dst.as_mut_ptr(), h_rows.as_ptr(), h_toks.as_ptr(), 64, 2)
            .unwrap();
        let mut h_dst = vec![0.0f32; 5 * 64];
        d_dst.copy_to_host(&mut h_dst, &stream).unwrap();
        stream.synchronize().unwrap();
        for i in 0..64 {
            assert!((h_dst[1 * 64 + i] - (1.0 - 5.0 + i as f32)).abs() < 1e-6);
            assert!((h_dst[3 * 64 + i] - (1.0 + 10.0 + i as f32)).abs() < 1e-6);
            assert!((h_dst[0 * 64 + i] - 1.0).abs() < 1e-6);
        }
    }
}

fn cpu_swiglu_clamp(gate: f32, up: f32, limit: f32) -> f32 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    (g / (1.0 + (-g).exp())) * u
}

fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn make_iq2_xxs_matrix(
    rows: usize,
    cols: usize,
    seed: u64,
    uniform_positive_row: Option<usize>,
    down_scale: bool,
) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let rb = QuantType::IQ2_XXS.row_bytes(cols);
    let n_blk = cols / 256;
    let mut out = vec![0u8; rows * rb];
    // IEEE-754 f16 encodings:
    // - uniform_positive_row uses 0x2c00 (0.0625) so single test row reaches |dot| > 10 to trigger clamping,
    // - remaining gate/up rows use 0x2000..0x2600 (~0.008..0.023) so outputs stay O(1..4) under BF16 WMMA,
    // - down_proj uses 0x1400..0x1a00 (~0.001..0.004) for F32 / BF16 stability.
    let d_f16s: [u16; 4] = if down_scale {
        [0x1400, 0x1600, 0x1800, 0x1a00]
    } else {
        [0x2000, 0x2200, 0x2400, 0x2600]
    };
    for r in 0..rows {
        for b in 0..n_blk {
            let blk = &mut out[r * rb + b * 66..r * rb + (b + 1) * 66];
            let d_bits = if Some(r) == uniform_positive_row {
                0x2c00 // 0.0625 so controlled large dot stays in 10..20 range cleanly
            } else {
                d_f16s[(r + b + seed as usize) & 3]
            };
            blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            for ib32 in 0..8 {
                let aux = &mut blk[2 + ib32 * 8..10 + ib32 * 8];
                if Some(r) == uniform_positive_row {
                    // Grid idx 17 -> 0x080808082b080808 (+all-positive sign idx 0 = KSIGNS_IQ2XS[0]==0, nibble scale 0)
                    for l in 0..4 {
                        aux[l] = 17;
                    }
                    let aux1: u32 = if ib32 == 0 { 0x1000_0000 } else { 0 };
                    aux[4..8].copy_from_slice(&aux1.to_le_bytes());
                } else {
                    let mut st = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(((r * 97 + b * 31 + ib32) as u64).wrapping_mul(1442695040888963407));
                    for l in 0..4 {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                        aux[l] = ((st >> 24) & 0xff) as u8;
                    }
                    let s0 = ((r * 7 + ib32 * 13 + seed as usize) % 127) as u32 + 1;
                    let s1 = ((r * 11 + ib32 * 17 + seed as usize) % 127) as u32 + 1;
                    let s2 = ((r * 13 + ib32 * 19 + seed as usize) % 127) as u32 + 1;
                    let s3 = ((r * 17 + ib32 * 23 + seed as usize) % 127) as u32 + 1;
                    let sc = ((r + ib32) & 3) as u32;
                    let aux1 = (sc << 28) | (s0 & 127) | ((s1 & 127) << 7) | ((s2 & 127) << 14) | ((s3 & 127) << 21);
                    aux[4..8].copy_from_slice(&aux1.to_le_bytes());
                }
            }
        }
    }
    out
}

fn dequant_matrix_f32(qt: QuantType, data: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = qt.row_bytes(cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        airig_gguf::quant::dequantize_row(qt, &data[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    out
}

#[test]
fn test_iq2_xxs_and_clamped_swiglu_hip() {
    let ctx = HipContext::init(0).expect("init GPU 0");
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx.clone()).expect("load HSACO kernels");

    // 1. Standalone silu_glu_clamped (limit=10.0 vs limit=0.0)
    {
        let gate = [-18.0f32, -5.0, 0.0, 5.0, 12.0, 25.0, 9.5, 10.5];
        let up = [-20.0f32, -9.0, 3.0, 14.0, -10.5, 0.125, -12.0, 2.0];
        let n = gate.len();
        let d_g = DeviceBuffer::from_slice(&gate, &stream).unwrap();
        let d_u = DeviceBuffer::from_slice(&up, &stream).unwrap();
        let mut d_out = DeviceBuffer::<f32>::alloc(n).unwrap();
        for limit in [10.0f32, 0.0f32] {
            k.silu_glu_clamped(&stream, d_g.as_ptr(), d_u.as_ptr(), d_out.as_mut_ptr(), n as i32, limit)
                .unwrap();
            let mut h_out = vec![0.0f32; n];
            d_out.copy_to_host(&mut h_out, &stream).unwrap();
            stream.synchronize().unwrap();
            let mut max_err = 0.0f32;
            for i in 0..n {
                let ref_v = cpu_swiglu_clamp(gate[i], up[i], limit);
                max_err = max_err.max((h_out[i] - ref_v).abs());
            }
            println!("  silu_glu_clamped limit={limit}: max_abs_err={max_err:.3e}");
            assert!(max_err < 1e-5, "silu_glu_clamped mismatch (limit={limit}): {max_err}");
        }
    }

    // 2. Shared/MoE IQ2_XXS + swiglu_limit=10.0 (< 4 MiB VRAM total)
    let n_embd = 256usize;
    let n_ff = 256usize;
    let n_exp = 4usize;
    let top_k = 2usize;
    let limit = 10.0f32;

    // Row 0 on gate & row 1 on up are uniform-positive so x magnitude triggers gate > 10 and |up| > 10 clamping cleanly.
    let mut wg_all = Vec::new();
    let mut wu_all = Vec::new();
    let mut wd_all = Vec::new();
    let mut wg_f32_all = Vec::new();
    let mut wu_f32_all = Vec::new();
    let mut wd_f32_all = Vec::new();
    for e in 0..n_exp {
        let g = make_iq2_xxs_matrix(n_ff, n_embd, 100 + e as u64, Some(0), false);
        let u = make_iq2_xxs_matrix(n_ff, n_embd, 200 + e as u64, Some(1), false);
        let d = make_iq2_xxs_matrix(n_embd, n_ff, 300 + e as u64, None, true);
        wg_f32_all.push(dequant_matrix_f32(QuantType::IQ2_XXS, &g, n_ff, n_embd));
        wu_f32_all.push(dequant_matrix_f32(QuantType::IQ2_XXS, &u, n_ff, n_embd));
        wd_f32_all.push(dequant_matrix_f32(QuantType::IQ2_XXS, &d, n_embd, n_ff));
        wg_all.extend_from_slice(&g);
        wu_all.extend_from_slice(&u);
        wd_all.extend_from_slice(&d);
    }
    let g_stride = n_ff * QuantType::IQ2_XXS.row_bytes(n_embd);
    let u_stride = g_stride;
    let d_stride = n_embd * QuantType::IQ2_XXS.row_bytes(n_ff);

    let d_w_g = DeviceBuffer::from_slice(&wg_all, &stream).unwrap();
    let d_w_u = DeviceBuffer::from_slice(&wu_all, &stream).unwrap();
    let d_w_d = DeviceBuffer::from_slice(&wd_all, &stream).unwrap();
    let exp_to_slot: Vec<i32> = (0..n_exp as i32).collect();
    let d_e2s = DeviceBuffer::from_slice(&exp_to_slot, &stream).unwrap();

    // 2a. shexp_gate_up_glu_mt_clamped for nt = 1, 2, 5, 8 (uses expert 0 weights)
    for &nt in &[1usize, 2, 5, 8] {
        // Exact BF16 multiples (0.125 increments, magnitude 0.5..1.5)
        let x: Vec<f32> = (0..nt * n_embd)
            .map(|i| 0.5 + ((i % 9) as f32) * 0.125)
            .collect();
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let mut d_hid = DeviceBuffer::<f32>::alloc(nt * n_ff).unwrap();
        k.shexp_gate_up_glu_mt_clamped(
            &stream,
            d_w_g.as_ptr(),
            d_w_u.as_ptr(),
            d_x.as_ptr(),
            d_hid.as_mut_ptr(),
            n_ff as i32,
            n_embd as i32,
            QuantType::IQ2_XXS,
            QuantType::IQ2_XXS,
            nt as i32,
            limit,
        )
        .unwrap();
        let mut h_hid = vec![0.0f32; nt * n_ff];
        d_hid.copy_to_host(&mut h_hid, &stream).unwrap();
        stream.synchronize().unwrap();

        let mut max_err = 0.0f32;
        let mut saw_gate_clamp = false;
        let mut saw_up_clamp = false;
        for t in 0..nt {
            let xt = &x[t * n_embd..(t + 1) * n_embd];
            for r in 0..n_ff {
                let g_dot = f32_dot(&wg_f32_all[0][r * n_embd..(r + 1) * n_embd], xt);
                let u_dot = f32_dot(&wu_f32_all[0][r * n_embd..(r + 1) * n_embd], xt);
                if g_dot > limit {
                    saw_gate_clamp = true;
                }
                if u_dot.abs() > limit {
                    saw_up_clamp = true;
                }
                let ref_v = cpu_swiglu_clamp(g_dot, u_dot, limit);
                max_err = max_err.max((h_hid[t * n_ff + r] - ref_v).abs());
            }
        }
        assert!(saw_gate_clamp && saw_up_clamp, "test input did not trigger both clamps");
        println!("  shexp_gate_up_glu_mt_clamped nt={nt} IQ2_XXS limit={limit}: max_abs_err={max_err:.3e}");
        assert!(max_err < 1e-4, "shexp_gate_up_glu_mt_clamped mismatch nt={nt}: {max_err}");
    }

    // 2b. Resident vs Bucketed SIMT MoE (covers m=1 on exp0, m=2 on exp1, m=5 on exp2!)
    {
        let nt = 8usize;
        let x: Vec<f32> = (0..nt * n_embd)
            .map(|i| 0.5 + (((i * 7 + i / n_embd) % 9) as f32) * 0.125)
            .collect();
        // Token-to-expert assignments with top_k=2 (16 total):
        // exp 0 -> 1x (m=1); exp 1 -> 2x (m=2); exp 2 -> 5x (m=5); exp 3 -> 8x
        let top_idx: Vec<i32> = vec![
            0, 3,
            1, 3,
            1, 3,
            2, 3,
            2, 3,
            2, 3,
            2, 3,
            2, 3,
        ];
        let top_wts: Vec<f32> = (0..nt * top_k).map(|i| 0.25 + 0.125 * ((i % 4) as f32)).collect();
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let d_ti = DeviceBuffer::from_slice(&top_idx, &stream).unwrap();
        let d_tw = DeviceBuffer::from_slice(&top_wts, &stream).unwrap();
        let mut d_hid_res = DeviceBuffer::<f32>::alloc(nt * top_k * n_ff).unwrap();
        let mut d_hid_bkt = DeviceBuffer::<f32>::alloc(nt * top_k * n_ff).unwrap();
        let mut d_out_res = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_out_w = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_out_a = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_out_tmp = DeviceBuffer::<f32>::alloc(nt * top_k * n_embd).unwrap();
        let mut d_as = DeviceBuffer::<i32>::alloc(n_exp).unwrap();
        let mut d_bo = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
        let mut d_ba = DeviceBuffer::<i32>::alloc(nt * top_k).unwrap();
        let mut d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_miss = DeviceBuffer::<i32>::alloc(1).unwrap();

        d_out_res.zero_async(&stream).unwrap();
        d_out_w.zero_async(&stream).unwrap();
        d_out_a.zero_async(&stream).unwrap();

        k.moe_build_buckets(
            &stream, d_ti.as_ptr(), d_e2s.as_ptr(), d_as.as_mut_ptr(),
            d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(),
            d_miss.as_mut_ptr(), (nt * top_k) as i32, n_exp as i32,
        ).unwrap();

        k.moe_gate_up_resident_clamped(
            &stream, d_w_g.as_ptr(), d_w_u.as_ptr(), d_e2s.as_ptr(), d_ti.as_ptr(),
            d_x.as_ptr(), d_hid_res.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
            QuantType::IQ2_XXS, QuantType::IQ2_XXS, nt as u32, limit,
        ).unwrap();
        k.moe_gate_up_bucketed_clamped(
            &stream, d_w_g.as_ptr(), g_stride, d_w_u.as_ptr(), u_stride,
            d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(),
            d_x.as_ptr(), d_hid_bkt.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
            QuantType::IQ2_XXS, QuantType::IQ2_XXS, n_exp as u32, i32::MAX, limit,
        ).unwrap();

        k.moe_down_resident_accum(
            &stream, d_w_d.as_ptr(), d_e2s.as_ptr(), d_ti.as_ptr(), d_tw.as_ptr(),
            d_hid_res.as_ptr(), d_out_res.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32,
            QuantType::IQ2_XXS, nt as u32,
        ).unwrap();
        k.moe_down_bucketed_write(
            &stream, d_w_d.as_ptr(), d_stride, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(),
            d_na.as_ptr(), d_tw.as_ptr(), d_hid_bkt.as_ptr(), d_out_tmp.as_mut_ptr(),
            n_embd as i32, n_ff as i32, QuantType::IQ2_XXS, n_exp as u32,
        ).unwrap();
        k.moe_reduce_topk(
            &stream, d_out_tmp.as_ptr(), d_ti.as_ptr(), d_e2s.as_ptr(), d_out_w.as_mut_ptr(),
            n_embd as i32, top_k as i32, nt as u32,
        ).unwrap();
        k.moe_down_bucketed_atomic(
            &stream, d_w_d.as_ptr(), d_stride, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(),
            d_na.as_ptr(), d_tw.as_ptr(), d_hid_bkt.as_ptr(), d_out_a.as_mut_ptr(),
            n_embd as i32, n_ff as i32, top_k as i32, QuantType::IQ2_XXS, n_exp as u32, i32::MAX,
        ).unwrap();

        let mut h_hid_res = vec![0.0f32; nt * top_k * n_ff];
        let mut h_hid_bkt = vec![0.0f32; nt * top_k * n_ff];
        let mut h_out_res = vec![0.0f32; nt * n_embd];
        let mut h_out_w = vec![0.0f32; nt * n_embd];
        let mut h_out_a = vec![0.0f32; nt * n_embd];
        d_hid_res.copy_to_host(&mut h_hid_res, &stream).unwrap();
        d_hid_bkt.copy_to_host(&mut h_hid_bkt, &stream).unwrap();
        d_out_res.copy_to_host(&mut h_out_res, &stream).unwrap();
        d_out_w.copy_to_host(&mut h_out_w, &stream).unwrap();
        d_out_a.copy_to_host(&mut h_out_a, &stream).unwrap();
        stream.synchronize().unwrap();

        let mut cpu_hid = vec![0.0f32; nt * top_k * n_ff];
        let mut cpu_out = vec![0.0f32; nt * n_embd];
        for t in 0..nt {
            let xt = &x[t * n_embd..(t + 1) * n_embd];
            for ki in 0..top_k {
                let e = top_idx[t * top_k + ki] as usize;
                let wt = top_wts[t * top_k + ki];
                let h_slice = &mut cpu_hid[(t * top_k + ki) * n_ff..(t * top_k + ki + 1) * n_ff];
                for r in 0..n_ff {
                    let g_dot = f32_dot(&wg_f32_all[e][r * n_embd..(r + 1) * n_embd], xt);
                    let u_dot = f32_dot(&wu_f32_all[e][r * n_embd..(r + 1) * n_embd], xt);
                    h_slice[r] = cpu_swiglu_clamp(g_dot, u_dot, limit);
                }
                for r in 0..n_embd {
                    let d_dot = f32_dot(&wd_f32_all[e][r * n_ff..(r + 1) * n_ff], h_slice);
                    cpu_out[t * n_embd + r] += wt * d_dot;
                }
            }
        }
        let max_err_hr = h_hid_res.iter().zip(&cpu_hid).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_hb = h_hid_bkt.iter().zip(&cpu_hid).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_or = h_out_res.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_ow = h_out_w.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_oa = h_out_a.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rel_or = rel_l2(&h_out_res, &cpu_out);
        let rel_ow = rel_l2(&h_out_w, &cpu_out);
        let rel_oa = rel_l2(&h_out_a, &cpu_out);
        println!(
            "  MoE SIMT IQ2_XXS (m=1,2,5,8): hid_res={max_err_hr:.2e}, hid_bkt={max_err_hb:.2e}, out_res={max_err_or:.2e} (rel={rel_or:.2e}), out_w={max_err_ow:.2e} (rel={rel_ow:.2e}), out_a={max_err_oa:.2e} (rel={rel_oa:.2e})"
        );
        assert!(max_err_hr < 1e-4 && max_err_hb < 1e-4 && max_err_or < 1e-4 && max_err_ow < 1e-4 && max_err_oa < 1e-4);
        assert!(rel_or < 1e-5 && rel_ow < 1e-5 && rel_oa < 1e-5);
    }

    // 2c. WMMA gate_up + down (m=20 >= min_m=16, IQ2_XXS, limit=10.0)
    {
        let nt = 20usize;
        let tk = 1usize;
        // Exact BF16 inputs; row 0 hits gate > 10 with moderate up, row 1 hits up > 10 with moderate gate
        let x: Vec<f32> = (0..nt * n_embd)
            .map(|i| if (i % n_embd) < 32 { 0.5 } else { (((i * 3) % 5) as f32 - 2.0) * 0.125 })
            .collect();
        let top_idx = vec![0i32; nt];
        let top_wts = vec![1.0f32; nt];
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let d_ti = DeviceBuffer::from_slice(&top_idx, &stream).unwrap();
        let d_tw = DeviceBuffer::from_slice(&top_wts, &stream).unwrap();
        let mut d_hid = DeviceBuffer::<f32>::alloc(nt * n_ff).unwrap();
        let mut d_out = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_as = DeviceBuffer::<i32>::alloc(n_exp).unwrap();
        let mut d_bo = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
        let mut d_ba = DeviceBuffer::<i32>::alloc(nt).unwrap();
        let mut d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
        let mut d_miss = DeviceBuffer::<i32>::alloc(1).unwrap();
        d_out.zero_async(&stream).unwrap();

        k.moe_build_buckets(
            &stream, d_ti.as_ptr(), d_e2s.as_ptr(), d_as.as_mut_ptr(),
            d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(),
            d_miss.as_mut_ptr(), nt as i32, n_exp as i32,
        ).unwrap();
        k.moe_wmma_gate_up_bucketed_clamped(
            &stream, d_w_g.as_ptr(), g_stride, d_w_u.as_ptr(), u_stride,
            d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(),
            d_x.as_ptr(), d_hid.as_mut_ptr(), n_embd as i32, n_ff as i32, tk as i32,
            QuantType::IQ2_XXS, QuantType::IQ2_XXS, n_exp as u32, 16, nt as u32, limit,
        ).unwrap();
        k.moe_wmma_down_bucketed_atomic(
            &stream, d_w_d.as_ptr(), d_stride, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(),
            d_na.as_ptr(), d_tw.as_ptr(), d_hid.as_ptr(), d_out.as_mut_ptr(),
            n_embd as i32, n_ff as i32, tk as i32, QuantType::IQ2_XXS, n_exp as u32, 16, nt as u32,
        ).unwrap();

        let mut h_hid = vec![0.0f32; nt * n_ff];
        let mut h_out = vec![0.0f32; nt * n_embd];
        d_hid.copy_to_host(&mut h_hid, &stream).unwrap();
        d_out.copy_to_host(&mut h_out, &stream).unwrap();
        stream.synchronize().unwrap();

        let mut cpu_hid = vec![0.0f32; nt * n_ff];
        let mut cpu_out = vec![0.0f32; nt * n_embd];
        for t in 0..nt {
            let xt = &x[t * n_embd..(t + 1) * n_embd];
            for r in 0..n_ff {
                let g_dot = f32_dot(&wg_f32_all[0][r * n_embd..(r + 1) * n_embd], xt);
                let u_dot = f32_dot(&wu_f32_all[0][r * n_embd..(r + 1) * n_embd], xt);
                cpu_hid[t * n_ff + r] = cpu_swiglu_clamp(g_dot, u_dot, limit);
            }
            for r in 0..n_embd {
                cpu_out[t * n_embd + r] = f32_dot(&wd_f32_all[0][r * n_ff..(r + 1) * n_ff], &cpu_hid[t * n_ff..(t + 1) * n_ff]);
            }
        }
        let max_err_h = h_hid.iter().zip(&cpu_hid).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_err_o = h_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cos_h = cosine_sim(&h_hid, &cpu_hid);
        let cos_o = cosine_sim(&h_out, &cpu_out);
        let rel_h = rel_l2(&h_hid, &cpu_hid);
        let rel_o = rel_l2(&h_out, &cpu_out);
        println!(
            "  MoE WMMA IQ2_XXS (m=20): hid_err={max_err_h:.3e} rel={rel_h:.3e} cos={cos_h:.6} | out_err={max_err_o:.3e} rel={rel_o:.3e} cos={cos_o:.6}"
        );
        assert!(cos_h > 0.9999 && cos_o > 0.9999);
        assert!(rel_h < 6e-3 && rel_o < 6e-3);
        assert!(max_err_h < 5e-2 && max_err_o < 5e-2, "WMMA error too high: h={max_err_h}, o={max_err_o}");
    }

    let _ = ctx;
}

#[test]
fn test_glm5next_mhc_kda_mla_kpool_hip() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx.clone()).unwrap();

    let bf16_round = |x: f32| half::bf16::from_f32(x).to_f32();
    let bf16_bits = |x: f32| half::bf16::from_f32(x).to_bits();
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let fp8_round = |x: f32| -> (u8, f32) {
        // Pure-Rust exact IEEE-like FP8 E4M3 (max 448.0, bias 7) matching kernel `f32_to_fp8_e4m3`.
        let bits = x.to_bits();
        let sign = ((bits >> 31) & 1) as u8;
        let ax = x.abs().min(448.0);
        if ax < 2.0f32.powi(-9) {
            return (sign << 7, if sign != 0 { -0.0 } else { 0.0 });
        }
        let mut best_code = 0u8;
        let mut best_val = 0.0f32;
        let mut best_diff = f32::INFINITY;
        for q in 1u8..=126u8 {
            let e = ((q >> 3) & 0x0f) as i32;
            let m = (q & 0x07) as f32;
            let mag = if e == 0 {
                (m / 8.0) * 2.0f32.powi(-6)
            } else {
                (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
            };
            let diff = (mag - ax).abs();
            if diff < best_diff {
                best_diff = diff;
                best_code = (sign << 7) | q;
                best_val = if sign != 0 { -mag } else { mag };
            }
        }
        (best_code, best_val)
    };

    // 1. embed_gather on QuantType::Q4_K
    {
        let vocab = 32usize;
        let n_embd = 256usize;
        let row_bytes = QuantType::Q4_K.row_bytes(n_embd);
        let mut emb_raw = vec![0u8; vocab * row_bytes];
        for r in 0..vocab {
            let row = &mut emb_raw[r * row_bytes..(r + 1) * row_bytes];
            let d = half::f16::from_f32(0.03 + 0.002 * (r as f32)).to_bits().to_le_bytes();
            let dmin = half::f16::from_f32(0.01 + 0.001 * (r as f32)).to_bits().to_le_bytes();
            row[0..2].copy_from_slice(&d);
            row[2..4].copy_from_slice(&dmin);
            for i in 4..16 {
                row[i] = (((r * 17 + i * 31) % 63) + 1) as u8;
            }
            for i in 16..row_bytes {
                row[i] = ((r * 29 + i * 13) % 256) as u8;
            }
        }
        let ids = [3i32, 0, 17, 31, 5];
        let nt = ids.len();
        let mut cpu_emb = vec![0.0f32; nt * n_embd];
        for (ti, &id) in ids.iter().enumerate() {
            let src = &emb_raw[(id as usize) * row_bytes..(id as usize + 1) * row_bytes];
            airig_gguf::quant::dequantize_row(
                QuantType::Q4_K,
                src,
                &mut cpu_emb[ti * n_embd..(ti + 1) * n_embd],
            );
        }
        let d_emb = DeviceBuffer::from_slice(&emb_raw, &stream).unwrap();
        let d_ids = DeviceBuffer::from_slice(&ids, &stream).unwrap();
        let mut d_out = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        k.embed_gather(
            &stream,
            d_emb.as_ptr(),
            d_ids.as_ptr(),
            d_out.as_mut_ptr(),
            n_embd as i32,
            QuantType::Q4_K,
            nt as i32,
        )
        .unwrap();
        let mut h_out = vec![0.0f32; nt * n_embd];
        d_out.copy_to_host(&mut h_out, &stream).unwrap();
        stream.synchronize().unwrap();
        let max_err = h_out
            .iter()
            .zip(&cpu_emb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  GLM5 embed_gather Q4_K (nt={nt}): max_abs={max_err:.3e}");
        assert!(max_err < 1e-6, "embed_gather Q4_K max_abs={max_err}");
    }

    // 2. mHC Sinkhorn-20 + RMSNorm no-weight + post_combine + mhc_mean_4
    {
        let n_embd = 384usize; // multiple blocks (2 blocks)
        let nt = 5usize;
        let hc_eps = 1e-6f32;
        let eps = 1e-6f32;
        let sinkhorn_iters = 20i32;

        let x_hc: Vec<f32> = (0..nt * 4 * n_embd)
            .map(|i| ((i as f32) * 0.037).sin() * 0.7)
            .collect();
        let mixes: Vec<f32> = (0..nt * 24)
            .map(|i| ((i as f32) * 0.19).cos() * 0.8)
            .collect();
        let hc_scale = [0.25f32, 0.35, 0.45];
        let hc_base: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.13).sin() * 0.2).collect();

        let mut cpu_cur = vec![0.0f32; nt * n_embd];
        let mut cpu_post = vec![0.0f32; nt * 4];
        let mut cpu_comb = vec![0.0f32; nt * 16];
        let mut cpu_norm = vec![0.0f32; nt * n_embd];
        let mut cpu_hc = x_hc.clone();
        let mut cpu_mean = vec![0.0f32; nt * n_embd];

        for t in 0..nt {
            let mo = t * 24;
            let mut pre = [0.0f32; 4];
            for s in 0..4 {
                pre[s] = sigmoid(mixes[mo + s] * hc_scale[0] + hc_base[s]) + hc_eps;
                cpu_post[t * 4 + s] =
                    2.0 * sigmoid(mixes[mo + 4 + s] * hc_scale[1] + hc_base[4 + s]);
            }
            let mut c = [[0.0f32; 4]; 4];
            for src in 0..4 {
                let mut v = [0.0f32; 4];
                let mut mx = f32::NEG_INFINITY;
                for dst in 0..4 {
                    let idx = 8 + src * 4 + dst;
                    v[dst] = mixes[mo + idx] * hc_scale[2] + hc_base[idx];
                    mx = mx.max(v[dst]);
                }
                let mut sm = 0.0f32;
                for dst in 0..4 {
                    c[dst][src] = (v[dst] - mx).exp();
                    sm += c[dst][src];
                }
                for dst in 0..4 {
                    c[dst][src] = c[dst][src] / sm + hc_eps;
                }
            }
            for dst in 0..4 {
                let sm = hc_eps + (0..4).map(|src| c[dst][src]).sum::<f32>();
                for src in 0..4 {
                    c[dst][src] /= sm;
                }
            }
            for _it in 1..sinkhorn_iters {
                for src in 0..4 {
                    let sm = hc_eps + (0..4).map(|dst| c[dst][src]).sum::<f32>();
                    for dst in 0..4 {
                        c[dst][src] /= sm;
                    }
                }
                for dst in 0..4 {
                    let sm = hc_eps + (0..4).map(|src| c[dst][src]).sum::<f32>();
                    for src in 0..4 {
                        c[dst][src] /= sm;
                    }
                }
            }
            for src in 0..4 {
                for dst in 0..4 {
                    cpu_comb[t * 16 + src * 4 + dst] = c[dst][src];
                }
            }
            // Verify doubly stochastic within eps tolerance
            for r in 0..4 {
                let rsum: f32 = (0..4).map(|dst| cpu_comb[t * 16 + r * 4 + dst]).sum();
                let csum: f32 = (0..4).map(|src| cpu_comb[t * 16 + src * 4 + r]).sum();
                assert!((rsum - 1.0).abs() < 1e-3 && (csum - 1.0).abs() < 1e-3);
            }
            for d in 0..n_embd {
                let b = t * 4 * n_embd + d;
                cpu_cur[t * n_embd + d] = pre[0] * x_hc[b]
                    + pre[1] * x_hc[b + n_embd]
                    + pre[2] * x_hc[b + 2 * n_embd]
                    + pre[3] * x_hc[b + 3 * n_embd];
            }
            let ss: f32 = cpu_cur[t * n_embd..(t + 1) * n_embd]
                .iter()
                .map(|x| x * x)
                .sum();
            let inv = 1.0 / (ss / n_embd as f32 + eps).sqrt();
            for d in 0..n_embd {
                cpu_norm[t * n_embd + d] = cpu_cur[t * n_embd + d] * inv;
            }
            let prev = cpu_hc.clone();
            for d in 0..n_embd {
                let cur_d = cpu_norm[t * n_embd + d];
                let b = t * 4 * n_embd + d;
                let r = [
                    prev[b],
                    prev[b + n_embd],
                    prev[b + 2 * n_embd],
                    prev[b + 3 * n_embd],
                ];
                let mut sum_mean = 0.0f32;
                for dst in 0..4 {
                    let val = cpu_post[t * 4 + dst] * cur_d
                        + (0..4).map(|src| cpu_comb[t * 16 + src * 4 + dst] * r[src]).sum::<f32>();
                    cpu_hc[b + dst * n_embd] = val;
                    sum_mean += val;
                }
                cpu_mean[t * n_embd + d] = sum_mean * 0.25;
            }
        }

        let mut d_hc = DeviceBuffer::from_slice(&x_hc, &stream).unwrap();
        let d_mix = DeviceBuffer::from_slice(&mixes, &stream).unwrap();
        let d_scale = DeviceBuffer::from_slice(&hc_scale, &stream).unwrap();
        let d_base = DeviceBuffer::from_slice(&hc_base, &stream).unwrap();
        let mut d_cur = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_post = DeviceBuffer::<f32>::alloc(nt * 4).unwrap();
        let mut d_comb = DeviceBuffer::<f32>::alloc(nt * 16).unwrap();
        let mut d_norm = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
        let mut d_mean = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();

        k.mhc_sinkhorn_pre(
            &stream,
            d_hc.as_ptr(),
            d_mix.as_ptr(),
            d_scale.as_ptr(),
            d_base.as_ptr(),
            d_cur.as_mut_ptr(),
            d_post.as_mut_ptr(),
            d_comb.as_mut_ptr(),
            n_embd as i32,
            hc_eps,
            sinkhorn_iters,
            nt as i32,
        )
        .unwrap();
        k.rmsnorm_noweight(
            &stream,
            d_cur.as_ptr(),
            d_norm.as_mut_ptr(),
            nt as i32,
            n_embd as i32,
            eps,
        )
        .unwrap();
        // Test in-place out_hc == residual
        let hc_ro = d_hc.as_ptr();
        k.mhc_post_combine(
            &stream,
            d_norm.as_ptr(),
            hc_ro,
            d_post.as_ptr(),
            d_comb.as_ptr(),
            d_hc.as_mut_ptr(),
            n_embd as i32,
            nt as i32,
        )
        .unwrap();
        k.mhc_mean_4(
            &stream,
            d_hc.as_ptr(),
            d_mean.as_mut_ptr(),
            n_embd as i32,
            nt as i32,
        )
        .unwrap();

        let mut h_cur = vec![0.0f32; nt * n_embd];
        let mut h_post = vec![0.0f32; nt * 4];
        let mut h_comb = vec![0.0f32; nt * 16];
        let mut h_hc = vec![0.0f32; nt * 4 * n_embd];
        let mut h_mean = vec![0.0f32; nt * n_embd];
        d_cur.copy_to_host(&mut h_cur, &stream).unwrap();
        d_post.copy_to_host(&mut h_post, &stream).unwrap();
        d_comb.copy_to_host(&mut h_comb, &stream).unwrap();
        d_hc.copy_to_host(&mut h_hc, &stream).unwrap();
        d_mean.copy_to_host(&mut h_mean, &stream).unwrap();
        stream.synchronize().unwrap();

        let e_cur = h_cur.iter().zip(&cpu_cur).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let e_post = h_post.iter().zip(&cpu_post).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let e_comb = h_comb.iter().zip(&cpu_comb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let e_hc = h_hc.iter().zip(&cpu_hc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let e_mean = h_mean.iter().zip(&cpu_mean).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "  GLM5 mHC Sinkhorn+RMS+Post+Mean (embd={n_embd}, nt={nt}): cur={e_cur:.2e} post={e_post:.2e} comb={e_comb:.2e} hc={e_hc:.2e} mean={e_mean:.2e}"
        );
        assert!(e_cur < 1e-5 && e_post < 1e-5 && e_comb < 1e-5 && e_hc < 1e-5 && e_mean < 1e-5);
    }

    // 3. KDA pipeline: ssm_conv1d_silu + kda_gate_beta + kda_step (decode+snap, prefill) + norm_gated_sigmoid
    {
        let n_head = 4usize;
        let head_dim = 128usize;
        let d_inner = n_head * head_dim; // 512
        let conv_k = 4usize;
        let eps_norm = 1e-6f32;
        let gate_lb = -5.0f32;

        let dt_bias: Vec<f32> = (0..d_inner).map(|i| ((i as f32) * 0.03).sin() * 0.2).collect();
        let ssm_a: Vec<f32> = (0..n_head).map(|h| -0.35 - 0.1 * (h as f32)).collect();
        let conv_w_all: Vec<f32> = (0..3 * d_inner * conv_k)
            .map(|i| 0.2 * ((i as f32) * 0.05).cos())
            .collect();
        let init_conv_all: Vec<f32> = (0..3 * 3 * d_inner)
            .map(|i| 0.05 * ((i as f32) * 0.07).sin())
            .collect();
        let init_state_f32: Vec<f32> = (0..n_head * 128 * 128)
            .map(|i| bf16_round(0.02 * ((i as f32) * 0.09).cos()))
            .collect();
        let init_state_u16: Vec<u16> = init_state_f32.iter().map(|&v| bf16_bits(v)).collect();
        let norm_w: Vec<f32> = (0..128).map(|i| 0.9 + 0.2 * ((i as f32) * 0.04).sin()).collect();

        let d_dt = DeviceBuffer::from_slice(&dt_bias, &stream).unwrap();
        let d_sa = DeviceBuffer::from_slice(&ssm_a, &stream).unwrap();
        let d_cw = DeviceBuffer::from_slice(&conv_w_all, &stream).unwrap();
        let d_nw = DeviceBuffer::from_slice(&norm_w, &stream).unwrap();

        let cpu_kda_ref = |nt: usize,
                           q_in: &[f32],
                           k_in: &[f32],
                           v_in: &[f32],
                           rf: &[f32],
                           rb: &[f32],
                           z: &[f32]|
         -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
            let mut cs_q = init_conv_all[0..3 * d_inner].to_vec();
            let mut cs_k = init_conv_all[3 * d_inner..6 * d_inner].to_vec();
            let mut cs_v = init_conv_all[6 * d_inner..9 * d_inner].to_vec();
            let cw_q = &conv_w_all[0..d_inner * 4];
            let cw_k = &conv_w_all[d_inner * 4..2 * d_inner * 4];
            let cw_v = &conv_w_all[2 * d_inner * 4..3 * d_inner * 4];

            let mut kstate = init_state_f32.clone();
            let mut kda_out = vec![0.0f32; nt * d_inner];
            let mut norm_out = vec![0.0f32; nt * d_inner];
            let mut snaps = Vec::with_capacity(nt);
            let q_scale = 1.0f32 / (128.0f32).sqrt();
            let eps2 = eps_norm * eps_norm;

            let step_conv = |cs: &mut [f32], cw: &[f32], x_t: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; d_inner];
                for c in 0..d_inner {
                    let dot = cs[c] * cw[c * 4]
                        + cs[d_inner + c] * cw[c * 4 + 1]
                        + cs[2 * d_inner + c] * cw[c * 4 + 2]
                        + x_t[c] * cw[c * 4 + 3];
                    cs[c] = cs[d_inner + c];
                    cs[d_inner + c] = cs[2 * d_inner + c];
                    cs[2 * d_inner + c] = x_t[c];
                    out[c] = dot * sigmoid(dot);
                }
                out
            };

            for t in 0..nt {
                let q_silu = step_conv(&mut cs_q, cw_q, &q_in[t * d_inner..(t + 1) * d_inner]);
                let k_silu = step_conv(&mut cs_k, cw_k, &k_in[t * d_inner..(t + 1) * d_inner]);
                let v_silu = step_conv(&mut cs_v, cw_v, &v_in[t * d_inner..(t + 1) * d_inner]);
                for h in 0..n_head {
                    let q_s = &q_silu[h * 128..(h + 1) * 128];
                    let k_s = &k_silu[h * 128..(h + 1) * 128];
                    let v_s = &v_silu[h * 128..(h + 1) * 128];
                    let q_inv = 1.0 / q_s.iter().map(|x| x * x).sum::<f32>().max(eps2).sqrt();
                    let k_inv = 1.0 / k_s.iter().map(|x| x * x).sum::<f32>().max(eps2).sqrt();
                    let b_t = sigmoid(rb[t * n_head + h]);
                    let st = &mut kstate[h * 128 * 128..(h + 1) * 128 * 128];
                    let mut g1h = [0.0f32; 128];
                    for i in 0..128 {
                        let idx = h * 128 + i;
                        let g = (rf[t * d_inner + idx] + dt_bias[idx]) * ssm_a[h];
                        g1h[i] = gate_lb * sigmoid(-g);
                    }
                    for j in 0..128 {
                        let mut dot_sk = 0.0f32;
                        for i in 0..128 {
                            st[j * 128 + i] *= g1h[i].exp();
                            dot_sk += st[j * 128 + i] * (k_s[i] * k_inv);
                        }
                        let delta = (v_s[j] - dot_sk) * b_t;
                        let mut o = 0.0f32;
                        for i in 0..128 {
                            st[j * 128 + i] += delta * (k_s[i] * k_inv);
                            o += st[j * 128 + i] * (q_s[i] * q_inv);
                        }
                        kda_out[t * d_inner + h * 128 + j] = o * q_scale;
                    }
                    let head_row = &kda_out[t * d_inner + h * 128..t * d_inner + (h + 1) * 128];
                    let ss: f32 = head_row.iter().map(|x| x * x).sum();
                    let inv = 1.0 / (ss / 128.0 + eps_norm).sqrt();
                    for j in 0..128 {
                        let zj = z[t * d_inner + h * 128 + j];
                        norm_out[t * d_inner + h * 128 + j] = head_row[j] * inv * norm_w[j] * sigmoid(zj);
                    }
                }
                snaps.push(kstate.clone());
            }
            (kda_out, norm_out, kstate, snaps)
        };

        // Case 3a: decode batch nt=5 with snapshot capture + rollback verification
        let nt5 = 5usize;
        let q5: Vec<f32> = (0..nt5 * d_inner).map(|i| 0.25 * ((i as f32) * 0.06).sin()).collect();
        let k5: Vec<f32> = (0..nt5 * d_inner).map(|i| 0.25 * ((i as f32) * 0.09).cos()).collect();
        let v5: Vec<f32> = (0..nt5 * d_inner).map(|i| 0.25 * ((i as f32) * 0.13).sin()).collect();
        let rf5: Vec<f32> = (0..nt5 * d_inner).map(|i| 0.3 * ((i as f32) * 0.11).cos()).collect();
        let rb5: Vec<f32> = (0..nt5 * n_head).map(|i| -0.2 + 0.3 * (i as f32)).collect();
        let z5: Vec<f32> = (0..nt5 * d_inner).map(|i| 0.4 * ((i as f32) * 0.05).cos()).collect();
        let (cpu_out5, cpu_norm5, cpu_end5, cpu_snaps5) =
            cpu_kda_ref(nt5, &q5, &k5, &v5, &rf5, &rb5, &z5);

        let mut d_cs = DeviceBuffer::from_slice(&init_conv_all, &stream).unwrap();
        let d_q5 = DeviceBuffer::from_slice(&q5, &stream).unwrap();
        let d_k5 = DeviceBuffer::from_slice(&k5, &stream).unwrap();
        let d_v5 = DeviceBuffer::from_slice(&v5, &stream).unwrap();
        let mut d_qc5 = DeviceBuffer::<f32>::alloc(nt5 * d_inner).unwrap();
        let mut d_kc5 = DeviceBuffer::<f32>::alloc(nt5 * d_inner).unwrap();
        let mut d_vc5 = DeviceBuffer::<f32>::alloc(nt5 * d_inner).unwrap();
        let d_rf = DeviceBuffer::from_slice(&rf5, &stream).unwrap();
        let d_rb = DeviceBuffer::from_slice(&rb5, &stream).unwrap();
        let d_z = DeviceBuffer::from_slice(&z5, &stream).unwrap();
        let mut d_g1 = DeviceBuffer::<f32>::alloc(nt5 * d_inner).unwrap();
        let mut d_b = DeviceBuffer::<f32>::alloc(nt5 * n_head).unwrap();
        let mut d_kstate = DeviceBuffer::from_slice(&init_state_u16, &stream).unwrap();
        let mut d_kout = DeviceBuffer::<f32>::alloc(nt5 * d_inner).unwrap();
        let mut d_nout = DeviceBuffer::<f32>::alloc(nt5 * d_inner).unwrap();

        let state_u16_len = n_head * 128 * 128;
        let mut d_snap = DeviceBuffer::<u16>::alloc(nt5 * state_u16_len).unwrap();

        for (seg, (din, dout)) in [
            (d_q5.as_ptr(), d_qc5.as_mut_ptr()),
            (d_k5.as_ptr(), d_kc5.as_mut_ptr()),
            (d_v5.as_ptr(), d_vc5.as_mut_ptr()),
        ]
        .into_iter()
        .enumerate()
        {
            k.ssm_conv1d_silu(
                &stream,
                unsafe { d_cs.as_mut_ptr().add(seg * 3 * d_inner) },
                din,
                unsafe { d_cw.as_ptr().add(seg * d_inner * 4) },
                dout,
                d_inner as i32,
                4,
                nt5 as i32,
            )
            .unwrap();
        }
        k.kda_gate_beta(
            &stream,
            d_rf.as_ptr(),
            d_dt.as_ptr(),
            d_sa.as_ptr(),
            d_rb.as_ptr(),
            d_g1.as_mut_ptr(),
            d_b.as_mut_ptr(),
            n_head as i32,
            128,
            gate_lb,
            nt5 as i32,
        )
        .unwrap();
        k.kda_step_decode_with_snap(
            &stream,
            d_qc5.as_ptr(),
            d_kc5.as_ptr(),
            d_vc5.as_ptr(),
            d_g1.as_ptr(),
            d_b.as_ptr(),
            d_kstate.as_mut_ptr(),
            d_kout.as_mut_ptr(),
            n_head as i32,
            nt5 as i32,
            eps_norm,
            d_snap.as_mut_ptr(),
            state_u16_len,
            0,
        )
        .unwrap();
        k.norm_gated_sigmoid(
            &stream,
            d_kout.as_ptr(),
            d_nw.as_ptr(),
            d_z.as_ptr(),
            d_nout.as_mut_ptr(),
            128,
            (nt5 * n_head) as i32,
            eps_norm,
        )
        .unwrap();

        let mut h_kout = vec![0.0f32; nt5 * d_inner];
        let mut h_nout = vec![0.0f32; nt5 * d_inner];
        let mut h_end = vec![0u16; state_u16_len];
        let mut h_snap = vec![0u16; nt5 * state_u16_len];
        d_kout.copy_to_host(&mut h_kout, &stream).unwrap();
        d_nout.copy_to_host(&mut h_nout, &stream).unwrap();
        d_kstate.copy_to_host(&mut h_end, &stream).unwrap();
        d_snap.copy_to_host(&mut h_snap, &stream).unwrap();
        stream.synchronize().unwrap();

        let h_end_f32: Vec<f32> = h_end.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
        let h_snap2_f32: Vec<f32> = h_snap[2 * state_u16_len..3 * state_u16_len]
            .iter()
            .map(|&u| half::bf16::from_bits(u).to_f32())
            .collect();
        let cos5 = cosine_sim(&h_kout, &cpu_out5);
        let max_o5 = h_kout.iter().zip(&cpu_out5).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_n5 = h_nout.iter().zip(&cpu_norm5).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_st5 = h_end_f32.iter().zip(&cpu_end5).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_sn2 = h_snap2_f32.iter().zip(&cpu_snaps5[2]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "  GLM5 KDA decode+snap (nt=5): cos={cos5:.6} out_max={max_o5:.2e} norm_max={max_n5:.2e} state_max={max_st5:.2e} snap2_max={max_sn2:.2e}"
        );
        assert!(cos5 > 0.9999 && max_o5 < 1.5e-2 && max_n5 < 1.5e-2 && max_st5 < 1.5e-2 && max_sn2 < 1.5e-2);

        // Case 3b: prefill batch nt=20 (dispatches `kda_step_prefill_bf16`)
        let nt20 = 20usize;
        let q20: Vec<f32> = (0..nt20 * d_inner).map(|i| 0.22 * ((i as f32) * 0.043).sin()).collect();
        let k20: Vec<f32> = (0..nt20 * d_inner).map(|i| 0.22 * ((i as f32) * 0.067).cos()).collect();
        let v20: Vec<f32> = (0..nt20 * d_inner).map(|i| 0.22 * ((i as f32) * 0.097).sin()).collect();
        let rf20: Vec<f32> = (0..nt20 * d_inner).map(|i| 0.25 * ((i as f32) * 0.081).cos()).collect();
        let rb20: Vec<f32> = (0..nt20 * n_head).map(|i| -0.1 + 0.08 * (i as f32)).collect();
        let z20: Vec<f32> = vec![0.2f32; nt20 * d_inner];
        let (cpu_out20, _, cpu_end20, _) = cpu_kda_ref(nt20, &q20, &k20, &v20, &rf20, &rb20, &z20);

        let mut d_cs20 = DeviceBuffer::from_slice(&init_conv_all, &stream).unwrap();
        let d_q20 = DeviceBuffer::from_slice(&q20, &stream).unwrap();
        let d_k20 = DeviceBuffer::from_slice(&k20, &stream).unwrap();
        let d_v20 = DeviceBuffer::from_slice(&v20, &stream).unwrap();
        let mut d_qc20 = DeviceBuffer::<f32>::alloc(nt20 * d_inner).unwrap();
        let mut d_kc20 = DeviceBuffer::<f32>::alloc(nt20 * d_inner).unwrap();
        let mut d_vc20 = DeviceBuffer::<f32>::alloc(nt20 * d_inner).unwrap();
        let d_rf20 = DeviceBuffer::from_slice(&rf20, &stream).unwrap();
        let d_rb20 = DeviceBuffer::from_slice(&rb20, &stream).unwrap();
        let mut d_g1_20 = DeviceBuffer::<f32>::alloc(nt20 * d_inner).unwrap();
        let mut d_b_20 = DeviceBuffer::<f32>::alloc(nt20 * n_head).unwrap();
        let mut d_st20 = DeviceBuffer::from_slice(&init_state_u16, &stream).unwrap();
        let mut d_ko20 = DeviceBuffer::<f32>::alloc(nt20 * d_inner).unwrap();

        for (seg, (din, dout)) in [
            (d_q20.as_ptr(), d_qc20.as_mut_ptr()),
            (d_k20.as_ptr(), d_kc20.as_mut_ptr()),
            (d_v20.as_ptr(), d_vc20.as_mut_ptr()),
        ]
        .into_iter()
        .enumerate()
        {
            k.ssm_conv1d_silu(
                &stream,
                unsafe { d_cs20.as_mut_ptr().add(seg * 3 * d_inner) },
                din,
                unsafe { d_cw.as_ptr().add(seg * d_inner * 4) },
                dout,
                d_inner as i32,
                4,
                nt20 as i32,
            )
            .unwrap();
        }
        k.kda_gate_beta(
            &stream,
            d_rf20.as_ptr(),
            d_dt.as_ptr(),
            d_sa.as_ptr(),
            d_rb20.as_ptr(),
            d_g1_20.as_mut_ptr(),
            d_b_20.as_mut_ptr(),
            n_head as i32,
            128,
            gate_lb,
            nt20 as i32,
        )
        .unwrap();
        k.kda_step(
            &stream,
            d_qc20.as_ptr(),
            d_kc20.as_ptr(),
            d_vc20.as_ptr(),
            d_g1_20.as_ptr(),
            d_b_20.as_ptr(),
            d_st20.as_mut_ptr(),
            d_ko20.as_mut_ptr(),
            n_head as i32,
            nt20 as i32,
            eps_norm,
        )
        .unwrap();

        let mut h_ko20 = vec![0.0f32; nt20 * d_inner];
        let mut h_st20 = vec![0u16; state_u16_len];
        d_ko20.copy_to_host(&mut h_ko20, &stream).unwrap();
        d_st20.copy_to_host(&mut h_st20, &stream).unwrap();
        stream.synchronize().unwrap();
        let h_st20_f32: Vec<f32> = h_st20.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
        let cos20 = cosine_sim(&h_ko20, &cpu_out20);
        let max_o20 = h_ko20.iter().zip(&cpu_out20).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_st20 = h_st20_f32.iter().zip(&cpu_end20).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "  GLM5 KDA prefill (nt=20): cos={cos20:.6} out_max={max_o20:.2e} state_max={max_st20:.2e}"
        );
        assert!(cos20 > 0.9999 && max_o20 < 1.5e-2 && max_st20 < 1.5e-2);
    }

    // 4. moe_topk_sigmoid_bias
    {
        let nt = 5usize;
        let n_experts = 288usize;
        let top_k = 8usize;
        let routed_scale = 2.5f32;
        let logits: Vec<f32> = (0..nt * n_experts)
            .map(|i| ((i as f32) * 0.27).sin() * 2.0)
            .collect();
        let bias: Vec<f32> = (0..n_experts)
            .map(|i| ((i as f32) * 0.11).cos() * 0.4)
            .collect();

        let d_log = DeviceBuffer::from_slice(&logits, &stream).unwrap();
        let d_bias = DeviceBuffer::from_slice(&bias, &stream).unwrap();
        let mut d_idx = DeviceBuffer::<i32>::alloc(nt * top_k).unwrap();
        let mut d_wts = DeviceBuffer::<f32>::alloc(nt * top_k).unwrap();

        for norm_weights in [true, false] {
            let mut cpu_idx = vec![0i32; nt * top_k];
            let mut cpu_wts = vec![0.0f32; nt * top_k];
            for t in 0..nt {
                let mut cands: Vec<(f32, usize, f32)> = (0..n_experts)
                    .map(|e| {
                        let p = sigmoid(logits[t * n_experts + e]);
                        (p + bias[e], e, p)
                    })
                    .collect();
                cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let p_sum: f32 = cands[..top_k].iter().map(|c| c.2).sum();
                let sc = if norm_weights {
                    routed_scale / p_sum.max(1e-20)
                } else {
                    routed_scale
                };
                for k_i in 0..top_k {
                    cpu_idx[t * top_k + k_i] = cands[k_i].1 as i32;
                    cpu_wts[t * top_k + k_i] = cands[k_i].2 * sc;
                }
            }
            k.moe_topk_sigmoid_bias(
                &stream,
                d_log.as_ptr(),
                d_bias.as_ptr(),
                d_idx.as_mut_ptr(),
                d_wts.as_mut_ptr(),
                nt as i32,
                n_experts as i32,
                top_k as i32,
                norm_weights,
                routed_scale,
            )
            .unwrap();
            let mut h_idx = vec![0i32; nt * top_k];
            let mut h_wts = vec![0.0f32; nt * top_k];
            d_idx.copy_to_host(&mut h_idx, &stream).unwrap();
            d_wts.copy_to_host(&mut h_wts, &stream).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(h_idx, cpu_idx);
            let w_err = h_wts
                .iter()
                .zip(&cpu_wts)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("  GLM5 moe_topk_sigmoid_bias (norm={norm_weights}): idx=exact w_max={w_err:.2e}");
            assert!(w_err < 1e-5);
        }
    }

    // 5. batched_head_gemm_quant (`Q8_0` for `256 -> 512` and `512 -> 256`)
    for (out_dim, in_dim) in [(512usize, 256usize), (256usize, 512usize)] {
        let nt = 4usize;
        let n_head = 8usize;
        let row_bytes = QuantType::Q8_0.row_bytes(in_dim);
        let head_stride = out_dim * row_bytes;
        let n_blocks = in_dim / 32;
        let mut w_raw = vec![0u8; n_head * head_stride];
        for h in 0..n_head {
            for r in 0..out_dim {
                let row = &mut w_raw[h * head_stride + r * row_bytes..h * head_stride + (r + 1) * row_bytes];
                for blk in 0..n_blocks {
                    let b = &mut row[blk * 34..(blk + 1) * 34];
                    let d = half::f16::from_f32(0.02 * (1.0 + ((h + r + blk) % 5) as f32)).to_bits().to_le_bytes();
                    b[0..2].copy_from_slice(&d);
                    for j in 0..32 {
                        let q = (((h * 7 + r * 11 + blk * 13 + j * 19) % 101) as i32 - 50) as i8;
                        b[2 + j] = q as u8;
                    }
                }
            }
        }
        let x: Vec<f32> = (0..nt * n_head * in_dim)
            .map(|i| 0.1 * ((i as f32) * 0.037).sin())
            .collect();
        let mut cpu_y = vec![0.0f32; nt * n_head * out_dim];
        let mut w_deq = vec![0.0f32; in_dim];
        for t in 0..nt {
            for h in 0..n_head {
                let xt = &x[(t * n_head + h) * in_dim..(t * n_head + h + 1) * in_dim];
                for r in 0..out_dim {
                    let wr = &w_raw[h * head_stride + r * row_bytes..h * head_stride + (r + 1) * row_bytes];
                    airig_gguf::quant::dequantize_row(QuantType::Q8_0, wr, &mut w_deq);
                    cpu_y[(t * n_head + h) * out_dim + r] = f32_dot(&w_deq, xt);
                }
            }
        }
        let d_w = DeviceBuffer::from_slice(&w_raw, &stream).unwrap();
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let mut d_y = DeviceBuffer::<f32>::alloc(nt * n_head * out_dim).unwrap();
        k.batched_head_gemm_quant(
            &stream,
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y.as_mut_ptr(),
            nt as i32,
            n_head as i32,
            out_dim as i32,
            in_dim as i32,
            head_stride,
            row_bytes,
            QuantType::Q8_0,
        )
        .unwrap();
        let mut h_y = vec![0.0f32; nt * n_head * out_dim];
        d_y.copy_to_host(&mut h_y, &stream).unwrap();
        stream.synchronize().unwrap();
        let max_err = h_y.iter().zip(&cpu_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  GLM5 batched_head_gemm Q8_0 ({in_dim}->{out_dim}, h={n_head}, nt={nt}): max_abs={max_err:.2e}");
        assert!(max_err < 1e-4, "batched_head_gemm_quant err={max_err}");
    }

    // 6. layernorm + mla_kv_fp8_append + kpool_compress_append + kpool_lightning_select + mla_nope_flash_decode
    {
        let dim_idx = 128usize;
        let kv_lora_rank = 512usize;
        let n_head = 64usize;
        let n_idx_head = 8usize;
        let page_size = 16usize;
        let pools_per_page = page_size / 4; // 4
        let num_pages = 6usize;
        let seq_len = 19usize;
        let top_k_pools = 2usize;
        let max_sel = 16usize;
        let w_scale = 1.0f32 / ((n_idx_head * dim_idx) as f32).sqrt();
        let kq_scale = 1.0f32 / 16.0f32;
        let block_table = [3i32, 1i32]; // non-identity mapping: logical 0->3, 1->1

        // 6a. Test layernorm with and without bias
        let ln_x: Vec<f32> = (0..5 * dim_idx).map(|i| 0.3 + ((i as f32) * 0.07).sin()).collect();
        let ln_w: Vec<f32> = (0..dim_idx).map(|i| 0.8 + 0.3 * ((i as f32) * 0.05).cos()).collect();
        let ln_b: Vec<f32> = (0..dim_idx).map(|i| 0.1 * ((i as f32) * 0.09).sin()).collect();
        let d_lnx = DeviceBuffer::from_slice(&ln_x, &stream).unwrap();
        let d_lnw = DeviceBuffer::from_slice(&ln_w, &stream).unwrap();
        let d_lnb = DeviceBuffer::from_slice(&ln_b, &stream).unwrap();
        let mut d_lno = DeviceBuffer::<f32>::alloc(5 * dim_idx).unwrap();
        for with_bias in [true, false] {
            let mut cpu_ln = vec![0.0f32; 5 * dim_idx];
            for t in 0..5 {
                let row = &ln_x[t * dim_idx..(t + 1) * dim_idx];
                let mean = row.iter().sum::<f32>() / dim_idx as f32;
                let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim_idx as f32;
                let inv = 1.0 / (var + 1e-6).sqrt();
                for i in 0..dim_idx {
                    cpu_ln[t * dim_idx + i] =
                        (row[i] - mean) * inv * ln_w[i] + if with_bias { ln_b[i] } else { 0.0 };
                }
            }
            k.layernorm(
                &stream,
                d_lnx.as_ptr(),
                d_lnw.as_ptr(),
                if with_bias { d_lnb.as_ptr() } else { std::ptr::null() },
                d_lno.as_mut_ptr(),
                dim_idx as i32,
                5,
                1e-6,
            )
            .unwrap();
            let mut h_ln = vec![0.0f32; 5 * dim_idx];
            d_lno.copy_to_host(&mut h_ln, &stream).unwrap();
            stream.synchronize().unwrap();
            let ln_err = h_ln.iter().zip(&cpu_ln).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  GLM5 layernorm (bias={with_bias}): max_abs={ln_err:.2e}");
            assert!(ln_err < 1e-5);
        }

        // 6b. Append 19 tokens into paged FP8 MLA KV cache & paged BF16 KPool (in 2 calls: nt=5 then nt=14 + snaps)
        let kv_all: Vec<f32> = (0..seq_len * kv_lora_rank)
            .map(|i| 0.5 * ((i as f32) * 0.031).sin() + 0.1 * ((i as f32) * 0.007).cos())
            .collect();
        let ik_all: Vec<f32> = (0..seq_len * dim_idx)
            .map(|i| 0.6 * ((i as f32) * 0.047).cos())
            .collect();
        let ig_all: Vec<f32> = (0..seq_len * dim_idx)
            .map(|i| 0.5 * ((i as f32) * 0.083).sin())
            .collect();
        let ape: Vec<f32> = (0..4 * dim_idx)
            .map(|i| 0.25 * ((i as f32) * 0.11).sin())
            .collect();
        let page_ids_all: Vec<i32> = (0..seq_len).map(|p| block_table[p / page_size]).collect();
        let page_offs_all: Vec<i32> = (0..seq_len).map(|p| (p % page_size) as i32).collect();

        // Pure-Rust CPU reference for FP8 KV and BF16 KPool
        let mut cpu_c_pages = vec![0.0f32; num_pages * page_size * kv_lora_rank];
        for p in 0..seq_len {
            let src = &kv_all[p * kv_lora_rank..(p + 1) * kv_lora_rank];
            let gm = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sc = (gm / 448.0).max(1e-12);
            let dst_slot = (page_ids_all[p] as usize) * page_size + (page_offs_all[p] as usize);
            for d in 0..kv_lora_rank {
                let (_, qv) = fp8_round(src[d] / sc);
                cpu_c_pages[dst_slot * kv_lora_rank + d] = qv * sc;
            }
        }
        let mut cpu_kpool = vec![0.0f32; num_pages * pools_per_page * dim_idx];
        for pool in 0..4 {
            let base = pool * 4;
            let phys_pg = page_ids_all[base + 3] as usize;
            let q_in_pg = (base + 3) % page_size / 4;
            for c in 0..dim_idx {
                let mut mx = f32::NEG_INFINITY;
                let mut logits = [0.0f32; 4];
                for m in 0..4 {
                    logits[m] = ig_all[(base + m) * dim_idx + c] + ape[m * dim_idx + c];
                    mx = mx.max(logits[m]);
                }
                let mut sm = 0.0f32;
                let mut num = 0.0f32;
                for m in 0..4 {
                    let w = (logits[m] - mx).exp();
                    sm += w;
                    num += w * ik_all[(base + m) * dim_idx + c];
                }
                cpu_kpool[(phys_pg * pools_per_page + q_in_pg) * dim_idx + c] = bf16_round(num / sm);
            }
        }

        let d_kv = DeviceBuffer::from_slice(&kv_all, &stream).unwrap();
        let mut d_c_pages = DeviceBuffer::<u8>::alloc(num_pages * page_size * kv_lora_rank).unwrap();
        let mut d_c_scales = DeviceBuffer::<f32>::alloc(num_pages * page_size).unwrap();
        let d_pids = DeviceBuffer::from_slice(&page_ids_all, &stream).unwrap();
        let d_poffs = DeviceBuffer::from_slice(&page_offs_all, &stream).unwrap();
        let d_ik = DeviceBuffer::from_slice(&ik_all, &stream).unwrap();
        let d_ig = DeviceBuffer::from_slice(&ig_all, &stream).unwrap();
        let d_ape = DeviceBuffer::from_slice(&ape, &stream).unwrap();
        let mut d_tail_ik = DeviceBuffer::<f32>::alloc(3 * dim_idx).unwrap();
        let mut d_tail_ig = DeviceBuffer::<f32>::alloc(3 * dim_idx).unwrap();
        let mut d_kpool_pages =
            DeviceBuffer::<u16>::alloc(num_pages * pools_per_page * dim_idx).unwrap();
        let mut d_snap_ik = DeviceBuffer::<f32>::alloc(14 * 3 * dim_idx).unwrap();
        let mut d_snap_ig = DeviceBuffer::<f32>::alloc(14 * 3 * dim_idx).unwrap();

        k.mla_kv_fp8_append(
            &stream,
            d_kv.as_ptr(),
            d_c_pages.as_mut_ptr(),
            d_c_scales.as_mut_ptr(),
            d_pids.as_ptr(),
            d_poffs.as_ptr(),
            kv_lora_rank as i32,
            page_size as i32,
            seq_len as i32,
        )
        .unwrap();

        // Call 1: nt=5 from start_pos=0 (pool 0 + tail_cnt=1)
        k.kpool_compress_append(
            &stream,
            d_ik.as_ptr(),
            d_ig.as_ptr(),
            d_ape.as_ptr(),
            d_pids.as_ptr(),
            0,
            5,
            dim_idx as i32,
            page_size as i32,
            d_tail_ik.as_mut_ptr(),
            d_tail_ig.as_mut_ptr(),
            d_kpool_pages.as_mut_ptr(),
        )
        .unwrap();
        // Call 2: nt=14 from start_pos=5 with snapshot capture (pools 1..3 + tail_cnt=3)
        k.kpool_compress_append_with_snap(
            &stream,
            unsafe { d_ik.as_ptr().add(5 * dim_idx) },
            unsafe { d_ig.as_ptr().add(5 * dim_idx) },
            d_ape.as_ptr(),
            unsafe { d_pids.as_ptr().add(5) },
            5,
            14,
            dim_idx as i32,
            page_size as i32,
            d_tail_ik.as_mut_ptr(),
            d_tail_ig.as_mut_ptr(),
            d_kpool_pages.as_mut_ptr(),
            d_snap_ik.as_mut_ptr(),
            d_snap_ig.as_mut_ptr(),
            3 * dim_idx,
            0,
        )
        .unwrap();

        let mut h_kpool_u16 = vec![0u16; num_pages * pools_per_page * dim_idx];
        let mut h_tail_ik = vec![0.0f32; 3 * dim_idx];
        let mut h_snap_ik = vec![0.0f32; 14 * 3 * dim_idx];
        d_kpool_pages.copy_to_host(&mut h_kpool_u16, &stream).unwrap();
        d_tail_ik.copy_to_host(&mut h_tail_ik, &stream).unwrap();
        d_snap_ik.copy_to_host(&mut h_snap_ik, &stream).unwrap();
        stream.synchronize().unwrap();

        for pool in 0..4 {
            let phys_pg = page_ids_all[pool * 4 + 3] as usize;
            let q_in_pg = (pool * 4 + 3) % page_size / 4;
            let off = (phys_pg * pools_per_page + q_in_pg) * dim_idx;
            for c in 0..dim_idx {
                let got = half::bf16::from_bits(h_kpool_u16[off + c]).to_f32();
                let exp = cpu_kpool[off + c];
                assert!(
                    (got - exp).abs() < 1e-2,
                    "kpool mismatch pool={pool} c={c}: got={got}, exp={exp}"
                );
            }
        }
        // Snapshot at t=11 (pos=16, tail_cnt=1) holds token 16 in slot 0
        let snap11_err = h_snap_ik[11 * 3 * dim_idx..11 * 3 * dim_idx + dim_idx]
            .iter()
            .zip(&ik_all[16 * dim_idx..17 * dim_idx])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tail16_18_err = h_tail_ik
            .iter()
            .zip(&ik_all[16 * dim_idx..19 * dim_idx])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(snap11_err < 1e-6 && tail16_18_err < 1e-6);

        // 6c. kpool_lightning_select (nt=4 at start_pos=15 -> pos=15,16,17,18)
        let nt_q = 4usize;
        let start_pos_q = 15usize;
        let iq: Vec<f32> = (0..nt_q * n_idx_head * dim_idx)
            .map(|i| 0.4 * ((i as f32) * 0.059).sin())
            .collect();
        let iw: Vec<f32> = (0..nt_q * n_idx_head)
            .map(|i| 0.3 + 0.1 * ((i as f32) * 0.21).cos())
            .collect();

        let d_bt = DeviceBuffer::from_slice(&block_table, &stream).unwrap();
        let d_iq = DeviceBuffer::from_slice(&iq, &stream).unwrap();
        let d_iw = DeviceBuffer::from_slice(&iw, &stream).unwrap();
        let score_stride = 16usize;
        let mut d_scores = DeviceBuffer::<f32>::alloc(nt_q * score_stride).unwrap();
        let mut d_sel_idx = DeviceBuffer::<i32>::alloc(nt_q * max_sel).unwrap();
        let mut d_sel_cnt = DeviceBuffer::<i32>::alloc(nt_q).unwrap();

        k.kpool_lightning_select(
            &stream,
            d_iq.as_ptr(),
            d_iw.as_ptr(),
            d_kpool_pages.as_ptr(),
            d_bt.as_ptr(),
            d_scores.as_mut_ptr(),
            score_stride as i32,
            d_sel_idx.as_mut_ptr(),
            d_sel_cnt.as_mut_ptr(),
            max_sel as i32,
            n_idx_head as i32,
            pools_per_page as i32,
            top_k_pools as i32,
            start_pos_q as i32,
            w_scale,
            nt_q as i32,
        )
        .unwrap();

        let mut h_sel_idx = vec![0i32; nt_q * max_sel];
        let mut h_sel_cnt = vec![0i32; nt_q];
        d_sel_idx.copy_to_host(&mut h_sel_idx, &stream).unwrap();
        d_sel_cnt.copy_to_host(&mut h_sel_cnt, &stream).unwrap();
        stream.synchronize().unwrap();

        // Verify CPU vs GPU pool selection
        for t in 0..nt_q {
            let causal_len = start_pos_q + t + 1;
            let n_vis = causal_len / 4; // 4 pools
            let tail_start = n_vis * 4;
            let tail_len = causal_len - tail_start;
            assert_eq!(h_sel_cnt[t] as usize, top_k_pools * 4 + tail_len);

            let mut p_scores = Vec::with_capacity(n_vis);
            for p in 0..n_vis {
                let phys_pg = block_table[p / pools_per_page] as usize;
                let pin = p % pools_per_page;
                let kvec = &cpu_kpool[(phys_pg * pools_per_page + pin) * dim_idx..];
                let mut total = 0.0f32;
                for h in 0..n_idx_head {
                    let qh = &iq[(t * n_idx_head + h) * dim_idx..(t * n_idx_head + h + 1) * dim_idx];
                    let dot: f32 = (0..dim_idx).map(|c| kvec[c] * qh[c]).sum();
                    if dot > 0.0 {
                        total += (iw[t * n_idx_head + h] * w_scale) * dot;
                    }
                }
                p_scores.push((total, p));
            }
            p_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut expected_pos: Vec<i32> = Vec::new();
            for &( _, p) in &p_scores[..top_k_pools] {
                for m in 0..4 {
                    expected_pos.push((p * 4 + m) as i32);
                }
            }
            for m in 0..tail_len {
                expected_pos.push((tail_start + m) as i32);
            }
            expected_pos.sort();
            let mut got_pos = h_sel_idx[t * max_sel..t * max_sel + h_sel_cnt[t] as usize].to_vec();
            got_pos.sort();
            assert_eq!(got_pos, expected_pos, "kpool select mismatch at t={t}");
        }

        // 6d. mla_nope_flash_decode: sparse (splits=2) + dense (splits=1 & splits=2)
        let q_abs: Vec<f32> = (0..nt_q * n_head * kv_lora_rank)
            .map(|i| 0.35 * ((i as f32) * 0.023).cos())
            .collect();
        let d_q_abs = DeviceBuffer::from_slice(&q_abs, &stream).unwrap();
        let mut d_out_sparse = DeviceBuffer::<f32>::alloc(nt_q * n_head * kv_lora_rank).unwrap();
        let mut d_out_dense1 = DeviceBuffer::<f32>::alloc(nt_q * n_head * kv_lora_rank).unwrap();
        let mut d_out_dense2 = DeviceBuffer::<f32>::alloc(nt_q * n_head * kv_lora_rank).unwrap();

        k.mla_nope_flash_decode_with_splits(
            &stream,
            d_q_abs.as_ptr(),
            d_c_pages.as_ptr(),
            d_c_scales.as_ptr(),
            d_bt.as_ptr(),
            d_sel_idx.as_ptr(),
            d_sel_cnt.as_ptr(),
            max_sel as i32,
            seq_len as i32,
            page_size as i32,
            n_head as i32,
            kq_scale,
            start_pos_q as i32,
            nt_q as i32,
            d_out_sparse.as_mut_ptr(),
            2,
        )
        .unwrap();
        k.mla_nope_flash_decode_with_splits(
            &stream,
            d_q_abs.as_ptr(),
            d_c_pages.as_ptr(),
            d_c_scales.as_ptr(),
            d_bt.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            seq_len as i32,
            page_size as i32,
            n_head as i32,
            kq_scale,
            start_pos_q as i32,
            nt_q as i32,
            d_out_dense1.as_mut_ptr(),
            1,
        )
        .unwrap();
        k.mla_nope_flash_decode_with_splits(
            &stream,
            d_q_abs.as_ptr(),
            d_c_pages.as_ptr(),
            d_c_scales.as_ptr(),
            d_bt.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            seq_len as i32,
            page_size as i32,
            n_head as i32,
            kq_scale,
            start_pos_q as i32,
            nt_q as i32,
            d_out_dense2.as_mut_ptr(),
            2,
        )
        .unwrap();

        let mut h_sparse = vec![0.0f32; nt_q * n_head * kv_lora_rank];
        let mut h_dense1 = vec![0.0f32; nt_q * n_head * kv_lora_rank];
        let mut h_dense2 = vec![0.0f32; nt_q * n_head * kv_lora_rank];
        d_out_sparse.copy_to_host(&mut h_sparse, &stream).unwrap();
        d_out_dense1.copy_to_host(&mut h_dense1, &stream).unwrap();
        d_out_dense2.copy_to_host(&mut h_dense2, &stream).unwrap();
        stream.synchronize().unwrap();

        let cpu_mla = |pos_lists: &[Vec<usize>]| -> Vec<f32> {
            let mut out = vec![0.0f32; nt_q * n_head * kv_lora_rank];
            for (t, positions) in pos_lists.iter().enumerate() {
                for qh in 0..n_head {
                    let qv = &q_abs[(t * n_head + qh) * kv_lora_rank..(t * n_head + qh + 1) * kv_lora_rank];
                    let mut scores = Vec::with_capacity(positions.len());
                    let mut mx = f32::NEG_INFINITY;
                    for &pos in positions {
                        let pg = block_table[pos / page_size] as usize;
                        let off = pos % page_size;
                        let cvec = &cpu_c_pages[(pg * page_size + off) * kv_lora_rank..];
                        let s = (0..kv_lora_rank).map(|d| qv[d] * cvec[d]).sum::<f32>() * kq_scale;
                        mx = mx.max(s);
                        scores.push((s, pg * page_size + off));
                    }
                    let mut l_sum = 0.0f32;
                    let dst = &mut out[(t * n_head + qh) * kv_lora_rank..(t * n_head + qh + 1) * kv_lora_rank];
                    for (s, slot) in scores {
                        let w = (s - mx).exp();
                        l_sum += w;
                        let cvec = &cpu_c_pages[slot * kv_lora_rank..];
                        for d in 0..kv_lora_rank {
                            dst[d] += w * cvec[d];
                        }
                    }
                    for v in dst.iter_mut() {
                        *v /= l_sum;
                    }
                }
            }
            out
        };

        let sparse_lists: Vec<Vec<usize>> = (0..nt_q)
            .map(|t| {
                h_sel_idx[t * max_sel..t * max_sel + h_sel_cnt[t] as usize]
                    .iter()
                    .map(|&p| p as usize)
                    .collect()
            })
            .collect();
        let dense_lists: Vec<Vec<usize>> = (0..nt_q)
            .map(|t| (0..(start_pos_q + t + 1).min(seq_len)).collect())
            .collect();

        let cpu_sparse = cpu_mla(&sparse_lists);
        let cpu_dense = cpu_mla(&dense_lists);

        let sp_cos = cosine_sim(&h_sparse, &cpu_sparse);
        let sp_rel = rel_l2(&h_sparse, &cpu_sparse);
        let dn1_cos = cosine_sim(&h_dense1, &cpu_dense);
        let dn1_rel = rel_l2(&h_dense1, &cpu_dense);
        let dn2_rel = rel_l2(&h_dense2, &cpu_dense);
        let split_diff = h_dense1
            .iter()
            .zip(&h_dense2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  GLM5 MLA+KPool (h=64, nt=4): sparse_cos={sp_cos:.6} rel={sp_rel:.2e} | dense1_cos={dn1_cos:.6} rel={dn1_rel:.2e} | dense2_rel={dn2_rel:.2e} split_diff={split_diff:.2e}"
        );
        assert!(sp_cos > 0.9999 && sp_rel < 5e-3);
        assert!(dn1_cos > 0.9999 && dn1_rel < 5e-3);
        assert!(dn2_rel < 5e-3 && split_diff < 1e-5);
    }

    let _ = ctx;
}

#[test]
fn test_lora_apply_bf16_decode_and_wmma_prefill_parity() {
    use half::bf16;

    let Ok(ctx) = HipContext::init(0) else {
        println!("Skipping HIP LoRA test: no HIP GPU available");
        return;
    };
    let Ok(info) = ctx.info() else {
        return;
    };
    if info.free_vram_bytes < 64 * 1024 * 1024 {
        println!(
            "Skipping HIP LoRA test: insufficient free VRAM ({} MiB)",
            info.free_vram_bytes / (1024 * 1024)
        );
        return;
    }

    let stream = HipStream::new_non_blocking().unwrap();
    let kernels = HipKernels::load(ctx.clone()).unwrap();

    for &(nt, in_dim, out_dim, rank, scale) in &[
        (5usize, 256usize, 384usize, 32usize, 2.0f32),  // Wave32 lora_down + LDS lora_up
        (32usize, 512usize, 512usize, 64usize, 1.5f32), // RDNA4 WMMA BF16 down + LDS lora_up
    ] {
        let x_h: Vec<f32> = (0..nt * in_dim)
            .map(|i| ((i * 13 + 7) as f32 * 0.031).sin() * 0.4)
            .collect();
        let y0_h: Vec<f32> = (0..nt * out_dim)
            .map(|i| ((i * 19 + 3) as f32 * 0.023).cos() * 0.3)
            .collect();
        let a_bf: Vec<bf16> = (0..rank * in_dim)
            .map(|i| bf16::from_f32(((i * 11 + 5) as f32 * 0.017).sin() * 0.15))
            .collect();
        let b_bf: Vec<bf16> = (0..out_dim * rank)
            .map(|i| bf16::from_f32(((i * 29 + 1) as f32 * 0.019).cos() * 0.15))
            .collect();

        let mut a_bytes = Vec::with_capacity(a_bf.len() * 2);
        for &v in &a_bf {
            a_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(b_bf.len() * 2);
        for &v in &b_bf {
            b_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let d_x = DeviceBuffer::from_slice(&x_h, &stream).unwrap();
        let mut d_y = DeviceBuffer::from_slice(&y0_h, &stream).unwrap();
        let d_a = DeviceBuffer::from_slice(&a_bytes, &stream).unwrap();
        let d_b = DeviceBuffer::from_slice(&b_bytes, &stream).unwrap();

        kernels
            .lora_apply_bf16(
                &stream,
                d_x.as_ptr(),
                d_a.as_ptr(),
                d_b.as_ptr(),
                d_y.as_mut_ptr(),
                in_dim as i32,
                out_dim as i32,
                rank as i32,
                nt as i32,
                scale,
            )
            .unwrap();
        let mut y_gpu = vec![0.0f32; nt * out_dim];
        d_y.copy_to_host(&mut y_gpu, &stream).unwrap();
        stream.synchronize().unwrap();

        let mut y_ref = y0_h.clone();
        for t in 0..nt {
            let mut u = vec![0.0f32; rank];
            for r in 0..rank {
                let mut acc = 0.0f32;
                for j in 0..in_dim {
                    acc += x_h[t * in_dim + j] * a_bf[r * in_dim + j].to_f32();
                }
                u[r] = acc;
            }
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for r in 0..rank {
                    acc += u[r] * b_bf[o * rank + r].to_f32();
                }
                y_ref[t * out_dim + o] += scale * acc;
            }
        }

        let cos = cosine_sim(&y_gpu, &y_ref);
        let rel = rel_l2(&y_gpu, &y_ref);
        println!("  HIP LoRA (nt={nt}, in={in_dim}, out={out_dim}, r={rank}): cos={cos:.6}, rel={rel:.2e}");
        assert!(cos > 0.9999 && rel < 2e-3);
    }
}

#[test]
fn test_glm_moe_dsa_rope_indexer_and_flash_decode_hip() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    let n_head = 16usize;
    let d_nope = 192usize;
    let rope_dim = 64usize;
    let d_qk = d_nope + rope_dim;
    let kv_lora = 512usize;
    let idx_heads = 32usize;
    let idx_dim = 128usize;
    let page_size = 16usize;
    let seq_len = 160usize;
    let nt = 4usize;
    let start_pos = seq_len - nt;
    let top_k = 48usize;
    let num_pages = seq_len / page_size;
    let freq_base = 8_000_000.0f32;
    let kq_scale = 1.0f32 / (d_qk as f32).sqrt();
    let w_scale = 1.0f32 / ((idx_heads * idx_dim) as f32).sqrt();

    let rot_interleave = |src: &[f32], pos: usize| -> Vec<f32> {
        let half = rope_dim / 2;
        let mut out = vec![0.0f32; rope_dim];
        for p in 0..half {
            let x1 = src[2 * p];
            let x2 = src[2 * p + 1];
            let theta = (pos as f32) * freq_base.powf(-2.0 * (p as f32) / (rope_dim as f32));
            let (s, c) = theta.sin_cos();
            out[p] = x1 * c - x2 * s;
            out[half + p] = x2 * c + x1 * s;
        }
        out
    };

    // 1. Populate all `seq_len` historical tokens (`c_pages`, `k_pe_pages`, `idx_k_pages`)
    let kv_mqa_all: Vec<f32> = (0..seq_len * (kv_lora + rope_dim))
        .map(|i| 0.25 * ((i as f32) * 0.0173 + 0.1).sin())
        .collect();
    let ik_all: Vec<f32> = (0..seq_len * idx_dim)
        .map(|i| 0.35 * ((i as f32) * 0.0231 - 0.2).cos())
        .collect();
    let pids_all: Vec<i32> = (0..seq_len).map(|p| (p / page_size) as i32).collect();
    let poffs_all: Vec<i32> = (0..seq_len).map(|p| (p % page_size) as i32).collect();
    let bt_h: Vec<i32> = (0..num_pages).map(|p| p as i32).collect();

    let d_kv_mqa = DeviceBuffer::from_slice(&kv_mqa_all, &stream).unwrap();
    let mut d_kv_cmpr = DeviceBuffer::<f32>::alloc(seq_len * kv_lora).unwrap();
    let mut d_c_pages = DeviceBuffer::<u8>::alloc(num_pages * page_size * kv_lora).unwrap();
    let mut d_c_scales = DeviceBuffer::<f32>::alloc(num_pages * page_size).unwrap();
    let mut d_kpe_pages = DeviceBuffer::<u16>::alloc(num_pages * page_size * rope_dim).unwrap();
    let mut d_idxk_pages = DeviceBuffer::<u16>::alloc(num_pages * page_size * idx_dim).unwrap();
    let d_pids = DeviceBuffer::from_slice(&pids_all, &stream).unwrap();
    let d_poffs = DeviceBuffer::from_slice(&poffs_all, &stream).unwrap();
    let d_bt = DeviceBuffer::from_slice(&bt_h, &stream).unwrap();

    k.mla_split_kv_rope_append(
        &stream,
        d_kv_mqa.as_ptr(),
        d_kv_cmpr.as_mut_ptr(),
        d_kpe_pages.as_mut_ptr(),
        d_pids.as_ptr(),
        d_poffs.as_ptr(),
        kv_lora as i32,
        rope_dim as i32,
        page_size as i32,
        0,
        freq_base,
        seq_len as i32,
    )
    .unwrap();
    k.mla_kv_fp8_append(
        &stream,
        d_kv_cmpr.as_ptr(),
        d_c_pages.as_mut_ptr(),
        d_c_scales.as_mut_ptr(),
        d_pids.as_ptr(),
        d_poffs.as_ptr(),
        kv_lora as i32,
        page_size as i32,
        seq_len as i32,
    )
    .unwrap();

    // Populate `idx_k_pages` for `0..start_pos`, then test fused `iq`+`ik` on `start_pos..seq_len`
    let d_ik_all = DeviceBuffer::from_slice(&ik_all, &stream).unwrap();
    let mut d_dummy_iq = DeviceBuffer::<f32>::alloc(16).unwrap();
    k.dsa_idx_rope_append(
        &stream,
        d_dummy_iq.as_mut_ptr(),
        d_ik_all.as_ptr(),
        d_idxk_pages.as_mut_ptr(),
        d_pids.as_ptr(),
        d_poffs.as_ptr(),
        0,
        idx_dim as i32,
        rope_dim as i32,
        page_size as i32,
        0,
        freq_base,
        start_pos as i32,
    )
    .unwrap();

    let iq_raw: Vec<f32> = (0..nt * idx_heads * idx_dim)
        .map(|i| 0.3 * ((i as f32) * 0.0137).sin())
        .collect();
    let iw_h: Vec<f32> = (0..nt * idx_heads)
        .map(|i| 0.4 * ((i as f32) * 0.071).cos())
        .collect();
    let mut d_iq = DeviceBuffer::from_slice(&iq_raw, &stream).unwrap();
    let d_iw = DeviceBuffer::from_slice(&iw_h, &stream).unwrap();
    k.dsa_idx_rope_append(
        &stream,
        d_iq.as_mut_ptr(),
        unsafe { d_ik_all.as_ptr().add(start_pos * idx_dim) },
        d_idxk_pages.as_mut_ptr(),
        unsafe { d_pids.as_ptr().add(start_pos) },
        unsafe { d_poffs.as_ptr().add(start_pos) },
        idx_heads as i32,
        idx_dim as i32,
        rope_dim as i32,
        page_size as i32,
        start_pos as i32,
        freq_base,
        nt as i32,
    )
    .unwrap();

    let score_stride = 256usize;
    let mut d_scores = DeviceBuffer::<f32>::alloc(nt * score_stride).unwrap();
    let mut d_sel_idx = DeviceBuffer::<i32>::alloc(nt * top_k).unwrap();
    let mut d_sel_cnt = DeviceBuffer::<i32>::alloc(nt).unwrap();
    k.dsa_lightning_select(
        &stream,
        d_iq.as_ptr(),
        d_iw.as_ptr(),
        d_idxk_pages.as_ptr(),
        d_bt.as_ptr(),
        d_scores.as_mut_ptr(),
        score_stride as i32,
        d_sel_idx.as_mut_ptr(),
        d_sel_cnt.as_mut_ptr(),
        top_k as i32,
        idx_heads as i32,
        page_size as i32,
        top_k as i32,
        start_pos as i32,
        w_scale,
        nt as i32,
    )
    .unwrap();

    // 2. Test `mla_q_split_rope_interleave` + `mla_rope_flash_decode`
    let q_raw: Vec<f32> = (0..nt * n_head * d_qk)
        .map(|i| 0.28 * ((i as f32) * 0.0193).cos())
        .collect();
    let q_abs: Vec<f32> = (0..nt * n_head * kv_lora)
        .map(|i| 0.22 * ((i as f32) * 0.0113).sin())
        .collect();
    let d_q_raw = DeviceBuffer::from_slice(&q_raw, &stream).unwrap();
    let d_q_abs = DeviceBuffer::from_slice(&q_abs, &stream).unwrap();
    let mut d_q_nope = DeviceBuffer::<f32>::alloc(nt * n_head * d_nope).unwrap();
    let mut d_q_pe = DeviceBuffer::<f32>::alloc(nt * n_head * rope_dim).unwrap();
    let mut d_out = DeviceBuffer::<f32>::alloc(nt * n_head * kv_lora).unwrap();

    k.mla_q_split_rope_interleave(
        &stream,
        d_q_raw.as_ptr(),
        d_q_nope.as_mut_ptr(),
        d_q_pe.as_mut_ptr(),
        n_head as i32,
        d_nope as i32,
        rope_dim as i32,
        start_pos as i32,
        freq_base,
        nt as i32,
    )
    .unwrap();
    k.mla_rope_flash_decode(
        &stream,
        d_q_abs.as_ptr(),
        d_q_pe.as_ptr(),
        d_c_pages.as_ptr(),
        d_c_scales.as_ptr(),
        d_kpe_pages.as_ptr(),
        d_bt.as_ptr(),
        d_sel_idx.as_ptr(),
        d_sel_cnt.as_ptr(),
        top_k as i32,
        seq_len as i32,
        page_size as i32,
        n_head as i32,
        kq_scale,
        start_pos as i32,
        nt as i32,
        d_out.as_mut_ptr(),
    )
    .unwrap();

    let mut q_nope_gpu = vec![0.0f32; nt * n_head * d_nope];
    let mut q_pe_gpu = vec![0.0f32; nt * n_head * rope_dim];
    let mut sel_idx_gpu = vec![0i32; nt * top_k];
    let mut sel_cnt_gpu = vec![0i32; nt];
    let mut out_gpu = vec![0.0f32; nt * n_head * kv_lora];
    d_q_nope.copy_to_host(&mut q_nope_gpu, &stream).unwrap();
    d_q_pe.copy_to_host(&mut q_pe_gpu, &stream).unwrap();
    d_sel_idx.copy_to_host(&mut sel_idx_gpu, &stream).unwrap();
    d_sel_cnt.copy_to_host(&mut sel_cnt_gpu, &stream).unwrap();
    d_out.copy_to_host(&mut out_gpu, &stream).unwrap();
    stream.synchronize().unwrap();

    // Verify `q_nope` & `q_pe` against exact CPU `apply_rotary_pos_emb_interleave`
    for t in 0..nt {
        for h in 0..n_head {
            let th = t * n_head + h;
            let src = &q_raw[th * d_qk..(th + 1) * d_qk];
            let got_nope = &q_nope_gpu[th * d_nope..(th + 1) * d_nope];
            let got_pe = &q_pe_gpu[th * rope_dim..(th + 1) * rope_dim];
            let exp_pe = rot_interleave(&src[d_nope..], start_pos + t);
            assert!(rel_l2(got_nope, &src[..d_nope]) < 1e-7);
            let pe_err = rel_l2(got_pe, &exp_pe);
            assert!(pe_err < 1e-5, "q_pe rel_l2={pe_err}");
        }
    }

    // Verify `sel_counts` == `top_k` and exact CPU Flash-Decode parity over selected indices
    let mut kpe_ref = vec![0.0f32; seq_len * rope_dim];
    for p in 0..seq_len {
        let pe = rot_interleave(
            &kv_mqa_all[p * (kv_lora + rope_dim) + kv_lora..(p + 1) * (kv_lora + rope_dim)],
            p,
        );
        kpe_ref[p * rope_dim..(p + 1) * rope_dim].copy_from_slice(&pe);
    }
    let mut out_ref = vec![0.0f32; nt * n_head * kv_lora];
    for t in 0..nt {
        assert_eq!(sel_cnt_gpu[t] as usize, top_k);
        let sel = &sel_idx_gpu[t * top_k..(t + 1) * top_k];
        for &pos in sel {
            assert!(pos >= 0 && (pos as usize) <= start_pos + t);
        }
        for h in 0..n_head {
            let th = t * n_head + h;
            let qa = &q_abs[th * kv_lora..(th + 1) * kv_lora];
            let qp = &q_pe_gpu[th * rope_dim..(th + 1) * rope_dim];
            let mut logits = Vec::with_capacity(top_k);
            let mut mx = f32::NEG_INFINITY;
            for &pos_i in sel {
                let p = pos_i as usize;
                let c_row = &kv_mqa_all[p * (kv_lora + rope_dim)..p * (kv_lora + rope_dim) + kv_lora];
                let kpe_row = &kpe_ref[p * rope_dim..(p + 1) * rope_dim];
                let dc: f32 = qa.iter().zip(c_row.iter()).map(|(a, b)| a * b).sum();
                let dpe: f32 = qp.iter().zip(kpe_row.iter()).map(|(a, b)| a * b).sum();
                let s = (dc + dpe) * kq_scale;
                mx = mx.max(s);
                logits.push((p, s));
            }
            let mut z = 0.0f32;
            let dst = &mut out_ref[th * kv_lora..(th + 1) * kv_lora];
            for (p, s) in logits {
                let w = (s - mx).exp();
                z += w;
                let c_row = &kv_mqa_all[p * (kv_lora + rope_dim)..p * (kv_lora + rope_dim) + kv_lora];
                for d in 0..kv_lora {
                    dst[d] += w * c_row[d];
                }
            }
            for v in dst.iter_mut() {
                *v /= z;
            }
        }
    }
    let cos = cosine_sim(&out_gpu, &out_ref);
    let rel = rel_l2(&out_gpu, &out_ref);
    println!("  GLM-MoE-DSA RoPE MLA + unpooled DSA (seq={seq_len}, top_k={top_k}, nt={nt}): cos={cos:.6}, rel={rel:.3e}");
    assert!(cos > 0.9998 && rel < 1.2e-2);
}

#[test]
fn test_group_h_qsa_sparse_gqa_and_penalties() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    // 1. Verify `apply_token_penalties`
    let vocab_size = 512usize;
    let nt_pen = 3usize;
    let mut h_logits: Vec<f32> = (0..nt_pen * vocab_size)
        .map(|i| {
            if i % 97 == 0 {
                -1e30
            } else {
                2.5 * ((i as f32) * 0.137).sin()
            }
        })
        .collect();
    let pen_ids: Vec<u32> = vec![3, 17, 97, 255, 511];
    let pen_cnts: Vec<u32> = vec![1, 4, 2, 3, 1];
    let rep_p = 1.10f32;
    let pres_p = 0.60f32;
    let freq_p = 0.15f32;

    let mut ref_logits = h_logits.clone();
    for t in 0..nt_pen {
        for (&tok, &cnt) in pen_ids.iter().zip(pen_cnts.iter()) {
            let off = t * vocab_size + tok as usize;
            let mut v = ref_logits[off];
            if v.is_finite() && v > -1e29 {
                v = if v > 0.0 { v / rep_p } else { v * rep_p };
                v -= pres_p + freq_p * (cnt as f32);
                ref_logits[off] = v;
            }
        }
    }
    let mut d_logits = DeviceBuffer::from_slice(&h_logits, &stream).unwrap();
    let d_pids = DeviceBuffer::from_slice(&pen_ids, &stream).unwrap();
    let d_pcnts = DeviceBuffer::from_slice(&pen_cnts, &stream).unwrap();
    k.apply_token_penalties(
        &stream,
        d_logits.as_mut_ptr(),
        d_pids.as_ptr(),
        d_pcnts.as_ptr(),
        pen_ids.len() as i32,
        vocab_size as i32,
        nt_pen as i32,
        rep_p,
        pres_p,
        freq_p,
    )
    .unwrap();
    d_logits.copy_to_host(&mut h_logits, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&h_logits, &ref_logits) < 1e-6);

    // 2. Verify QSA unaligned chunked pooling + speculative snapshots + 4-head ReLU scoring + GQA-8 sparse FP8 Flash-Decode/Prefill
    let seq_len = 169usize; // 42 complete pools + 1 incomplete tail token
    let n_head = 16usize;
    let n_head_kv = 2usize;
    let head_dim = 256usize;
    let idx_dim = 128usize;
    let n_idx_h = 4usize;
    let rope_dim = 64usize;
    let freq_base = 10_000_000.0f32;
    let eps = 1e-6f32;
    let page_size = 16usize;
    let n_logical_pages = seq_len.div_ceil(page_size); // 11
    let num_phys_pages = 16usize;
    // Non-contiguous block table to verify paged addressing
    let block_table: Vec<i32> = (0..n_logical_pages)
        .map(|lp| ((lp * 3 + 5) % num_phys_pages) as i32)
        .collect();
    let page_ids: Vec<i32> = (0..seq_len)
        .map(|pos| block_table[pos / page_size])
        .collect();
    let page_offs: Vec<i32> = (0..seq_len).map(|pos| (pos % page_size) as i32).collect();

    let k_raw_all: Vec<f32> = (0..seq_len * idx_dim)
        .map(|i| 0.7 * ((i as f32) * 0.0213).sin() - 0.3 * ((i as f32) * 0.0079).cos())
        .collect();
    let k_norm_w: Vec<f32> = (0..idx_dim)
        .map(|d| 0.85 + 0.25 * ((d as f32) * 0.09).cos())
        .collect();
    let q_norm_w: Vec<f32> = (0..idx_dim)
        .map(|d| 0.90 + 0.20 * ((d as f32) * 0.07).sin())
        .collect();

    let d_kraw_all = DeviceBuffer::from_slice(&k_raw_all, &stream).unwrap();
    let d_knw = DeviceBuffer::from_slice(&k_norm_w, &stream).unwrap();
    let d_qnw = DeviceBuffer::from_slice(&q_norm_w, &stream).unwrap();
    let d_page_ids = DeviceBuffer::from_slice(&page_ids, &stream).unwrap();
    let d_page_offs = DeviceBuffer::from_slice(&page_offs, &stream).unwrap();
    let d_bt = DeviceBuffer::from_slice(&block_table, &stream).unwrap();
    let mut d_kpool = DeviceBuffer::<u16>::alloc(num_phys_pages * 4 * idx_dim).unwrap();
    d_kpool.zero_async(&stream).unwrap();
    let mut d_tail = DeviceBuffer::<f32>::alloc(3 * idx_dim).unwrap();
    d_tail.zero_async(&stream).unwrap();
    let snap_stride = 768i32;
    let mut d_snaps = DeviceBuffer::<f32>::alloc(5 * snap_stride as usize).unwrap();
    d_snaps.zero_async(&stream).unwrap();

    // Feed unaligned chunks: [0..7), [7..20), [20..150), and speculative 5-token chunk [150..155) + [155..169)
    for &(s0, chunk_nt, k_snaps) in &[(0usize, 7usize, 0i32), (7, 13, 0), (20, 130, 0), (150, 5, 4), (155, 14, 0)] {
        let snap_ptr = if k_snaps > 0 {
            d_snaps.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        k.qsa_update_kpool(
            &stream,
            unsafe { d_kraw_all.as_ptr().add(s0 * idx_dim) },
            d_knw.as_ptr(),
            d_tail.as_mut_ptr(),
            unsafe { d_page_ids.as_ptr().add(s0) },
            d_kpool.as_mut_ptr(),
            s0 as i32,
            chunk_nt as i32,
            rope_dim as i32,
            freq_base,
            eps,
            snap_ptr,
            snap_stride,
            k_snaps,
            num_phys_pages as i32,
        )
        .unwrap();
    }

    // Verify speculative tail snapshots captured at [150..155): snap s in 0..4 corresponds to end_pos = 151 + s
    let mut h_snaps = vec![0.0f32; 5 * snap_stride as usize];
    d_snaps.copy_to_host(&mut h_snaps, &stream).unwrap();
    stream.synchronize().unwrap();
    for s in 0..4usize {
        let snap_end = 150 + 1 + s;
        let rem = snap_end & 3;
        let blk_start = snap_end & !3;
        for m in 0..rem {
            let got = &h_snaps[s * snap_stride as usize + m * idx_dim..s * snap_stride as usize + (m + 1) * idx_dim];
            let exp = &k_raw_all[(blk_start + m) * idx_dim..(blk_start + m + 1) * idx_dim];
            assert!(rel_l2(got, exp) < 1e-6, "snap {s} tail slot {m} mismatch");
        }
    }

    // CPU reference for 42 pooled keys
    let rms_neox_rope = |vec128: &[f32], nw: &[f32], pos: usize| -> Vec<f32> {
        let ss: f32 = vec128.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / (idx_dim as f32) + eps).sqrt();
        let normed: Vec<f32> = vec128.iter().zip(nw.iter()).map(|(v, w)| v * scale * w).collect();
        let mut out = normed.clone();
        let half_r = rope_dim / 2;
        for d in 0..half_r {
            let theta = (pos as f32) * freq_base.powf(-2.0 * (d as f32) / (rope_dim as f32));
            let (sin_t, cos_t) = theta.sin_cos();
            out[d] = normed[d] * cos_t - normed[d + half_r] * sin_t;
            out[d + half_r] = normed[d] * sin_t + normed[d + half_r] * cos_t;
        }
        out
    };
    let n_pools_tot = seq_len / 4; // 42
    let mut kpool_cpu = vec![0.0f32; n_pools_tot * idx_dim];
    for p in 0..n_pools_tot {
        let mut mean = vec![0.0f32; idx_dim];
        for m in 0..4 {
            let row = &k_raw_all[(p * 4 + m) * idx_dim..(p * 4 + m + 1) * idx_dim];
            for d in 0..idx_dim {
                mean[d] += 0.25 * row[d];
            }
        }
        let rot = rms_neox_rope(&mean, &k_norm_w, p * 4);
        for d in 0..idx_dim {
            let bits = half::bf16::from_f32(rot[d]).to_bits();
            kpool_cpu[p * idx_dim + d] = half::bf16::from_bits(bits).to_f32();
        }
    }

    // Populate FP8 KV pages
    let k_seq: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
        .map(|i| 0.35 * ((i as f32) * 0.0171).cos())
        .collect();
    let v_seq: Vec<f32> = (0..seq_len * n_head_kv * head_dim)
        .map(|i| 0.40 * ((i as f32) * 0.0239).sin())
        .collect();
    let d_ks = DeviceBuffer::from_slice(&k_seq, &stream).unwrap();
    let d_vs = DeviceBuffer::from_slice(&v_seq, &stream).unwrap();
    let mut d_k_pages = DeviceBuffer::<u8>::alloc(num_phys_pages * page_size * n_head_kv * head_dim).unwrap();
    let mut d_v_pages = DeviceBuffer::<u8>::alloc(num_phys_pages * page_size * n_head_kv * head_dim).unwrap();
    let mut d_k_sc = DeviceBuffer::<f32>::alloc(num_phys_pages * page_size * n_head_kv).unwrap();
    let mut d_v_sc = DeviceBuffer::<f32>::alloc(num_phys_pages * page_size * n_head_kv).unwrap();
    k.kv_fp8_append(
        &stream,
        d_ks.as_ptr(),
        d_vs.as_ptr(),
        d_k_pages.as_mut_ptr(),
        d_v_pages.as_mut_ptr(),
        d_k_sc.as_mut_ptr(),
        d_v_sc.as_mut_ptr(),
        d_page_ids.as_ptr(),
        d_page_offs.as_ptr(),
        n_head_kv as i32,
        head_dim as i32,
        page_size as i32,
        seq_len as i32,
    )
    .unwrap();

    // Multi-query test: `nt_q = 19` (> 16, exercises 2 slices in `attn_gqa_sparse_fp8`) at `start_pos = 150`
    let nt_q = 19usize;
    let start_pos = seq_len - nt_q; // 150
    let top_k_pools = 12usize; // selects 12 * 4 + (0..3) = 48..51 tokens out of 151..169!
    let max_sel = top_k_pools * 4 + 3; // 51
    let pos_q: Vec<i32> = (0..nt_q).map(|t| (start_pos + t) as i32).collect();
    let iq_raw: Vec<f32> = (0..nt_q * n_idx_h * idx_dim)
        .map(|i| 0.5 * ((i as f32) * 0.0317).sin() + 0.2 * ((i as f32) * 0.0113).cos())
        .collect();
    let q_attn: Vec<f32> = (0..nt_q * n_head * head_dim)
        .map(|i| 0.3 * ((i as f32) * 0.0197).sin())
        .collect();

    let mut d_iq = DeviceBuffer::from_slice(&iq_raw, &stream).unwrap();
    let d_pos_q = DeviceBuffer::from_slice(&pos_q, &stream).unwrap();
    let d_q_attn = DeviceBuffer::from_slice(&q_attn, &stream).unwrap();
    let score_stride = 64usize;
    let mut d_scores = DeviceBuffer::<f32>::alloc(nt_q * score_stride).unwrap();
    let mut d_sel_idx = DeviceBuffer::<i32>::alloc(nt_q * max_sel).unwrap();
    let mut d_sel_cnt = DeviceBuffer::<i32>::alloc(nt_q).unwrap();
    let mut d_out = DeviceBuffer::<f32>::alloc(nt_q * n_head * head_dim).unwrap();

    k.qsa_prep_iq_rope(
        &stream,
        d_iq.as_mut_ptr(),
        d_qnw.as_ptr(),
        d_pos_q.as_ptr(),
        n_idx_h as i32,
        rope_dim as i32,
        freq_base,
        eps,
        nt_q as i32,
    )
    .unwrap();
    k.qsa_select_topk(
        &stream,
        d_iq.as_ptr(),
        d_kpool.as_ptr(),
        d_bt.as_ptr(),
        d_scores.as_mut_ptr(),
        score_stride as i32,
        d_sel_idx.as_mut_ptr(),
        d_sel_cnt.as_mut_ptr(),
        max_sel as i32,
        n_idx_h as i32,
        top_k_pools as i32,
        start_pos as i32,
        nt_q as i32,
        num_phys_pages as i32,
    )
    .unwrap();
    let kq_scale = 1.0f32 / (head_dim as f32).sqrt();
    k.attn_gqa_sparse_fp8(
        &stream,
        d_q_attn.as_ptr(),
        d_k_pages.as_ptr(),
        d_v_pages.as_ptr(),
        d_k_sc.as_ptr(),
        d_v_sc.as_ptr(),
        d_bt.as_ptr(),
        d_sel_idx.as_ptr(),
        d_sel_cnt.as_ptr(),
        max_sel as i32,
        seq_len as i32,
        n_head as i32,
        n_head_kv as i32,
        kq_scale,
        nt_q as u32,
        num_phys_pages as i32,
        d_out.as_mut_ptr(),
    )
    .unwrap();

    let mut h_scores = vec![0.0f32; nt_q * score_stride];
    let mut h_sel_idx = vec![0i32; nt_q * max_sel];
    let mut h_sel_cnt = vec![0i32; nt_q];
    let mut h_out = vec![0.0f32; nt_q * n_head * head_dim];
    d_scores.copy_to_host(&mut h_scores, &stream).unwrap();
    d_sel_idx.copy_to_host(&mut h_sel_idx, &stream).unwrap();
    d_sel_cnt.copy_to_host(&mut h_sel_cnt, &stream).unwrap();
    d_out.copy_to_host(&mut h_out, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut cpu_out = vec![0.0f32; nt_q * n_head * head_dim];
    for t in 0..nt_q {
        let causal_len = start_pos + t + 1;
        let vis_pools = causal_len / 4;
        let tail_len = causal_len & 3;
        // Check QSA ReLU 4-head pool scores against CPU reference
        let mut cpu_sc = vec![0.0f32; vis_pools];
        for h in 0..n_idx_h {
            let q_rot = rms_neox_rope(
                &iq_raw[(t * n_idx_h + h) * idx_dim..(t * n_idx_h + h + 1) * idx_dim],
                &q_norm_w,
                start_pos + t,
            );
            for p in 0..vis_pools {
                let kp = &kpool_cpu[p * idx_dim..(p + 1) * idx_dim];
                let dot: f32 = q_rot.iter().zip(kp.iter()).map(|(a, b)| a * b).sum();
                if dot > 0.0 {
                    cpu_sc[p] += dot;
                }
            }
        }
        let sc_err = rel_l2(&h_scores[t * score_stride..t * score_stride + vis_pools], &cpu_sc);
        assert!(sc_err < 1e-4, "QSA pool score mismatch at query {t}: {sc_err}");

        let cnt = h_sel_cnt[t] as usize;
        assert_eq!(cnt, top_k_pools * 4 + tail_len);
        let sel = &h_sel_idx[t * max_sel..t * max_sel + cnt];
        for &pos in sel {
            assert!(pos >= 0 && (pos as usize) < causal_len);
        }

        // CPU attention over selected positions
        for qh in 0..n_head {
            let kh = qh / (n_head / n_head_kv);
            let qv = &q_attn[(t * n_head + qh) * head_dim..(t * n_head + qh + 1) * head_dim];
            let mut mx = -1e30f32;
            let mut scs = Vec::with_capacity(cnt);
            for &pos_i in sel {
                let p = pos_i as usize;
                let kv = &k_seq[(p * n_head_kv + kh) * head_dim..(p * n_head_kv + kh + 1) * head_dim];
                let s: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
                mx = mx.max(s);
                scs.push((p, s));
            }
            let mut sum_e = 0.0f32;
            let dst = &mut cpu_out[(t * n_head + qh) * head_dim..(t * n_head + qh + 1) * head_dim];
            for (p, s) in scs {
                let w = (s - mx).exp();
                sum_e += w;
                let vv = &v_seq[(p * n_head_kv + kh) * head_dim..(p * n_head_kv + kh + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] += w * vv[d];
                }
            }
            for v in dst.iter_mut() {
                *v /= sum_e;
            }
        }
    }
    // Also run existing masked `attn_dkq256_fp8` on the exact same FP8 KV pages to verify < 1e-5 exact FP8 parity!
    let mut active_mask = vec![0u8; nt_q * seq_len];
    for t in 0..nt_q {
        let cnt = h_sel_cnt[t] as usize;
        for &pos_i in &h_sel_idx[t * max_sel..t * max_sel + cnt] {
            active_mask[t * seq_len + pos_i as usize] = 1;
        }
    }
    let d_mask = DeviceBuffer::from_slice(&active_mask, &stream).unwrap();
    let mut d_out_masked = DeviceBuffer::<f32>::alloc(nt_q * n_head * head_dim).unwrap();
    k.attn_dkq256_fp8(
        &stream,
        d_q_attn.as_ptr(),
        d_k_pages.as_ptr(),
        d_v_pages.as_ptr(),
        d_k_sc.as_ptr(),
        d_v_sc.as_ptr(),
        d_bt.as_ptr(),
        d_mask.as_ptr(),
        seq_len as i32,
        page_size as i32,
        n_head as i32,
        n_head_kv as i32,
        head_dim as i32,
        kq_scale,
        start_pos as i32,
        nt_q as u32,
        d_out_masked.as_mut_ptr(),
    )
    .unwrap();
    let mut h_out_masked = vec![0.0f32; nt_q * n_head * head_dim];
    d_out_masked.copy_to_host(&mut h_out_masked, &stream).unwrap();
    stream.synchronize().unwrap();

    let fp8_exact_err = rel_l2(&h_out, &h_out_masked);
    let attn_cos = cosine_sim(&h_out, &cpu_out);
    let attn_err = rel_l2(&h_out, &cpu_out);
    println!(
        "  Group H QSA Sparse GQA-8 FP8 (seq={seq_len}, top_k_pools={top_k_pools}, nt_q={nt_q}): vs_fp8_ref={fp8_exact_err:.3e}, cos_f32={attn_cos:.6}, rel_f32={attn_err:.3e}"
    );
    assert!(
        fp8_exact_err < 1e-5,
        "QSA sparse GQA FP8 diverged from masked FP8 reference: {fp8_exact_err}"
    );
    assert!(
        attn_cos > 0.999 && attn_err < 3.6e-2,
        "QSA sparse GQA FP8 vs F32 error too high: cos={attn_cos}, rel={attn_err}"
    );

    // Also verify GQA-4 (`n_head = 8, n_head_kv = 2 -> block = 128 < 256` threads) against masked `attn_dkq256_fp8`!
    let nh4 = 8usize;
    let q_attn4: Vec<f32> = (0..nt_q * nh4 * head_dim)
        .map(|i| 0.35 * ((i as f32) * 0.023 - 0.15).sin())
        .collect();
    let d_q4 = DeviceBuffer::from_slice(&q_attn4, &stream).unwrap();
    let mut d_out4 = DeviceBuffer::<f32>::alloc(nt_q * nh4 * head_dim).unwrap();
    let mut d_ref4 = DeviceBuffer::<f32>::alloc(nt_q * nh4 * head_dim).unwrap();
    k.attn_gqa_sparse_fp8(
        &stream,
        d_q4.as_ptr(),
        d_k_pages.as_ptr(),
        d_v_pages.as_ptr(),
        d_k_sc.as_ptr(),
        d_v_sc.as_ptr(),
        d_bt.as_ptr(),
        d_sel_idx.as_ptr(),
        d_sel_cnt.as_ptr(),
        max_sel as i32,
        seq_len as i32,
        nh4 as i32,
        n_head_kv as i32,
        kq_scale,
        nt_q as u32,
        num_phys_pages as i32,
        d_out4.as_mut_ptr(),
    )
    .unwrap();
    k.attn_dkq256_fp8(
        &stream,
        d_q4.as_ptr(),
        d_k_pages.as_ptr(),
        d_v_pages.as_ptr(),
        d_k_sc.as_ptr(),
        d_v_sc.as_ptr(),
        d_bt.as_ptr(),
        d_mask.as_ptr(),
        seq_len as i32,
        page_size as i32,
        nh4 as i32,
        n_head_kv as i32,
        head_dim as i32,
        kq_scale,
        start_pos as i32,
        nt_q as u32,
        d_ref4.as_mut_ptr(),
    )
    .unwrap();
    let mut h_out4 = vec![0.0f32; nt_q * nh4 * head_dim];
    let mut h_ref4 = vec![0.0f32; nt_q * nh4 * head_dim];
    d_out4.copy_to_host(&mut h_out4, &stream).unwrap();
    d_ref4.copy_to_host(&mut h_ref4, &stream).unwrap();
    stream.synchronize().unwrap();
    let gqa4_err = rel_l2(&h_out4, &h_ref4);
    println!("  Group H QSA Sparse GQA-4 (block=128) vs_fp8_ref={gqa4_err:.3e}");
    assert!(gqa4_err < 1e-5, "QSA sparse GQA-4 diverged from masked FP8 ref: {gqa4_err}");

    // Bounds-guard regression: verify out-of-bounds page_id/page_off (`[13494, 13495]`, `14337`, `-1`)
    // and all-`-inf` `argmax_mapped_prob` never trigger an amdgpu L2 VM protection fault (`HIP error 700`).
    let d_bad_pids = DeviceBuffer::from_slice(&[13494i32, -1i32, 14337i32, 14337i32], &stream).unwrap();
    let d_bad_poffs = DeviceBuffer::from_slice(&[13495i32, 0i32, 17i32, -3i32], &stream).unwrap();
    let d_bad_pos = DeviceBuffer::from_slice(&[13494i32, 13495i32, 13496i32, 13497i32], &stream).unwrap();
    let d_qf_small = DeviceBuffer::from_slice(&vec![0.25f32; 4 * n_head * head_dim * 2], &stream).unwrap();
    let d_kv_small = DeviceBuffer::from_slice(&vec![0.5f32; 4 * n_head_kv * head_dim], &stream).unwrap();
    let d_norm_256 = DeviceBuffer::from_slice(&vec![1.0f32; head_dim], &stream).unwrap();
    let mut d_qo_small = DeviceBuffer::<f32>::alloc(4 * n_head * head_dim).unwrap();
    let mut d_go_small = DeviceBuffer::<f32>::alloc(4 * n_head * head_dim).unwrap();
    k.qkv_prep_rope_kv_fp8_strided(
        &stream,
        d_qf_small.as_ptr(),
        d_kv_small.as_ptr(),
        d_kv_small.as_ptr(),
        d_norm_256.as_ptr(),
        d_norm_256.as_ptr(),
        d_bad_pos.as_ptr(),
        d_bad_pids.as_ptr(),
        d_bad_poffs.as_ptr(),
        d_qo_small.as_mut_ptr(),
        d_go_small.as_mut_ptr(),
        d_k_pages.as_mut_ptr(),
        d_v_pages.as_mut_ptr(),
        d_k_sc.as_mut_ptr(),
        d_v_sc.as_mut_ptr(),
        n_head as i32,
        n_head_kv as i32,
        head_dim as i32,
        rope_dim as i32,
        page_size as i32,
        freq_base,
        eps,
        4,
        (n_head_kv * head_dim) as i32,
        num_phys_pages as i32,
    )
    .unwrap();
    k.qsa_update_kpool(
        &stream,
        d_kraw_all.as_ptr(),
        d_knw.as_ptr(),
        d_tail.as_mut_ptr(),
        d_bad_pids.as_ptr(),
        d_kpool.as_mut_ptr(),
        0,
        4,
        rope_dim as i32,
        freq_base,
        eps,
        std::ptr::null_mut(),
        0,
        0,
        num_phys_pages as i32,
    )
    .unwrap();
    let mut bad_bt = vec![14337i32; 16];
    bad_bt[0] = 0;
    let d_bad_bt = DeviceBuffer::from_slice(&bad_bt, &stream).unwrap();
    k.qsa_select_topk(
        &stream,
        d_iq.as_ptr(),
        d_kpool.as_ptr(),
        d_bad_bt.as_ptr(),
        d_scores.as_mut_ptr(),
        score_stride as i32,
        d_sel_idx.as_mut_ptr(),
        d_sel_cnt.as_mut_ptr(),
        max_sel as i32,
        n_idx_h as i32,
        top_k_pools as i32,
        64,
        1,
        num_phys_pages as i32,
    )
    .unwrap();
    k.attn_gqa_sparse_fp8(
        &stream,
        d_q_attn.as_ptr(),
        d_k_pages.as_ptr(),
        d_v_pages.as_ptr(),
        d_k_sc.as_ptr(),
        d_v_sc.as_ptr(),
        d_bad_bt.as_ptr(),
        d_sel_idx.as_ptr(),
        d_sel_cnt.as_ptr(),
        max_sel as i32,
        80,
        n_head as i32,
        n_head_kv as i32,
        kq_scale,
        1,
        num_phys_pages as i32,
        d_out.as_mut_ptr(),
    )
    .unwrap();
    let neg_inf_logits = vec![f32::NEG_INFINITY; 16];
    let map_ids = vec![777i32; 16];
    let d_ninf = DeviceBuffer::from_slice(&neg_inf_logits, &stream).unwrap();
    let d_mids = DeviceBuffer::from_slice(&map_ids, &stream).unwrap();
    let mut d_aid = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_aprob = DeviceBuffer::<f32>::alloc(1).unwrap();
    k.argmax_mapped_prob(
        &stream,
        d_ninf.as_ptr(),
        d_mids.as_ptr(),
        d_aid.as_mut_ptr(),
        d_aprob.as_mut_ptr(),
        16,
        1,
    )
    .unwrap();
    let mut h_aid = [0i32; 1];
    let mut h_guarded_out = vec![0.0f32; n_head * head_dim];
    d_aid.copy_to_host(&mut h_aid, &stream).unwrap();
    d_out.copy_slice_to_host(0, &mut h_guarded_out, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(h_aid[0], 777);
    assert!(h_guarded_out.iter().all(|v| v.is_finite()));
    println!("  Group H OOB page & -inf argmax bounds guards verified clean (0 VM faults)");
}

#[test]
fn test_group_i_dsv41_and_dspark_kernels_parity() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    // --- 1. IQ2_XS, MXFP4, MXFP8 GEMM & WMMA + Bucketed MoE parity vs vec_dot_f32_ref ---
    let n_rows = 64usize;
    let n_cols = 256usize;
    let x_rows = 35usize; // exercises both mt=1/16 SIMT and mt>=17 WMMA paths
    let x_gemm: Vec<f32> = (0..x_rows * n_cols)
        .map(|i| 0.35 * ((i as f32) * 0.017).sin() - 0.12 * ((i as f32) * 0.009).cos())
        .collect();
    let d_x_gemm = DeviceBuffer::from_slice(&x_gemm, &stream).unwrap();

    let mut w_iq2xs = vec![0u8; n_rows * QuantType::IQ2_XS.row_bytes(n_cols)];
    for r in 0..n_rows {
        let rb = QuantType::IQ2_XS.row_bytes(n_cols);
        let row = &mut w_iq2xs[r * rb..(r + 1) * rb];
        let d_bits = half::f16::from_f32(0.08 + 0.01 * ((r % 7) as f32)).to_le_bytes();
        row[0] = d_bits[0];
        row[1] = d_bits[1];
        for (idx, b) in row[2..].iter_mut().enumerate() {
            *b = ((r * 37 + idx * 19 + 7) & 0xff) as u8;
        }
    }
    let mut w_mxfp4 = vec![0u8; n_rows * QuantType::MXFP4.row_bytes(n_cols)];
    let mut w_mxfp8 = vec![0u8; n_rows * QuantType::MXFP8.row_bytes(n_cols)];
    let src_f32: Vec<f32> = (0..n_rows * n_cols)
        .map(|i| 0.9 * ((i as f32) * 0.023).cos() + 0.2 * ((i as f32) * 0.011).sin())
        .collect();
    for r in 0..n_rows {
        let rb4 = QuantType::MXFP4.row_bytes(n_cols);
        airig_gguf::quant::quantize_row_mxfp4_imatrix(
            &src_f32[r * n_cols..(r + 1) * n_cols],
            None,
            &mut w_mxfp4[r * rb4..(r + 1) * rb4],
        );
        let rb8 = QuantType::MXFP8.row_bytes(n_cols);
        let row8 = &mut w_mxfp8[r * rb8..(r + 1) * rb8];
        for blk in 0..(n_cols / 32) {
            let bo = blk * 33;
            row8[bo] = (122 + ((r + blk) % 5)) as u8;
            for j in 0..32 {
                // valid non-NaN E4M3 codes avoiding 0x7f / 0xff
                let code = (((r * 13 + blk * 7 + j * 5) % 120) as u8)
                    | if ((r + j) & 1) != 0 { 0x80 } else { 0 };
                row8[bo + 1 + j] = code;
            }
        }
    }

    for (label, qt, w_bytes) in [
        ("IQ2_XS", QuantType::IQ2_XS, &w_iq2xs),
        ("MXFP4", QuantType::MXFP4, &w_mxfp4),
        ("MXFP8", QuantType::MXFP8, &w_mxfp8),
    ] {
        let rb = qt.row_bytes(n_cols);
        let d_w = DeviceBuffer::from_slice(w_bytes, &stream).unwrap();
        for &nt in &[1usize, 5, 35] {
            let mut cpu_y = vec![0.0f32; nt * n_rows];
            for t in 0..nt {
                let xt = &x_gemm[t * n_cols..(t + 1) * n_cols];
                for r in 0..n_rows {
                    cpu_y[t * n_rows + r] = vec_dot_f32_ref(qt, &w_bytes[r * rb..(r + 1) * rb], xt);
                }
            }
            let mut d_y = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
            k.gemm_quant(
                &stream,
                d_w.as_ptr(),
                d_x_gemm.as_ptr(),
                d_y.as_mut_ptr(),
                n_rows as i32,
                n_cols as i32,
                qt,
                nt as u32,
            )
            .unwrap();
            let mut gpu_y = vec![0.0f32; nt * n_rows];
            d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
            stream.synchronize().unwrap();
            let err = rel_l2(&gpu_y, &cpu_y);
            let tol = if nt >= 17 { 8e-3 } else { 1e-4 };
            assert!(err < tol, "{label} GEMM nt={nt} rel_l2={err:.3e} >= {tol}");
        }
    }
    println!("  Group I quants (IQ2_XS, MXFP4, MXFP8) GEMM & WMMA parity verified");

    // Bucketed WMMA MoE parity for IQ2_XS and MXFP4 (simulates both Trunk & DSpark MoE paths)
    let nt_moe = 32usize;
    let n_embd_moe = 256usize;
    let n_ff_moe = 256usize;
    let top_k_moe = 3usize;
    let swiglu_limit = 10.0f32;
    let x_moe: Vec<f32> = (0..nt_moe * n_embd_moe)
        .map(|i| 0.3 * ((i as f32) * 0.013).sin())
        .collect();
    let d_x_moe = DeviceBuffer::from_slice(&x_moe, &stream).unwrap();
    let d_active_slots = DeviceBuffer::from_slice(&[0i32], &stream).unwrap();
    let d_bkt_offs = DeviceBuffer::from_slice(&[0i32, (nt_moe * top_k_moe) as i32], &stream).unwrap();
    let assigns: Vec<i32> = (0..(nt_moe * top_k_moe) as i32).collect();
    let d_bkt_assign = DeviceBuffer::from_slice(&assigns, &stream).unwrap();
    let d_n_act = DeviceBuffer::from_slice(&[1i32], &stream).unwrap();
    let wts = vec![0.5f32; nt_moe * top_k_moe];
    let d_wts = DeviceBuffer::from_slice(&wts, &stream).unwrap();

    let rbi4xs = QuantType::IQ4_XS.row_bytes(n_embd_moe);
    let mut w_iq4xs = vec![0u8; 64 * rbi4xs];
    for (ri, row) in w_iq4xs.chunks_exact_mut(rbi4xs).enumerate() {
        let d16 = half::f16::from_f32(0.025).to_le_bytes();
        row[0..2].copy_from_slice(&d16);
        row[2..4].copy_from_slice(&0x5555u16.to_le_bytes()); // sh bits = 1 -> ls = 16 + sl (~24 -> -8..+8)
        for j in 4..8 {
            row[j] = 0xbb; // sl = 11 -> ls = 16 + 11 = 27 -> dl = d * -5; mix signs/magnitudes
        }
        for (j, b) in row[8..].iter_mut().enumerate() {
            *b = ((ri * 131 + j * 73 + 29) & 0xff) as u8;
        }
    }

    for (label, qt, wg_sub) in [
        ("IQ2_XS", QuantType::IQ2_XS, &w_iq2xs),
        ("MXFP4", QuantType::MXFP4, &w_mxfp4),
        ("IQ4_XS", QuantType::IQ4_XS, &w_iq4xs),
    ] {
        // w_gate, w_up, w_down: [256 rows, 256 cols] tiled from 64-row matrix
        let rbg = qt.row_bytes(n_embd_moe);
        let rbd = qt.row_bytes(n_ff_moe);
        let mut wg_bytes = vec![0u8; n_ff_moe * rbg];
        let mut wd_bytes = vec![0u8; n_embd_moe * rbd];
        for r in 0..n_ff_moe {
            wg_bytes[r * rbg..(r + 1) * rbg].copy_from_slice(&wg_sub[(r % 64) * rbg..(r % 64 + 1) * rbg]);
        }
        let wu_bytes = wg_bytes.clone();
        for r in 0..n_embd_moe {
            wd_bytes[r * rbd..(r + 1) * rbd].copy_from_slice(&wg_sub[(r % 64) * rbg..(r % 64 + 1) * rbg]);
        }
        let d_wg = DeviceBuffer::from_slice(&wg_bytes, &stream).unwrap();
        let d_wu = DeviceBuffer::from_slice(&wu_bytes, &stream).unwrap();
        let d_wd = DeviceBuffer::from_slice(&wd_bytes, &stream).unwrap();
        let mut d_hid = DeviceBuffer::<f32>::alloc(nt_moe * top_k_moe * n_ff_moe).unwrap();
        let mut d_out = DeviceBuffer::<f32>::alloc(nt_moe * n_embd_moe).unwrap();
        d_out.zero_async(&stream).unwrap();

        let exp_stride_gu = n_ff_moe * rbg;
        let exp_stride_dn = n_embd_moe * rbd;
        let max_m_cap = (nt_moe * top_k_moe) as u32;
        k.moe_wmma_gate_up_bucketed_clamped(
            &stream,
            d_wg.as_ptr(),
            exp_stride_gu,
            d_wu.as_ptr(),
            exp_stride_gu,
            d_active_slots.as_ptr(),
            d_bkt_offs.as_ptr(),
            d_bkt_assign.as_ptr(),
            d_n_act.as_ptr(),
            d_x_moe.as_ptr(),
            d_hid.as_mut_ptr(),
            n_embd_moe as i32,
            n_ff_moe as i32,
            top_k_moe as i32,
            qt,
            qt,
            1,
            1,
            max_m_cap,
            swiglu_limit,
        )
        .unwrap();
        k.moe_wmma_down_bucketed_atomic(
            &stream,
            d_wd.as_ptr(),
            exp_stride_dn,
            d_active_slots.as_ptr(),
            d_bkt_offs.as_ptr(),
            d_bkt_assign.as_ptr(),
            d_n_act.as_ptr(),
            d_wts.as_ptr(),
            d_hid.as_ptr(),
            d_out.as_mut_ptr(),
            n_embd_moe as i32,
            n_ff_moe as i32,
            top_k_moe as i32,
            qt,
            1,
            1,
            max_m_cap,
        )
        .unwrap();
        let mut gpu_out = vec![0.0f32; nt_moe * n_embd_moe];
        d_out.copy_to_host(&mut gpu_out, &stream).unwrap();
        stream.synchronize().unwrap();

        let mut cpu_out = vec![0.0f32; nt_moe * n_embd_moe];
        for t in 0..nt_moe {
            let xt = &x_moe[t * n_embd_moe..(t + 1) * n_embd_moe];
            let mut hid = vec![0.0f32; n_ff_moe];
            for r in 0..n_ff_moe {
                let g = vec_dot_f32_ref(qt, &wg_bytes[r * rbg..(r + 1) * rbg], xt).min(swiglu_limit);
                let u = vec_dot_f32_ref(qt, &wu_bytes[r * rbg..(r + 1) * rbg], xt).clamp(-swiglu_limit, swiglu_limit);
                hid[r] = (g / (1.0 + (-g).exp())) * u;
            }
            for r in 0..n_embd_moe {
                let dv = vec_dot_f32_ref(qt, &wd_bytes[r * rbd..(r + 1) * rbd], &hid);
                cpu_out[t * n_embd_moe + r] = dv * 1.5; // 3 identical experts * 0.5 weight
            }
        }
        let err = rel_l2(&gpu_out, &cpu_out);
        println!("    Group I MoE WMMA {label:6}: rel_l2={err:.3e}");
        assert!(err < 1.2e-2, "{label} MoE WMMA rel_l2={err:.3e}");
    }
    println!("  Group I MoE WMMA bucketed kernels (IQ2_XS, MXFP4 iu8, IQ4_XS iu8) verified");

    // --- 2. moe_topk_sqrtsoftplus_bias (384 experts, top_k = 6, norm = true, scale = 1.5) ---
    let n_exp = 384usize;
    let top_k = 6usize;
    let nt_r = 3usize;
    let router_logits: Vec<f32> = (0..nt_r * n_exp)
        .map(|i| -2.0 + 4.5 * ((i as f32) * 0.137).sin())
        .collect();
    let router_bias: Vec<f32> = (0..n_exp)
        .map(|e| 0.2 * ((e as f32) * 0.053).cos())
        .collect();
    let mut cpu_tidx = vec![0i32; nt_r * top_k];
    let mut cpu_twts = vec![0.0f32; nt_r * top_k];
    for t in 0..nt_r {
        let mut items: Vec<(f32, f32, usize)> = (0..n_exp)
            .map(|e| {
                let lr = router_logits[t * n_exp + e];
                let sp = if lr > 20.0 { lr } else { (lr.exp()).ln_1p() };
                let p = sp.max(0.0).sqrt();
                let sc = p + router_bias[e];
                (sc, p, e)
            })
            .collect();
        items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        let sum_p: f32 = items[..top_k].iter().map(|x| x.1).sum();
        for j in 0..top_k {
            cpu_tidx[t * top_k + j] = items[j].2 as i32;
            cpu_twts[t * top_k + j] = items[j].1 * (1.5 / sum_p.max(1e-20));
        }
    }
    let d_rl = DeviceBuffer::from_slice(&router_logits, &stream).unwrap();
    let d_rb = DeviceBuffer::from_slice(&router_bias, &stream).unwrap();
    let mut d_ti = DeviceBuffer::<i32>::alloc(nt_r * top_k).unwrap();
    let mut d_tw = DeviceBuffer::<f32>::alloc(nt_r * top_k).unwrap();
    k.moe_topk_sqrtsoftplus_bias(
        &stream,
        d_rl.as_ptr(),
        d_rb.as_ptr(),
        d_ti.as_mut_ptr(),
        d_tw.as_mut_ptr(),
        nt_r as i32,
        n_exp as i32,
        top_k as i32,
        true,
        1.5,
    )
    .unwrap();
    let mut gpu_ti = vec![0i32; nt_r * top_k];
    let mut gpu_tw = vec![0.0f32; nt_r * top_k];
    d_ti.copy_to_host(&mut gpu_ti, &stream).unwrap();
    d_tw.copy_to_host(&mut gpu_tw, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(gpu_ti, cpu_tidx);
    assert!(rel_l2(&gpu_tw, &cpu_twts) < 1e-6);

    // --- 3. dsv41_hc_sinkhorn + dsv41_hc_apply_pre (lagged null & non-null + rmsnorm) ---
    let nt_hc = 4usize;
    let embd_hc = 5120usize;
    let hc_eps = 1e-6f32;
    let mixes: Vec<f32> = (0..nt_hc * 24)
        .map(|i| 0.8 * ((i as f32) * 0.19).sin())
        .collect();
    let hc_scale = vec![0.12f32, 0.25f32, 0.31f32];
    let hc_base: Vec<f32> = (0..24).map(|i| -0.2 + 0.03 * (i as f32)).collect();
    let x_hc: Vec<f32> = (0..nt_hc * 4 * embd_hc)
        .map(|i| 0.5 * ((i as f32) * 0.011).cos())
        .collect();
    let norm_w: Vec<f32> = (0..embd_hc)
        .map(|i| 0.9 + 0.2 * ((i as f32) * 0.007).sin())
        .collect();

    let mut cpu_pre = vec![0.0f32; nt_hc * 4];
    let mut cpu_post = vec![0.0f32; nt_hc * 4];
    let mut cpu_comb = vec![0.0f32; nt_hc * 16];
    for t in 0..nt_hc {
        for s in 0..4 {
            let vp = mixes[t * 24 + s] * hc_scale[0] + hc_base[s];
            cpu_pre[t * 4 + s] = 1.0 / (1.0 + (-vp).exp()) + hc_eps;
            let vq = mixes[t * 24 + 4 + s] * hc_scale[1] + hc_base[4 + s];
            cpu_post[t * 4 + s] = 2.0 / (1.0 + (-vq).exp());
        }
        let mut c = [[0.0f32; 4]; 4];
        for src in 0..4 {
            let mut mx = f32::NEG_INFINITY;
            let mut v = [0.0f32; 4];
            for dst in 0..4 {
                let idx = 8 + src * 4 + dst;
                v[dst] = mixes[t * 24 + idx] * hc_scale[2] + hc_base[idx];
                mx = mx.max(v[dst]);
            }
            let mut sm = 0.0f32;
            for dst in 0..4 {
                c[dst][src] = (v[dst] - mx).exp();
                sm += c[dst][src];
            }
            for dst in 0..4 {
                c[dst][src] = c[dst][src] / sm + hc_eps;
            }
        }
        for dst in 0..4 {
            let s = hc_eps + (0..4).map(|src| c[dst][src]).sum::<f32>();
            for src in 0..4 {
                c[dst][src] /= s;
            }
        }
        for _ in 1..20 {
            for src in 0..4 {
                let s = hc_eps + (0..4).map(|dst| c[dst][src]).sum::<f32>();
                for dst in 0..4 {
                    c[dst][src] /= s;
                }
            }
            for dst in 0..4 {
                let s = hc_eps + (0..4).map(|src| c[dst][src]).sum::<f32>();
                for src in 0..4 {
                    c[dst][src] /= s;
                }
            }
        }
        for src in 0..4 {
            for dst in 0..4 {
                cpu_comb[t * 16 + src * 4 + dst] = c[dst][src];
            }
        }
    }

    let d_mix = DeviceBuffer::from_slice(&mixes, &stream).unwrap();
    let d_hcs = DeviceBuffer::from_slice(&hc_scale, &stream).unwrap();
    let d_hcb = DeviceBuffer::from_slice(&hc_base, &stream).unwrap();
    let mut d_pre = DeviceBuffer::<f32>::alloc(nt_hc * 4).unwrap();
    let mut d_post = DeviceBuffer::<f32>::alloc(nt_hc * 4).unwrap();
    let mut d_comb = DeviceBuffer::<f32>::alloc(nt_hc * 16).unwrap();
    k.dsv41_hc_sinkhorn(
        &stream,
        d_mix.as_ptr(),
        d_hcs.as_ptr(),
        d_hcb.as_ptr(),
        d_pre.as_mut_ptr(),
        d_post.as_mut_ptr(),
        d_comb.as_mut_ptr(),
        hc_eps,
        20,
        nt_hc as i32,
    )
    .unwrap();
    let d_xhc = DeviceBuffer::from_slice(&x_hc, &stream).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w, &stream).unwrap();
    let mut d_cur0 = DeviceBuffer::<f32>::alloc(nt_hc * embd_hc).unwrap();
    let mut d_cur1 = DeviceBuffer::<f32>::alloc(nt_hc * embd_hc).unwrap();
    k.dsv41_hc_apply_pre(
        &stream,
        d_xhc.as_ptr(),
        std::ptr::null(),
        d_nw.as_ptr(),
        d_cur0.as_mut_ptr(),
        embd_hc as i32,
        1e-20,
        nt_hc as i32,
    )
    .unwrap();
    k.dsv41_hc_apply_pre(
        &stream,
        d_xhc.as_ptr(),
        d_pre.as_ptr(),
        d_nw.as_ptr(),
        d_cur1.as_mut_ptr(),
        embd_hc as i32,
        1e-20,
        nt_hc as i32,
    )
    .unwrap();
    let mut gpu_pre = vec![0.0f32; nt_hc * 4];
    let mut gpu_post = vec![0.0f32; nt_hc * 4];
    let mut gpu_comb = vec![0.0f32; nt_hc * 16];
    let mut gpu_cur0 = vec![0.0f32; nt_hc * embd_hc];
    let mut gpu_cur1 = vec![0.0f32; nt_hc * embd_hc];
    d_pre.copy_to_host(&mut gpu_pre, &stream).unwrap();
    d_post.copy_to_host(&mut gpu_post, &stream).unwrap();
    d_comb.copy_to_host(&mut gpu_comb, &stream).unwrap();
    d_cur0.copy_to_host(&mut gpu_cur0, &stream).unwrap();
    d_cur1.copy_to_host(&mut gpu_cur1, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&gpu_pre, &cpu_pre) < 1e-6);
    assert!(rel_l2(&gpu_post, &cpu_post) < 1e-6);
    assert!(rel_l2(&gpu_comb, &cpu_comb) < 1e-5);

    let mut cpu_cur0 = vec![0.0f32; nt_hc * embd_hc];
    let mut cpu_cur1 = vec![0.0f32; nt_hc * embd_hc];
    for t in 0..nt_hc {
        let mut ss0 = 0.0f64;
        let mut ss1 = 0.0f64;
        for d in 0..embd_hc {
            let v0 = x_hc[t * 4 * embd_hc + d];
            let v1 = (0..4)
                .map(|s| cpu_pre[t * 4 + s] * x_hc[(t * 4 + s) * embd_hc + d])
                .sum::<f32>();
            cpu_cur0[t * embd_hc + d] = v0;
            cpu_cur1[t * embd_hc + d] = v1;
            ss0 += (v0 as f64) * (v0 as f64);
            ss1 += (v1 as f64) * (v1 as f64);
        }
        let inv0 = 1.0 / (ss0 / embd_hc as f64 + 1e-20).sqrt();
        let inv1 = 1.0 / (ss1 / embd_hc as f64 + 1e-20).sqrt();
        for d in 0..embd_hc {
            cpu_cur0[t * embd_hc + d] = ((cpu_cur0[t * embd_hc + d] as f64) * inv0) as f32 * norm_w[d];
            cpu_cur1[t * embd_hc + d] = ((cpu_cur1[t * embd_hc + d] as f64) * inv1) as f32 * norm_w[d];
        }
    }
    assert!(rel_l2(&gpu_cur0, &cpu_cur0) < 1e-5);
    assert!(rel_l2(&gpu_cur1, &cpu_cur1) < 1e-5);
    println!("  Group I lagged mHC Sinkhorn-20 & apply_pre parity verified");

    // --- 4. dsv41_engram_inject ---
    let nt_eng = 2usize;
    let mut eng_xhc = x_hc[..nt_eng * 4 * embd_hc].to_vec();
    let eng_kv: Vec<f32> = (0..nt_eng * 5 * embd_hc)
        .map(|i| 0.4 * ((i as f32) * 0.031).sin() - 0.1)
        .collect();
    let eng_gate: Vec<f32> = (0..4 * embd_hc)
        .map(|i| 0.7 * ((i as f32) * 0.029).cos())
        .collect();
    let d_eng_xhc = DeviceBuffer::from_slice(&eng_xhc, &stream).unwrap();
    let d_eng_kv = DeviceBuffer::from_slice(&eng_kv, &stream).unwrap();
    let d_eng_g = DeviceBuffer::from_slice(&eng_gate, &stream).unwrap();
    k.dsv41_engram_inject(
        &stream,
        d_eng_xhc.as_ptr() as *mut f32,
        d_eng_kv.as_ptr(),
        d_eng_g.as_ptr(),
        embd_hc as i32,
        1e-20,
        nt_eng as i32,
    )
    .unwrap();
    let mut gpu_eng_xhc = vec![0.0f32; eng_xhc.len()];
    d_eng_xhc.copy_to_host(&mut gpu_eng_xhc, &stream).unwrap();
    stream.synchronize().unwrap();
    for t in 0..nt_eng {
        let v_t = &eng_kv[(t * 5 + 4) * embd_hc..(t * 5 + 5) * embd_hc];
        for s in 0..4 {
            let xs = &mut eng_xhc[(t * 4 + s) * embd_hc..(t * 4 + s + 1) * embd_hc];
            let ks = &eng_kv[(t * 5 + s) * embd_hc..(t * 5 + s + 1) * embd_hc];
            let gs = &eng_gate[s * embd_hc..(s + 1) * embd_hc];
            let inv_x = 1.0 / (xs.iter().map(|&v| v * v).sum::<f32>() / embd_hc as f32 + 1e-20).sqrt();
            let inv_k = 1.0 / (ks.iter().map(|&v| v * v).sum::<f32>() / embd_hc as f32 + 1e-20).sqrt();
            let mut dot = 0.0f32;
            for d in 0..embd_hc {
                dot += (xs[d] * inv_x) * (ks[d] * inv_k) * gs[d];
            }
            dot /= (embd_hc as f32).sqrt();
            let shaped = dot.abs().max(1e-6).sqrt().copysign(dot);
            let gate = 1.0 / (1.0 + (-shaped).exp());
            for d in 0..embd_hc {
                xs[d] += gate * v_t[d];
            }
        }
    }
    assert!(rel_l2(&gpu_eng_xhc, &eng_xhc) < 1e-5);

    // --- 5. dsv41_rope_tail (YaRN + inverse round-trip) ---
    let n_q_h = 8usize;
    let hd = 512usize;
    let rope_orig: Vec<f32> = (0..2 * n_q_h * hd)
        .map(|i| ((i as f32) * 0.043).sin())
        .collect();
    let d_rope = DeviceBuffer::from_slice(&rope_orig, &stream).unwrap();
    let d_pos = DeviceBuffer::from_slice(&[37i32, 215i32], &stream).unwrap();
    k.dsv41_rope_tail(
        &stream,
        d_rope.as_ptr() as *mut f32,
        d_pos.as_ptr(),
        n_q_h as i32,
        hd as i32,
        64,
        160000.0,
        32.0,
        32768,
        32.0,
        1.0,
        false,
        2,
    )
    .unwrap();
    let mut rope_fwd = vec![0.0f32; rope_orig.len()];
    d_rope.copy_to_host(&mut rope_fwd, &stream).unwrap();
    stream.synchronize().unwrap();
    for v in 0..(2 * n_q_h) {
        assert_eq!(&rope_fwd[v * hd..v * hd + 448], &rope_orig[v * hd..v * hd + 448]);
    }
    k.dsv41_rope_tail(
        &stream,
        d_rope.as_ptr() as *mut f32,
        d_pos.as_ptr(),
        n_q_h as i32,
        hd as i32,
        64,
        160000.0,
        32.0,
        32768,
        32.0,
        1.0,
        true,
        2,
    )
    .unwrap();
    let mut rope_rt = vec![0.0f32; rope_orig.len()];
    d_rope.copy_to_host(&mut rope_rt, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(rel_l2(&rope_rt, &rope_orig) < 1e-5);
    println!("  Group I Engram inject & YaRN tail RoPE forward/inverse round-trip verified");

    // --- 6. dsv41_compressor_pool_r2 (odd start_pos=1 + nt=3 -> 2 new blocks [0, 1]) ---
    let dim_c = 512usize;
    let rem_ckv: Vec<f32> = (0..dim_c).map(|d| 0.3 * ((d as f32) * 0.05).sin()).collect();
    let rem_cgate: Vec<f32> = (0..dim_c).map(|d| 0.2 * ((d as f32) * 0.07).cos()).collect();
    let batch_ckv: Vec<f32> = (0..3 * dim_c).map(|i| 0.4 * ((i as f32) * 0.03).cos()).collect();
    let batch_cgate: Vec<f32> = (0..3 * dim_c).map(|i| -0.1 + 0.3 * ((i as f32) * 0.04).sin()).collect();
    let comp_nw: Vec<f32> = (0..dim_c).map(|d| 1.0 + 0.1 * ((d as f32) * 0.02).sin()).collect();

    let d_rckv = DeviceBuffer::from_slice(&rem_ckv, &stream).unwrap();
    let d_rcg = DeviceBuffer::from_slice(&rem_cgate, &stream).unwrap();
    let d_bckv = DeviceBuffer::from_slice(&batch_ckv, &stream).unwrap();
    let d_bcg = DeviceBuffer::from_slice(&batch_cgate, &stream).unwrap();
    let d_cnw = DeviceBuffer::from_slice(&comp_nw, &stream).unwrap();
    let mut d_clat = DeviceBuffer::<f32>::alloc(2 * dim_c).unwrap();
    let mut d_ck_cache = DeviceBuffer::<u16>::alloc(4 * dim_c).unwrap();
    k.dsv41_compressor_pool_r2(
        &stream,
        d_bckv.as_ptr(),
        d_bcg.as_ptr(),
        d_cnw.as_ptr(),
        d_rckv.as_ptr(),
        d_rcg.as_ptr(),
        d_clat.as_mut_ptr(),
        d_ck_cache.as_mut_ptr(),
        dim_c as i32,
        1, // start_pos=1 => block_start=0 covering (rem, batch[0]) and block 1 covering (batch[1], batch[2])
        64,
        160000.0,
        32.0,
        32768,
        32.0,
        1.0,
        1e-20,
        2,
    )
    .unwrap();
    let mut gpu_clat = vec![0.0f32; 2 * dim_c];
    let mut gpu_ck = vec![0u16; 2 * dim_c];
    d_clat.copy_to_host(&mut gpu_clat, &stream).unwrap();
    d_ck_cache.copy_slice_to_host(0, &mut gpu_ck, &stream).unwrap();
    stream.synchronize().unwrap();

    for blk in 0..2 {
        let (v0, g0) = if blk == 0 {
            (&rem_ckv[..], &rem_cgate[..])
        } else {
            (&batch_ckv[dim_c..2 * dim_c], &batch_cgate[dim_c..2 * dim_c])
        };
        let (v1, g1) = if blk == 0 {
            (&batch_ckv[..dim_c], &batch_cgate[..dim_c])
        } else {
            (&batch_ckv[2 * dim_c..3 * dim_c], &batch_cgate[2 * dim_c..3 * dim_c])
        };
        let mut pooled = vec![0.0f32; dim_c];
        for d in 0..dim_c {
            let mx = g0[d].max(g1[d]);
            let e0 = (g0[d] - mx).exp();
            let e1 = (g1[d] - mx).exp();
            pooled[d] = (e0 * v0[d] + e1 * v1[d]) / (e0 + e1);
        }
        let ss: f32 = pooled.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / dim_c as f32 + 1e-20).sqrt();
        for d in 0..dim_c {
            let cpu_lat = pooled[d] * inv * comp_nw[d];
            assert!((gpu_clat[blk * dim_c + d] - cpu_lat).abs() < 1e-4);
            if d < dim_c - 64 {
                let ck_f = half::f16::from_bits(gpu_ck[blk * dim_c + d]).to_f32();
                assert!((ck_f - cpu_lat).abs() < 2e-3);
            }
        }
    }

    // --- 7. dsv41_indexer_score + cand_pool + radix_topk + mla_attn_512 (Trunk & DSpark modes) ---
    let n_comp = 24usize;
    let compress_ratio = 2usize;
    let swa = 128usize;
    let pos_q = 140i32; // eligible blocks satisfy (p + 1) * 2 <= 140 - 127 = 13 => p in 0..=5 (6 eligible blocks)
    let iq: Vec<f32> = (0..32 * 128).map(|i| 0.25 * ((i as f32) * 0.07).sin()).collect();
    let iw: Vec<f32> = (0..32).map(|h| 0.5 + 0.1 * (h as f32)).collect();
    let idx_k: Vec<u16> = (0..n_comp * 128)
        .map(|i| half::f16::from_f32(0.3 * ((i as f32) * 0.041).cos()).to_bits())
        .collect();
    let comp_kv: Vec<u16> = (0..n_comp * 512)
        .map(|i| half::f16::from_f32(0.2 * ((i as f32) * 0.019).sin()).to_bits())
        .collect();

    let d_iq = DeviceBuffer::from_slice(&iq, &stream).unwrap();
    let d_iw = DeviceBuffer::from_slice(&iw, &stream).unwrap();
    let d_idx_k = DeviceBuffer::from_slice(&idx_k, &stream).unwrap();
    let d_comp_kv = DeviceBuffer::from_slice(&comp_kv, &stream).unwrap();
    let d_qpos = DeviceBuffer::from_slice(&[pos_q], &stream).unwrap();
    let mut d_isc = DeviceBuffer::<f32>::alloc(n_comp).unwrap();
    let mut d_cand_sc = DeviceBuffer::<f32>::alloc(3).unwrap();
    let mut d_cand_m = DeviceBuffer::<u8>::alloc(3).unwrap();
    let mut d_sel = DeviceBuffer::<i32>::alloc(4).unwrap();

    k.dsv41_indexer_score(
        &stream,
        d_iq.as_ptr(),
        d_iw.as_ptr(),
        d_idx_k.as_ptr(),
        std::ptr::null(),
        d_qpos.as_ptr(),
        d_isc.as_mut_ptr(),
        n_comp as i32,
        n_comp as i32,
        32,
        compress_ratio as i32,
        swa as i32,
        8,
        3,
        1.0 / 64.0,
        1,
    )
    .unwrap();
    k.dsv41_indexer_cand_pool(&stream, d_isc.as_ptr(), d_cand_sc.as_mut_ptr(), n_comp as i32, n_comp as i32, 3, 8, 1)
        .unwrap();
    k.dsv41_radix_topk(
        &stream,
        d_cand_sc.as_ptr(),
        std::ptr::null_mut(),
        d_cand_m.as_mut_ptr(),
        3,
        3,
        2,
        1,
        -1e20,
    )
    .unwrap();
    k.dsv41_radix_topk(
        &stream,
        d_isc.as_ptr(),
        d_sel.as_mut_ptr(),
        std::ptr::null_mut(),
        n_comp as i32,
        n_comp as i32,
        4,
        1,
        -1e20,
    )
    .unwrap();

    let mut gpu_isc = vec![0.0f32; n_comp];
    let mut gpu_sel = vec![0i32; 4];
    let mut gpu_cm = vec![0u8; 3];
    d_isc.copy_to_host(&mut gpu_isc, &stream).unwrap();
    d_sel.copy_to_host(&mut gpu_sel, &stream).unwrap();
    d_cand_m.copy_to_host(&mut gpu_cm, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut cpu_isc = vec![f32::NEG_INFINITY; n_comp];
    for p in 0..n_comp {
        if (p + 1) * compress_ratio - 1 < (pos_q as usize) - swa + 1 {
            let mut ts = 0.0f32;
            for h in 0..32 {
                let mut dot = 0.0f32;
                for d in 0..128 {
                    let kv = half::f16::from_bits(idx_k[p * 128 + d]).to_f32();
                    dot += iq[h * 128 + d] * kv;
                }
                if dot > 0.0 {
                    ts += iw[h] * (1.0 / 64.0) * dot;
                }
            }
            cpu_isc[p] = ts;
        }
        if cpu_isc[p].is_finite() {
            assert!((gpu_isc[p] - cpu_isc[p]).abs() < 1e-3);
        } else {
            assert!(gpu_isc[p] <= -1e29);
        }
    }
    assert_eq!(gpu_cm, vec![1u8, 0u8, 0u8]);
    let mut ranked: Vec<(f32, usize)> = (0..6).map(|p| (cpu_isc[p], p)).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    let expected_set: std::collections::HashSet<i32> = ranked[..4].iter().map(|x| x.1 as i32).collect();
    let got_set: std::collections::HashSet<i32> = gpu_sel.iter().copied().collect();
    assert_eq!(got_set, expected_set);

    // Trunk MLA-512 attention with ring + batch + compressed KV + attn_sinks
    let ring_cap = 128usize;
    let raw_ring_f32: Vec<f32> = (0..ring_cap * 512).map(|i| 0.2 * ((i as f32) * 0.013).cos()).collect();
    let raw_batch_f32: Vec<f32> = (0..512).map(|i| 0.25 * ((i as f32) * 0.029).sin()).collect();
    let d_rr_f32 = DeviceBuffer::from_slice(&raw_ring_f32, &stream).unwrap();
    let d_rb_f32 = DeviceBuffer::from_slice(&raw_batch_f32, &stream).unwrap();
    let mut d_rr = DeviceBuffer::<u16>::alloc(ring_cap * 512).unwrap();
    let mut d_rb_kv = DeviceBuffer::<u16>::alloc(512).unwrap();
    k.dsv41_store_kv_fp16(&stream, d_rr_f32.as_ptr(), d_rr.as_mut_ptr(), 0, 512, 127, ring_cap as i32)
        .unwrap();
    k.dsv41_store_kv_fp16(&stream, d_rb_f32.as_ptr(), d_rb_kv.as_mut_ptr(), 0, 512, 0, 1)
        .unwrap();
    let q_attn: Vec<f32> = (0..64 * 512).map(|i| 0.15 * ((i as f32) * 0.017).sin()).collect();
    let sinks: Vec<f32> = (0..64).map(|h| -1.5 + 0.05 * (h as f32)).collect();
    let d_qa = DeviceBuffer::from_slice(&q_attn, &stream).unwrap();
    let d_sinks = DeviceBuffer::from_slice(&sinks, &stream).unwrap();
    let mut d_aout = DeviceBuffer::<f32>::alloc(64 * 512).unwrap();
    let kq_scale = 1.0 / (512.0f32).sqrt();
    k.dsv41_mla_attn_512(
        &stream,
        d_qa.as_ptr(),
        d_rr.as_ptr(),
        d_rb_kv.as_ptr(),
        d_comp_kv.as_ptr(),
        d_sel.as_ptr(),
        d_sinks.as_ptr(),
        d_aout.as_mut_ptr(),
        64,
        ring_cap as i32,
        pos_q,
        swa as i32,
        4,
        n_comp as i32,
        kq_scale,
        false,
        1,
    )
    .unwrap();
    let mut gpu_aout = vec![0.0f32; 64 * 512];
    d_aout.copy_to_host(&mut gpu_aout, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut cpu_aout = vec![0.0f32; 64 * 512];
    for qh in 0..64 {
        let mut keys: Vec<Vec<f32>> = Vec::new();
        for kp in (pos_q - 127)..=pos_q {
            if kp < pos_q {
                let off = ((kp as usize) & 127) * 512;
                keys.push((0..512).map(|d| half::f16::from_f32(raw_ring_f32[off + d]).to_f32()).collect());
            } else {
                keys.push((0..512).map(|d| half::f16::from_f32(raw_batch_f32[d]).to_f32()).collect());
            }
        }
        for &cp in &gpu_sel {
            let off = (cp as usize) * 512;
            keys.push((0..512).map(|d| half::f16::from_bits(comp_kv[off + d]).to_f32()).collect());
        }
        let scores: Vec<f32> = keys
            .iter()
            .map(|kv| {
                let mut dot = 0.0f32;
                for d in 0..512 {
                    dot += q_attn[qh * 512 + d] * kv[d];
                }
                dot * kq_scale
            })
            .collect();
        let mut mx = sinks[qh];
        for &sc in &scores {
            mx = mx.max(sc);
        }
        let weights: Vec<f32> = scores.iter().map(|&sc| (sc - mx).exp()).collect();
        let denom = weights.iter().sum::<f32>() + (sinks[qh] - mx).exp();
        for d in 0..512 {
            let num: f32 = weights.iter().zip(keys.iter()).map(|(&w, kv)| w * kv[d]).sum();
            cpu_aout[qh * 512 + d] = num / denom;
        }
    }
    assert!(rel_l2(&gpu_aout, &cpu_aout) < 1e-4);

    // DSpark Mode B bidirectional 5-token block attention check (`anchor_pos = 10, nt = 5`)
    let q5: Vec<f32> = (0..5 * 64 * 512).map(|i| 0.12 * ((i as f32) * 0.011).cos()).collect();
    let kv5_f32: Vec<f32> = (0..5 * 512).map(|i| 0.18 * ((i as f32) * 0.023).sin()).collect();
    let d_q5 = DeviceBuffer::from_slice(&q5, &stream).unwrap();
    let d_kv5_f32 = DeviceBuffer::from_slice(&kv5_f32, &stream).unwrap();
    let mut d_kv5 = DeviceBuffer::<u16>::alloc(5 * 512).unwrap();
    let mut d_out5 = DeviceBuffer::<f32>::alloc(5 * 64 * 512).unwrap();
    k.dsv41_store_kv_fp16(&stream, d_kv5_f32.as_ptr(), d_kv5.as_mut_ptr(), 0, 512, 0, 5)
        .unwrap();
    k.dsv41_mla_attn_512(
        &stream,
        d_q5.as_ptr(),
        d_rr.as_ptr(),
        d_kv5.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        d_sinks.as_ptr(),
        d_out5.as_mut_ptr(),
        64,
        ring_cap as i32,
        10,
        swa as i32,
        0,
        0,
        kq_scale,
        true,
        5,
    )
    .unwrap();
    let mut gpu_out5 = vec![0.0f32; 5 * 64 * 512];
    d_out5.copy_to_host(&mut gpu_out5, &stream).unwrap();
    stream.synchronize().unwrap();
    // Verify token t=0 attends bidirectionally to kv_blk[4] at head 0
    let mut keys0 = Vec::new();
    for kp in 0..10 {
        keys0.push((0..512).map(|d| half::f16::from_f32(raw_ring_f32[kp * 512 + d]).to_f32()).collect::<Vec<_>>());
    }
    for kp in 0..5 {
        keys0.push((0..512).map(|d| half::f16::from_f32(kv5_f32[kp * 512 + d]).to_f32()).collect::<Vec<_>>());
    }
    let sc0: Vec<f32> = keys0
        .iter()
        .map(|kv| (0..512).map(|d| q5[d] * kv[d]).sum::<f32>() * kq_scale)
        .collect();
    let mut mx0 = sinks[0];
    for &s in &sc0 {
        mx0 = mx0.max(s);
    }
    let w0: Vec<f32> = sc0.iter().map(|&s| (s - mx0).exp()).collect();
    let den0 = w0.iter().sum::<f32>() + (sinks[0] - mx0).exp();
    let cpu_h0: Vec<f32> = (0..512)
        .map(|d| w0.iter().zip(keys0.iter()).map(|(&w, kv)| w * kv[d]).sum::<f32>() / den0)
        .collect();
    assert!(rel_l2(&gpu_out5[..512], &cpu_h0) < 1e-4);

    // --- 8. dsv41_markov_add_bf16 ---
    let vocab_m = 517usize;
    let rank_m = 256usize;
    let mw1_bf16: Vec<u16> = (0..vocab_m * rank_m)
        .map(|i| half::bf16::from_f32(0.25 * ((i as f32) * 0.019).sin()).to_bits())
        .collect();
    let mw2_bf16: Vec<u16> = (0..vocab_m * rank_m)
        .map(|i| half::bf16::from_f32(0.35 * ((i as f32) * 0.027).cos()).to_bits())
        .collect();
    let base_logits: Vec<f32> = (0..vocab_m).map(|i| 0.1 * ((i as f32) * 0.03).sin()).collect();
    let prev_id = 42i32;

    let d_mw1 = DeviceBuffer::from_slice(&mw1_bf16, &stream).unwrap();
    let d_mw2 = DeviceBuffer::from_slice(&mw2_bf16, &stream).unwrap();
    let d_mlogits = DeviceBuffer::from_slice(&base_logits, &stream).unwrap();
    let d_prev = DeviceBuffer::from_slice(&[prev_id], &stream).unwrap();
    k.dsv41_markov_add_bf16(
        &stream,
        d_mw1.as_ptr() as *const u8,
        d_mw2.as_ptr() as *const u8,
        d_prev.as_ptr(),
        -1,
        d_mlogits.as_ptr() as *mut f32,
        vocab_m as i32,
        rank_m as i32,
    )
    .unwrap();
    let mut gpu_mlogits = vec![0.0f32; vocab_m];
    d_mlogits.copy_to_host(&mut gpu_mlogits, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut cpu_mlogits = base_logits.clone();
    let h_vec: Vec<f32> = (0..rank_m)
        .map(|j| half::bf16::from_bits(mw1_bf16[prev_id as usize * rank_m + j]).to_f32())
        .collect();
    for v in 0..vocab_m {
        let mut dot = 0.0f32;
        for j in 0..rank_m {
            dot += half::bf16::from_bits(mw2_bf16[v * rank_m + j]).to_f32() * h_vec[j];
        }
        cpu_mlogits[v] += dot;
    }
    assert!(rel_l2(&gpu_mlogits, &cpu_mlogits) < 1e-5);

    // --- 9. dsv41_dspark_conf_f32 ---
    let n_embd_c = 5120usize;
    let h_norm_c: Vec<f32> = (0..n_embd_c)
        .map(|i| 0.2 * ((i as f32) * 0.013).sin())
        .collect();
    let conf_proj_c: Vec<f32> = (0..(n_embd_c + rank_m))
        .map(|i| 0.05 * ((i as f32) * 0.011).cos())
        .collect();
    let d_h_norm_c = DeviceBuffer::from_slice(&h_norm_c, &stream).unwrap();
    let d_conf_proj_c = DeviceBuffer::from_slice(&conf_proj_c, &stream).unwrap();
    let mut d_conf_out = DeviceBuffer::<f32>::alloc(2).unwrap();

    // Test both d_prev_tok == null (immediate) and d_prev_tok != null paths.
    k.dsv41_dspark_conf(
        &stream,
        d_h_norm_c.as_ptr(),
        d_mw1.as_ptr() as *const u8,
        std::ptr::null(),
        prev_id,
        d_conf_proj_c.as_ptr(),
        d_conf_out.as_mut_ptr(),
        n_embd_c as i32,
        rank_m as i32,
        vocab_m as i32,
    )
    .unwrap();
    k.dsv41_dspark_conf(
        &stream,
        d_h_norm_c.as_ptr(),
        d_mw1.as_ptr() as *const u8,
        d_prev.as_ptr(),
        -1,
        d_conf_proj_c.as_ptr(),
        unsafe { d_conf_out.as_mut_ptr().add(1) },
        n_embd_c as i32,
        rank_m as i32,
        vocab_m as i32,
    )
    .unwrap();
    let mut gpu_conf = [0.0f32; 2];
    d_conf_out.copy_to_host(&mut gpu_conf, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut cpu_dot = 0.0f32;
    for i in 0..n_embd_c {
        cpu_dot += h_norm_c[i] * conf_proj_c[i];
    }
    for j in 0..rank_m {
        cpu_dot += h_vec[j] * conf_proj_c[n_embd_c + j];
    }
    let cpu_conf = 1.0f32 / (1.0f32 + (-cpu_dot).exp());
    assert!((gpu_conf[0] - cpu_conf).abs() < 1e-5, "imm conf mismatch: {} vs {}", gpu_conf[0], cpu_conf);
    assert!((gpu_conf[1] - cpu_conf).abs() < 1e-5, "dev conf mismatch: {} vs {}", gpu_conf[1], cpu_conf);
    println!("  Group I compressor_r2, indexer, mla_attn_512 (Trunk+DSpark), markov_add_bf16, & dspark_conf verified!");
}

fn synth_q6_k_matrix(n_rows: usize, n_cols: usize) -> Vec<u8> {
    assert_eq!(n_cols % 256, 0);
    let rb = QuantType::Q6_K.row_bytes(n_cols);
    let n_blks = n_cols / 256;
    let mut out = vec![0u8; n_rows * rb];
    for r in 0..n_rows {
        let row = &mut out[r * rb..(r + 1) * rb];
        for b in 0..n_blks {
            let blk = &mut row[b * 210..(b + 1) * 210];
            let mut h = ((r as u64).wrapping_mul(6364136223846793005)) ^ ((b as u64) * 1442695040888963407);
            for dst in &mut blk[0..192] {
                h = h.wrapping_mul(6364136223846793005).wrapping_add(1);
                *dst = (h >> 24) as u8;
            }
            for sc in &mut blk[192..208] {
                h = h.wrapping_mul(6364136223846793005).wrapping_add(3);
                let v = (((h >> 24) as i8) % 23) + if (h & 1) == 0 { 1 } else { -1 };
                *sc = v as u8;
            }
            let d = half::f16::from_f32(0.015 + 0.005 * ((r % 7) as f32));
            blk[208..210].copy_from_slice(&d.to_le_bytes());
        }
    }
    out
}

#[test]
fn test_head_screen_2bit_wmma_and_rescore_parity() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    let n_rows = 4096usize;
    let n_cols = 512usize;
    let nt = 5usize;
    let markov_rank = 64usize;

    // 1. Test Q6_K on UVA HostPinned memory + BF16 Markov bias + token penalties!
    {
        let qt = QuantType::Q6_K;
        let rb = qt.row_bytes(n_cols);
        let q6_bytes = synth_q6_k_matrix(n_rows, n_cols);
        let mut h_pinned_w = PinnedHostBuffer::<u8>::alloc(q6_bytes.len()).unwrap();
        h_pinned_w.as_mut_slice().copy_from_slice(&q6_bytes);

        let w2_bytes = airig_hip::HipKernels::w2bit_byte_len(n_rows, n_cols);
        let mut d_w2bit = DeviceBuffer::<u8>::alloc(w2_bytes).unwrap();
        k.pack_w2bit_quant(
            &stream,
            h_pinned_w.as_ptr(),
            d_w2bit.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            rb,
            qt,
        )
        .unwrap();
        stream.synchronize().unwrap();

        let targets = [17usize, 513, 1999, 2777, 4011];
        let mut x = vec![0.0f32; nt * n_cols];
        let mut dec_row = vec![0.0f32; n_cols];
        for (ti, &targ) in targets.iter().enumerate() {
            airig_gguf::quant::dequantize_row(qt, &q6_bytes[targ * rb..(targ + 1) * rb], &mut dec_row);
            let norm: f32 = dec_row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for c in 0..n_cols {
                let noise = 0.04 * (((ti * 997 + c * 13) as f32).sin());
                x[ti * n_cols + c] = dec_row[c] / norm * 16.0 + noise;
            }
        }
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();

        // BF16 Markov matrices (vocab_size = n_rows, rank = markov_rank)
        let prev_tok = 42i32;
        let mw1: Vec<u16> = (0..n_rows * markov_rank)
            .map(|i| half::bf16::from_f32(0.08 * ((i as f32) * 0.017).sin()).to_bits())
            .collect();
        let mw2: Vec<u16> = (0..n_rows * markov_rank)
            .map(|i| half::bf16::from_f32(0.08 * ((i as f32) * 0.029).cos()).to_bits())
            .collect();
        let d_mw1 = DeviceBuffer::from_slice(&mw1, &stream).unwrap();
        let d_mw2 = DeviceBuffer::from_slice(&mw2, &stream).unwrap();
        let d_prev = DeviceBuffer::from_slice(&[prev_tok], &stream).unwrap();

        // Exact reference via gemm_quant (on UVA pinned weights!) + dsv41_markov_add_bf16
        let mut d_ref_logits = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
        k.gemm_quant(
            &stream,
            h_pinned_w.as_ptr(),
            d_x.as_ptr(),
            d_ref_logits.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            qt,
            nt as u32,
        )
        .unwrap();
        for t in 0..nt {
            k.dsv41_markov_add_bf16(
                &stream,
                d_mw1.as_ptr() as *const u8,
                d_mw2.as_ptr() as *const u8,
                if t == 0 { std::ptr::null() } else { d_prev.as_ptr() },
                if t == 0 { prev_tok } else { -1 },
                unsafe { d_ref_logits.as_mut_ptr().add(t * n_rows) },
                n_rows as i32,
                markov_rank as i32,
            )
            .unwrap();
        }
        let mut ref_logits = vec![0.0f32; nt * n_rows];
        d_ref_logits.copy_to_host(&mut ref_logits, &stream).unwrap();
        stream.synchronize().unwrap();

        // Screened pipeline with Markov bias + device argmax/prob
        let mut d_x_q8 = DeviceBuffer::<u8>::alloc(HipKernels::x_q8_1_byte_len(nt, n_cols)).unwrap();
        let mut d_scr_logits = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
        let mut d_hot = DeviceBuffer::<i32>::alloc(nt * airig_hip::ops::HEAD_SCREEN_CANDIDATES).unwrap();
        let mut d_res = DeviceBuffer::<f32>::alloc(nt * airig_hip::ops::HEAD_SCREEN_CANDIDATES).unwrap();
        let mut d_argmax = DeviceBuffer::<i32>::alloc(nt).unwrap();
        let mut d_pairs = DeviceBuffer::<u32>::alloc(nt * 2).unwrap();

        k.quant_q8_1_screen(&stream, d_x.as_ptr(), d_x_q8.as_mut_ptr(), n_cols as i32, nt as i32)
            .unwrap();
        k.head_screen_2bit_wmma(
            &stream,
            d_w2bit.as_ptr(),
            d_x_q8.as_ptr(),
            d_scr_logits.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            nt as i32,
        )
        .unwrap();
        for t in 0..nt {
            k.dsv41_markov_add_bf16(
                &stream,
                d_mw1.as_ptr() as *const u8,
                d_mw2.as_ptr() as *const u8,
                if t == 0 { std::ptr::null() } else { d_prev.as_ptr() },
                if t == 0 { prev_tok } else { -1 },
                unsafe { d_scr_logits.as_mut_ptr().add(t * n_rows) },
                n_rows as i32,
                markov_rank as i32,
            )
            .unwrap();
        }
        k.head_pick_top4x128(&stream, d_scr_logits.as_ptr(), d_hot.as_mut_ptr(), n_rows as i32, nt as i32)
            .unwrap();
        for t in 0..nt {
            k.head_rescore_rows(
                &stream,
                h_pinned_w.as_ptr(),
                unsafe { d_x.as_ptr().add(t * n_cols) },
                unsafe { d_hot.as_ptr().add(t * 512) },
                unsafe { d_res.as_mut_ptr().add(t * 512) },
                std::ptr::null_mut(),
                d_mw1.as_ptr() as *const u8,
                d_mw2.as_ptr() as *const u8,
                if t == 0 { std::ptr::null() } else { d_prev.as_ptr() },
                if t == 0 { prev_tok } else { -1 },
                n_rows as i32,
                n_cols as i32,
                rb,
                qt,
                markov_rank as i32,
                1,
            )
            .unwrap();
        }
        k.head_argmax_512(
            &stream,
            d_hot.as_ptr(),
            d_res.as_ptr(),
            std::ptr::null(),
            d_argmax.as_mut_ptr(),
            d_pairs.as_mut_ptr(),
            n_rows as i32,
            nt as i32,
        )
        .unwrap();

        let mut scr_ids = vec![0i32; nt];
        let mut scr_pairs = vec![0u32; nt * 2];
        d_argmax.copy_to_host(&mut scr_ids, &stream).unwrap();
        d_pairs.copy_to_host(&mut scr_pairs, &stream).unwrap();
        stream.synchronize().unwrap();

        for t in 0..nt {
            let row = &ref_logits[t * n_rows..(t + 1) * n_rows];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            assert_eq!(scr_ids[t] as usize, best_i, "Q6_K Markov top-1 mismatch at t={t}");
            assert_eq!(scr_pairs[t * 2] as usize, best_i);
            let p_gpu = f32::from_bits(scr_pairs[t * 2 + 1]);
            assert!(p_gpu > 0.99 && p_gpu <= 1.0001, "Expected sharp prob near 1.0, got {p_gpu}");
        }

        // Also test penalty flow + top-16 parity!
        let pen_ids: Vec<u32> = targets.iter().map(|&x| x as u32).collect();
        let pen_cnts = vec![3u32; pen_ids.len()];
        let d_pen_ids = DeviceBuffer::from_slice(&pen_ids, &stream).unwrap();
        let d_pen_cnts = DeviceBuffer::from_slice(&pen_cnts, &stream).unwrap();

        // Exact reference with penalty on full logits
        k.gemm_quant(
            &stream,
            h_pinned_w.as_ptr(),
            d_x.as_ptr(),
            d_ref_logits.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            qt,
            nt as u32,
        )
        .unwrap();
        for t in 0..nt {
            k.apply_token_penalties(
                &stream,
                unsafe { d_ref_logits.as_mut_ptr().add(t * n_rows) },
                d_pen_ids.as_ptr(),
                d_pen_cnts.as_ptr(),
                pen_ids.len() as i32,
                n_rows as i32,
                1,
                2.5,
                12.0,
                4.0,
            )
            .unwrap();
        }
        let mut d_ref_top_ids = DeviceBuffer::<i32>::alloc(nt * 16).unwrap();
        let mut d_ref_top_vals = DeviceBuffer::<f32>::alloc(nt * 16).unwrap();
        k.topk_logits(
            &stream,
            d_ref_logits.as_ptr(),
            d_ref_top_ids.as_mut_ptr(),
            d_ref_top_vals.as_mut_ptr(),
            n_rows as i32,
            16,
            nt as u32,
        )
        .unwrap();

        // Screened penalty flow
        k.head_screen_2bit_wmma(
            &stream,
            d_w2bit.as_ptr(),
            d_x_q8.as_ptr(),
            d_scr_logits.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            nt as i32,
        )
        .unwrap();
        for t in 0..nt {
            k.apply_token_penalties(
                &stream,
                unsafe { d_scr_logits.as_mut_ptr().add(t * n_rows) },
                d_pen_ids.as_ptr(),
                d_pen_cnts.as_ptr(),
                pen_ids.len() as i32,
                n_rows as i32,
                1,
                2.5,
                12.0,
                4.0,
            )
            .unwrap();
        }
        k.head_pick_top4x128(&stream, d_scr_logits.as_ptr(), d_hot.as_mut_ptr(), n_rows as i32, nt as i32)
            .unwrap();
        k.head_rescore_rows(
            &stream,
            h_pinned_w.as_ptr(),
            d_x.as_ptr(),
            d_hot.as_ptr(),
            d_res.as_mut_ptr(),
            d_scr_logits.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            n_rows as i32,
            n_cols as i32,
            rb,
            qt,
            0,
            nt as i32,
        )
        .unwrap();
        for t in 0..nt {
            k.apply_token_penalties(
                &stream,
                unsafe { d_scr_logits.as_mut_ptr().add(t * n_rows) },
                d_pen_ids.as_ptr(),
                d_pen_cnts.as_ptr(),
                pen_ids.len() as i32,
                n_rows as i32,
                1,
                2.5,
                12.0,
                4.0,
            )
            .unwrap();
        }
        let mut d_scr_top_ids = DeviceBuffer::<i32>::alloc(nt * 16).unwrap();
        let mut d_scr_top_vals = DeviceBuffer::<f32>::alloc(nt * 16).unwrap();
        k.head_topk_512(
            &stream,
            d_hot.as_ptr(),
            d_res.as_ptr(),
            d_scr_logits.as_ptr(),
            d_scr_top_ids.as_mut_ptr(),
            d_scr_top_vals.as_mut_ptr(),
            n_rows as i32,
            16,
            nt as i32,
        )
        .unwrap();

        let mut ref_tids = vec![0i32; nt * 16];
        let mut ref_tvals = vec![0.0f32; nt * 16];
        let mut scr_tids = vec![0i32; nt * 16];
        let mut scr_tvals = vec![0.0f32; nt * 16];
        d_ref_top_ids.copy_to_host(&mut ref_tids, &stream).unwrap();
        d_ref_top_vals.copy_to_host(&mut ref_tvals, &stream).unwrap();
        d_scr_top_ids.copy_to_host(&mut scr_tids, &stream).unwrap();
        d_scr_top_vals.copy_to_host(&mut scr_tvals, &stream).unwrap();
        stream.synchronize().unwrap();

        for t in 0..nt {
            assert_eq!(
                &scr_tids[t * 16..(t + 1) * 16],
                &ref_tids[t * 16..(t + 1) * 16],
                "Q6_K penalized top-16 ID mismatch at t={t}"
            );
            assert!(
                rel_l2(&scr_tvals[t * 16..(t + 1) * 16], &ref_tvals[t * 16..(t + 1) * 16]) < 1e-4,
                "Q6_K penalized top-16 value mismatch at t={t}"
            );
        }
    }

    // 2. Test Q8_0 on DeviceBuffer without Markov (verifying exact 2-bit screen math + top-1 and top-16 parity)
    {
        let qt = QuantType::Q8_0;
        let rb = qt.row_bytes(n_cols);
        let mut q8_bytes = vec![0u8; n_rows * rb];
        let mut f_row = vec![0.0f32; n_cols];
        for r in 0..n_rows {
            let mut h = (r as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
            for c in 0..n_cols {
                h = h.wrapping_mul(6364136223846793005).wrapping_add((c as u64) | 1);
                let u = (((h >> 32) as u32) as f32) / (u32::MAX as f32);
                f_row[c] = (u - 0.5) * 0.5;
            }
            airig_gguf::quant::quantize_row_q8_0_imatrix(&f_row, None, &mut q8_bytes[r * rb..(r + 1) * rb]);
        }
        let d_w = DeviceBuffer::from_slice(&q8_bytes, &stream).unwrap();
        let mut d_w2bit = DeviceBuffer::<u8>::alloc(HipKernels::w2bit_byte_len(n_rows, n_cols)).unwrap();
        k.pack_w2bit_quant(&stream, d_w.as_ptr(), d_w2bit.as_mut_ptr(), n_rows as i32, n_cols as i32, rb, qt)
            .unwrap();

        let targets = [3usize, 700, 1500, 2900, 3999];
        let mut x = vec![0.0f32; nt * n_cols];
        for (ti, &targ) in targets.iter().enumerate() {
            airig_gguf::quant::dequantize_row(qt, &q8_bytes[targ * rb..(targ + 1) * rb], &mut f_row);
            let norm: f32 = f_row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for c in 0..n_cols {
                let mut h = ((ti * 997 + c * 17) as u64).wrapping_mul(6364136223846793005).wrapping_add(5);
                h ^= h >> 29;
                let u = ((h as u32) as f32) / (u32::MAX as f32) - 0.5;
                x[ti * n_cols + c] = f_row[c] / norm * 14.0 + 0.04 * u;
            }
        }
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let mut d_ref_logits = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
        k.gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_ref_logits.as_mut_ptr(), n_rows as i32, n_cols as i32, qt, nt as u32)
            .unwrap();
        let mut d_ref_top_ids = DeviceBuffer::<i32>::alloc(nt * 16).unwrap();
        let mut d_ref_top_vals = DeviceBuffer::<f32>::alloc(nt * 16).unwrap();
        k.topk_logits(&stream, d_ref_logits.as_ptr(), d_ref_top_ids.as_mut_ptr(), d_ref_top_vals.as_mut_ptr(), n_rows as i32, 16, nt as u32)
            .unwrap();

        let mut d_x_q8 = DeviceBuffer::<u8>::alloc(HipKernels::x_q8_1_byte_len(nt, n_cols)).unwrap();
        let mut d_scr_logits = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
        let mut d_hot = DeviceBuffer::<i32>::alloc(nt * 512).unwrap();
        let mut d_res = DeviceBuffer::<f32>::alloc(nt * 512).unwrap();
        let mut d_scr_argmax = DeviceBuffer::<i32>::alloc(nt).unwrap();
        let mut d_scr_top_ids = DeviceBuffer::<i32>::alloc(nt * 16).unwrap();
        let mut d_scr_top_vals = DeviceBuffer::<f32>::alloc(nt * 16).unwrap();

        k.quant_q8_1_screen(&stream, d_x.as_ptr(), d_x_q8.as_mut_ptr(), n_cols as i32, nt as i32).unwrap();
        k.head_screen_2bit_wmma(&stream, d_w2bit.as_ptr(), d_x_q8.as_ptr(), d_scr_logits.as_mut_ptr(), n_rows as i32, n_cols as i32, nt as i32).unwrap();

        // Independently verify GPU 2-bit Lloyd-Max iu8 WMMA logits vs CPU Lloyd-Max 2-bit matmul!
        let mut gpu_scr = vec![0.0f32; nt * n_rows];
        d_scr_logits.copy_to_host(&mut gpu_scr, &stream).unwrap();
        stream.synchronize().unwrap();
        let mut cpu_scr = vec![0.0f32; nt * n_rows];
        for r in 0..n_rows {
            airig_gguf::quant::dequantize_row(qt, &q8_bytes[r * rb..(r + 1) * rb], &mut f_row);
            let mut w2 = vec![0.0f32; n_cols];
            for g in 0..(n_cols / 128) {
                let wg = &f_row[g * 128..(g + 1) * 128];
                let ss: f32 = wg.iter().map(|v| v * v).sum();
                let mut s = 0.9957f32 * (ss / 128.0f32).sqrt();
                for _ in 0..4 {
                    if s <= 0.0 { break; }
                    let inv = 1.0 / s;
                    let (mut num, mut den) = (0.0f32, 0.0f32);
                    for &v in wg {
                        let c = (v * inv + 1.5).round().clamp(0.0, 3.0);
                        let l = c - 1.5;
                        num += v * l;
                        den += l * l;
                    }
                    if num <= 0.0 || den <= 0.0 { break; }
                    s = num / den;
                }
                let sq = half::f16::from_f32(s).to_f32();
                let inv = if sq > 0.0 { 1.0 / sq } else { 0.0 };
                for i in 0..128 {
                    let c = if inv > 0.0 { (wg[i] * inv + 1.5).round().clamp(0.0, 3.0) } else { 1.0 };
                    w2[g * 128 + i] = sq * (c - 1.5);
                }
            }
            for t in 0..nt {
                let xt = &x[t * n_cols..(t + 1) * n_cols];
                let mut dot = 0.0f32;
                for c in 0..n_cols {
                    dot += w2[c] * xt[c];
                }
                cpu_scr[t * n_rows + r] = dot;
            }
        }
        let scr_err = rel_l2(&gpu_scr, &cpu_scr);
        println!("  GPU 2-bit Lloyd-Max iu8 WMMA vs CPU f32 Lloyd-Max reference: rel_l2={scr_err:.3e}");
        assert!(scr_err < 2e-2, "GPU 2-bit screen vs CPU reference diverged: {scr_err}");

        k.head_pick_top4x128(&stream, d_scr_logits.as_ptr(), d_hot.as_mut_ptr(), n_rows as i32, nt as i32).unwrap();
        k.head_rescore_rows(&stream, d_w.as_ptr(), d_x.as_ptr(), d_hot.as_ptr(), d_res.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, n_rows as i32, n_cols as i32, rb, qt, 0, nt as i32).unwrap();
        k.head_argmax_512(&stream, d_hot.as_ptr(), d_res.as_ptr(), std::ptr::null(), d_scr_argmax.as_mut_ptr(), std::ptr::null_mut(), n_rows as i32, nt as i32).unwrap();
        k.head_topk_512(&stream, d_hot.as_ptr(), d_res.as_ptr(), std::ptr::null(), d_scr_top_ids.as_mut_ptr(), d_scr_top_vals.as_mut_ptr(), n_rows as i32, 16, nt as i32).unwrap();

        let mut ref_ids = vec![0i32; nt * 16];
        let mut scr_ids = vec![0i32; nt * 16];
        let mut scr_top1 = vec![0i32; nt];
        d_ref_top_ids.copy_to_host(&mut ref_ids, &stream).unwrap();
        d_scr_top_ids.copy_to_host(&mut scr_ids, &stream).unwrap();
        d_scr_argmax.copy_to_host(&mut scr_top1, &stream).unwrap();
        stream.synchronize().unwrap();

        for t in 0..nt {
            assert_eq!(scr_top1[t], ref_ids[t * 16], "Q8_0 top-1 mismatch at t={t}");
            assert_eq!(&scr_ids[t * 16..(t + 1) * 16], &ref_ids[t * 16..(t + 1) * 16], "Q8_0 top-16 mismatch at t={t}");
        }
    }
    println!("  2-bit Lloyd-Max iu8 WMMA screened LM head + 512 rescore (Q6_K UVA + Markov + penalties + Q8_0) verified!");
}

#[test]
fn test_batched_head_gemm_mt_and_wmma() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    let n_head = 8usize;
    let out_dim = 128usize;
    let in_dim = 256usize;
    let qt = QuantType::Q4_K;
    let rb = qt.row_bytes(in_dim);
    let head_stride = out_dim * rb;
    let mut w_bytes = vec![0u8; n_head * head_stride];
    let mut f_row = vec![0.0f32; in_dim];
    for h in 0..n_head {
        for r in 0..out_dim {
            for c in 0..in_dim {
                f_row[c] = 0.2 * (((h * 97 + r * 31 + c * 7) as f32) * 0.017).sin();
            }
            let off = h * head_stride + r * rb;
            airig_gguf::quant::quantize_row_q4_k_imatrix(&f_row, None, &mut w_bytes[off..off + rb]);
        }
    }
    let d_w = DeviceBuffer::from_slice(&w_bytes, &stream).unwrap();

    for &(nt, tol) in &[(5usize, 1e-4f32), (16usize, 1e-4f32), (17usize, 1e-4f32), (23usize, 1e-4f32), (64usize, 2e-2f32)] {
        let x: Vec<f32> = (0..nt * n_head * in_dim)
            .map(|i| 0.35 * ((i as f32) * 0.023).cos())
            .collect();
        let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
        let mut d_y = DeviceBuffer::<f32>::alloc(nt * n_head * out_dim).unwrap();
        k.batched_head_gemm_quant(
            &stream,
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y.as_mut_ptr(),
            nt as i32,
            n_head as i32,
            out_dim as i32,
            in_dim as i32,
            head_stride,
            rb,
            qt,
        )
        .unwrap();

        let mut cpu_y = vec![0.0f32; nt * n_head * out_dim];
        for t in 0..nt {
            for h in 0..n_head {
                let xt = &x[(t * n_head + h) * in_dim..(t * n_head + h + 1) * in_dim];
                for r in 0..out_dim {
                    let off = h * head_stride + r * rb;
                    cpu_y[(t * n_head + h) * out_dim + r] = vec_dot_f32_ref(qt, &w_bytes[off..off + rb], xt);
                }
            }
        }
        let mut gpu_y = vec![0.0f32; nt * n_head * out_dim];
        d_y.copy_to_host(&mut gpu_y, &stream).unwrap();
        stream.synchronize().unwrap();
        let err = rel_l2(&gpu_y, &cpu_y);
        println!("  batched_head_gemm nt={nt}: rel_l2={err:.3e}");
        assert!(err < tol, "batched_head_gemm nt={nt} rel_l2={err} >= {tol}");
    }
}

#[test]
fn test_dsv41_fp8_kv_and_bf16_uva() {
    let ctx = HipContext::init(0).expect("init GPU 0");
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).expect("load HSACO kernels");

    // 1. BF16 F32 <-> PinnedHostBuffer UVA round-trip (including non-multiple-of-4 tail)
    let n_bf = 16387usize;
    let src_f32: Vec<f32> = (0..n_bf)
        .map(|i| (((i * 37) % 997) as f32 - 498.0) * 0.013)
        .collect();
    let d_src = DeviceBuffer::from_slice(&src_f32, &stream).unwrap();
    let mut h_bf16 = PinnedHostBuffer::<u16>::alloc(n_bf).unwrap();
    let mut d_dst = DeviceBuffer::<f32>::alloc(n_bf).unwrap();
    k.cvt_f32_to_bf16(&stream, d_src.as_ptr(), h_bf16.as_mut_ptr(), n_bf)
        .unwrap();
    k.cvt_bf16_to_f32(&stream, h_bf16.as_ptr(), d_dst.as_mut_ptr(), n_bf)
        .unwrap();
    let mut got_f32 = vec![0.0f32; n_bf];
    d_dst.copy_to_host(&mut got_f32, &stream).unwrap();
    stream.synchronize().unwrap();
    let mut max_bf_err = 0.0f32;
    for i in 0..n_bf {
        let exp_bits = half::bf16::from_f32(src_f32[i]).to_bits();
        assert_eq!(h_bf16.as_slice()[i], exp_bits, "BF16 bit mismatch at {i}");
        max_bf_err = max_bf_err.max((got_f32[i] - src_f32[i]).abs());
    }
    let bf_rel = rel_l2(&got_f32, &src_f32);
    assert!(max_bf_err < 0.02 && bf_rel < 3e-3, "BF16 UVA round-trip max_err={max_bf_err} rel={bf_rel}");
    println!("  BF16 UVA round-trip n={n_bf}: max_abs={max_bf_err:.3e}, rel_l2={bf_rel:.3e}");

    // 2. dsv41_compressor_pool_r2_fp8 vs FP16 reference
    let dim_c = 512usize;
    let rem_ckv: Vec<f32> = (0..dim_c).map(|d| 0.3 * ((d as f32) * 0.05).sin()).collect();
    let rem_cgate: Vec<f32> = (0..dim_c).map(|d| 0.2 * ((d as f32) * 0.07).cos()).collect();
    let batch_ckv: Vec<f32> = (0..3 * dim_c).map(|i| 0.4 * ((i as f32) * 0.03).cos()).collect();
    let batch_cgate: Vec<f32> = (0..3 * dim_c).map(|i| -0.1 + 0.3 * ((i as f32) * 0.04).sin()).collect();
    let comp_nw: Vec<f32> = (0..dim_c).map(|d| 1.0 + 0.1 * ((d as f32) * 0.02).sin()).collect();

    let d_rckv = DeviceBuffer::from_slice(&rem_ckv, &stream).unwrap();
    let d_rcg = DeviceBuffer::from_slice(&rem_cgate, &stream).unwrap();
    let d_bckv = DeviceBuffer::from_slice(&batch_ckv, &stream).unwrap();
    let d_bcg = DeviceBuffer::from_slice(&batch_cgate, &stream).unwrap();
    let d_cnw = DeviceBuffer::from_slice(&comp_nw, &stream).unwrap();
    let mut d_clat = DeviceBuffer::<f32>::alloc(2 * dim_c).unwrap();
    let mut d_ck_fp16 = DeviceBuffer::<u16>::alloc(4 * dim_c).unwrap();
    let mut d_ck_fp8 = DeviceBuffer::<u8>::alloc(4 * dim_c).unwrap();
    let mut d_ck_sc = DeviceBuffer::<f32>::alloc(4).unwrap();

    k.dsv41_compressor_pool_r2(
        &stream, d_bckv.as_ptr(), d_bcg.as_ptr(), d_cnw.as_ptr(), d_rckv.as_ptr(), d_rcg.as_ptr(),
        d_clat.as_mut_ptr(), d_ck_fp16.as_mut_ptr(), dim_c as i32, 1, 64, 160000.0, 32.0, 32768, 32.0, 1.0, 1e-20, 2,
    ).unwrap();
    k.dsv41_compressor_pool_r2_fp8(
        &stream, d_bckv.as_ptr(), d_bcg.as_ptr(), d_cnw.as_ptr(), d_rckv.as_ptr(), d_rcg.as_ptr(),
        d_clat.as_mut_ptr(), d_ck_fp8.as_mut_ptr(), d_ck_sc.as_mut_ptr(), dim_c as i32, 1, 64, 160000.0, 32.0, 32768, 32.0, 1.0, 1e-20, 2,
    ).unwrap();
    let mut ck_fp16_h = vec![0u16; 2 * dim_c];
    let mut ck_fp8_h = vec![0u8; 2 * dim_c];
    let mut ck_sc_h = vec![0.0f32; 2];
    d_ck_fp16.copy_slice_to_host(0, &mut ck_fp16_h, &stream).unwrap();
    d_ck_fp8.copy_slice_to_host(0, &mut ck_fp8_h, &stream).unwrap();
    d_ck_sc.copy_slice_to_host(0, &mut ck_sc_h, &stream).unwrap();
    stream.synchronize().unwrap();

    // 3. dsv41_store_kv_fp8 + dsv41_indexer_score_fp8 + dsv41_mla_attn_512_fp8 (Device AND UVA)
    let n_comp = 24usize;
    let compress_ratio = 2usize;
    let swa = 128usize;
    let pos_q = 140i32;
    let iq: Vec<f32> = (0..32 * 128).map(|i| 0.25 * ((i as f32) * 0.07).sin()).collect();
    let iw: Vec<f32> = (0..32).map(|h| 0.5 + 0.1 * (h as f32)).collect();
    let idx_f32: Vec<f32> = (0..n_comp * 128).map(|i| 0.3 * ((i as f32) * 0.041).cos()).collect();
    let comp_f32: Vec<f32> = (0..n_comp * 512).map(|i| 0.2 * ((i as f32) * 0.019).sin()).collect();
    let d_iq = DeviceBuffer::from_slice(&iq, &stream).unwrap();
    let d_iw = DeviceBuffer::from_slice(&iw, &stream).unwrap();
    let d_idx_f32 = DeviceBuffer::from_slice(&idx_f32, &stream).unwrap();
    let d_comp_f32 = DeviceBuffer::from_slice(&comp_f32, &stream).unwrap();
    let d_qpos = DeviceBuffer::from_slice(&[pos_q], &stream).unwrap();

    let mut d_idx_fp16 = DeviceBuffer::<u16>::alloc(n_comp * 128).unwrap();
    let mut d_idx_fp8 = DeviceBuffer::<u8>::alloc(n_comp * 128).unwrap();
    let mut d_idx_sc = DeviceBuffer::<f32>::alloc(n_comp).unwrap();
    let mut d_comp_fp16 = DeviceBuffer::<u16>::alloc(n_comp * 512).unwrap();
    let mut d_comp_fp8 = DeviceBuffer::<u8>::alloc(n_comp * 512).unwrap();
    let mut d_comp_sc = DeviceBuffer::<f32>::alloc(n_comp).unwrap();
    let mut h_comp_fp8 = PinnedHostBuffer::<u8>::alloc(n_comp * 512).unwrap();
    let mut h_comp_sc = PinnedHostBuffer::<f32>::alloc(n_comp).unwrap();

    k.dsv41_store_kv_fp16(&stream, d_idx_f32.as_ptr(), d_idx_fp16.as_mut_ptr(), 0, 128, 0, n_comp as i32).unwrap();
    k.dsv41_store_kv_fp8(&stream, d_idx_f32.as_ptr(), d_idx_fp8.as_mut_ptr(), d_idx_sc.as_mut_ptr(), 0, 128, n_comp as i32).unwrap();
    k.dsv41_store_kv_fp16(&stream, d_comp_f32.as_ptr(), d_comp_fp16.as_mut_ptr(), 0, 512, 0, n_comp as i32).unwrap();
    k.dsv41_store_kv_fp8(&stream, d_comp_f32.as_ptr(), d_comp_fp8.as_mut_ptr(), d_comp_sc.as_mut_ptr(), 0, 512, n_comp as i32).unwrap();
    k.dsv41_store_kv_fp8(&stream, d_comp_f32.as_ptr(), h_comp_fp8.as_mut_ptr(), h_comp_sc.as_mut_ptr(), 0, 512, n_comp as i32).unwrap();

    let mut d_isc_16 = DeviceBuffer::<f32>::alloc(n_comp).unwrap();
    let mut d_isc_8 = DeviceBuffer::<f32>::alloc(n_comp).unwrap();
    let mut d_sel_16 = DeviceBuffer::<i32>::alloc(4).unwrap();
    let mut d_sel_8 = DeviceBuffer::<i32>::alloc(4).unwrap();
    k.dsv41_indexer_score(
        &stream, d_iq.as_ptr(), d_iw.as_ptr(), d_idx_fp16.as_ptr(), std::ptr::null(),
        d_qpos.as_ptr(), d_isc_16.as_mut_ptr(), n_comp as i32, n_comp as i32, 32,
        compress_ratio as i32, swa as i32, 8, 3, 1.0 / 64.0, 1,
    ).unwrap();
    k.dsv41_indexer_score_fp8(
        &stream, d_iq.as_ptr(), d_iw.as_ptr(), d_idx_fp8.as_ptr(), d_idx_sc.as_ptr(), std::ptr::null(),
        d_qpos.as_ptr(), d_isc_8.as_mut_ptr(), n_comp as i32, n_comp as i32, 32,
        compress_ratio as i32, swa as i32, 8, 3, 1.0 / 64.0, 1,
    ).unwrap();
    k.dsv41_radix_topk(&stream, d_isc_16.as_ptr(), d_sel_16.as_mut_ptr(), std::ptr::null_mut(), n_comp as i32, n_comp as i32, 4, 1, -1e20).unwrap();
    k.dsv41_radix_topk(&stream, d_isc_8.as_ptr(), d_sel_8.as_mut_ptr(), std::ptr::null_mut(), n_comp as i32, n_comp as i32, 4, 1, -1e20).unwrap();

    let mut isc_16 = vec![0.0f32; n_comp];
    let mut isc_8 = vec![0.0f32; n_comp];
    let mut sel_16 = vec![0i32; 4];
    let mut sel_8 = vec![0i32; 4];
    d_isc_16.copy_to_host(&mut isc_16, &stream).unwrap();
    d_isc_8.copy_to_host(&mut isc_8, &stream).unwrap();
    d_sel_16.copy_to_host(&mut sel_16, &stream).unwrap();
    d_sel_8.copy_to_host(&mut sel_8, &stream).unwrap();
    stream.synchronize().unwrap();

    let mut max_isc_err = 0.0f32;
    for p in 0..n_comp {
        if isc_16[p] > -1e20 {
            max_isc_err = max_isc_err.max((isc_16[p] - isc_8[p]).abs());
        } else {
            assert!(isc_8[p] <= -1e29);
        }
    }
    assert!(max_isc_err < 0.03, "indexer FP8 max_abs={max_isc_err}");
    let s16: std::collections::HashSet<i32> = sel_16.into_iter().collect();
    let s8: std::collections::HashSet<i32> = sel_8.into_iter().collect();
    assert_eq!(s8, s16, "FP8 vs FP16 top-k mismatch");

    // MLA-512 attention compare: FP16 vs FP8 Device vs FP8 UVA
    let ring_cap = 128usize;
    let raw_ring_f32: Vec<f32> = (0..ring_cap * 512).map(|i| 0.2 * ((i as f32) * 0.013).cos()).collect();
    let raw_batch_f32: Vec<f32> = (0..512).map(|i| 0.25 * ((i as f32) * 0.029).sin()).collect();
    let d_rr_f32 = DeviceBuffer::from_slice(&raw_ring_f32, &stream).unwrap();
    let d_rb_f32 = DeviceBuffer::from_slice(&raw_batch_f32, &stream).unwrap();
    let mut d_rr = DeviceBuffer::<u16>::alloc(ring_cap * 512).unwrap();
    let mut d_rb_kv = DeviceBuffer::<u16>::alloc(512).unwrap();
    k.dsv41_store_kv_fp16(&stream, d_rr_f32.as_ptr(), d_rr.as_mut_ptr(), 0, 512, 127, ring_cap as i32).unwrap();
    k.dsv41_store_kv_fp16(&stream, d_rb_f32.as_ptr(), d_rb_kv.as_mut_ptr(), 0, 512, 0, 1).unwrap();
    let q_attn: Vec<f32> = (0..64 * 512).map(|i| 0.15 * ((i as f32) * 0.017).sin()).collect();
    let sinks: Vec<f32> = (0..64).map(|h| -1.5 + 0.05 * (h as f32)).collect();
    let d_qa = DeviceBuffer::from_slice(&q_attn, &stream).unwrap();
    let d_sinks = DeviceBuffer::from_slice(&sinks, &stream).unwrap();
    let mut d_out_16 = DeviceBuffer::<f32>::alloc(64 * 512).unwrap();
    let mut d_out_8d = DeviceBuffer::<f32>::alloc(64 * 512).unwrap();
    let mut d_out_8u = DeviceBuffer::<f32>::alloc(64 * 512).unwrap();
    let kq_scale = 1.0 / (512.0f32).sqrt();

    k.dsv41_mla_attn_512(
        &stream, d_qa.as_ptr(), d_rr.as_ptr(), d_rb_kv.as_ptr(),
        d_comp_fp16.as_ptr(), d_sel_16.as_ptr(), d_sinks.as_ptr(), d_out_16.as_mut_ptr(),
        64, ring_cap as i32, pos_q, swa as i32, 4, n_comp as i32, kq_scale, false, 1,
    ).unwrap();
    k.dsv41_mla_attn_512_fp8(
        &stream, d_qa.as_ptr(), d_rr.as_ptr(), d_rb_kv.as_ptr(),
        d_comp_fp8.as_ptr(), d_comp_sc.as_ptr(), d_sel_8.as_ptr(), d_sinks.as_ptr(), d_out_8d.as_mut_ptr(),
        64, ring_cap as i32, pos_q, swa as i32, 4, n_comp as i32, kq_scale, false, 1,
    ).unwrap();
    k.dsv41_mla_attn_512_fp8(
        &stream, d_qa.as_ptr(), d_rr.as_ptr(), d_rb_kv.as_ptr(),
        h_comp_fp8.as_ptr(), h_comp_sc.as_ptr(), d_sel_8.as_ptr(), d_sinks.as_ptr(), d_out_8u.as_mut_ptr(),
        64, ring_cap as i32, pos_q, swa as i32, 4, n_comp as i32, kq_scale, false, 1,
    ).unwrap();

    let mut out_16 = vec![0.0f32; 64 * 512];
    let mut out_8d = vec![0.0f32; 64 * 512];
    let mut out_8u = vec![0.0f32; 64 * 512];
    d_out_16.copy_to_host(&mut out_16, &stream).unwrap();
    d_out_8d.copy_to_host(&mut out_8d, &stream).unwrap();
    d_out_8u.copy_to_host(&mut out_8u, &stream).unwrap();
    stream.synchronize().unwrap();

    let max_dev_err = out_16.iter().zip(out_8d.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_uva_err = out_16.iter().zip(out_8u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_dev_err < 0.03, "MLA FP8 dev max_err={max_dev_err}");
    assert!(max_uva_err < 0.03, "MLA FP8 UVA max_err={max_uva_err}");
    assert!(rel_l2(&out_8d, &out_8u) < 1e-6, "Device vs UVA FP8 mismatch");
    println!(
        "  dsv41 FP8 KV (pool sc={:?}, isc_err={max_isc_err:.3e}, attn_dev_err={max_dev_err:.3e}, attn_uva_err={max_uva_err:.3e}) verified",
        ck_sc_h
    );

    // 4. Exact FP32 tiled GEMM (`gemm_f32_tiled_gfx12`) vs SIMT reference (`nt=137, rows=384, cols=1024`)
    let f_rows = 384usize;
    let f_cols = 1024usize;
    let f_nt = 137usize;
    let fw: Vec<f32> = (0..f_rows * f_cols).map(|i| 0.1 * ((i as f32) * 0.013).sin()).collect();
    let fx: Vec<f32> = (0..f_nt * f_cols).map(|i| 0.1 * ((i as f32) * 0.017).cos()).collect();
    let d_fw = DeviceBuffer::from_slice(&fw, &stream).unwrap();
    let d_fx = DeviceBuffer::from_slice(&fx, &stream).unwrap();
    let mut d_fy_ref = DeviceBuffer::<f32>::alloc(f_nt * f_rows).unwrap();
    let mut d_fy_tiled = DeviceBuffer::<f32>::alloc(f_nt * f_rows).unwrap();
    k.gemm_quant_simt(&stream, d_fw.as_ptr() as *const u8, d_fx.as_ptr(), d_fy_ref.as_mut_ptr(), f_rows as i32, f_cols as i32, QuantType::F32, f_nt as u32).unwrap();
    k.gemm_f32_tiled(&stream, d_fw.as_ptr(), d_fx.as_ptr(), d_fy_tiled.as_mut_ptr(), f_rows as i32, f_cols as i32, f_nt as u32).unwrap();
    let mut fy_ref = vec![0.0f32; f_nt * f_rows];
    let mut fy_tiled = vec![0.0f32; f_nt * f_rows];
    d_fy_ref.copy_to_host(&mut fy_ref, &stream).unwrap();
    d_fy_tiled.copy_to_host(&mut fy_tiled, &stream).unwrap();
    stream.synchronize().unwrap();
    let f32_err = rel_l2(&fy_tiled, &fy_ref);
    println!("  gemm_f32_tiled_gfx12 (384x1024 @ nt=137) rel_l2={f32_err:.3e}");
    assert!(f32_err < 1e-5, "gemm_f32_tiled mismatch: {f32_err}");

    let _ = ck_fp16_h;
    let _ = ck_fp8_h;
}

#[test]
fn test_host_register_rw_and_ro_mmap_async_h2d() {
    use airig_hip::HostRegisteredRegion;
    use std::alloc::{Layout, alloc, dealloc};
    use std::io::Write;

    let _ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();

    // 1. 4K-aligned writable anonymous memory -> try_register_rw + async copy_htod_raw
    let len = 64 * 1024;
    let layout = Layout::from_size_align(len, 4096).unwrap();
    let ptr = unsafe { alloc(layout) };
    assert!(!ptr.is_null());
    let src_slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
    for (i, b) in src_slice.iter_mut().enumerate() {
        *b = ((i * 31 + 7) & 0xff) as u8;
    }
    let reg_rw = unsafe { HostRegisteredRegion::try_register_rw(ptr, len) };
    assert!(reg_rw.is_some(), "expected try_register_rw to succeed on 4K-aligned anon buffer");
    let reg_rw = reg_rw.unwrap();
    assert!(reg_rw.contains_range(ptr as usize + 4096, 8192));

    let mut d_buf = DeviceBuffer::<u8>::alloc(len).unwrap();
    unsafe {
        stream.copy_htod_raw(d_buf.as_mut_ptr(), src_slice).unwrap();
    }
    let mut back = vec![0u8; len];
    d_buf.copy_to_host(&mut back, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(&back[..], src_slice);
    drop(reg_rw);
    unsafe { dealloc(ptr, layout) };

    // 2. Read-only file-backed mmap -> try_register_ro_4k_inward
    use std::os::fd::AsRawFd;
    let tmp_path = std::env::temp_dir().join(format!("airig_hip_ro_reg_{}.bin", std::process::id()));
    let file_bytes: Vec<u8> = (0..len).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&file_bytes).unwrap();
        f.sync_all().unwrap();
    }
    let ro_file = std::fs::File::open(&tmp_path).unwrap();
    let map_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            ro_file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(map_ptr, libc::MAP_FAILED);
    let ro_reg = unsafe {
        HostRegisteredRegion::try_register_ro_4k_inward(map_ptr as usize, len)
    };
    println!(
        "  hipHostRegister RO file-backed mmap supported={} (len={})",
        ro_reg.is_some(),
        ro_reg.as_ref().map_or(0, |r| r.byte_len())
    );
    if let Some(r) = ro_reg {
        let mut back_ro = vec![0u8; len];
        let ro_slice = unsafe { std::slice::from_raw_parts(map_ptr as *const u8, len) };
        unsafe {
            stream.copy_htod_raw(d_buf.as_mut_ptr(), ro_slice).unwrap();
        }
        d_buf.copy_to_host(&mut back_ro, &stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(back_ro, file_bytes);
        drop(r);
    }
    unsafe {
        let _ = libc::munmap(map_ptr, len);
    }
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_dsv41_fused_sqrtsoftplus_buckets_and_dual_hc_pre_parity() {
    let ctx = HipContext::init(0).expect("HIP context");
    let stream = HipStream::new_non_blocking().expect("stream");
    let k = HipKernels::load(ctx).expect("kernels");

    // 1. Verify `dsv41_hc_apply_pre_dual` writes bit-identical VRAM `out` and pinned GTT `host_out`.
    let nt = 5usize;
    let n_embd = 5120usize;
    let x_hc: Vec<f32> = (0..nt * 4 * n_embd)
        .map(|i| (((i * 17 + 5) % 997) as f32 - 498.0) * 0.003)
        .collect();
    let pre: Vec<f32> = (0..nt * 4)
        .map(|i| 0.1 + 0.2 * ((i % 4) as f32))
        .collect();
    let norm_w: Vec<f32> = (0..n_embd)
        .map(|i| 0.8 + 0.4 * (((i * 13) % 101) as f32 / 101.0))
        .collect();
    let d_xhc = DeviceBuffer::from_slice(&x_hc, &stream).unwrap();
    let d_pre = DeviceBuffer::from_slice(&pre, &stream).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w, &stream).unwrap();
    let mut d_ref = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
    let mut d_dual = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
    let mut h_dual = PinnedHostBuffer::<f32>::alloc(nt * n_embd).unwrap();

    k.dsv41_hc_apply_pre(
        &stream,
        d_xhc.as_ptr(),
        d_pre.as_ptr(),
        d_nw.as_ptr(),
        d_ref.as_mut_ptr(),
        n_embd as i32,
        1e-6,
        nt as i32,
    )
    .unwrap();
    k.dsv41_hc_apply_pre_dual(
        &stream,
        d_xhc.as_ptr(),
        d_pre.as_ptr(),
        d_nw.as_ptr(),
        d_dual.as_mut_ptr(),
        h_dual.as_mut_ptr(),
        n_embd as i32,
        1e-6,
        nt as i32,
    )
    .unwrap();
    let mut v_ref = vec![0.0f32; nt * n_embd];
    let mut v_dual = vec![0.0f32; nt * n_embd];
    d_ref.copy_to_host(&mut v_ref, &stream).unwrap();
    d_dual.copy_to_host(&mut v_dual, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(v_ref, v_dual);
    assert_eq!(v_ref.as_slice(), h_dual.as_slice());

    // 2. Verify `moe_topk_sqrtsoftplus_buckets_pack` bit-identical parity against
    //    `moe_topk_sqrtsoftplus_bias` + `moe_build_buckets` + `moe_pack_meta_d2h`.
    let n_exp = 384usize;
    let top_k = 6usize;
    let topk_len = nt * top_k;
    let logits: Vec<f32> = (0..nt * n_exp)
        .map(|i| (((i * 73 + 19) % 1009) as f32 - 504.0) * 0.015)
        .collect();
    let bias: Vec<f32> = (0..n_exp)
        .map(|i| (((i * 29 + 3) % 113) as f32 - 56.0) * 0.002)
        .collect();
    let e2s: Vec<i32> = (0..n_exp)
        .map(|i| if i % 5 == 0 { (i / 5) as i32 } else { -1 })
        .collect();

    let d_logits = DeviceBuffer::from_slice(&logits, &stream).unwrap();
    let d_bias = DeviceBuffer::from_slice(&bias, &stream).unwrap();
    let d_e2s = DeviceBuffer::from_slice(&e2s, &stream).unwrap();

    let mut idx_ref = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut wts_ref = DeviceBuffer::<f32>::alloc(topk_len).unwrap();
    let mut act_ref = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut off_ref = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut asg_ref = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut nact_ref = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut miss_ref = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut xfer_ref = PinnedHostBuffer::<u32>::alloc(1 + 2 * topk_len).unwrap();

    let mut idx_fus = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut wts_fus = DeviceBuffer::<f32>::alloc(topk_len).unwrap();
    let mut act_fus = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut off_fus = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut asg_fus = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut nact_fus = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut miss_fus = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut xfer_fus = PinnedHostBuffer::<u32>::alloc(1 + 2 * topk_len).unwrap();

    k.moe_topk_sqrtsoftplus_bias(
        &stream,
        d_logits.as_ptr(),
        d_bias.as_ptr(),
        idx_ref.as_mut_ptr(),
        wts_ref.as_mut_ptr(),
        nt as i32,
        n_exp as i32,
        top_k as i32,
        true,
        2.5,
    )
    .unwrap();
    k.moe_build_buckets(
        &stream,
        idx_ref.as_ptr(),
        d_e2s.as_ptr(),
        act_ref.as_mut_ptr(),
        off_ref.as_mut_ptr(),
        asg_ref.as_mut_ptr(),
        nact_ref.as_mut_ptr(),
        miss_ref.as_mut_ptr(),
        topk_len as i32,
        n_exp as i32,
    )
    .unwrap();
    k.moe_pack_meta_d2h(
        &stream,
        miss_ref.as_ptr(),
        idx_ref.as_ptr(),
        wts_ref.as_ptr(),
        xfer_ref.as_mut_ptr(),
        topk_len as i32,
    )
    .unwrap();

    k.moe_topk_sqrtsoftplus_buckets_pack(
        &stream,
        d_logits.as_ptr(),
        d_bias.as_ptr(),
        d_e2s.as_ptr(),
        idx_fus.as_mut_ptr(),
        wts_fus.as_mut_ptr(),
        act_fus.as_mut_ptr(),
        off_fus.as_mut_ptr(),
        asg_fus.as_mut_ptr(),
        nact_fus.as_mut_ptr(),
        miss_fus.as_mut_ptr(),
        xfer_fus.as_mut_ptr(),
        n_exp as i32,
        top_k as i32,
        true,
        2.5,
        nt as i32,
    )
    .unwrap();

    let mut h_idx_ref = vec![0i32; topk_len];
    let mut h_idx_fus = vec![0i32; topk_len];
    let mut h_wts_ref = vec![0.0f32; topk_len];
    let mut h_wts_fus = vec![0.0f32; topk_len];
    let mut h_nact_ref = [0i32; 1];
    let mut h_nact_fus = [0i32; 1];
    let mut h_act_ref = vec![0i32; n_exp + 1];
    let mut h_act_fus = vec![0i32; n_exp + 1];
    let mut h_off_ref = vec![0i32; n_exp + 1];
    let mut h_off_fus = vec![0i32; n_exp + 1];
    idx_ref.copy_to_host(&mut h_idx_ref, &stream).unwrap();
    idx_fus.copy_to_host(&mut h_idx_fus, &stream).unwrap();
    wts_ref.copy_to_host(&mut h_wts_ref, &stream).unwrap();
    wts_fus.copy_to_host(&mut h_wts_fus, &stream).unwrap();
    nact_ref.copy_to_host(&mut h_nact_ref, &stream).unwrap();
    nact_fus.copy_to_host(&mut h_nact_fus, &stream).unwrap();
    act_ref.copy_to_host(&mut h_act_ref, &stream).unwrap();
    act_fus.copy_to_host(&mut h_act_fus, &stream).unwrap();
    off_ref.copy_to_host(&mut h_off_ref, &stream).unwrap();
    off_fus.copy_to_host(&mut h_off_fus, &stream).unwrap();
    stream.synchronize().unwrap();

    assert_eq!(h_idx_ref, h_idx_fus);
    assert_eq!(h_wts_ref, h_wts_fus);
    assert_eq!(xfer_ref.as_slice(), xfer_fus.as_slice());
    assert_eq!(h_nact_ref, h_nact_fus);
    let na = h_nact_ref[0] as usize;
    assert_eq!(&h_act_ref[..na], &h_act_fus[..na]);
    assert_eq!(&h_off_ref[..=na], &h_off_fus[..=na]);

    // 3. Verify `moe_topk_sqrtsoftplus_psr_buckets_pack`:
    //    (a) 0-ULP bit-identical parity when all PSR lambdas/floors are 0.0.
    //    (b) Top-J exact protection on leading rows, cold-NVMe steering + pre-gate `P2a` promotion,
    //        and exact `routed_scale` renormalization over unmodified `sqrt(softplus(logit))`.
    let mut host_bits = [0u64; 8];
    for e in 0..n_exp {
        if e % 3 == 0 && e2s[e] < 0 {
            host_bits[e >> 6] |= 1u64 << (e & 63);
        }
    }
    let d_host_bits = DeviceBuffer::from_slice(&host_bits, &stream).unwrap();
    let mut idx_psr = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut wts_psr = DeviceBuffer::<f32>::alloc(topk_len).unwrap();
    let mut act_psr = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut off_psr = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut asg_psr = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut nact_psr = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut miss_psr = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut xfer_psr = PinnedHostBuffer::<u32>::alloc(1 + 2 * topk_len).unwrap();

    k.moe_topk_sqrtsoftplus_psr_buckets_pack(
        &stream,
        d_logits.as_ptr(),
        d_bias.as_ptr(),
        d_e2s.as_ptr(),
        d_e2s.as_ptr(),
        d_host_bits.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        idx_psr.as_mut_ptr(),
        wts_psr.as_mut_ptr(),
        act_psr.as_mut_ptr(),
        off_psr.as_mut_ptr(),
        asg_psr.as_mut_ptr(),
        nact_psr.as_mut_ptr(),
        miss_psr.as_mut_ptr(),
        xfer_psr.as_mut_ptr(),
        n_exp as i32,
        top_k as i32,
        true,
        2.5,
        nt as i32,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        0,
        0,
    )
    .unwrap();

    let mut h_idx_psr = vec![0i32; topk_len];
    let mut h_wts_psr = vec![0.0f32; topk_len];
    idx_psr.copy_to_host(&mut h_idx_psr, &stream).unwrap();
    wts_psr.copy_to_host(&mut h_wts_psr, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(h_idx_ref, h_idx_psr);
    assert_eq!(h_wts_ref, h_wts_psr);
    assert_eq!(xfer_ref.as_slice(), xfer_psr.as_slice());

    let count_cold = |idxs: &[i32]| -> usize {
        idxs.iter()
            .filter(|&&e| {
                let eu = e as usize;
                e2s[eu] < 0 && ((host_bits[eu >> 6] >> (eu & 63)) & 1) == 0
            })
            .count()
    };
    let ref_cold = count_cold(&h_idx_ref);

    k.moe_topk_sqrtsoftplus_psr_buckets_pack(
        &stream,
        d_logits.as_ptr(),
        d_bias.as_ptr(),
        d_e2s.as_ptr(),
        d_e2s.as_ptr(),
        d_host_bits.as_ptr(),
        idx_ref.as_ptr(),
        wts_ref.as_ptr(),
        idx_psr.as_mut_ptr(),
        wts_psr.as_mut_ptr(),
        act_psr.as_mut_ptr(),
        off_psr.as_mut_ptr(),
        asg_psr.as_mut_ptr(),
        nact_psr.as_mut_ptr(),
        miss_psr.as_mut_ptr(),
        xfer_psr.as_mut_ptr(),
        n_exp as i32,
        top_k as i32,
        true,
        2.5,
        nt as i32,
        0.30,
        0.40,
        0.20,
        0.35,
        0.0,
        1,
        2,
        1,
        2,
    )
    .unwrap();
    idx_psr.copy_to_host(&mut h_idx_psr, &stream).unwrap();
    wts_psr.copy_to_host(&mut h_wts_psr, &stream).unwrap();
    stream.synchronize().unwrap();

    // Protected leading rows 0..2 must preserve exact top-1 expert.
    for r in 0..nt.min(2) {
        assert_eq!(h_idx_psr[r * top_k], h_idx_ref[r * top_k]);
    }
    // Every row must pick `top_k` distinct valid experts and sum cleanly to `routed_scale = 2.5`.
    for r in 0..nt {
        let row_idx = &h_idx_psr[r * top_k..(r + 1) * top_k];
        let row_wts = &h_wts_psr[r * top_k..(r + 1) * top_k];
        for (a, &ea) in row_idx.iter().enumerate() {
            assert!(ea >= 0 && (ea as usize) < n_exp);
            for &eb in &row_idx[a + 1..] {
                assert_ne!(ea, eb);
            }
        }
        let wsum: f32 = row_wts.iter().sum();
        assert!((wsum - 2.5).abs() < 1e-4, "row {r} weight sum={wsum}");
    }
    let psr_cold = count_cold(&h_idx_psr);
    assert!(
        psr_cold < ref_cold,
        "expected PSR to reduce cold NVMe picks: psr_cold={psr_cold} vs ref_cold={ref_cold}"
    );
}

#[test]
fn test_mhc_post_combine_rmsnorm_noweight_and_coherent_mailbox() {
    use std::sync::atomic::{AtomicU32, Ordering};
    let ctx = HipContext::init(0).expect("HIP init failed");
    let stream = HipStream::new_non_blocking().expect("stream");
    let k = HipKernels::load(ctx).expect("load kernels");

    // 1. Parity of fused `mhc_post_combine_rmsnorm_noweight` vs separate `mhc_post_combine` + `rmsnorm_noweight`
    let n_embd = 3072usize;
    let nt = 5usize;
    let eps = 1e-6f32;
    let cur: Vec<f32> = (0..nt * n_embd).map(|i| ((i % 97) as f32 - 48.0) * 0.03).collect();
    let res: Vec<f32> = (0..nt * 4 * n_embd)
        .map(|i| ((i % 131) as f32 - 65.0) * 0.02)
        .collect();
    let post: Vec<f32> = (0..nt * 4).map(|i| 0.5 + 0.1 * (i % 4) as f32).collect();
    let comb: Vec<f32> = (0..nt * 16)
        .map(|i| 0.2 + 0.03 * (i % 16) as f32)
        .collect();

    let d_cur = DeviceBuffer::from_slice(&cur, &stream).unwrap();
    let d_res = DeviceBuffer::from_slice(&res, &stream).unwrap();
    let d_post = DeviceBuffer::from_slice(&post, &stream).unwrap();
    let d_comb = DeviceBuffer::from_slice(&comb, &stream).unwrap();
    let mut d_hc_ref = DeviceBuffer::<f32>::alloc(nt * 4 * n_embd).unwrap();
    let mut d_norm_ref = DeviceBuffer::<f32>::alloc(nt * 4 * n_embd).unwrap();
    let mut d_hc_fus = DeviceBuffer::<f32>::alloc(nt * 4 * n_embd).unwrap();
    let mut d_norm_fus = DeviceBuffer::<f32>::alloc(nt * 4 * n_embd).unwrap();

    k.mhc_post_combine(
        &stream,
        d_cur.as_ptr(),
        d_res.as_ptr(),
        d_post.as_ptr(),
        d_comb.as_ptr(),
        d_hc_ref.as_mut_ptr(),
        n_embd as i32,
        nt as i32,
    )
    .unwrap();
    k.rmsnorm_noweight(
        &stream,
        d_hc_ref.as_ptr(),
        d_norm_ref.as_mut_ptr(),
        nt as i32,
        (4 * n_embd) as i32,
        eps,
    )
    .unwrap();
    k.mhc_post_combine_rmsnorm_noweight(
        &stream,
        d_cur.as_ptr(),
        d_res.as_ptr(),
        d_post.as_ptr(),
        d_comb.as_ptr(),
        d_hc_fus.as_mut_ptr(),
        d_norm_fus.as_mut_ptr(),
        n_embd as i32,
        eps,
        nt as i32,
    )
    .unwrap();

    let mut h_hc_ref = vec![0.0f32; nt * 4 * n_embd];
    let mut h_hc_fus = vec![0.0f32; nt * 4 * n_embd];
    let mut h_norm_ref = vec![0.0f32; nt * 4 * n_embd];
    let mut h_norm_fus = vec![0.0f32; nt * 4 * n_embd];
    d_hc_ref.copy_to_host(&mut h_hc_ref, &stream).unwrap();
    d_hc_fus.copy_to_host(&mut h_hc_fus, &stream).unwrap();
    d_norm_ref.copy_to_host(&mut h_norm_ref, &stream).unwrap();
    d_norm_fus.copy_to_host(&mut h_norm_fus, &stream).unwrap();
    stream.synchronize().unwrap();

    let err_hc = rel_l2(&h_hc_ref, &h_hc_fus);
    let err_norm = rel_l2(&h_norm_ref, &h_norm_fus);
    assert!(err_hc < 1e-6, "mhc_post_combine rel_l2={err_hc}");
    assert!(err_norm < 1e-6, "mhc_post_combine_rmsnorm_noweight rel_l2={err_norm}");

    // 2. Coherent host-pinned GPU->CPU->GPU mailbox round-trip via `s_sleep(1)`.
    let mut h_mail = PinnedHostBuffer::<u32>::alloc_coherent(4).expect("alloc_coherent");
    h_mail.as_mut_slice().fill(0);
    let mut d_iters = DeviceBuffer::<u32>::alloc(1).unwrap();
    let req_val = 0x1234_5678u32;
    let ack_val = 0xCAFE_BABEu32;
    let max_iters = 5_000_000u32;
    k.mailbox_ping_pong(
        &stream,
        h_mail.as_mut_ptr(),
        req_val,
        ack_val,
        max_iters,
        d_iters.as_mut_ptr(),
    )
    .unwrap();

    let req_atomic = unsafe { &*(h_mail.as_ptr() as *const AtomicU32) };
    let ack_atomic = unsafe { &*(h_mail.as_ptr().add(1) as *const AtomicU32) };
    let t0 = std::time::Instant::now();
    while req_atomic.load(Ordering::Acquire) != req_val {
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "timed out waiting for coherent GPU->CPU mailbox signal"
        );
        std::hint::spin_loop();
    }
    ack_atomic.store(ack_val, Ordering::Release);
    let mut h_iters = [0u32; 1];
    d_iters.copy_to_host(&mut h_iters, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(
        h_iters[0] < max_iters,
        "GPU coherent mailbox timed out waiting for CPU ack (iters={})",
        h_iters[0]
    );
    println!(
        "  mhc_post_combine_rmsnorm_noweight err_hc={err_hc:.2e} err_norm={err_norm:.2e}; coherent mailbox acked in {} GPU s_sleep iters",
        h_iters[0]
    );
}

#[test]
fn test_phase4_gdn_wy_wmma_and_sparse_qsa_wmma_parity() {
    let ctx = HipContext::init(0).expect("HIP init failed");
    let stream = HipStream::new_non_blocking().expect("stream");
    let k = HipKernels::load(ctx).expect("load kernels");

    // 1. GDN WY-WMMA prefill vs exact token-by-token `gdn_step_f32` over non-multiple-of-16 length (nt = 53)
    let h_k = 16usize;
    let h_v = 32usize;
    let nt = 53usize;
    let eps = 1e-6f32;
    let conv_stride = 2 * h_k * 128 + h_v * 128;
    let conv_out: Vec<f32> = (0..nt * conv_stride)
        .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.04)
        .collect();
    let alpha: Vec<f32> = (0..nt * h_v)
        .map(|i| -1.5 + ((i * 19) % 23) as f32 * 0.08)
        .collect();
    let beta: Vec<f32> = (0..nt * h_v)
        .map(|i| -0.8 + ((i * 29) % 17) as f32 * 0.1)
        .collect();
    let dt_bias: Vec<f32> = (0..h_v).map(|i| 0.2 + 0.02 * i as f32).collect();
    let ssm_a: Vec<f32> = (0..h_v).map(|i| -0.4 - 0.01 * i as f32).collect();
    let init_state: Vec<f32> = (0..h_v * 128 * 128)
        .map(|i| (((i * 41) % 89) as f32 - 44.0) * 0.01)
        .collect();

    let d_conv = DeviceBuffer::from_slice(&conv_out, &stream).unwrap();
    let d_alpha = DeviceBuffer::from_slice(&alpha, &stream).unwrap();
    let d_beta = DeviceBuffer::from_slice(&beta, &stream).unwrap();
    let d_dt = DeviceBuffer::from_slice(&dt_bias, &stream).unwrap();
    let d_a = DeviceBuffer::from_slice(&ssm_a, &stream).unwrap();

    let mut d_state_ref = DeviceBuffer::from_slice(&init_state, &stream).unwrap();
    let mut d_state_wy = DeviceBuffer::from_slice(&init_state, &stream).unwrap();
    let mut d_out_ref = DeviceBuffer::<f32>::alloc(nt * h_v * 128).unwrap();
    let mut d_out_wy = DeviceBuffer::<f32>::alloc(nt * h_v * 128).unwrap();

    // Reference: launch `gdn_step_f32` directly (via `gdn_step_with_snap_strided` with non-null dummy? No, launch kernel directly via dummy or helper).
    // Here we launch `gdn_step_f32` directly to compare against `gdn_prefill_wy_wmma`.
    let s_v_i = 128i32;
    let hk_i = h_k as i32;
    let hv_i = h_v as i32;
    let nt_i = nt as i32;
    let ab_i = h_v as i32;
    let null_snap: *mut f32 = std::ptr::null_mut();
    let z_sz: usize = 0;
    let conv_p = d_conv.as_ptr();
    let alpha_p = d_alpha.as_ptr();
    let dt_p = d_dt.as_ptr();
    let a_p = d_a.as_ptr();
    let beta_p = d_beta.as_ptr();
    let st_ref_p = d_state_ref.as_mut_ptr();
    let out_ref_p = d_out_ref.as_mut_ptr();
    let mut ref_args: [*mut libc::c_void; 16] = [
        &conv_p as *const _ as *mut libc::c_void,
        &alpha_p as *const _ as *mut libc::c_void,
        &dt_p as *const _ as *mut libc::c_void,
        &a_p as *const _ as *mut libc::c_void,
        &beta_p as *const _ as *mut libc::c_void,
        &st_ref_p as *const _ as *mut libc::c_void,
        &out_ref_p as *const _ as *mut libc::c_void,
        &s_v_i as *const _ as *mut libc::c_void,
        &hk_i as *const _ as *mut libc::c_void,
        &hv_i as *const _ as *mut libc::c_void,
        &nt_i as *const _ as *mut libc::c_void,
        &eps as *const _ as *mut libc::c_void,
        &null_snap as *const _ as *mut libc::c_void,
        &z_sz as *const _ as *mut libc::c_void,
        &z_sz as *const _ as *mut libc::c_void,
        &ab_i as *const _ as *mut libc::c_void,
    ];
    unsafe {
        k.gdn_step_f32
            .launch((h_v as u32, 4, 1), (128, 1, 1), 0, &stream, &mut ref_args)
            .unwrap();
    }
    k.gdn_prefill_wy_wmma(
        &stream,
        d_conv.as_ptr(),
        d_alpha.as_ptr(),
        d_dt.as_ptr(),
        d_a.as_ptr(),
        d_beta.as_ptr(),
        d_state_wy.as_mut_ptr(),
        d_out_wy.as_mut_ptr(),
        hk_i,
        hv_i,
        nt_i,
        eps,
        ab_i,
    )
    .unwrap();

    let mut h_out_ref = vec![0.0f32; nt * h_v * 128];
    let mut h_out_wy = vec![0.0f32; nt * h_v * 128];
    let mut h_st_ref = vec![0.0f32; h_v * 128 * 128];
    let mut h_st_wy = vec![0.0f32; h_v * 128 * 128];
    d_out_ref.copy_to_host(&mut h_out_ref, &stream).unwrap();
    d_out_wy.copy_to_host(&mut h_out_wy, &stream).unwrap();
    d_state_ref.copy_to_host(&mut h_st_ref, &stream).unwrap();
    d_state_wy.copy_to_host(&mut h_st_wy, &stream).unwrap();
    stream.synchronize().unwrap();

    let err_out = rel_l2(&h_out_ref, &h_out_wy);
    let err_st = rel_l2(&h_st_ref, &h_st_wy);
    assert!(err_out < 5e-3, "gdn_prefill_wy_wmma out rel_l2={err_out}");
    assert!(err_st < 5e-3, "gdn_prefill_wy_wmma state rel_l2={err_st}");

    // 2. Sparse QSA WMMA (`attn_gqa_sparse_wmma_split_fp8_gfx12`) vs SIMT (`attn_gqa_sparse_split_fp8_gfx12`)
    let n_head = 16usize;
    let n_head_kv = 2usize;
    let gqa = n_head / n_head_kv;
    let num_pages = 8usize;
    let seq_len = num_pages * 16;
    let nt_q = 32usize;
    let max_sel = 64usize;
    let kq_scale = 1.0f32 / 16.0f32;

    let q_h: Vec<f32> = (0..nt_q * n_head * 256)
        .map(|i| (((i * 23) % 61) as f32 - 30.0) * 0.05)
        .collect();
    // Valid FP8 E4M3 bytes (avoid NaN 0x7f/0xff)
    let k_pg: Vec<u8> = (0..num_pages * 16 * n_head_kv * 256)
        .map(|i| ((i * 17 + 5) % 0x68) as u8)
        .collect();
    let v_pg: Vec<u8> = (0..num_pages * 16 * n_head_kv * 256)
        .map(|i| ((i * 31 + 11) % 0x68) as u8)
        .collect();
    let k_sc: Vec<f32> = vec![0.125f32; num_pages * 16 * n_head_kv];
    let v_sc: Vec<f32> = vec![0.25f32; num_pages * 16 * n_head_kv];
    let tbl: Vec<i32> = (0..num_pages as i32).collect();
    let mut sel_idx = vec![0i32; nt_q * max_sel];
    let mut sel_cnt = vec![0i32; nt_q];
    for t in 0..nt_q {
        let cnt = 37 + (t % 25);
        sel_cnt[t] = cnt as i32;
        for s in 0..cnt {
            sel_idx[t * max_sel + s] = ((s * 3 + t) % seq_len) as i32;
        }
    }

    let d_q = DeviceBuffer::from_slice(&q_h, &stream).unwrap();
    let d_kp = DeviceBuffer::from_slice(&k_pg, &stream).unwrap();
    let d_vp = DeviceBuffer::from_slice(&v_pg, &stream).unwrap();
    let d_ks = DeviceBuffer::from_slice(&k_sc, &stream).unwrap();
    let d_vs = DeviceBuffer::from_slice(&v_sc, &stream).unwrap();
    let d_tbl = DeviceBuffer::from_slice(&tbl, &stream).unwrap();
    let d_sidx = DeviceBuffer::from_slice(&sel_idx, &stream).unwrap();
    let d_scnt = DeviceBuffer::from_slice(&sel_cnt, &stream).unwrap();
    let mut d_o_simt = DeviceBuffer::<f32>::alloc(nt_q * n_head * 256).unwrap();
    let mut d_o_wmma = DeviceBuffer::<f32>::alloc(nt_q * n_head * 256).unwrap();

    // Launch SIMT directly (num_splits = 1)
    let q_p = d_q.as_ptr();
    let kp_p = d_kp.as_ptr();
    let vp_p = d_vp.as_ptr();
    let ks_p = d_ks.as_ptr();
    let vs_p = d_vs.as_ptr();
    let tbl_p = d_tbl.as_ptr();
    let sidx_p = d_sidx.as_ptr();
    let scnt_p = d_scnt.as_ptr();
    let ms_i = max_sel as i32;
    let sl_i = seq_len as i32;
    let nh_i = n_head as i32;
    let nhkv_i = n_head_kv as i32;
    let ntq_i = nt_q as i32;
    let ips_i = max_sel as i32;
    let ns_i = 1i32;
    let np_i = num_pages as i32;
    let null_p: *mut f32 = std::ptr::null_mut();
    let os_p = d_o_simt.as_mut_ptr();
    let mut simt_args: [*mut libc::c_void; 20] = [
        &q_p as *const _ as *mut libc::c_void,
        &kp_p as *const _ as *mut libc::c_void,
        &vp_p as *const _ as *mut libc::c_void,
        &ks_p as *const _ as *mut libc::c_void,
        &vs_p as *const _ as *mut libc::c_void,
        &tbl_p as *const _ as *mut libc::c_void,
        &sidx_p as *const _ as *mut libc::c_void,
        &scnt_p as *const _ as *mut libc::c_void,
        &ms_i as *const _ as *mut libc::c_void,
        &sl_i as *const _ as *mut libc::c_void,
        &nh_i as *const _ as *mut libc::c_void,
        &nhkv_i as *const _ as *mut libc::c_void,
        &kq_scale as *const _ as *mut libc::c_void,
        &ntq_i as *const _ as *mut libc::c_void,
        &ips_i as *const _ as *mut libc::c_void,
        &ns_i as *const _ as *mut libc::c_void,
        &np_i as *const _ as *mut libc::c_void,
        &null_p as *const _ as *mut libc::c_void,
        &null_p as *const _ as *mut libc::c_void,
        &os_p as *const _ as *mut libc::c_void,
    ];
    unsafe {
        k.attn_gqa_sparse_split_fp8_gfx12
            .launch(
                (1, (n_head_kv * nt_q) as u32, 1),
                ((gqa * 32) as u32, 1, 1),
                0,
                &stream,
                &mut simt_args,
            )
            .unwrap();
    }
    k.attn_gqa_sparse_fp8(
        &stream,
        d_q.as_ptr(),
        d_kp.as_ptr(),
        d_vp.as_ptr(),
        d_ks.as_ptr(),
        d_vs.as_ptr(),
        d_tbl.as_ptr(),
        d_sidx.as_ptr(),
        d_scnt.as_ptr(),
        ms_i,
        sl_i,
        nh_i,
        nhkv_i,
        kq_scale,
        nt_q as u32,
        np_i,
        d_o_wmma.as_mut_ptr(),
    )
    .unwrap();

    let mut h_os = vec![0.0f32; nt_q * n_head * 256];
    let mut h_ow = vec![0.0f32; nt_q * n_head * 256];
    d_o_simt.copy_to_host(&mut h_os, &stream).unwrap();
    d_o_wmma.copy_to_host(&mut h_ow, &stream).unwrap();
    stream.synchronize().unwrap();

    let err_attn = rel_l2(&h_os, &h_ow);
    assert!(err_attn < 5e-3, "attn_gqa_sparse_wmma rel_l2={err_attn}");
    println!(
        "  Phase 4 parity: gdn_wy out={err_out:.2e} state={err_st:.2e}, sparse_qsa_wmma={err_attn:.2e}"
    );
}

#[test]
fn test_phase5_gemm_wmma_128x128_parity() {
    let ctx = HipContext::init(0).expect("HIP init failed");
    let stream = HipStream::new_non_blocking().expect("stream");
    let k = HipKernels::load(ctx).expect("load kernels");

    let n_rows = 2048usize;
    let n_cols = 256usize;
    let nt = 1024usize;
    let x_h: Vec<f32> = (0..nt * n_cols)
        .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.03)
        .collect();
    let d_x = DeviceBuffer::from_slice(&x_h, &stream).unwrap();

    for qt in [
        QuantType::Q4_K,
        QuantType::Q5_K,
        QuantType::Q6_K,
        QuantType::Q8_0,
        QuantType::MXFP4,
        QuantType::BF16,
    ] {
        let rb = qt.row_bytes(n_cols);
        let w_bytes: Vec<u8> = match qt {
            QuantType::Q6_K => synth_q6_k_matrix(n_rows, n_cols),
            QuantType::BF16 => (0..n_rows * n_cols)
                .flat_map(|i| {
                    let v = (((i * 13) % 53) as f32 - 26.0) * 0.02;
                    half::bf16::from_f32(v).to_le_bytes()
                })
                .collect(),
            _ => {
                // Valid finite quant blocks (avoid NaN f16 headers by writing 0x3800 = 0.5f16 into headers)
                let mut buf = vec![0u8; n_rows * rb];
                let bs = qt.block_size();
                let nb = n_cols / bs;
                let bb = rb / nb;
                for r in 0..n_rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        if qt == QuantType::MXFP4 {
                            buf[off] = 124; // UE8M0 2^-3 = 0.125
                            for j in 1..bb {
                                buf[off + j] = ((r * 31 + b * 17 + j * 13) & 0xff) as u8;
                            }
                        } else {
                            // f16 scale = 0.0625 (0x2c00)
                            buf[off] = 0x00;
                            buf[off + 1] = 0x2c;
                            let start_j = if qt == QuantType::Q4_K || qt == QuantType::Q5_K {
                                buf[off + 2] = 0x00;
                                buf[off + 3] = 0x28;
                                4
                            } else {
                                2
                            };
                            for j in start_j..bb {
                                buf[off + j] = ((r * 31 + b * 17 + j * 13) & 0xff) as u8;
                            }
                        }
                    }
                }
                buf
            }
        };
        let d_w = DeviceBuffer::from_slice(&w_bytes, &stream).unwrap();
        let mut d_y_ref = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
        let mut d_y_128 = DeviceBuffer::<f32>::alloc(nt * n_rows).unwrap();
        k.gemm_quant_simt(
            &stream,
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y_ref.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            qt,
            nt as u32,
        )
        .unwrap();
        k.gemm_quant_wmma(
            &stream,
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y_128.as_mut_ptr(),
            n_rows as i32,
            n_cols as i32,
            qt,
            nt as u32,
        )
        .unwrap();
        let mut h_ref = vec![0.0f32; nt * n_rows];
        let mut h_128 = vec![0.0f32; nt * n_rows];
        d_y_ref.copy_to_host(&mut h_ref, &stream).unwrap();
        d_y_128.copy_to_host(&mut h_128, &stream).unwrap();
        stream.synchronize().unwrap();
        let err = rel_l2(&h_ref, &h_128);
        assert!(err < 5e-3, "gemm_wmma_128x128 {qt:?} rel_l2={err}");
        println!("  Phase 5 gemm_wmma_128x128 {qt:?}: rel_l2={err:.2e}");
    }
}

#[test]
fn test_lemon_squeeze_kernels_parity_and_bench() {
    use airig_hip::HipEvent;
    let ctx = HipContext::init(0).expect("init GPU 0");
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    // 1. Fused `dsv41_rmsnorm_rope_store_kv_fp16` exact parity
    {
        let nt = 5usize;
        let dim = 512usize;
        let rope_dim = 64i32;
        let kv_in: Vec<f32> = (0..nt * dim).map(|i| ((i as f32) * 0.031).sin() * 1.7).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.5 + ((i as f32) * 0.07).cos() * 0.25).collect();
        let pos: Vec<i32> = (1024..1024 + nt as i32).collect();
        let d_in = DeviceBuffer::from_slice(&kv_in, &stream).unwrap();
        let d_w = DeviceBuffer::from_slice(&w, &stream).unwrap();
        let d_pos = DeviceBuffer::from_slice(&pos, &stream).unwrap();
        let mut d_ref_f32 = DeviceBuffer::<f32>::alloc(nt * dim).unwrap();
        let mut d_ref_f16 = DeviceBuffer::<u16>::alloc(nt * dim).unwrap();
        let mut d_fus_f32 = DeviceBuffer::<f32>::alloc(nt * dim).unwrap();
        let mut d_fus_f16 = DeviceBuffer::<u16>::alloc(nt * dim).unwrap();

        k.rmsnorm_grouped(&stream, d_in.as_ptr(), d_w.as_ptr(), d_ref_f32.as_mut_ptr(), nt as u32, dim as i32, 1, 1e-6).unwrap();
        k.dsv41_rope_tail(&stream, d_ref_f32.as_mut_ptr(), d_pos.as_ptr(), 1, dim as i32, rope_dim, 10000.0, 1.0, 4096, 32.0, 1.0, false, nt as i32).unwrap();
        k.dsv41_store_kv_fp16(&stream, d_ref_f32.as_ptr(), d_ref_f16.as_mut_ptr(), 0, dim as i32, 0, nt as i32).unwrap();

        k.dsv41_rmsnorm_rope_store_kv_fp16(&stream, d_in.as_ptr(), d_w.as_ptr(), d_pos.as_ptr(), d_fus_f32.as_mut_ptr(), d_fus_f16.as_mut_ptr(), rope_dim, 10000.0, 1.0, 4096, 32.0, 1.0, 1e-6, nt as i32).unwrap();
        let mut h_rf32 = vec![0.0f32; nt * dim];
        let mut h_ff32 = vec![0.0f32; nt * dim];
        let mut h_rf16 = vec![0u16; nt * dim];
        let mut h_ff16 = vec![0u16; nt * dim];
        d_ref_f32.copy_to_host(&mut h_rf32, &stream).unwrap();
        d_fus_f32.copy_to_host(&mut h_ff32, &stream).unwrap();
        d_ref_f16.copy_to_host(&mut h_rf16, &stream).unwrap();
        d_fus_f16.copy_to_host(&mut h_ff16, &stream).unwrap();
        stream.synchronize().unwrap();
        let err = rel_l2(&h_rf32, &h_ff32);
        let f16_diffs = h_rf16.iter().zip(&h_ff16).filter(|(a, b)| a != b).count();
        assert!(err < 1e-6, "fused rmsnorm+rope+store rel_l2={err}");
        assert_eq!(f16_diffs, 0, "fused rmsnorm+rope+store fp16 diffs={f16_diffs}");
        println!("[1] dsv41_rmsnorm_rope_store_kv_fp16: rel_l2={err:.2e}, fp16_diffs=0 PASS");
    }

    // 2. Compile-time Q8_0 `batched_head_gemm_q8_0_mt*` parity + benchmark (`output_a` shape)
    {
        let n_head = 16usize;
        let out_dim = 512usize;
        let in_dim = 4096usize;
        let rb = QuantType::Q8_0.row_bytes(in_dim);
        let hs = out_dim * rb;
        let mut w_bytes = vec![0u8; n_head * hs];
        for (i, b) in w_bytes.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 5)) & 0xff) as u8;
        }
        // Set clean valid FP16 scales (0x3800 = 0.5) on every 34-byte Q8_0 block
        for blk in 0..(w_bytes.len() / 34) {
            w_bytes[blk * 34] = 0x00;
            w_bytes[blk * 34 + 1] = 0x38;
        }
        let d_w = DeviceBuffer::from_slice(&w_bytes, &stream).unwrap();
        for &nt in &[1usize, 4, 5] {
            let x: Vec<f32> = (0..nt * n_head * in_dim).map(|i| ((i as f32) * 0.013).sin()).collect();
            let d_x = DeviceBuffer::from_slice(&x, &stream).unwrap();
            let mut d_y_old = DeviceBuffer::<f32>::alloc(nt * n_head * out_dim).unwrap();
            let mut d_y_new = DeviceBuffer::<f32>::alloc(nt * n_head * out_dim).unwrap();

            // Old generic kernel direct launch
            let q_code = QuantType::Q8_0 as i32;
            let nh_i = n_head as i32;
            let od_i = out_dim as i32;
            let id_i = in_dim as i32;
            let nt_i = nt as i32;
            let wp = d_w.as_ptr();
            let xp = d_x.as_ptr();
            let yop = d_y_old.as_mut_ptr();
            let run_old = || {
                if nt == 1 {
                    let mut args: [*mut libc::c_void; 9] = [
                        &wp as *const _ as *mut libc::c_void, &xp as *const _ as *mut libc::c_void, &yop as *const _ as *mut libc::c_void,
                        &nh_i as *const _ as *mut libc::c_void, &od_i as *const _ as *mut libc::c_void, &id_i as *const _ as *mut libc::c_void,
                        &hs as *const _ as *mut libc::c_void, &rb as *const _ as *mut libc::c_void, &q_code as *const _ as *mut libc::c_void,
                    ];
                    unsafe { k.batched_head_gemm_quant_f32.launch(((out_dim as u32).div_ceil(4), n_head as u32, 1), (128, 1, 1), 0, &stream, &mut args).unwrap(); }
                } else {
                    let mut args: [*mut libc::c_void; 10] = [
                        &wp as *const _ as *mut libc::c_void, &xp as *const _ as *mut libc::c_void, &yop as *const _ as *mut libc::c_void,
                        &nh_i as *const _ as *mut libc::c_void, &od_i as *const _ as *mut libc::c_void, &id_i as *const _ as *mut libc::c_void,
                        &hs as *const _ as *mut libc::c_void, &rb as *const _ as *mut libc::c_void, &q_code as *const _ as *mut libc::c_void,
                        &nt_i as *const _ as *mut libc::c_void,
                    ];
                    unsafe { k.batched_head_gemm_quant_mt5_f32.launch(((out_dim as u32).div_ceil(4), n_head as u32, 1), (128, 1, 1), 0, &stream, &mut args).unwrap(); }
                }
            };
            run_old();
            k.batched_head_gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y_new.as_mut_ptr(), nt as i32, n_head as i32, out_dim as i32, in_dim as i32, hs, rb, QuantType::Q8_0).unwrap();
            let mut h_old = vec![0.0f32; nt * n_head * out_dim];
            let mut h_new = vec![0.0f32; nt * n_head * out_dim];
            d_y_old.copy_to_host(&mut h_old, &stream).unwrap();
            d_y_new.copy_to_host(&mut h_new, &stream).unwrap();
            stream.synchronize().unwrap();
            let err = rel_l2(&h_old, &h_new);
            assert!(err < 1e-5, "batched_head_gemm_q8_0 nt={nt} rel_l2={err}");

            let ev0 = HipEvent::new().unwrap();
            let ev1 = HipEvent::new().unwrap();
            let iters = 50;
            for _ in 0..5 { run_old(); }
            ev0.record(&stream).unwrap();
            for _ in 0..iters { run_old(); }
            ev1.record(&stream).unwrap();
            ev1.synchronize().unwrap();
            let old_us = HipEvent::elapsed_ms(&ev0, &ev1).unwrap() * 1000.0 / iters as f32;

            for _ in 0..5 {
                k.batched_head_gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y_new.as_mut_ptr(), nt as i32, n_head as i32, out_dim as i32, in_dim as i32, hs, rb, QuantType::Q8_0).unwrap();
            }
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                k.batched_head_gemm_quant(&stream, d_w.as_ptr(), d_x.as_ptr(), d_y_new.as_mut_ptr(), nt as i32, n_head as i32, out_dim as i32, in_dim as i32, hs, rb, QuantType::Q8_0).unwrap();
            }
            ev1.record(&stream).unwrap();
            ev1.synchronize().unwrap();
            let new_us = HipEvent::elapsed_ms(&ev0, &ev1).unwrap() * 1000.0 / iters as f32;
            println!("[2] batched_head_gemm Q8_0 nt={nt}: old={old_us:.1}us -> new={new_us:.1}us ({:.2}x), rel_l2={err:.2e}", old_us / new_us);
        }
    }

    // 3. Split-K FlashDecoding MLA + fused inverse RoPE parity + benchmark (`n_head=128, max_sel=512, swa=128`)
    {
        let n_head = 128usize;
        let ring_cap = 256usize;
        let comp_cap = 1024usize;
        let max_sel = 512usize;
        let start_pos = 1024i32;
        let raw_ring: Vec<u16> = (0..ring_cap * 512).map(|i| 0x3400u16 ^ ((i as u16) & 0x03ff)).collect();
        let comp_fp8: Vec<u8> = (0..comp_cap * 512).map(|i| ((i.wrapping_mul(29) & 0x3f) | 0x20) as u8).collect();
        let comp_sc: Vec<f32> = (0..comp_cap).map(|i| 0.05 + ((i % 17) as f32) * 0.01).collect();
        let sinks: Vec<f32> = (0..n_head).map(|i| -2.0 + (i as f32) * 0.01).collect();
        let d_ring = DeviceBuffer::from_slice(&raw_ring, &stream).unwrap();
        let d_comp = DeviceBuffer::from_slice(&comp_fp8, &stream).unwrap();
        let d_csc = DeviceBuffer::from_slice(&comp_sc, &stream).unwrap();
        let d_sinks = DeviceBuffer::from_slice(&sinks, &stream).unwrap();
        let mut d_part_o = DeviceBuffer::<f32>::alloc(8 * 5 * n_head * 512).unwrap();
        let mut d_part_ml = DeviceBuffer::<f32>::alloc(8 * 5 * n_head * 2).unwrap();

        for &(nt, n_splits) in &[(1usize, 8i32), (4, 4), (5, 4)] {
            let q: Vec<f32> = (0..nt * n_head * 512).map(|i| ((i as f32) * 0.019).sin() * 0.5).collect();
            let raw_b: Vec<u16> = (0..nt * 512).map(|i| 0x3400u16 ^ ((i as u16) & 0x03ff)).collect();
            let sel: Vec<i32> = (0..nt * max_sel).map(|i| ((i * 7) % comp_cap) as i32).collect();
            let pos: Vec<i32> = (start_pos..start_pos + nt as i32).collect();
            let d_q = DeviceBuffer::from_slice(&q, &stream).unwrap();
            let d_rb = DeviceBuffer::from_slice(&raw_b, &stream).unwrap();
            let d_sel = DeviceBuffer::from_slice(&sel, &stream).unwrap();
            let d_pos = DeviceBuffer::from_slice(&pos, &stream).unwrap();
            let mut d_out_ref = DeviceBuffer::<f32>::alloc(nt * n_head * 512).unwrap();
            let mut d_out_sk = DeviceBuffer::<f32>::alloc(nt * n_head * 512).unwrap();
            let kq_scale = 1.0f32 / (512.0f32).sqrt();

            k.dsv41_mla_attn_512_fp8(&stream, d_q.as_ptr(), d_ring.as_ptr(), d_rb.as_ptr(), d_comp.as_ptr(), d_csc.as_ptr(), d_sel.as_ptr(), d_sinks.as_ptr(), d_out_ref.as_mut_ptr(), n_head as i32, ring_cap as i32, start_pos, 128, max_sel as i32, comp_cap as i32, kq_scale, false, nt as i32).unwrap();
            k.dsv41_rope_tail(&stream, d_out_ref.as_mut_ptr(), d_pos.as_ptr(), n_head as i32, 512, 64, 10000.0, 1.0, 4096, 32.0, 1.0, true, nt as i32).unwrap();

            k.dsv41_mla_attn_512_fp8_splitk(&stream, d_q.as_ptr(), d_ring.as_ptr(), d_rb.as_ptr(), d_comp.as_ptr(), d_csc.as_ptr(), d_sel.as_ptr(), d_sinks.as_ptr(), d_part_o.as_mut_ptr(), d_part_ml.as_mut_ptr(), d_out_sk.as_mut_ptr(), n_head as i32, ring_cap as i32, start_pos, 128, max_sel as i32, comp_cap as i32, kq_scale, false, nt as i32, n_splits, d_pos.as_ptr(), 64, 10000.0, 1.0, 4096, 32.0, 1.0).unwrap();

            let mut h_ref = vec![0.0f32; nt * n_head * 512];
            let mut h_sk = vec![0.0f32; nt * n_head * 512];
            d_out_ref.copy_to_host(&mut h_ref, &stream).unwrap();
            d_out_sk.copy_to_host(&mut h_sk, &stream).unwrap();
            stream.synchronize().unwrap();
            let err = rel_l2(&h_ref, &h_sk);
            assert!(err < 5e-4, "dsv41_mla_splitk nt={nt} splits={n_splits} rel_l2={err}");

            let ev0 = HipEvent::new().unwrap();
            let ev1 = HipEvent::new().unwrap();
            let iters = 40;
            for _ in 0..5 {
                k.dsv41_mla_attn_512_fp8(&stream, d_q.as_ptr(), d_ring.as_ptr(), d_rb.as_ptr(), d_comp.as_ptr(), d_csc.as_ptr(), d_sel.as_ptr(), d_sinks.as_ptr(), d_out_ref.as_mut_ptr(), n_head as i32, ring_cap as i32, start_pos, 128, max_sel as i32, comp_cap as i32, kq_scale, false, nt as i32).unwrap();
                k.dsv41_rope_tail(&stream, d_out_ref.as_mut_ptr(), d_pos.as_ptr(), n_head as i32, 512, 64, 10000.0, 1.0, 4096, 32.0, 1.0, true, nt as i32).unwrap();
            }
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                k.dsv41_mla_attn_512_fp8(&stream, d_q.as_ptr(), d_ring.as_ptr(), d_rb.as_ptr(), d_comp.as_ptr(), d_csc.as_ptr(), d_sel.as_ptr(), d_sinks.as_ptr(), d_out_ref.as_mut_ptr(), n_head as i32, ring_cap as i32, start_pos, 128, max_sel as i32, comp_cap as i32, kq_scale, false, nt as i32).unwrap();
                k.dsv41_rope_tail(&stream, d_out_ref.as_mut_ptr(), d_pos.as_ptr(), n_head as i32, 512, 64, 10000.0, 1.0, 4096, 32.0, 1.0, true, nt as i32).unwrap();
            }
            ev1.record(&stream).unwrap();
            ev1.synchronize().unwrap();
            let ref_us = HipEvent::elapsed_ms(&ev0, &ev1).unwrap() * 1000.0 / iters as f32;

            for _ in 0..5 {
                k.dsv41_mla_attn_512_fp8_splitk(&stream, d_q.as_ptr(), d_ring.as_ptr(), d_rb.as_ptr(), d_comp.as_ptr(), d_csc.as_ptr(), d_sel.as_ptr(), d_sinks.as_ptr(), d_part_o.as_mut_ptr(), d_part_ml.as_mut_ptr(), d_out_sk.as_mut_ptr(), n_head as i32, ring_cap as i32, start_pos, 128, max_sel as i32, comp_cap as i32, kq_scale, false, nt as i32, n_splits, d_pos.as_ptr(), 64, 10000.0, 1.0, 4096, 32.0, 1.0).unwrap();
            }
            ev0.record(&stream).unwrap();
            for _ in 0..iters {
                k.dsv41_mla_attn_512_fp8_splitk(&stream, d_q.as_ptr(), d_ring.as_ptr(), d_rb.as_ptr(), d_comp.as_ptr(), d_csc.as_ptr(), d_sel.as_ptr(), d_sinks.as_ptr(), d_part_o.as_mut_ptr(), d_part_ml.as_mut_ptr(), d_out_sk.as_mut_ptr(), n_head as i32, ring_cap as i32, start_pos, 128, max_sel as i32, comp_cap as i32, kq_scale, false, nt as i32, n_splits, d_pos.as_ptr(), 64, 10000.0, 1.0, 4096, 32.0, 1.0).unwrap();
            }
            ev1.record(&stream).unwrap();
            ev1.synchronize().unwrap();
            let sk_us = HipEvent::elapsed_ms(&ev0, &ev1).unwrap() * 1000.0 / iters as f32;
            println!("[3] MLA Split-K (nt={nt}, splits={n_splits}): ref+derope={ref_us:.1}us -> splitk={sk_us:.1}us ({:.2}x), rel_l2={err:.2e}", ref_us / sk_us);
        }
    }
}

#[test]
fn test_multibank_moe_gate_up_down_parity_and_bench() {
    let ctx = HipContext::init(0).unwrap();
    let k = HipKernels::load(ctx).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();

    // 1. Parity across all 4 multibank QTs (Bank B + Bank A MXFP4 + Lent Bank) at nt=6 (m=1,2,3,5,6).
    let n_embd = 512usize;
    let n_ff = 256usize;
    let n_exp = 32usize;
    let nt = 6usize;
    let top_k = 8usize;
    let topk_len = nt * top_k;
    let limit = 7.0f32;

    let x_host: Vec<f32> = (0..nt * n_embd)
        .map(|i| 0.35 * ((i as f32) * 0.037).sin() - 0.15 * ((i as f32) * 0.013).cos())
        .collect();
    let d_x = DeviceBuffer::from_slice(&x_host, &stream).unwrap();

    // Assign experts:
    //   0..10  -> Bank B slots 0..10
    //   10..16 -> Bank A (MXFP4) slots 0..6
    //   16..19 -> Lent Bank slots 0..3
    //   19..32 -> host miss (-1)
    let mut e2s_b = vec![-1i32; n_exp];
    let mut e2s_hot = vec![-1i32; n_exp];
    let mut e2s_lent = vec![-1i32; n_exp];
    let mut combined = vec![-1i32; n_exp];
    for s in 0..10 {
        e2s_b[s] = s as i32;
        combined[s] = s as i32;
    }
    for s in 0..6 {
        e2s_hot[10 + s] = s as i32;
        combined[10 + s] = (1 << 24) | (s as i32);
    }
    for s in 0..3 {
        e2s_lent[16 + s] = s as i32;
        combined[16 + s] = (2 << 24) | (s as i32);
    }
    let d_e2s_b = DeviceBuffer::from_slice(&e2s_b, &stream).unwrap();
    let d_e2s_hot = DeviceBuffer::from_slice(&e2s_hot, &stream).unwrap();
    let d_e2s_lent = DeviceBuffer::from_slice(&e2s_lent, &stream).unwrap();
    let d_comb = DeviceBuffer::from_slice(&combined, &stream).unwrap();

    // Build top_idx covering m=6 (exp 10 Bank A, exp 0 Bank B), m=5 (exp 11 Bank A, exp 1 Bank B),
    // m=3 (exp 16 Lent), m=2 (exp 2 Bank B), m=1 (exp 12 Bank A, exp 17 Lent), plus misses (exp 20..25).
    let rows: [[i32; 8]; 6] = [
        [10, 0, 11, 1, 16, 2, 12, 20],
        [10, 0, 11, 1, 16, 2, 17, 21],
        [10, 0, 11, 1, 16, 3, 22, 23],
        [10, 0, 11, 1, 4,  5, 24, 25],
        [10, 0, 11, 1, 6,  7, 13, 26],
        [10, 0, 8,  9, 14, 15, 18, 27],
    ];
    let top_idx: Vec<i32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    let top_wts: Vec<f32> = (0..topk_len)
        .map(|i| 0.08 + 0.03 * ((i % 7) as f32))
        .collect();
    let d_tidx = DeviceBuffer::from_slice(&top_idx, &stream).unwrap();
    let d_twts = DeviceBuffer::from_slice(&top_wts, &stream).unwrap();

    let mut d_as = DeviceBuffer::<i32>::alloc(n_exp).unwrap();
    let mut d_bo = DeviceBuffer::<i32>::alloc(n_exp + 1).unwrap();
    let mut d_ba = DeviceBuffer::<i32>::alloc(topk_len).unwrap();
    let mut d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_miss = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_hid_ref = DeviceBuffer::<f32>::alloc(topk_len * n_ff).unwrap();
    let mut d_hid_mb = DeviceBuffer::<f32>::alloc(topk_len * n_ff).unwrap();
    let mut d_out_ref = DeviceBuffer::<f32>::alloc(topk_len * n_embd).unwrap();
    let mut d_out_mb = DeviceBuffer::<f32>::alloc(topk_len * n_embd).unwrap();
    let mut d_red_ref = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();
    let mut d_red_mb = DeviceBuffer::<f32>::alloc(nt * n_embd).unwrap();

    let make_bytes = |n: usize, seed: u64| -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let b = (s >> 33) as u8;
                // Keep FP16/E8M0 exponents finite and moderate for synthetic quant blocks.
                b & 0x3f
            })
            .collect()
    };

    let gs_hot = QuantType::MXFP4.row_bytes(n_embd) * n_ff;
    let ds_hot = QuantType::MXFP4.row_bytes(n_ff) * n_embd;
    let d_wg_hot = DeviceBuffer::from_slice(&make_bytes(6 * gs_hot, 101), &stream).unwrap();
    let d_wu_hot = DeviceBuffer::from_slice(&make_bytes(6 * gs_hot, 102), &stream).unwrap();
    let d_wd_hot = DeviceBuffer::from_slice(&make_bytes(6 * ds_hot, 103), &stream).unwrap();

    for qt_b in [QuantType::MXFP4, QuantType::IQ2_XXS, QuantType::IQ2_S, QuantType::IQ3_S] {
        let gs_b = qt_b.row_bytes(n_embd) * n_ff;
        let ds_b = qt_b.row_bytes(n_ff) * n_embd;
        let d_wg_b = DeviceBuffer::from_slice(&make_bytes(10 * gs_b, 201 + qt_b as u64), &stream).unwrap();
        let d_wu_b = DeviceBuffer::from_slice(&make_bytes(10 * gs_b, 202 + qt_b as u64), &stream).unwrap();
        let d_wd_b = DeviceBuffer::from_slice(&make_bytes(10 * ds_b, 203 + qt_b as u64), &stream).unwrap();
        let d_wg_lent = DeviceBuffer::from_slice(&make_bytes(3 * gs_b, 301 + qt_b as u64), &stream).unwrap();
        let d_wu_lent = DeviceBuffer::from_slice(&make_bytes(3 * gs_b, 302 + qt_b as u64), &stream).unwrap();
        let d_wd_lent = DeviceBuffer::from_slice(&make_bytes(3 * ds_b, 303 + qt_b as u64), &stream).unwrap();

        d_hid_ref.zero_async(&stream).unwrap();
        d_out_ref.zero_async(&stream).unwrap();
        // Legacy 3-bank path
        for &(e2s_ptr, wg_p, gs, wu_p, us, wd_p, ds, qt, mb) in &[
            (d_e2s_b.as_ptr(), d_wg_b.as_ptr(), gs_b, d_wu_b.as_ptr(), gs_b, d_wd_b.as_ptr(), ds_b, qt_b, 10u32),
            (d_e2s_hot.as_ptr(), d_wg_hot.as_ptr(), gs_hot, d_wu_hot.as_ptr(), gs_hot, d_wd_hot.as_ptr(), ds_hot, QuantType::MXFP4, 6u32),
            (d_e2s_lent.as_ptr(), d_wg_lent.as_ptr(), gs_b, d_wu_lent.as_ptr(), gs_b, d_wd_lent.as_ptr(), ds_b, qt_b, 3u32),
        ] {
            k.moe_build_buckets(&stream, d_tidx.as_ptr(), e2s_ptr, d_as.as_mut_ptr(), d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(), d_miss.as_mut_ptr(), topk_len as i32, n_exp as i32).unwrap();
            k.moe_gate_up_bucketed_clamped(&stream, wg_p, gs, wu_p, us, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_x.as_ptr(), d_hid_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, qt, qt, mb, i32::MAX, limit).unwrap();
            k.moe_down_bucketed_write(&stream, wd_p, ds, d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_twts.as_ptr(), d_hid_ref.as_ptr(), d_out_ref.as_mut_ptr(), n_embd as i32, n_ff as i32, qt, mb).unwrap();
        }
        k.moe_reduce_topk(&stream, d_out_ref.as_ptr(), d_tidx.as_ptr(), d_comb.as_ptr(), d_red_ref.as_mut_ptr(), n_embd as i32, top_k as i32, nt as u32).unwrap();

        // Unified multi-bank path (both `MC_CHUNK=6` and wide `mb10` `MC_CHUNK=10/8`)
        for wide_mc in [false, true] {
            d_hid_mb.zero_async(&stream).unwrap();
            d_out_mb.zero_async(&stream).unwrap();
            k.moe_build_buckets(&stream, d_tidx.as_ptr(), d_comb.as_ptr(), d_as.as_mut_ptr(), d_bo.as_mut_ptr(), d_ba.as_mut_ptr(), d_na.as_mut_ptr(), d_miss.as_mut_ptr(), topk_len as i32, n_exp as i32).unwrap();
            k.moe_gate_up_bucketed_multibank_clamped(&stream, d_wg_b.as_ptr(), gs_b, d_wu_b.as_ptr(), gs_b, qt_b, d_wg_hot.as_ptr(), gs_hot, d_wu_hot.as_ptr(), gs_hot, d_wg_lent.as_ptr(), d_wu_lent.as_ptr(), d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_x.as_ptr(), d_hid_mb.as_mut_ptr(), n_embd as i32, n_ff as i32, top_k as i32, 19, i32::MAX, limit, wide_mc).unwrap();
            k.moe_down_bucketed_write_multibank(&stream, d_wd_b.as_ptr(), ds_b, qt_b, d_wd_hot.as_ptr(), ds_hot, d_wd_lent.as_ptr(), d_as.as_ptr(), d_bo.as_ptr(), d_ba.as_ptr(), d_na.as_ptr(), d_twts.as_ptr(), d_hid_mb.as_ptr(), d_out_mb.as_mut_ptr(), n_embd as i32, n_ff as i32, 19, wide_mc).unwrap();
            k.moe_reduce_topk(&stream, d_out_mb.as_ptr(), d_tidx.as_ptr(), d_comb.as_ptr(), d_red_mb.as_mut_ptr(), n_embd as i32, top_k as i32, nt as u32).unwrap();

            let mut h_ref = vec![0.0f32; nt * n_embd];
            let mut h_mb = vec![0.0f32; nt * n_embd];
            d_red_ref.copy_to_host(&mut h_ref, &stream).unwrap();
            d_red_mb.copy_to_host(&mut h_mb, &stream).unwrap();
            stream.synchronize().unwrap();
            let max_abs = h_ref.iter().zip(&h_mb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  Multibank MoE ({qt_b:?} + MXFP4 + Lent, nt=6, wide_mc={wide_mc}): max_abs={max_abs:.2e}");
            assert!(max_abs < 1e-6, "multibank parity failed for {qt_b:?} wide_mc={wide_mc}: max_abs={max_abs}");
        }
    }
}

#[test]
fn test_mt12_and_f32_decode_gemm_parity() {
    let ctx = HipContext::init(0).unwrap();
    let stream = HipStream::new_non_blocking().unwrap();
    let k = HipKernels::load(ctx).unwrap();

    let nt = 10usize;
    let n_cols = 2048usize;
    let n_rows_splitk = 24usize;
    let n_rows_big = 384usize;

    let mut x_host = vec![0.0f32; nt * n_cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 29) as f32 - 14.0) * 0.05;
    }
    let d_x = DeviceBuffer::<f32>::alloc(x_host.len()).unwrap();
    d_x.copy_from_host(&x_host, &stream).unwrap();

    // 1. `gemm_splitk_f32_mt12` (`24 x 2048`, `nt = 10`) vs CPU exact dot
    let mut w_sk = vec![0.0f32; n_rows_splitk * n_cols];
    for (i, v) in w_sk.iter_mut().enumerate() {
        *v = (((i * 19 + 3) % 23) as f32 - 11.0) * 0.04;
    }
    let w_sk_u8: &[u8] = unsafe {
        std::slice::from_raw_parts(w_sk.as_ptr() as *const u8, w_sk.len() * 4)
    };
    let d_w_sk = DeviceBuffer::<u8>::alloc(w_sk_u8.len()).unwrap();
    d_w_sk.copy_from_host(w_sk_u8, &stream).unwrap();
    let mut d_y_sk = DeviceBuffer::<f32>::alloc(nt * n_rows_splitk).unwrap();
    k.gemm_quant(
        &stream,
        d_w_sk.as_ptr(),
        d_x.as_ptr(),
        d_y_sk.as_mut_ptr(),
        n_rows_splitk as i32,
        n_cols as i32,
        QuantType::F32,
        nt as u32,
    )
    .unwrap();
    let mut h_y_sk = vec![0.0f32; nt * n_rows_splitk];
    d_y_sk.copy_to_host(&mut h_y_sk, &stream).unwrap();
    stream.synchronize().unwrap();
    let mut max_sk = 0.0f32;
    for t in 0..nt {
        for r in 0..n_rows_splitk {
            let mut acc = 0.0f64;
            for c in 0..n_cols {
                acc += (w_sk[r * n_cols + c] as f64) * (x_host[t * n_cols + c] as f64);
            }
            max_sk = max_sk.max((h_y_sk[t * n_rows_splitk + r] - acc as f32).abs());
        }
    }
    println!("  gemm_splitk_f32_mt12 (24x2048, nt=10): max_abs={max_sk:.2e}");
    assert!(max_sk < 1e-4, "gemm_splitk_f32_mt12 parity failed: {max_sk}");

    // 2. `gemm_f32_mt12` (`384 x 2048`, `nt = 10`) vs CPU exact dot
    let mut w_big = vec![0.0f32; n_rows_big * n_cols];
    for (i, v) in w_big.iter_mut().enumerate() {
        *v = (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03;
    }
    let w_big_u8: &[u8] = unsafe {
        std::slice::from_raw_parts(w_big.as_ptr() as *const u8, w_big.len() * 4)
    };
    let d_w_big = DeviceBuffer::<u8>::alloc(w_big_u8.len()).unwrap();
    d_w_big.copy_from_host(w_big_u8, &stream).unwrap();
    let mut d_y_big = DeviceBuffer::<f32>::alloc(nt * n_rows_big).unwrap();
    k.gemm_quant(
        &stream,
        d_w_big.as_ptr(),
        d_x.as_ptr(),
        d_y_big.as_mut_ptr(),
        n_rows_big as i32,
        n_cols as i32,
        QuantType::F32,
        nt as u32,
    )
    .unwrap();
    let mut h_y_big = vec![0.0f32; nt * n_rows_big];
    d_y_big.copy_to_host(&mut h_y_big, &stream).unwrap();
    stream.synchronize().unwrap();
    let mut max_big = 0.0f32;
    for t in 0..nt {
        for r in [0usize, 1, 7, 191, 383] {
            let mut acc = 0.0f64;
            for c in 0..n_cols {
                acc += (w_big[r * n_cols + c] as f64) * (x_host[t * n_cols + c] as f64);
            }
            max_big = max_big.max((h_y_big[t * n_rows_big + r] - acc as f32).abs());
        }
    }
    println!("  gemm_f32_mt12 (384x2048, nt=10): max_abs={max_big:.2e}");
    assert!(max_big < 1e-4, "gemm_f32_mt12 parity failed: {max_big}");

    // 3. `gemm_q8_0_mt12` + `gemm_dual_q8_0_mt12` + `shexp_gate_up_glu_q8_0_mt12` + `shexp_down_sigmoid_acc_q8_0_mt12`
    let nb = n_cols / 32;
    let rb_q8 = nb * 34;
    let mut w_q8_a = vec![0u8; n_rows_big * rb_q8];
    let mut w_q8_b = vec![0u8; n_rows_big * rb_q8];
    for r in 0..n_rows_big {
        for b in 0..nb {
            let off = r * rb_q8 + b * 34;
            let sc = half::f16::from_f32(0.02 + ((r + b) % 5) as f32 * 0.005).to_le_bytes();
            w_q8_a[off] = sc[0];
            w_q8_a[off + 1] = sc[1];
            w_q8_b[off] = sc[0];
            w_q8_b[off + 1] = sc[1];
            for j in 0..32 {
                w_q8_a[off + 2 + j] = ((((r * 7 + b * 3 + j) % 21) as i8) - 10) as u8;
                w_q8_b[off + 2 + j] = ((((r * 5 + b * 11 + j) % 19) as i8) - 9) as u8;
            }
        }
    }
    let d_qa = DeviceBuffer::<u8>::alloc(w_q8_a.len()).unwrap();
    let d_qb = DeviceBuffer::<u8>::alloc(w_q8_b.len()).unwrap();
    d_qa.copy_from_host(&w_q8_a, &stream).unwrap();
    d_qb.copy_from_host(&w_q8_b, &stream).unwrap();
    let mut d_ya_dual = DeviceBuffer::<f32>::alloc(nt * n_rows_big).unwrap();
    let mut d_yb_dual = DeviceBuffer::<f32>::alloc(nt * n_rows_big).unwrap();
    let mut d_ya_ref = DeviceBuffer::<f32>::alloc(nt * n_rows_big).unwrap();
    let mut d_yb_ref = DeviceBuffer::<f32>::alloc(nt * n_rows_big).unwrap();
    k.gemm_quant_dual(
        &stream,
        d_qa.as_ptr(),
        d_ya_dual.as_mut_ptr(),
        n_rows_big as i32,
        QuantType::Q8_0,
        d_qb.as_ptr(),
        d_yb_dual.as_mut_ptr(),
        n_rows_big as i32,
        QuantType::Q8_0,
        d_x.as_ptr(),
        n_cols as i32,
        nt as u32,
    )
    .unwrap();
    k.gemm_quant_simt(&stream, d_qa.as_ptr(), d_x.as_ptr(), d_ya_ref.as_mut_ptr(), n_rows_big as i32, n_cols as i32, QuantType::Q8_0, nt as u32).unwrap();
    k.gemm_quant_simt(&stream, d_qb.as_ptr(), d_x.as_ptr(), d_yb_ref.as_mut_ptr(), n_rows_big as i32, n_cols as i32, QuantType::Q8_0, nt as u32).unwrap();
    let mut ha_d = vec![0.0f32; nt * n_rows_big];
    let mut hb_d = vec![0.0f32; nt * n_rows_big];
    let mut ha_r = vec![0.0f32; nt * n_rows_big];
    let mut hb_r = vec![0.0f32; nt * n_rows_big];
    d_ya_dual.copy_to_host(&mut ha_d, &stream).unwrap();
    d_yb_dual.copy_to_host(&mut hb_d, &stream).unwrap();
    d_ya_ref.copy_to_host(&mut ha_r, &stream).unwrap();
    d_yb_ref.copy_to_host(&mut hb_r, &stream).unwrap();
    stream.synchronize().unwrap();
    let max_dual = ha_d.iter().zip(&ha_r).chain(hb_d.iter().zip(&hb_r)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("  gemm_dual_q8_0_mt12 (384x2048, nt=10): max_abs={max_dual:.2e}");
    assert!(max_dual < 1e-4, "gemm_dual_q8_0_mt12 parity failed: {max_dual}");
}

#[test]
fn test_dsv41_radix_topk_512_and_mla_subnormal_p_amax() {
    let ctx = HipContext::init(0).expect("HIP init");
    let stream = HipStream::new_non_blocking().expect("stream");
    let k = HipKernels::load(ctx).expect("load kernels");

    // 1. Multi-wave `dsv41_radix_topk` with n_items=2048 > top_k=512 (exercises LDS sort without global L0 race)
    let nt_r = 4usize;
    let n_items = 2048usize;
    let top_k = 512usize;
    let mut scores = vec![-1e30f32; nt_r * n_items];
    for t in 0..nt_r {
        for p in 0..n_items {
            // Mix unique scores across all 32 warps plus ties at the boundary
            let v = if p % 4 == 0 {
                ((p * 37 + t * 131) % 997) as f32 * 0.01
            } else {
                ((p * 17 + t * 53) % 1500) as f32 * 0.01
            };
            scores[t * n_items + p] = v;
        }
    }
    let d_scores = DeviceBuffer::from_slice(&scores, &stream).unwrap();
    let mut d_sel = DeviceBuffer::<i32>::alloc(nt_r * top_k).unwrap();
    // Pre-poison `d_sel` with garbage to catch any stale global read
    let poison = vec![-999_999i32; nt_r * top_k];
    d_sel.copy_from_host(&poison, &stream).unwrap();
    k.dsv41_radix_topk(
        &stream,
        d_scores.as_ptr(),
        d_sel.as_mut_ptr(),
        std::ptr::null_mut(),
        n_items as i32,
        n_items as i32,
        top_k as i32,
        nt_r as i32,
        -1e20,
    )
    .unwrap();
    let mut got_sel = vec![0i32; nt_r * top_k];
    d_sel.copy_to_host(&mut got_sel, &stream).unwrap();
    stream.synchronize().unwrap();
    for t in 0..nt_r {
        let mut ranked: Vec<(f32, i32)> = (0..n_items)
            .map(|p| (scores[t * n_items + p], p as i32))
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut expected: Vec<i32> = ranked[..top_k].iter().map(|x| x.1).collect();
        expected.sort_unstable();
        let row = &got_sel[t * top_k..(t + 1) * top_k];
        assert_eq!(row, expected.as_slice(), "dsv41_radix_topk_512 mismatch at t={t}");
    }

    // 2. Sharp MLA attention scores causing subnormal `p_amax ~ 1e-39` (`16.0f / p_amax` overflow guard)
    let n_head = 16usize;
    let ring_cap = 128usize;
    let start_pos = 128i32;
    let nt = 2usize;
    let mut q = vec![0.0f32; nt * n_head * 512];
    for t in 0..nt {
        for h in 0..n_head {
            q[(t * n_head + h) * 512] = 100.0; // Huge dot product on dim 0
            q[(t * n_head + h) * 512 + 1] = 1.0;
        }
    }
    // Tile 0 (kp=1..8): key 1 has huge score (+1000 -> m_run = +1000).
    // Tile 1 (kp=9..16): key 9 has score +912.7 (delta = -87.3 -> exp(-87.3) = 1.2e-38 subnormal!),
    // other keys in tile 1 have score 0 (delta = -1000 -> exp = 0.0 -> 0.0 * Inf = NaN if unguarded!).
    let mut ring_f32 = vec![0.0f32; ring_cap * 512];
    ring_f32[1 * 512] = 10.0 * (512.0f32).sqrt();
    ring_f32[1 * 512 + 1] = 1.0;
    ring_f32[9 * 512] = 9.127 * (512.0f32).sqrt();
    ring_f32[9 * 512 + 1] = 2.0;
    let batch_f32 = vec![0.0f32; nt * 512];
    let d_rr_f32 = DeviceBuffer::from_slice(&ring_f32, &stream).unwrap();
    let d_rb_f32 = DeviceBuffer::from_slice(&batch_f32, &stream).unwrap();
    let mut d_ring = DeviceBuffer::<u16>::alloc(ring_cap * 512).unwrap();
    let mut d_rb = DeviceBuffer::<u16>::alloc(nt * 512).unwrap();
    k.dsv41_store_kv_fp16(&stream, d_rr_f32.as_ptr(), d_ring.as_mut_ptr(), 0, 512, 127, ring_cap as i32)
        .unwrap();
    k.dsv41_store_kv_fp16(&stream, d_rb_f32.as_ptr(), d_rb.as_mut_ptr(), 0, 512, 0, nt as i32)
        .unwrap();
    let sinks = vec![-2.0f32; n_head];
    let pos_ids: Vec<i32> = (0..nt).map(|t| start_pos + t as i32).collect();
    let d_q = DeviceBuffer::from_slice(&q, &stream).unwrap();
    let d_sinks = DeviceBuffer::from_slice(&sinks, &stream).unwrap();
    let d_pos = DeviceBuffer::from_slice(&pos_ids, &stream).unwrap();
    let mut d_out_wmma = DeviceBuffer::<f32>::alloc(nt * n_head * 512).unwrap();
    let mut d_out_sk = DeviceBuffer::<f32>::alloc(nt * n_head * 512).unwrap();
    let n_splits = 4i32;
    let mut d_part_o = DeviceBuffer::<f32>::alloc(n_splits as usize * nt * n_head * 512).unwrap();
    let mut d_part_ml = DeviceBuffer::<f32>::alloc(n_splits as usize * nt * n_head * 2).unwrap();
    let kq_scale = 1.0 / (512.0f32).sqrt();
    k.dsv41_mla_attn_512_fp8(
        &stream,
        d_q.as_ptr(),
        d_ring.as_ptr(),
        d_rb.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        d_sinks.as_ptr(),
        d_out_wmma.as_mut_ptr(),
        n_head as i32,
        ring_cap as i32,
        start_pos,
        128,
        0,
        0,
        kq_scale,
        false,
        nt as i32,
    )
    .unwrap();
    k.dsv41_mla_attn_512_fp8_splitk(
        &stream,
        d_q.as_ptr(),
        d_ring.as_ptr(),
        d_rb.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        d_sinks.as_ptr(),
        d_part_o.as_mut_ptr(),
        d_part_ml.as_mut_ptr(),
        d_out_sk.as_mut_ptr(),
        n_head as i32,
        ring_cap as i32,
        start_pos,
        128,
        0,
        0,
        kq_scale,
        false,
        nt as i32,
        n_splits,
        d_pos.as_ptr(),
        64,
        10000.0,
        1.0,
        4096,
        32.0,
        1.0,
    )
    .unwrap();
    let mut out_wmma = vec![0.0f32; nt * n_head * 512];
    let mut out_sk = vec![0.0f32; nt * n_head * 512];
    d_out_wmma.copy_to_host(&mut out_wmma, &stream).unwrap();
    d_out_sk.copy_to_host(&mut out_sk, &stream).unwrap();
    stream.synchronize().unwrap();
    assert!(
        out_wmma.iter().all(|v| v.is_finite()),
        "dsv41_mla_attn_512_fp8 produced NaN/Inf on subnormal p_amax!"
    );
    assert!(
        out_sk.iter().all(|v| v.is_finite()),
        "dsv41_mla_attn_512_fp8_splitk produced NaN/Inf on subnormal p_amax!"
    );
}
