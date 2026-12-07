use airig_cpu::{
    BlockQ8F, ColdExpertPackRef, PinnedPool, PleGatherer, compute_ple_indices, cpu_capabilities,
    gemv_quant_row_major, load_expert_rank_table, moe_ffn_cpu, moe_ffn_cpu_batch,
    moe_ffn_cpu_clamped, moe_ffn_cpu_missed, moe_ffn_cpu_missed_ext,
    moe_ffn_cpu_missed_ext_clamped, moe_ffn_cpu_sparse_compact,
    moe_ffn_cpu_sparse_compact_with_host_clamped, quantize_q8_f32, quantize_rows_q8, vec_dot,
    vec_dot2_q8_fast, vec_dot_f32_ref, vec_dot_q8_fast, vec_dot_q8_ref,
};
use airig_gguf::{BpeTokenizer, GgufModelSet, QuantType, Qwen4ExpHyperParams, discover_model_shards};
use std::time::Instant;

fn test_shards() -> Option<Vec<std::path::PathBuf>> {
    let v = discover_model_shards();
    if v.is_empty() { None } else { Some(v) }
}

#[test]
fn test_cpu_caps_and_pinned_pool() {
    let caps = cpu_capabilities();
    println!("CPU caps: {caps:?}");
    assert!(caps.avx512f && caps.avx512vnni && caps.avx512vbmi && caps.fma);

    let pool = PinnedPool::default_ryzen7700();
    assert_eq!(pool.num_workers(), 7);
    let mut out = vec![0usize; 256];
    let addr = out.as_mut_ptr() as usize;
    pool.dispatch(256, |i| unsafe {
        *((addr as *mut usize).add(i)) = i * 3 + 1;
    });
    for (i, &v) in out.iter().enumerate() {
        assert_eq!(v, i * 3 + 1);
    }
    println!("PinnedPool 7 workers initialized; any_pinned={}", pool.any_pinned());
}

#[test]
fn test_avx512_dots_and_ple_live_shard() {
    let Some(shards) = test_shards() else {
        eprintln!("Skipping live shard test (model shards not present)");
        return;
    };
    let model = GgufModelSet::open(&shards).expect("open shards");
    let hp = Qwen4ExpHyperParams::from_gguf(&model).expect("hparams");
    let tok = BpeTokenizer::from_gguf(&model).expect("tok");
    let pool = PinnedPool::default_ryzen7700();

    // Verify vec_dot (AVX-512 FMA) vs vec_dot_f32_ref across every real tensor quant type!
    let checks: &[&str] = if hp.block_count == 40 {
        &[
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.1.attn_qkv_gate.weight",
            "blk.3.attn_q.weight",
            "output.weight",
            "token_embd.weight",
            "blk.0.ssm_out.weight",
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.hc_attn_norm.weight",
        ]
    } else {
        &[
            "blk.0.ffn_gate_exps.weight",  // IQ3_XXS
            "blk.0.ffn_down_exps.weight",  // IQ4_NL
            "blk.1.ffn_gate_exps.weight",  // IQ2_S
            "blk.1.ffn_down_exps.weight",  // Q2_0
            "blk.17.ffn_gate_exps.weight", // IQ3_S
            "blk.3.attn_q.weight",         // IQ4_XS
            "blk.0.attn_gate.weight",      // Q4_K
            "blk.1.attn_qkv.weight",       // Q5_K
            "output.weight",               // Q6_K
            "blk.0.ssm_out.weight",        // Q8_0
            "blk.0.hc_attn_down.weight",   // BF16
            "blk.0.hc_attn_norm.weight",   // F32
        ]
    };

    for tname in checks {
        let tref = model.req_tensor(tname).expect(tname);
        let cols = tref.desc.ne0();
        let row = tref.row_slice(0);
        let mut x = vec![0.0f32; cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.0137).sin() + 0.5 * ((i as f32) * 0.071).cos();
        }
        let ref_val = vec_dot_f32_ref(tref.desc.quant, row, &x);
        let simd_val = vec_dot(tref.desc.quant, row, &x);
        let rel = (ref_val - simd_val).abs() / ref_val.abs().max(1e-6);
        assert!(
            rel < 1e-4,
            "AVX-512 FMA mismatch on {tname} ({:?}): ref={ref_val} simd={simd_val} rel={rel}",
            tref.desc.quant
        );

        if cols % 32 == 0 {
            let xq = quantize_q8_f32(&x);
            let q8_ref = vec_dot_q8_ref(tref.desc.quant, row, &xq);
            let vnni = vec_dot_q8_fast(tref.desc.quant, row, &xq);
            let rel_q8 = (q8_ref - vnni).abs() / q8_ref.abs().max(1e-6);
            assert!(
                rel_q8 < 1e-4,
                "AVX-512 VNNI vs scalar Q8 mismatch on {tname} ({:?}): ref={q8_ref} vnni={vnni} rel={rel_q8}",
                tref.desc.quant
            );
            let rb = tref.desc.quant.row_bytes(cols);
            if tref.as_bytes().len() >= 2 * rb {
                let row1 = &tref.as_bytes()[rb..2 * rb];
                let q8_ref1 = vec_dot_q8_ref(tref.desc.quant, row1, &xq);
                let (d0, d1) = vec_dot2_q8_fast(tref.desc.quant, row, row1, &xq);
                let rel0 = (q8_ref - d0).abs() / q8_ref.abs().max(1e-6);
                let rel1 = (q8_ref1 - d1).abs() / q8_ref1.abs().max(1e-6);
                assert!(
                    rel0 < 1e-4 && rel1 < 1e-4,
                    "Dual-row mismatch on {tname}: rel0={rel0} rel1={rel1}"
                );
            }
            let vnni_vs_f32 = (ref_val - vnni).abs() / ref_val.abs().max(1e-4);
            println!(
                "  {tname:30} {:?}: fma_rel={rel:.2e}, vnni_q8_rel={rel_q8:.2e}, vnni_vs_f32={vnni_vs_f32:.4}",
                tref.desc.quant
            );
        }
    }

    // Parallel GEMV test on blk.0.ffn_shexp (shared expert gate)
    let n_embd = hp.n_embd;
    let n_ff_exp = hp.n_ff_exp;
    let shexp_g = model.req_tensor("blk.0.ffn_gate_shexp.weight").unwrap();
    let x_embd: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.01).sin()).collect();
    let mut gemv_out = vec![0.0f32; shexp_g.desc.ne1()];
    gemv_quant_row_major(
        shexp_g.desc.quant,
        shexp_g.as_bytes(),
        shexp_g.desc.ne1(),
        shexp_g.desc.ne0(),
        &x_embd,
        &pool,
        &mut gemv_out,
    );
    assert!(gemv_out.iter().all(|v| v.is_finite()));

    // Benchmark routed experts of layer 0 on 7 pinned CPU cores (`moe_ffn_cpu`)
    let g_exp = model.req_tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let u_exp = model.req_tensor("blk.0.ffn_up_exps.weight").unwrap();
    let d_exp = model.req_tensor("blk.0.ffn_down_exps.weight").unwrap();
    let mut moe_out = vec![0.0f32; n_embd];
    let max_e = hp.expert_count - 1;
    let exp_ids = [0, 3, 17, 42, 99, 128, 160.min(max_e), 192.min(max_e), 224.min(max_e), max_e];
    let exp_wts = [0.1f32; 10];
    let t0 = Instant::now();
    moe_ffn_cpu(
        &x_embd,
        &exp_ids,
        &exp_wts,
        g_exp.desc.quant,
        g_exp.as_bytes(),
        u_exp.desc.quant,
        u_exp.as_bytes(),
        d_exp.desc.quant,
        d_exp.as_bytes(),
        n_embd,
        n_ff_exp,
        &pool,
        &mut moe_out,
    );
    let moe_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let moe_l2: f32 = moe_out.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(moe_out.iter().all(|v| v.is_finite()) && moe_l2 > 0.0);
    println!("  blk.0 top-10 CPU MoE latency (cold page fault + AVX-512): {moe_ms:.3} ms");

    // Warm benchmark second pass
    let t1 = Instant::now();
    moe_ffn_cpu(
        &x_embd,
        &exp_ids,
        &exp_wts,
        g_exp.desc.quant,
        g_exp.as_bytes(),
        u_exp.desc.quant,
        u_exp.as_bytes(),
        d_exp.desc.quant,
        d_exp.as_bytes(),
        n_embd,
        n_ff_exp,
        &pool,
        &mut moe_out,
    );
    println!(
        "  blk.0 top-10 CPU MoE latency (warm VNNI, AVX-512): {:.3} ms",
        t1.elapsed().as_secs_f64() * 1000.0
    );

    // Batched VNNI MoE parity vs single-token moe_ffn_cpu (nt=4)
    let x_batch = vec![x_embd.clone(); 4].concat();
    let ids_batch: Vec<i32> = (0..4).flat_map(|_| exp_ids.iter().map(|&i| i as i32)).collect();
    let wts_batch = vec![0.1f32; 40];
    let mut batch_out = vec![0.0f32; 4 * n_embd];
    moe_ffn_cpu_batch(
        &x_batch,
        &ids_batch,
        &wts_batch,
        4,
        10,
        g_exp.desc.quant,
        g_exp.as_bytes(),
        u_exp.desc.quant,
        u_exp.as_bytes(),
        d_exp.desc.quant,
        d_exp.as_bytes(),
        n_embd,
        n_ff_exp,
        &pool,
        &mut batch_out,
    );
    let diff: f32 = batch_out[..n_embd]
        .iter()
        .zip(moe_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-4, "moe_ffn_cpu_batch diff={diff}");

    // Live PLE 3-gram hash + Shard 2 pread64 gatherer test
    let prompt_ids = tok.encode("fn main() { println!(\"hello\"); }", false);
    let indices = compute_ple_indices(&hp, &prompt_ids, &[]);
    assert_eq!(indices.len(), prompt_ids.len() * 16);

    let ple = PleGatherer::from_gguf(&model, &hp).expect("open PLE Shard 2");
    let t2 = Instant::now();
    let vecs = ple.gather_token_ple_f32(&hp, &prompt_ids, &[], &pool);
    let cold_us = t2.elapsed().as_secs_f64() * 1e6;
    assert_eq!(vecs.len(), prompt_ids.len() * n_embd);
    assert!(vecs.iter().all(|v| v.is_finite()));
    let l2: f32 = vecs.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(l2 > 0.0);

    let t3 = Instant::now();
    let vecs2 = ple.gather_token_ple_f32(&hp, &prompt_ids, &[], &pool);
    let hot_us = t3.elapsed().as_secs_f64() * 1e6;
    assert_eq!(vecs, vecs2);
    let (hits, misses) = ple.cache_stats();
    println!(
        "  PLE gather ({} tokens x 16 heads): cold={cold_us:.1} us, hot={hot_us:.1} us, stats hits={hits} misses={misses}",
        prompt_ids.len()
    );
    assert!(hits >= (prompt_ids.len() * 16) as u64);

    // Also unit check F16/Q4_0/Q2_K/Q3_K/IQ1_S/IQ2_XXS/IQ2_XS scalar vs simd
    for qt in [
        QuantType::F16,
        QuantType::Q4_0,
        QuantType::Q2_K,
        QuantType::Q3_K,
        QuantType::IQ2_XXS,
        QuantType::IQ2_XS,
        QuantType::IQ1_S,
    ] {
        let raw = vec![0x3cu8; qt.row_bytes(256)];
        let x256: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.2).collect();
        let a = vec_dot_f32_ref(qt, &raw, &x256);
        let b = vec_dot(qt, &raw, &x256);
        let err = (a - b).abs() / a.abs().max(1e-6);
        assert!(err < 1e-4, "err={err} on {qt:?}");
    }
}

#[test]
fn test_expert_rank_table_and_moe_ffn_cpu_missed() {
    let rank_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("config/expert_rank_qwen4exp.bin");
    let ranks = load_expert_rank_table(&rank_path).expect("load AREX table");
    assert_eq!(ranks.len(), 48 * 512);
    let mut seen = vec![false; 48 * 512];
    for e in &ranks {
        assert!((e.layer as usize) < 48 && (e.expert as usize) < 512);
        let idx = (e.layer as usize) * 512 + (e.expert as usize);
        assert!(!seen[idx], "duplicate ({}, {})", e.layer, e.expert);
        seen[idx] = true;
    }
    assert!(seen.into_iter().all(|v| v));

    let Some(shards) = test_shards() else {
        return;
    };
    let model = GgufModelSet::open(&shards[..1]).expect("open shard 1");
    let pool = PinnedPool::default_ryzen7700();
    let g_exp = model.req_tensor("blk.0.ffn_gate_exps.weight").unwrap();
    let u_exp = model.req_tensor("blk.0.ffn_up_exps.weight").unwrap();
    let d_exp = model.req_tensor("blk.0.ffn_down_exps.weight").unwrap();
    let n_embd = g_exp.desc.ne0();
    let n_ff = g_exp.desc.ne1();
    let n_exp = g_exp.desc.dims.get(2).copied().unwrap_or(512) as usize;

    // Even experts are mapped to GPU (>= 0), odd experts run on CPU (-1)
    let exp_to_slot: Vec<i32> = (0..n_exp as i32).map(|e| if e % 2 == 0 { e / 2 } else { -1 }).collect();
    let all_cpu = vec![-1i32; n_exp];

    for nt in [1usize, 5, 64] {
        let mut x = vec![0.0f32; nt * n_embd];
        let mut ids = vec![0i32; nt * 10];
        let mut wts = vec![0.0f32; nt * 10];
        let mut odd_only_ids = Vec::with_capacity(nt * 10);
        let mut odd_only_wts = Vec::with_capacity(nt * 10);

        for t in 0..nt {
            for d in 0..n_embd {
                x[t * n_embd + d] = (((t * 17 + d) as f32) * 0.011).sin();
            }
            for k in 0..10 {
                // Mix even (GPU-resident) and odd (CPU-missed) experts; keep some shared misses across tokens
                let e = ((t * 7 + k * 13) % 40) as i32;
                let w = 0.05 + 0.01 * (k as f32);
                ids[t * 10 + k] = e;
                wts[t * 10 + k] = w;
                if e % 2 != 0 {
                    odd_only_ids.push(e);
                    odd_only_wts.push(w);
                } else {
                    odd_only_ids.push(0);
                    odd_only_wts.push(0.0);
                }
            }
        }

        let mut ref_out = vec![0.0f32; nt * n_embd];
        moe_ffn_cpu_batch(
            &x,
            &odd_only_ids,
            &odd_only_wts,
            nt,
            10,
            g_exp.desc.quant,
            g_exp.as_bytes(),
            u_exp.desc.quant,
            u_exp.as_bytes(),
            d_exp.desc.quant,
            d_exp.as_bytes(),
            n_embd,
            n_ff,
            &pool,
            &mut ref_out,
        );

        let mut missed_out = vec![999.0f32; nt * n_embd];
        let count = moe_ffn_cpu_missed(
            &x,
            &ids,
            &wts,
            &exp_to_slot,
            nt,
            10,
            g_exp.desc.quant,
            g_exp.as_bytes(),
            u_exp.desc.quant,
            u_exp.as_bytes(),
            d_exp.desc.quant,
            d_exp.as_bytes(),
            n_embd,
            n_ff,
            &pool,
            &mut missed_out,
        );
        assert!(count > 0);
        let max_diff = ref_out
            .iter()
            .zip(missed_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "nt={nt} max_diff={max_diff}");

        // Verify pre_x_q8 + ColdExpertPackRef exact bitwise parity vs moe_ffn_cpu_missed (with mixed hits & misses)
        let mut sparse_ids = ids.clone();
        if nt > 1 {
            for k in 0..10 {
                sparse_ids[k] = 0; // force token 0 to have 0 misses so sparse_pre branch executes too!
            }
        }
        let mut baseline_out = vec![0.0f32; nt * n_embd];
        let b_cnt = moe_ffn_cpu_missed(
            &x,
            &sparse_ids,
            &wts,
            &exp_to_slot,
            nt,
            10,
            g_exp.desc.quant,
            g_exp.as_bytes(),
            u_exp.desc.quant,
            u_exp.as_bytes(),
            d_exp.desc.quant,
            d_exp.as_bytes(),
            n_embd,
            n_ff,
            &pool,
            &mut baseline_out,
        );
        let g_eb = n_ff * g_exp.desc.quant.row_bytes(n_embd);
        let u_eb = n_ff * u_exp.desc.quant.row_bytes(n_embd);
        let d_eb = n_embd * d_exp.desc.quant.row_bytes(n_ff);
        let mut cp_g = Vec::new();
        let mut cp_u = Vec::new();
        let mut cp_d = Vec::new();
        let mut e2c = vec![-1i32; n_exp];
        let mut ci = 0i32;
        for ex in 0..n_exp {
            if exp_to_slot[ex] < 0 {
                cp_g.extend_from_slice(&g_exp.as_bytes()[ex * g_eb..(ex + 1) * g_eb]);
                cp_u.extend_from_slice(&u_exp.as_bytes()[ex * u_eb..(ex + 1) * u_eb]);
                cp_d.extend_from_slice(&d_exp.as_bytes()[ex * d_eb..(ex + 1) * d_eb]);
                e2c[ex] = ci;
                ci += 1;
            }
        }
        let mut pre_q8: Vec<BlockQ8F> = Vec::new();
        quantize_rows_q8(&x, nt, n_embd, &mut pre_q8);
        let mut ext_out = vec![0.0f32; nt * n_embd];
        let e_cnt = moe_ffn_cpu_missed_ext(
            &x,
            &sparse_ids,
            &wts,
            &exp_to_slot,
            nt,
            10,
            g_exp.desc.quant,
            g_exp.as_bytes(),
            u_exp.desc.quant,
            u_exp.as_bytes(),
            d_exp.desc.quant,
            d_exp.as_bytes(),
            n_embd,
            n_ff,
            &pool,
            &mut ext_out,
            Some(&pre_q8),
            Some(ColdExpertPackRef {
                gate: &cp_g,
                up: &cp_u,
                down: &cp_d,
                exp_to_cold: &e2c,
            }),
        );
        assert_eq!(e_cnt, b_cnt);
        assert_eq!(ext_out, baseline_out, "ext bitwise mismatch at nt={nt}");

        // Check zero misses path
        let all_gpu = vec![1i32; n_exp];
        let mut zero_out = vec![123.0f32; nt * n_embd];
        let zcount = moe_ffn_cpu_missed(
            &x,
            &ids,
            &wts,
            &all_gpu,
            nt,
            10,
            g_exp.desc.quant,
            g_exp.as_bytes(),
            u_exp.desc.quant,
            u_exp.as_bytes(),
            d_exp.desc.quant,
            d_exp.as_bytes(),
            n_embd,
            n_ff,
            &pool,
            &mut zero_out,
        );
        assert_eq!(zcount, 0);
        assert!(zero_out.iter().all(|&v| v == 0.0));
        let _ = &all_cpu;
    }

    // Benchmark 1 cold miss with all 7 cores vs warm 1-token full CPU MoE
    let x1: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.01).sin()).collect();
    let ids1 = [1i32, 2, 4, 6, 8, 10, 12, 14, 16, 18]; // only 1 missed expert!
    let wts1 = [0.1f32; 10];
    let mut o1 = vec![0.0f32; n_embd];
    let t0 = Instant::now();
    for _ in 0..10 {
        let c = moe_ffn_cpu_missed(
            &x1,
            &ids1,
            &wts1,
            &exp_to_slot,
            1,
            10,
            g_exp.desc.quant,
            g_exp.as_bytes(),
            u_exp.desc.quant,
            u_exp.as_bytes(),
            d_exp.desc.quant,
            d_exp.as_bytes(),
            n_embd,
            n_ff,
            &pool,
            &mut o1,
        );
        assert_eq!(c, 1);
    }
    println!(
        "  7-core 1-cold-miss CPU MoE avg latency: {:.1} us",
        t0.elapsed().as_secs_f64() * 1e5
    );

    // Verify moe_ffn_cpu_sparse_compact exact parity vs moe_ffn_cpu_missed_ext
    let mut is_cpu_exp = [false; 512];
    let mut e2s_sub = vec![0i32; n_exp];
    for e in 0..n_exp {
        if e % 2 != 0 {
            is_cpu_exp[e] = true;
            e2s_sub[e] = -1;
        }
    }
    let nt_sp = 64usize;
    let x_sp: Vec<f32> = (0..nt_sp * n_embd).map(|i| ((i as f32) * 0.013).sin()).collect();
    let mut ids_sp = vec![0i32; nt_sp * 10];
    let mut wts_sp = vec![0.0f32; nt_sp * 10];
    for t in 0..nt_sp {
        for k in 0..10 {
            // Make half the tokens completely resident so compact indexing is exercised
            ids_sp[t * 10 + k] = if t % 2 == 0 { 0 } else { ((t * 5 + k * 7) % 40) as i32 };
            wts_sp[t * 10 + k] = 0.04 + 0.01 * (k as f32);
        }
    }
    let mut ref_sp = vec![0.0f32; nt_sp * n_embd];
    moe_ffn_cpu_missed_ext(
        &x_sp,
        &ids_sp,
        &wts_sp,
        &e2s_sub,
        nt_sp,
        10,
        g_exp.desc.quant,
        g_exp.as_bytes(),
        u_exp.desc.quant,
        u_exp.as_bytes(),
        d_exp.desc.quant,
        d_exp.as_bytes(),
        n_embd,
        n_ff,
        &pool,
        &mut ref_sp,
        None,
        None,
    );
    let mut out_tok_ids = vec![-1i32; nt_sp];
    let mut out_rows = vec![0.0f32; nt_sp * n_embd];
    let n_act_rows = moe_ffn_cpu_sparse_compact(
        &x_sp,
        &ids_sp,
        &wts_sp,
        &is_cpu_exp,
        nt_sp,
        10,
        g_exp.desc.quant,
        g_exp.as_bytes(),
        u_exp.desc.quant,
        u_exp.as_bytes(),
        d_exp.desc.quant,
        d_exp.as_bytes(),
        n_embd,
        n_ff,
        &pool,
        &mut out_tok_ids,
        &mut out_rows,
    );
    assert!(n_act_rows > 0 && n_act_rows < nt_sp);
    let mut expanded = vec![0.0f32; nt_sp * n_embd];
    for r in 0..n_act_rows {
        let tok = out_tok_ids[r] as usize;
        expanded[tok * n_embd..(tok + 1) * n_embd]
            .copy_from_slice(&out_rows[r * n_embd..(r + 1) * n_embd]);
    }
    let sp_diff = ref_sp
        .iter()
        .zip(expanded.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("  moe_ffn_cpu_sparse_compact (n_act={n_act_rows}/{nt_sp}) max_diff={sp_diff:.3e}");
    assert!(sp_diff < 1e-5, "sparse_compact mismatch: {sp_diff}");
}

#[test]
fn test_iq2_xxs_avx512_and_clamped_swiglu() {
    let cols = 512usize;
    let rb = QuantType::IQ2_XXS.row_bytes(cols);
    let mut w_row0 = vec![0u8; rb];
    let mut w_row1 = vec![0u8; rb];
    for (i, b) in w_row0.iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xff) as u8;
    }
    for (i, b) in w_row1.iter_mut().enumerate() {
        *b = ((i * 137 + 41) & 0xff) as u8;
    }
    let scale_bytes = half::f16::from_f32(0.15).to_le_bytes();
    for b in 0..(cols / 256) {
        w_row0[b * 66..b * 66 + 2].copy_from_slice(&scale_bytes);
        w_row1[b * 66..b * 66 + 2].copy_from_slice(&scale_bytes);
    }

    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.037).sin() * 2.5 + ((i as f32) * 0.11).cos())
        .collect();
    let ref0 = vec_dot_f32_ref(QuantType::IQ2_XXS, &w_row0, &x);
    let simd0 = vec_dot(QuantType::IQ2_XXS, &w_row0, &x);
    let rel_f32 = (ref0 - simd0).abs() / ref0.abs().max(1e-6);
    assert!(rel_f32 < 1e-4, "IQ2_XXS FMA mismatch: ref={ref0} simd={simd0}");

    let xq = quantize_q8_f32(&x);
    let q8_ref0 = vec_dot_q8_ref(QuantType::IQ2_XXS, &w_row0, &xq);
    let q8_ref1 = vec_dot_q8_ref(QuantType::IQ2_XXS, &w_row1, &xq);
    let vnni0 = vec_dot_q8_fast(QuantType::IQ2_XXS, &w_row0, &xq);
    let (d0, d1) = vec_dot2_q8_fast(QuantType::IQ2_XXS, &w_row0, &w_row1, &xq);
    assert!((q8_ref0 - vnni0).abs() / q8_ref0.abs().max(1e-6) < 1e-4);
    assert!((q8_ref0 - d0).abs() / q8_ref0.abs().max(1e-6) < 1e-4);
    assert!((q8_ref1 - d1).abs() / q8_ref1.abs().max(1e-6) < 1e-4);

    // Clamped SwiGLU parity test across all 3 CPU MoE entrypoints with large pre-activations (> 10.0)
    let pool = PinnedPool::default_ryzen7700();
    let n_embd = 256usize;
    let n_ff = 256usize;
    let n_exp = 4usize;
    let rb_gu = QuantType::IQ2_XXS.row_bytes(n_embd);
    let rb_dn_q2 = QuantType::Q2_0.row_bytes(n_ff);
    let mut w_gate = vec![0u8; n_exp * n_ff * rb_gu];
    let mut w_up = vec![0u8; n_exp * n_ff * rb_gu];
    let mut w_down = vec![0u8; n_exp * n_embd * rb_dn_q2];
    for (i, b) in w_gate.iter_mut().enumerate() {
        *b = ((i * 59 + 7) & 0xff) as u8;
    }
    for (i, b) in w_up.iter_mut().enumerate() {
        *b = ((i * 83 + 13) & 0xff) as u8;
    }
    for (i, b) in w_down.iter_mut().enumerate() {
        *b = ((i * 101 + 29) & 0xff) as u8;
    }
    let big_scale = half::f16::from_f32(0.8).to_le_bytes();
    for blk in w_gate.chunks_exact_mut(66) {
        blk[0..2].copy_from_slice(&big_scale);
    }
    for blk in w_up.chunks_exact_mut(66) {
        blk[0..2].copy_from_slice(&big_scale);
    }
    let dn_scale = half::f16::from_f32(0.1).to_le_bytes();
    for blk in w_down.chunks_exact_mut(18) {
        blk[0..2].copy_from_slice(&dn_scale);
    }

    let x_tok: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.19).sin() * 4.0).collect();
    let x_q8_tok = quantize_q8_f32(&x_tok);
    let eids = [1usize, 3];
    let ewts = [0.6f32, 1.9];
    let limit = 10.0f32;

    // Exact Q8 reference
    let mut ref_out = vec![0.0f32; n_embd];
    let mut max_raw_gu = 0.0f32;
    for (&e, &wt) in eids.iter().zip(ewts.iter()) {
        let g_exp = &w_gate[e * n_ff * rb_gu..(e + 1) * n_ff * rb_gu];
        let u_exp = &w_up[e * n_ff * rb_gu..(e + 1) * n_ff * rb_gu];
        let d_exp = &w_down[e * n_embd * rb_dn_q2..(e + 1) * n_embd * rb_dn_q2];
        let mut hid = vec![0.0f32; n_ff];
        for r in 0..n_ff {
            let g = vec_dot_q8_ref(QuantType::IQ2_XXS, &g_exp[r * rb_gu..(r + 1) * rb_gu], &x_q8_tok);
            let u = vec_dot_q8_ref(QuantType::IQ2_XXS, &u_exp[r * rb_gu..(r + 1) * rb_gu], &x_q8_tok);
            max_raw_gu = max_raw_gu.max(g.abs()).max(u.abs());
            let gc = g.min(limit);
            let uc = u.clamp(-limit, limit);
            hid[r] = (gc / (1.0 + (-gc).exp())) * uc;
        }
        let h_q8 = quantize_q8_f32(&hid);
        for r in 0..n_embd {
            ref_out[r] += wt * vec_dot_q8_ref(QuantType::Q2_0, &d_exp[r * rb_dn_q2..(r + 1) * rb_dn_q2], &h_q8);
        }
    }
    assert!(max_raw_gu > limit, "test failed to trigger clamp: max_raw_gu={max_raw_gu}");

    let mut out1 = vec![0.0f32; n_embd];
    moe_ffn_cpu_clamped(
        &x_tok,
        &eids,
        &ewts,
        QuantType::IQ2_XXS,
        &w_gate,
        QuantType::IQ2_XXS,
        &w_up,
        QuantType::Q2_0,
        &w_down,
        n_embd,
        n_ff,
        &pool,
        &mut out1,
        limit,
    );
    let diff1 = ref_out.iter().zip(out1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff1 < 1e-4, "moe_ffn_cpu_clamped diff={diff1}");

    let eids_i = [1i32, 3];
    let e2s = [-1i32; 4];
    let mut out2 = vec![0.0f32; n_embd];
    moe_ffn_cpu_missed_ext_clamped(
        &x_tok,
        &eids_i,
        &ewts,
        &e2s,
        1,
        2,
        QuantType::IQ2_XXS,
        &w_gate,
        QuantType::IQ2_XXS,
        &w_up,
        QuantType::Q2_0,
        &w_down,
        n_embd,
        n_ff,
        &pool,
        &mut out2,
        None,
        None,
        limit,
    );
    let diff2 = ref_out.iter().zip(out2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff2 < 1e-4, "moe_ffn_cpu_missed_ext_clamped diff={diff2}");

    let mut is_cpu = [false; 512];
    is_cpu[1] = true;
    is_cpu[3] = true;
    let mut tok_ids = [-1i32; 1];
    let mut out3 = vec![0.0f32; n_embd];
    let n_act = moe_ffn_cpu_sparse_compact_with_host_clamped(
        &x_tok,
        &eids_i,
        &ewts,
        &is_cpu,
        1,
        2,
        QuantType::IQ2_XXS,
        &w_gate,
        QuantType::IQ2_XXS,
        &w_up,
        QuantType::Q2_0,
        &w_down,
        n_embd,
        n_ff,
        &pool,
        &mut tok_ids,
        &mut out3,
        limit,
        || (),
    )
    .0;
    assert_eq!(n_act, 1);
    let diff3 = ref_out.iter().zip(out3.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff3 < 1e-4, "moe_ffn_cpu_sparse_compact_with_host_clamped diff={diff3}");
}
