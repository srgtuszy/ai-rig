use airig_cpu::{
    BlockQ8F, ColdExpertAosRef, ColdExpertPackRef, PinnedPool, PleGatherer, compute_ple_indices,
    cpu_capabilities, gemv_quant_row_major, load_expert_rank_table, moe_ffn_cpu,
    moe_ffn_cpu_batch, moe_ffn_cpu_clamped, moe_ffn_cpu_missed, moe_ffn_cpu_missed_aos_clamped,
    moe_ffn_cpu_missed_aos_clamped_async_cold, moe_ffn_cpu_missed_ext,
    moe_ffn_cpu_missed_ext_clamped, moe_ffn_cpu_sparse_compact,
    moe_ffn_cpu_sparse_compact_with_host_clamped, quantize_q8_f32, quantize_rows_q8, vec_dot,
    vec_dot2_multi_q8_fast, vec_dot2_q8_fast, vec_dot_f32_ref, vec_dot_q8_fast, vec_dot_q8_ref,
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

#[test]
fn test_mxfp4_and_iq2_xs_avx512_vnni_and_dsv41_engram() {
    use airig_cpu::compute_engram_indices;
    use airig_gguf::{DeepSeekV41HyperParams, quant};

    // 1. Synthetic MXFP4 (including odd block count: 2304 = 72 blocks, and 288 = 9 odd blocks!)
    for &cols in &[288usize, 2304usize] {
        let mut w0 = vec![0u8; QuantType::MXFP4.row_bytes(cols)];
        let mut w1 = vec![0u8; QuantType::MXFP4.row_bytes(cols)];
        let mut x = vec![0.0f32; cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.031).sin() - 0.3 * ((i as f32) * 0.077).cos();
        }
        let fsrc0: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.017).cos()).collect();
        let fsrc1: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.029).sin()).collect();
        quant::quantize_row_with_imatrix(QuantType::MXFP4, &fsrc0, None, &mut w0).unwrap();
        quant::quantize_row_with_imatrix(QuantType::MXFP4, &fsrc1, None, &mut w1).unwrap();

        let xq = quantize_q8_f32(&x);
        let r0 = vec_dot_q8_ref(QuantType::MXFP4, &w0, &xq);
        let r1 = vec_dot_q8_ref(QuantType::MXFP4, &w1, &xq);
        let s0 = vec_dot_q8_fast(QuantType::MXFP4, &w0, &xq);
        let s1 = vec_dot_q8_fast(QuantType::MXFP4, &w1, &xq);
        let (p0, p1) = vec_dot2_q8_fast(QuantType::MXFP4, &w0, &w1, &xq);
        assert!((r0 - s0).abs() < 1e-3, "MXFP4 cols={cols} r0={r0} s0={s0}");
        assert!((r1 - s1).abs() < 1e-3, "MXFP4 cols={cols} r1={r1} s1={s1}");
        assert!((r0 - p0).abs() < 1e-3, "MXFP4 cols={cols} r0={r0} p0={p0}");
        assert!((r1 - p1).abs() < 1e-3, "MXFP4 cols={cols} r1={r1} p1={p1}");
    }

    // 2. Live IQ2_XS, MXFP4, and Engram MXFP8 check on DeepSeek-V4.1 shards if present
    let base_dir = std::env::var("AIRIG_DSV41_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_default();
            std::path::PathBuf::from(home).join("models/deepseek-v4.1-flash-1214")
        });
    let shard1 = base_dir.join("UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf");
    let engram = base_dir.join("engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file");
    if !shard1.exists() || !engram.exists() {
        eprintln!("Skipping live DeepSeek-V4.1 CPU kernel & Engram test (files absent)");
        return;
    }

    let mut shard_paths = Vec::new();
    for s in 1..=6 {
        shard_paths.push(base_dir.join(format!(
            "UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-{s:05}-of-00007.gguf"
        )));
    }
    shard_paths.push(engram);
    let model = GgufModelSet::open(&shard_paths).unwrap();
    let hp = DeepSeekV41HyperParams::from_gguf(&model).unwrap();

    // Check IQ2_XS and MXFP4 tensors directly from live GGUF
    for tname in ["blk.0.ffn_down_exps.weight", "blk.2.ffn_gate_exps.weight", "blk.4.ffn_gate_exps.weight"] {
        let tref = model.req_tensor(tname).unwrap();
        let cols = tref.desc.ne0();
        let row0 = tref.row_slice(0);
        let row1 = tref.row_slice(1);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.011).sin() + 0.5 * ((i as f32) * 0.053).cos())
            .collect();
        let xq = quantize_q8_f32(&x);
        let r0 = vec_dot_q8_ref(tref.desc.quant, row0, &xq);
        let r1 = vec_dot_q8_ref(tref.desc.quant, row1, &xq);
        let s0 = vec_dot_q8_fast(tref.desc.quant, row0, &xq);
        let (p0, p1) = vec_dot2_q8_fast(tref.desc.quant, row0, row1, &xq);
        let tol = r0.abs().max(1.0) * 1e-4;
        assert!((r0 - s0).abs() <= tol, "{tname} ({:?}) r0={r0} s0={s0}", tref.desc.quant);
        assert!((r0 - p0).abs() <= tol, "{tname} ({:?}) r0={r0} p0={p0}", tref.desc.quant);
        assert!(
            (r1 - p1).abs() <= r1.abs().max(1.0) * 1e-4,
            "{tname} ({:?}) r1={r1} p1={p1}",
            tref.desc.quant
        );
    }

    // Check Engram hashing & pread64 MXFP8 gather (prefill + decode suffix parity!)
    let pool = PinnedPool::default_ryzen7700();
    let ple = PleGatherer::from_dsv41_gguf(&model, &hp).unwrap();
    let seq = [0u32, 128803, 21750, 260, 58408, 2019];
    let idx_full = compute_engram_indices(&hp, 0, &seq, &[]);
    let idx_prefix = compute_engram_indices(&hp, 0, &seq[..4], &[]);
    let idx_suffix = compute_engram_indices(&hp, 0, &seq[4..], &seq[..4]);
    let cols_per = hp.ple_cols_per_layer();
    assert_eq!(idx_full.len(), seq.len() * cols_per);
    assert_eq!(&idx_full[..4 * cols_per], &idx_prefix[..]);
    assert_eq!(&idx_full[4 * cols_per..], &idx_suffix[..]);

    let gathered = ple.gather_token_engram_f32(&hp, 0, &seq, &[], &pool);
    assert_eq!(gathered.len(), seq.len() * cols_per * hp.ple_head_dim);
    assert!(gathered.iter().all(|v| v.is_finite()));
}

#[test]
fn test_moe_ffn_cpu_missed_aos_clamped_parity() {
    use airig_gguf::quant;
    let pool = PinnedPool::default_ryzen7700();
    let n_embd = 256usize;
    let n_ff = 256usize;
    let n_exp = 16usize;
    let top_k = 4usize;
    let nt = 5usize;
    let qt = QuantType::IQ2_S;

    let grb = qt.row_bytes(n_embd);
    let urb = qt.row_bytes(n_embd);
    let drb = qt.row_bytes(n_ff);
    let g_eb = n_ff * grb;
    let u_eb = n_ff * urb;
    let d_eb = n_embd * drb;
    let raw_eb = g_eb + u_eb + d_eb;
    let slot_stride = raw_eb.next_multiple_of(4096);

    let mut w_g = vec![0u8; n_exp * g_eb];
    let mut w_u = vec![0u8; n_exp * u_eb];
    let mut w_d = vec![0u8; n_exp * d_eb];
    for ex in 0..n_exp {
        for r in 0..n_ff {
            let src_g: Vec<f32> = (0..n_embd).map(|c| ((ex * 31 + r * 7 + c) as f32 * 0.05).sin()).collect();
            let src_u: Vec<f32> = (0..n_embd).map(|c| ((ex * 19 + r * 11 + c) as f32 * 0.04).cos()).collect();
            quant::quantize_row_with_imatrix(qt, &src_g, None, &mut w_g[ex * g_eb + r * grb..ex * g_eb + (r + 1) * grb]).unwrap();
            quant::quantize_row_with_imatrix(qt, &src_u, None, &mut w_u[ex * u_eb + r * urb..ex * u_eb + (r + 1) * urb]).unwrap();
        }
        for r in 0..n_embd {
            let src_d: Vec<f32> = (0..n_ff).map(|c| ((ex * 23 + r * 5 + c) as f32 * 0.03).sin()).collect();
            quant::quantize_row_with_imatrix(qt, &src_d, None, &mut w_d[ex * d_eb + r * drb..ex * d_eb + (r + 1) * drb]).unwrap();
        }
    }

    let x: Vec<f32> = (0..nt * n_embd).map(|i| (i as f32 * 0.021).cos()).collect();
    // Mix GPU-resident (0..4 => slot >= 0), warm mmap (-1 in exp_to_cold: 4..10), and AoS-cached (10..16)
    let exp_to_gpu = vec![0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    let ids = vec![
        0, 1, 2, 3,       // token 0: all GPU
        4, 10, 5, 11,     // token 1: mixed warm + AoS
        12, 13, 6, 0,     // token 2: AoS + warm + GPU
        14, 15, 7, 10,    // token 3: repeated AoS
        8, 9, 11, 14,     // token 4
    ];
    let wts = vec![0.25f32; nt * top_k];

    let mut aos_packed = vec![0u8; 6 * slot_stride];
    let mut e2c = vec![-1i32; n_exp];
    for (ci, ex) in (10..n_exp).enumerate() {
        e2c[ex] = ci as i32;
        let base = ci * slot_stride;
        aos_packed[base..base + g_eb].copy_from_slice(&w_g[ex * g_eb..(ex + 1) * g_eb]);
        aos_packed[base + g_eb..base + g_eb + u_eb].copy_from_slice(&w_u[ex * u_eb..(ex + 1) * u_eb]);
        aos_packed[base + g_eb + u_eb..base + g_eb + u_eb + d_eb].copy_from_slice(&w_d[ex * d_eb..(ex + 1) * d_eb]);
    }
    // Poison cold GGUF ranges for ex in 10..n_exp to prove AoS slices are read instead of GGUF mmap!
    let mut corrupted_g = w_g.clone();
    let mut corrupted_u = w_u.clone();
    let mut corrupted_d = w_d.clone();
    corrupted_g[10 * g_eb..].fill(0xAA);
    corrupted_u[10 * u_eb..].fill(0xAA);
    corrupted_d[10 * d_eb..].fill(0xAA);

    let mut pre_q8 = Vec::new();
    quantize_rows_q8(&x, nt, n_embd, &mut pre_q8);

    let mut ref_out = vec![0.0f32; nt * n_embd];
    let mut aos_out = vec![0.0f32; nt * n_embd];
    let r_cnt = moe_ffn_cpu_missed_ext_clamped(
        &x, &ids, &wts, &exp_to_gpu, nt, top_k,
        qt, &w_g, qt, &w_u, qt, &w_d,
        n_embd, n_ff, &pool, &mut ref_out,
        Some(&pre_q8), None, 7.0,
    );
    let a_cnt = moe_ffn_cpu_missed_aos_clamped(
        &x, &ids, &wts, &exp_to_gpu, nt, top_k,
        qt, &corrupted_g, qt, &corrupted_u, qt, &corrupted_d,
        n_embd, n_ff, &pool, &mut aos_out,
        Some(&pre_q8),
        Some(ColdExpertAosRef {
            packed: &aos_packed,
            slot_stride,
            exp_to_cold: &e2c,
        }),
        7.0,
    );
    assert_eq!(r_cnt, a_cnt);
    assert_eq!(ref_out, aos_out, "AoS cold path must be bitwise identical");
}

#[test]
fn test_iq_zero_stall_and_multi_token_vnni_parity() {
    use airig_gguf::{quant, tables::KSIGNS_IQ2XS};

    for (x, &expected) in KSIGNS_IQ2XS.iter().enumerate() {
        let computed = (x as u8) | (((x.count_ones() & 1) as u8) << 7);
        assert_eq!(computed, expected, "KSIGNS_IQ2XS mismatch at index {x}");
    }

    let qts = [
        QuantType::IQ2_XXS,
        QuantType::IQ2_XS,
        QuantType::IQ2_S,
        QuantType::IQ3_S,
        QuantType::IQ3_XXS,
        QuantType::MXFP4,
        QuantType::IQ4_NL,
        QuantType::IQ4_XS,
    ];
    for &cols in &[2560usize, 1536usize] {
        let acts_vec: Vec<Vec<BlockQ8F>> = (0..5)
            .map(|t| {
                let x: Vec<f32> = (0..cols)
                    .map(|c| ((t * 131 + c) as f32 * 0.0173).sin() + 0.4 * ((t * 17 + c) as f32 * 0.061).cos())
                    .collect();
                quantize_q8_f32(&x)
            })
            .collect();
        for &qt in &qts {
            let rb = qt.row_bytes(cols);
            let ts = qt.type_size();
            let mut w0 = vec![0u8; rb];
            let mut w1 = vec![0u8; rb];
            let d0 = half::f16::from_f32(0.03125).to_le_bytes();
            let d1 = half::f16::from_f32(0.0234375).to_le_bytes();
            for (bi, blk) in w0.chunks_exact_mut(ts).enumerate() {
                if qt == QuantType::MXFP4 {
                    blk[0] = 123; // 2^(123-128) = 0.03125
                    for (j, b) in blk[1..].iter_mut().enumerate() {
                        *b = ((bi * 173 + j * 97 + (qt as usize) * 31 + 19) & 0xff) as u8;
                    }
                } else {
                    blk[0] = d0[0];
                    blk[1] = d0[1];
                    for (j, b) in blk[2..].iter_mut().enumerate() {
                        *b = ((bi * 173 + j * 97 + (qt as usize) * 31 + 19) & 0xff) as u8;
                    }
                }
            }
            for (bi, blk) in w1.chunks_exact_mut(ts).enumerate() {
                if qt == QuantType::MXFP4 {
                    blk[0] = 122; // 2^(122-128) = 0.015625
                    for (j, b) in blk[1..].iter_mut().enumerate() {
                        *b = ((bi * 211 + j * 53 + (qt as usize) * 43 + 11) & 0xff) as u8;
                    }
                } else {
                    blk[0] = d1[0];
                    blk[1] = d1[1];
                    for (j, b) in blk[2..].iter_mut().enumerate() {
                        *b = ((bi * 211 + j * 53 + (qt as usize) * 43 + 11) & 0xff) as u8;
                    }
                }
            }

            let mut ref_pairs = [(0.0f32, 0.0f32); 5];
            let mut single_pairs = [(0.0f32, 0.0f32); 5];
            for t in 0..5 {
                let rq0 = vec_dot_q8_ref(qt, &w0, &acts_vec[t]);
                let rq1 = vec_dot_q8_ref(qt, &w1, &acts_vec[t]);
                let v0 = vec_dot_q8_fast(qt, &w0, &acts_vec[t]);
                let v1 = vec_dot_q8_fast(qt, &w1, &acts_vec[t]);
                let rel0 = (rq0 - v0).abs() / rq0.abs().max(1e-6);
                let rel1 = (rq1 - v1).abs() / rq1.abs().max(1e-6);
                assert!(
                    rel0 < 1e-4 && rel1 < 1e-4,
                    "{qt:?} cols={cols} t={t} rq=({rq0},{rq1}) v=({v0},{v1}) rel=({rel0},{rel1})"
                );
                let d2 = vec_dot2_q8_fast(qt, &w0, &w1, &acts_vec[t]);
                assert_eq!(d2.0.to_bits(), v0.to_bits(), "{qt:?} cols={cols} t={t} row0 bit mismatch");
                assert_eq!(d2.1.to_bits(), v1.to_bits(), "{qt:?} cols={cols} t={t} row1 bit mismatch");
                ref_pairs[t] = (rq0, rq1);
                single_pairs[t] = d2;
            }
            let m2 = vec_dot2_multi_q8_fast::<2>(qt, &w0, &w1, [&acts_vec[0], &acts_vec[1]]);
            let m3 = vec_dot2_multi_q8_fast::<3>(qt, &w0, &w1, [&acts_vec[0], &acts_vec[1], &acts_vec[2]]);
            let m4 = vec_dot2_multi_q8_fast::<4>(
                qt, &w0, &w1,
                [&acts_vec[0], &acts_vec[1], &acts_vec[2], &acts_vec[3]],
            );
            let m5 = vec_dot2_multi_q8_fast::<5>(
                qt, &w0, &w1,
                [&acts_vec[0], &acts_vec[1], &acts_vec[2], &acts_vec[3], &acts_vec[4]],
            );
            for (p, slice) in [(2, &m2[..]), (3, &m3[..]), (4, &m4[..]), (5, &m5[..])] {
                for (t, &(a, b)) in slice.iter().enumerate() {
                    assert_eq!(
                        a.to_bits(), single_pairs[t].0.to_bits(),
                        "{qt:?} cols={cols} P={p} t={t} row0 multi bit mismatch"
                    );
                    assert_eq!(
                        b.to_bits(), single_pairs[t].1.to_bits(),
                        "{qt:?} cols={cols} P={p} t={t} row1 multi bit mismatch"
                    );
                    let _ = ref_pairs[t];
                }
            }
        }
    }

    // Odd-block (cols = 96 = 3 x 32) bit-exact parity for 32-block 4-bit formats (MXFP4, IQ4_NL)
    for &qt in &[QuantType::MXFP4, QuantType::IQ4_NL] {
        let cols = 96usize;
        let acts_odd: Vec<Vec<BlockQ8F>> = (0..5)
            .map(|t| {
                let x: Vec<f32> = (0..cols).map(|c| ((t * 59 + c) as f32 * 0.043).sin()).collect();
                quantize_q8_f32(&x)
            })
            .collect();
        let rb = qt.row_bytes(cols);
        let ts = qt.type_size();
        let mut w0 = vec![0u8; rb];
        let mut w1 = vec![0u8; rb];
        let d16 = half::f16::from_f32(0.0625).to_le_bytes();
        for (bi, (b0, b1)) in w0.chunks_exact_mut(ts).zip(w1.chunks_exact_mut(ts)).enumerate() {
            if qt == QuantType::MXFP4 {
                b0[0] = 124;
                b1[0] = 123;
                for j in 1..ts {
                    b0[j] = ((bi * 37 + j * 83 + 7) & 0xff) as u8;
                    b1[j] = ((bi * 71 + j * 41 + 13) & 0xff) as u8;
                }
            } else {
                b0[0..2].copy_from_slice(&d16);
                b1[0..2].copy_from_slice(&d16);
                for j in 2..ts {
                    b0[j] = ((bi * 37 + j * 83 + 7) & 0xff) as u8;
                    b1[j] = ((bi * 71 + j * 41 + 13) & 0xff) as u8;
                }
            }
        }
        let m5 = vec_dot2_multi_q8_fast::<5>(
            qt, &w0, &w1,
            [&acts_odd[0], &acts_odd[1], &acts_odd[2], &acts_odd[3], &acts_odd[4]],
        );
        for t in 0..5 {
            let rq0 = vec_dot_q8_ref(qt, &w0, &acts_odd[t]);
            let rq1 = vec_dot_q8_ref(qt, &w1, &acts_odd[t]);
            let v0 = vec_dot_q8_fast(qt, &w0, &acts_odd[t]);
            let v1 = vec_dot_q8_fast(qt, &w1, &acts_odd[t]);
            let d2 = vec_dot2_q8_fast(qt, &w0, &w1, &acts_odd[t]);
            assert!((rq0 - v0).abs() < 1e-4 && (rq1 - v1).abs() < 1e-4);
            assert_eq!(d2.0.to_bits(), v0.to_bits());
            assert_eq!(d2.1.to_bits(), v1.to_bits());
            assert_eq!(m5[t].0.to_bits(), v0.to_bits());
            assert_eq!(m5[t].1.to_bits(), v1.to_bits());
        }
    }

    // Verify async cold Phase 1a/1b overlap is bitwise identical to synchronous AoS path.
    let pool = PinnedPool::default_ryzen7700();
    let qt = QuantType::IQ2_XXS;
    let n_embd = 512usize;
    let n_ff = 256usize;
    let n_exp = 16usize;
    let nt = 5usize;
    let top_k = 4usize;
    let grb = qt.row_bytes(n_embd);
    let drb = qt.row_bytes(n_ff);
    let g_eb = n_ff * grb;
    let d_eb = n_embd * drb;
    let slot_stride = (2 * g_eb + d_eb).next_multiple_of(4096);
    let mut w_g = vec![0u8; n_exp * g_eb];
    let mut w_u = vec![0u8; n_exp * g_eb];
    let mut w_d = vec![0u8; n_exp * d_eb];
    for ex in 0..n_exp {
        for r in 0..n_ff {
            let sg: Vec<f32> = (0..n_embd).map(|c| ((ex * 29 + r * 7 + c) as f32 * 0.041).sin()).collect();
            let su: Vec<f32> = (0..n_embd).map(|c| ((ex * 17 + r * 11 + c) as f32 * 0.037).cos()).collect();
            quant::quantize_row_with_imatrix(qt, &sg, None, &mut w_g[ex * g_eb + r * grb..ex * g_eb + (r + 1) * grb]).unwrap();
            quant::quantize_row_with_imatrix(qt, &su, None, &mut w_u[ex * g_eb + r * grb..ex * g_eb + (r + 1) * grb]).unwrap();
        }
        for r in 0..n_embd {
            let sd: Vec<f32> = (0..n_ff).map(|c| ((ex * 19 + r * 5 + c) as f32 * 0.029).sin()).collect();
            quant::quantize_row_with_imatrix(qt, &sd, None, &mut w_d[ex * d_eb + r * drb..ex * d_eb + (r + 1) * drb]).unwrap();
        }
    }
    let x: Vec<f32> = (0..nt * n_embd).map(|i| (i as f32 * 0.019).cos()).collect();
    let exp_to_gpu = vec![0, 1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    let ids = vec![
        4, 5, 10, 11,
        4, 6, 10, 12,
        4, 7, 10, 13,
        4, 8, 10, 14,
        4, 9, 10, 15,
    ];
    let wts = vec![0.25f32; nt * top_k];
    let mut aos_packed = vec![0u8; 6 * slot_stride];
    let mut e2c = vec![-1i32; n_exp];
    for (ci, ex) in (10..n_exp).enumerate() {
        e2c[ex] = ci as i32;
        let base = ci * slot_stride;
        aos_packed[base..base + g_eb].copy_from_slice(&w_g[ex * g_eb..(ex + 1) * g_eb]);
        aos_packed[base + g_eb..base + 2 * g_eb].copy_from_slice(&w_u[ex * g_eb..(ex + 1) * g_eb]);
        aos_packed[base + 2 * g_eb..base + 2 * g_eb + d_eb].copy_from_slice(&w_d[ex * d_eb..(ex + 1) * d_eb]);
    }
    let mut pre_q8 = Vec::new();
    quantize_rows_q8(&x, nt, n_embd, &mut pre_q8);
    let mut sync_out = vec![0.0f32; nt * n_embd];
    let mut async_out = vec![0.0f32; nt * n_embd];
    let mut fmask = [0u64; 1];
    for ex in [10usize, 12, 14] {
        fmask[0] |= 1u64 << ex;
    }
    let n_sync = moe_ffn_cpu_missed_aos_clamped(
        &x, &ids, &wts, &exp_to_gpu, nt, top_k,
        qt, &w_g, qt, &w_u, qt, &w_d,
        n_embd, n_ff, &pool, &mut sync_out, Some(&pre_q8),
        Some(ColdExpertAosRef { packed: &aos_packed, slot_stride, exp_to_cold: &e2c }),
        7.0,
    );
    let mut wait_calls = 0usize;
    let n_async = moe_ffn_cpu_missed_aos_clamped_async_cold(
        &x, &ids, &wts, &exp_to_gpu, nt, top_k,
        qt, &w_g, qt, &w_u, qt, &w_d,
        n_embd, n_ff, &pool, &mut async_out, Some(&pre_q8),
        Some(ColdExpertAosRef { packed: &aos_packed, slot_stride, exp_to_cold: &e2c }),
        7.0,
        Some(&fmask),
        || { wait_calls += 1; },
    );
    assert_eq!(n_sync, n_async);
    assert_eq!(wait_calls, 1);
    for (i, (&s, &a)) in sync_out.iter().zip(async_out.iter()).enumerate() {
        assert_eq!(s.to_bits(), a.to_bits(), "async cold Phase 1a/1b mismatch at {i}: {s} vs {a}");
    }

    // 8-core IQ2_XXS (2560 x 1536) expert microbenchmark across P = 1, 4, 5.
    let bm_embd = 2560usize;
    let bm_ff = 1536usize;
    let bm_grb = qt.row_bytes(bm_embd);
    let bm_drb = qt.row_bytes(bm_ff);
    let bm_g = vec![0x23u8; bm_ff * bm_grb];
    let bm_u = vec![0x45u8; bm_ff * bm_grb];
    let bm_d = vec![0x67u8; bm_embd * bm_drb];
    let exp_bytes = (2 * bm_g.len() + bm_d.len()) as f64;
    let bm_x: Vec<f32> = (0..5 * bm_embd).map(|i| (i as f32 * 0.013).sin()).collect();
    let mut bm_q8 = Vec::new();
    quantize_rows_q8(&bm_x, 5, bm_embd, &mut bm_q8);
    let mut bm_out = vec![0.0f32; 5 * bm_embd];
    let bm_e2g = [-1i32; 1];
    let iters = 32usize;
    for p in [1usize, 4usize, 5usize] {
        let ids_p = vec![0i32; p];
        let wts_p = vec![0.25f32; p];
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = moe_ffn_cpu_missed_ext_clamped(
                &bm_x[..p * bm_embd], &ids_p, &wts_p, &bm_e2g, p, 1,
                qt, &bm_g, qt, &bm_u, qt, &bm_d,
                bm_embd, bm_ff, &pool, &mut bm_out[..p * bm_embd],
                Some(&bm_q8[..p * (bm_embd / 32)]), None, 7.0,
            );
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbps = exp_bytes / (us * 1e3);
        let us_per_tok = us / p as f64;
        println!(
            "  IQ2_XXS 2560x1536 8-core P={p}: {us:.1} us/exp ({us_per_tok:.1} us/tok), {gbps:.2} GB/s weight read"
        );
    }

    // DeepSeek-V4.1 shape (5120 x 2304) P=1 vs P=5 benchmark for MXFP4 & IQ4_XS vs IQ2_XXS
    let ds_embd = 5120usize;
    let ds_ff = 2304usize;
    let ds_x: Vec<f32> = (0..5 * ds_embd).map(|i| (i as f32 * 0.013).sin()).collect();
    let mut ds_q8 = Vec::new();
    quantize_rows_q8(&ds_x, 5, ds_embd, &mut ds_q8);
    let mut ds_out = vec![0.0f32; 5 * ds_embd];
    for &bqt in &[QuantType::IQ2_XXS, QuantType::IQ3_S, QuantType::MXFP4, QuantType::IQ4_XS] {
        let g_rb = bqt.row_bytes(ds_embd);
        let d_rb = bqt.row_bytes(ds_ff);
        let g_w = vec![0x7bu8; ds_ff * g_rb];
        let u_w = vec![0x7au8; ds_ff * g_rb];
        let d_w = vec![0x7cu8; ds_embd * d_rb];
        let eb = (2 * g_w.len() + d_w.len()) as f64;
        for p in [1usize, 5usize] {
            let ids_p = vec![0i32; p];
            let wts_p = vec![0.25f32; p];
            let _ = moe_ffn_cpu_missed_ext_clamped(
                &ds_x[..p * ds_embd], &ids_p, &wts_p, &bm_e2g, p, 1,
                bqt, &g_w, bqt, &u_w, bqt, &d_w,
                ds_embd, ds_ff, &pool, &mut ds_out[..p * ds_embd],
                Some(&ds_q8[..p * (ds_embd / 32)]), None, 10.0,
            );
            let t0 = Instant::now();
            for _ in 0..12 {
                let _ = moe_ffn_cpu_missed_ext_clamped(
                    &ds_x[..p * ds_embd], &ids_p, &wts_p, &bm_e2g, p, 1,
                    bqt, &g_w, bqt, &u_w, bqt, &d_w,
                    ds_embd, ds_ff, &pool, &mut ds_out[..p * ds_embd],
                    Some(&ds_q8[..p * (ds_embd / 32)]), None, 10.0,
                );
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / 12.0;
            println!(
                "  {bqt:7?} 5120x2304 8-core P={p}: {us:6.1} us/exp ({:5.1} us/tok), {:5.2} GB/s",
                us / p as f64,
                eb / (us * 1e3)
            );
        }
    }
}

#[test]
fn test_moe_ffn_cpu_missed_async_cold_phase2a_overlap_parity() {
    let pool = PinnedPool::default_ryzen7700();
    let n_embd = 512usize;
    let n_ff = 256usize;
    let n_exp = 12usize;
    let top_k = 4usize;

    for &qt in &[QuantType::IQ2_XXS, QuantType::IQ3_S, QuantType::MXFP4] {
        let g_rb = qt.row_bytes(n_embd);
        let d_rb = qt.row_bytes(n_ff);
        let g_eb = n_ff * g_rb;
        let u_eb = n_ff * g_rb;
        let d_eb = n_embd * d_rb;
        let slot_stride = (g_eb + u_eb + d_eb).next_multiple_of(4096);

        let mut w_gate = vec![0u8; n_exp * g_eb];
        let mut w_up = vec![0u8; n_exp * u_eb];
        let mut w_down = vec![0u8; n_exp * d_eb];
        for (i, b) in w_gate.iter_mut().enumerate() {
            *b = ((i * 37 + 19) & 0x3F) as u8;
        }
        for (i, b) in w_up.iter_mut().enumerate() {
            *b = ((i * 53 + 11) & 0x3F) as u8;
        }
        for (i, b) in w_down.iter_mut().enumerate() {
            *b = ((i * 29 + 41) & 0x3F) as u8;
        }

        // Experts 0, 1 are on GPU (>= 0); 2..8 are warm DDR5; 8..12 live in AoS tail_cache (9 and 11 arrive late via async O_DIRECT).
        let mut exp_to_gpu = vec![-1i32; n_exp];
        exp_to_gpu[0] = 0;
        exp_to_gpu[1] = 1;
        let mut exp_to_cold = vec![-1i32; n_exp];
        let mut true_aos = vec![0u8; 4 * slot_stride];
        for (ci, ex) in (8..12).enumerate() {
            exp_to_cold[ex] = ci as i32;
            let base = ci * slot_stride;
            true_aos[base..base + g_eb].copy_from_slice(&w_gate[ex * g_eb..(ex + 1) * g_eb]);
            true_aos[base + g_eb..base + g_eb + u_eb]
                .copy_from_slice(&w_up[ex * u_eb..(ex + 1) * u_eb]);
            true_aos[base + g_eb + u_eb..base + g_eb + u_eb + d_eb]
                .copy_from_slice(&w_down[ex * d_eb..(ex + 1) * d_eb]);
        }

        for nt in [1usize, 4, 6] {
            let x: Vec<f32> = (0..nt * n_embd)
                .map(|i| ((i as f32) * 0.017 - 0.9).sin())
                .collect();
            let mut ids = vec![0i32; nt * top_k];
            let mut wts = vec![0.0f32; nt * top_k];
            for t in 0..nt {
                for k in 0..top_k {
                    ids[t * top_k + k] = if t == 0 && k == top_k - 1 {
                        9
                    } else {
                        ((t * 3 + k * 5) % n_exp) as i32
                    };
                    wts[t * top_k + k] = 0.15 + 0.07 * (k as f32);
                }
            }

            let mut ref_out = vec![-7.0f32; nt * n_embd];
            let c_ref = moe_ffn_cpu_missed_aos_clamped(
                &x,
                &ids,
                &wts,
                &exp_to_gpu,
                nt,
                top_k,
                qt,
                &w_gate,
                qt,
                &w_up,
                qt,
                &w_down,
                n_embd,
                n_ff,
                &pool,
                &mut ref_out,
                None,
                Some(ColdExpertAosRef {
                    packed: &true_aos,
                    slot_stride,
                    exp_to_cold: &exp_to_cold,
                }),
                10.0,
            );

            // Poison fetching slots (ci=1 -> ex=9, ci=3 -> ex=11) with 0xFF (FP16 NaN scales) until wait_cold fires!
            let mut live_aos = true_aos.clone();
            for ci in [1usize, 3usize] {
                live_aos[ci * slot_stride..(ci + 1) * slot_stride].fill(0xFF);
            }
            let live_aos_ptr = live_aos.as_mut_ptr() as usize;
            let fmask = [(1u64 << 9) | (1u64 << 11)];
            let mut waited = false;
            let mut got_out = vec![-9.0f32; nt * n_embd];
            let c_got = moe_ffn_cpu_missed_aos_clamped_async_cold(
                &x,
                &ids,
                &wts,
                &exp_to_gpu,
                nt,
                top_k,
                qt,
                &w_gate,
                qt,
                &w_up,
                qt,
                &w_down,
                n_embd,
                n_ff,
                &pool,
                &mut got_out,
                None,
                Some(ColdExpertAosRef {
                    packed: &live_aos,
                    slot_stride,
                    exp_to_cold: &exp_to_cold,
                }),
                10.0,
                Some(&fmask),
                || {
                    waited = true;
                    for ci in [1usize, 3usize] {
                        let off = ci * slot_stride;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                true_aos.as_ptr().add(off),
                                (live_aos_ptr as *mut u8).add(off),
                                slot_stride,
                            );
                        }
                    }
                },
            );
            assert_eq!(c_ref, c_got);
            assert!(waited);
            assert!(got_out.iter().all(|v| v.is_finite()), "NaN leaked before wait_cold on {qt:?} nt={nt}");
            for (idx, (&r, &g)) in ref_out.iter().zip(got_out.iter()).enumerate() {
                assert_eq!(
                    r.to_bits(),
                    g.to_bits(),
                    "0-ULP async Phase 2a overlap parity mismatch on {qt:?} nt={nt} at {idx}: {r} vs {g}"
                );
            }
        }
    }
}

#[test]
fn test_moe_ffn_cpu_sparse_compact_multi_vnni_parity() {
    use airig_cpu::moe_ffn_cpu_sparse_compact_with_host_clamped;

    let pool = PinnedPool::default_ryzen7700();
    let n_embd = 512usize;
    let n_ff = 256usize;
    let n_exp = 16usize;
    let top_k = 4usize;

    for qt in [
        QuantType::IQ2_XXS,
        QuantType::IQ2_S,
        QuantType::IQ3_S,
        QuantType::MXFP4,
    ] {
        let grb = qt.row_bytes(n_embd);
        let drb = qt.row_bytes(n_ff);
        let w_gate: Vec<u8> = (0..n_exp * n_ff * grb)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0x3f) as u8)
            .collect();
        let w_up: Vec<u8> = (0..n_exp * n_ff * grb)
            .map(|i| ((i.wrapping_mul(73).wrapping_add(29)) & 0x3f) as u8)
            .collect();
        let w_down: Vec<u8> = (0..n_exp * n_embd * drb)
            .map(|i| ((i.wrapping_mul(197).wrapping_add(43)) & 0x3f) as u8)
            .collect();

        // `is_cpu_exp` selects odd experts (1, 3, 5, 7, 9, 11, 13, 15); expert 1 gets > 20 hits
        // to exercise sub-group chunking (`m > 14`), `m == 6` (`3+3`), and 8-core CSR reduction (`nt_active >= 16`).
        let mut is_cpu_exp = [false; 512];
        let mut exp_to_gpu = vec![0i32; n_exp];
        for e in 0..n_exp {
            if e % 2 == 1 {
                is_cpu_exp[e] = true;
                exp_to_gpu[e] = -1;
            }
        }

        for nt in [6usize, 36usize] {
            let x: Vec<f32> = (0..nt * n_embd)
                .map(|i| (((i * 19 + 7) as f32) * 0.017).sin() * 0.75)
                .collect();
            let mut ids = vec![0i32; nt * top_k];
            let mut wts = vec![0.0f32; nt * top_k];
            for t in 0..nt {
                ids[t * top_k] = if t % 3 != 0 { 1 } else { 2 };
                ids[t * top_k + 1] = ((t * 3 + 3) % n_exp) as i32;
                ids[t * top_k + 2] = if t < 6 { 5 } else { ((t * 5 + 7) % n_exp) as i32 };
                ids[t * top_k + 3] = ((t * 7 + 11) % n_exp) as i32;
                // Deduplicate experts within each token
                for k in 1..top_k {
                    while ids[t * top_k..t * top_k + k].contains(&ids[t * top_k + k]) {
                        ids[t * top_k + k] = (ids[t * top_k + k] + 1) % (n_exp as i32);
                    }
                }
                for k in 0..top_k {
                    wts[t * top_k + k] = 0.15 + 0.08 * (k as f32);
                }
            }

            let mut ref_dense = vec![0.0f32; nt * n_embd];
            let _ = moe_ffn_cpu_missed_aos_clamped(
                &x,
                &ids,
                &wts,
                &exp_to_gpu,
                nt,
                top_k,
                qt,
                &w_gate,
                qt,
                &w_up,
                qt,
                &w_down,
                n_embd,
                n_ff,
                &pool,
                &mut ref_dense,
                None,
                None,
                10.0,
            );

            let mut out_tok_ids = vec![-1i32; nt];
            let mut out_rows = vec![0.0f32; nt * n_embd];
            let mut host_ran = false;
            let (n_act, hres) = moe_ffn_cpu_sparse_compact_with_host_clamped(
                &x,
                &ids,
                &wts,
                &is_cpu_exp,
                nt,
                top_k,
                qt,
                &w_gate,
                qt,
                &w_up,
                qt,
                &w_down,
                n_embd,
                n_ff,
                &pool,
                &mut out_tok_ids,
                &mut out_rows,
                10.0,
                || {
                    host_ran = true;
                    42usize
                },
            );
            assert!(host_ran);
            assert_eq!(hres, 42);

            let mut got_dense = vec![0.0f32; nt * n_embd];
            for tc in 0..n_act {
                let orig_t = out_tok_ids[tc] as usize;
                got_dense[orig_t * n_embd..(orig_t + 1) * n_embd]
                    .copy_from_slice(&out_rows[tc * n_embd..(tc + 1) * n_embd]);
            }

            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&r, &g) in ref_dense.iter().zip(got_dense.iter()) {
                let diff = (r - g) as f64;
                num += diff * diff;
                den += (r as f64) * (r as f64);
            }
            let rel_l2 = (num / den.max(1e-24)).sqrt();
            assert!(
                rel_l2 < 1e-5,
                "sparse_compact multi-VNNI parity mismatch on {qt:?} nt={nt}: rel_l2={rel_l2}"
            );
        }
    }
}

#[test]
fn test_copy_bytes_nt_exact_parity() {
    let max_len = 262_144 + 137;
    let src: Vec<u8> = (0..max_len)
        .map(|i: usize| ((i.wrapping_mul(131) ^ (i >> 3)) & 0xff) as u8)
        .collect();
    let mut dst = vec![0xA5u8; max_len + 128];
    for &(src_off, dst_off, len) in &[
        (0usize, 0usize, 0usize),
        (1, 3, 63),
        (7, 13, 4095),
        (0, 0, 4096),
        (5, 19, 4096 + 33),
        (17, 61, 65_536 + 111),
        (3, 64, 262_144 + 77),
    ] {
        dst[dst_off..dst_off + len].fill(0x5A);
        unsafe {
            airig_cpu::copy_bytes_nt(
                src.as_ptr().add(src_off),
                dst.as_mut_ptr().add(dst_off),
                len,
            );
        }
        assert_eq!(
            &dst[dst_off..dst_off + len],
            &src[src_off..src_off + len],
            "copy_bytes_nt mismatch for src_off={src_off} dst_off={dst_off} len={len}"
        );
    }
}
