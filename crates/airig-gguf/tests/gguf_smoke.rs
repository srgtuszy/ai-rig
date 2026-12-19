use airig_gguf::{
    BpeTokenizer, GgufModelSet, MtpHyperParams, QuantType, Qwen4ExpHyperParams,
    discover_model_shards, discover_mtp_path, quant,
};
use half::f16;

#[test]
fn test_q2_0_exact_dequant() {
    // d = 0.5, pack 0b11_10_01_00 = 0xE4 repeated => indices j: -1, j+16: 0, j+32: +1, j+48: +2
    let mut blk = [0u8; 18];
    blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    for b in &mut blk[2..18] {
        *b = 0b11_10_01_00;
    }
    let mut out = [0.0f32; 64];
    quant::dequantize_row(QuantType::Q2_0, &blk, &mut out);
    for j in 0..16 {
        assert_eq!(out[j], -0.5);
        assert_eq!(out[j + 16], 0.0);
        assert_eq!(out[j + 32], 0.5);
        assert_eq!(out[j + 48], 1.0);
    }
}

#[test]
fn test_q5_1_exact_dequant() {
    // d = 0.5, m = -2.0, qh = 0xffff_0000 (first 16 have 5th bit 0, next 16 have 5th bit 1), qs = 0x31
    let mut blk = [0u8; 24];
    blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    blk[2..4].copy_from_slice(&f16::from_f32(-2.0).to_le_bytes());
    blk[4..8].copy_from_slice(&0xffff_0000u32.to_le_bytes());
    for b in &mut blk[8..24] {
        *b = 0x31; // low nibble = 1, high nibble = 3
    }
    let mut out = [0.0f32; 32];
    quant::dequantize_row(QuantType::Q5_1, &blk, &mut out);
    for j in 0..16 {
        // x0 = 1 | 0 = 1 => 1 * 0.5 - 2.0 = -1.5
        assert_eq!(out[j], -1.5);
        // x1 = 3 | 16 = 19 => 19 * 0.5 - 2.0 = 7.5
        assert_eq!(out[j + 16], 7.5);
    }
}

#[test]
fn test_iq4_nl_exact_dequant() {
    let mut blk = [0u8; 18];
    blk[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    // low nibble 0 => -127, high nibble 15 => +113
    for b in &mut blk[2..18] {
        *b = 0xf0;
    }
    let mut out = [0.0f32; 32];
    quant::dequantize_row(QuantType::IQ4_NL, &blk, &mut out);
    for j in 0..16 {
        assert_eq!(out[j], -127.0);
        assert_eq!(out[j + 16], 113.0);
    }
}

#[test]
fn test_unit_iq_and_k_blocks_finite() {
    for (qt, cols) in [
        (QuantType::Q4_0, 32),
        (QuantType::Q5_1, 32),
        (QuantType::Q8_0, 32),
        (QuantType::Q2_0, 64),
        (QuantType::Q2_K, 256),
        (QuantType::Q3_K, 256),
        (QuantType::Q4_K, 256),
        (QuantType::Q5_K, 256),
        (QuantType::Q6_K, 256),
        (QuantType::IQ2_XXS, 256),
        (QuantType::IQ2_XS, 256),
        (QuantType::IQ2_S, 256),
        (QuantType::IQ3_XXS, 256),
        (QuantType::IQ3_S, 256),
        (QuantType::IQ1_S, 256),
        (QuantType::IQ4_NL, 32),
        (QuantType::IQ4_XS, 256),
    ] {
        let mut raw = vec![0x3cu8; qt.row_bytes(cols)];
        raw[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        let mut out = vec![0.0f32; cols];
        quant::dequantize_row(qt, &raw, &mut out);
        assert!(out.iter().all(|v| v.is_finite()), "Non-finite in {qt:?}");
    }
}

#[test]
fn test_live_qwen4exp_and_mtp_gguf() {
    let shards = discover_model_shards();
    if shards.is_empty() {
        eprintln!("Skipping live GGUF shard test (no shards found in ~/.local/share/ai-rig/models or AIRIG_MODEL_SHARDS)");
        return;
    }
    let model = GgufModelSet::open(&shards).expect("open model shards");
    let hp = Qwen4ExpHyperParams::from_gguf(&model).expect("parse hparams");
    if hp.block_count == 40 {
        // Qwen4-35B-A3B (40 trunk + 1 embedded nextn MTP + 1 Shard-2 PLE = 912 tensors)
        assert_eq!(model.total_tensors(), 912);
        assert_eq!(hp.nextn_predict_layers, 1);
        assert_eq!(hp.total_block_count, 41);
        assert_eq!(hp.expert_count, 256);
        assert_eq!(hp.expert_used_count, 8);
        assert_eq!(hp.n_embd, 2048);
        assert_eq!(hp.n_head, 16);
        assert_eq!(hp.n_head_kv, 2);
        assert_eq!(hp.key_length, 256);
        assert_eq!(hp.ple_layers, vec![1]);
        assert_eq!(hp.ple_embd_dim, 128);
        assert_eq!(hp.ple_head_vocab_sizes.len(), 16);
    } else {
        // Qwen3.8-Flash-Next (48 trunk + 1 Shard-2 PLE = 1224 tensors)
        assert_eq!(model.total_tensors(), 1224);
        assert_eq!(hp.block_count, 48);
        assert_eq!(hp.expert_count, 512);
        assert_eq!(hp.expert_used_count, 10);
        assert_eq!(hp.n_embd, 2560);
        assert_eq!(hp.n_head, 24);
        assert_eq!(hp.n_head_kv, 2);
        assert_eq!(hp.key_length, 256);
        assert_eq!(hp.ple_layers, vec![1]);
        assert_eq!(hp.ple_embd_dim, 160);
        assert_eq!(hp.ple_head_vocab_sizes.len(), 16);
    }

    // Spot-check dequantization across real shard tensors of every major quant family.
    let sample_tensors: &[&str] = if hp.block_count == 40 {
        &[
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.1.attn_qkv_gate.weight",
            "blk.3.attn_q.weight",
            "blk.40.nextn.eh_proj.weight",
            "output.weight",
            "token_embd.weight",
            "per_layer_token_embd.weight",
        ]
    } else {
        &[
            "blk.0.ffn_gate_exps.weight", // IQ3_XXS
            "blk.0.ffn_down_exps.weight", // IQ4_NL
            "blk.1.ffn_gate_exps.weight", // IQ2_S
            "blk.1.ffn_down_exps.weight", // Q2_0
            "blk.17.ffn_gate_exps.weight", // IQ3_S
            "blk.3.attn_q.weight",        // IQ4_XS
            "blk.0.attn_gate.weight",     // Q4_K
            "blk.1.attn_qkv.weight",      // Q5_K
            "output.weight",              // Q6_K
            "blk.0.ssm_out.weight",       // Q8_0
            "per_layer_token_embd.weight", // Shard 2 IQ4_NL
        ]
    };
    for tname in sample_tensors {
        let tref = model.req_tensor(tname).expect(tname);
        let cols = tref.desc.ne0();
        let row = tref.row_slice(0);
        let mut out = vec![0.0f32; cols];
        quant::dequantize_row(tref.desc.quant, row, &mut out);
        let l2: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(out.iter().all(|v| v.is_finite()) && l2 > 0.0, "Bad row0 for {tname}");
    }

    let tok = BpeTokenizer::from_gguf(&model).expect("load tokenizer");
    assert_eq!(tok.vocab_size(), 248320);
    assert_eq!(tok.token_id("<|im_start|>"), Some(248045));
    assert_eq!(tok.token_id("<|im_end|>"), Some(248046));
    assert_eq!(tok.token_id("<|endoftext|>"), Some(248044));

    let sample = "<|im_start|>user\nWrite Rust code for fn add(a: i32, b: i32) -> i32 { a + b } 12345 zażółć!<|im_end|>\n<|im_start|>assistant\n";
    let ids = tok.encode(sample, true);
    assert_eq!(ids[0], 248045);
    assert!(ids.contains(&248046));
    let decoded = tok.decode(&ids, false);
    assert_eq!(decoded, sample);

    // Check MTP GGUF if present
    if let Some(mtp_path) = discover_mtp_path() {
        let mtp = GgufModelSet::open(&[mtp_path]).expect("open mtp gguf");
        let mtp_hp = MtpHyperParams::from_gguf(&mtp).expect("parse mtp");
        assert_eq!(mtp_hp.architecture, "qwen4exp-mtp");
        assert_eq!(mtp_hp.expert_format, "q2_0");
        assert!(mtp_hp.has_fc_embedding);
        assert!(mtp_hp.has_indexer);
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn synth_gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut next_u = || -> f32 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s & 0x00ff_ffff) as f32) / (0x0100_0000 as f32)
    };
    (0..n)
        .map(|_| {
            // Irwin-Hall approximate N(0, 1)
            let sum: f32 = (0..12).map(|_| next_u()).sum();
            (sum - 6.0) * 0.05
        })
        .collect()
}

#[test]
fn test_quantize_q2_0_and_iq2_s_roundtrip() {
    let src = synth_gaussian(2048, 0x1234_5678_9abc_def0);
    let mut q2_buf = vec![0u8; QuantType::Q2_0.row_bytes(2048)];
    quant::quantize_row_q2_0(&src, &mut q2_buf);
    let mut dec_q2 = vec![0.0f32; 2048];
    quant::dequantize_row(QuantType::Q2_0, &q2_buf, &mut dec_q2);
    let cos_q2 = cosine_sim(&src, &dec_q2);
    assert!(cos_q2 > 0.90, "Q2_0 cosine similarity too low: {cos_q2}");

    let mut iq2s_buf = vec![0u8; QuantType::IQ2_S.row_bytes(2048)];
    quant::quantize_row_iq2_s(&src, &mut iq2s_buf);
    let mut dec_iq2s = vec![0.0f32; 2048];
    quant::dequantize_row(QuantType::IQ2_S, &iq2s_buf, &mut dec_iq2s);
    let cos_iq2s = cosine_sim(&src, &dec_iq2s);

    let imat: Vec<f32> = (0..2048).map(|i| 1.0 + ((i % 7) as f32) * 0.25).collect();
    let mut iq2xxs_buf = vec![0u8; QuantType::IQ2_XXS.row_bytes(2048)];
    quant::quantize_row_iq2_xxs_imatrix(&src, Some(&imat), &mut iq2xxs_buf);
    let mut dec_iq2xxs = vec![0.0f32; 2048];
    quant::dequantize_row(QuantType::IQ2_XXS, &iq2xxs_buf, &mut dec_iq2xxs);
    let cos_iq2xxs = cosine_sim(&src, &dec_iq2xxs);
    eprintln!(
        "Roundtrip cosine: Q2_0={cos_q2:.4}, IQ2_S={cos_iq2s:.4}, IQ2_XXS={cos_iq2xxs:.4}"
    );
    assert!(cos_iq2s > 0.95, "IQ2_S cosine similarity too low: {cos_iq2s}");
    assert!(
        cos_iq2xxs > 0.93,
        "IQ2_XXS cosine similarity too low: {cos_iq2xxs}"
    );

    // Zero block must round-trip cleanly without NaNs
    let zeros = vec![0.0f32; 256];
    let mut z_iq2s = vec![0u8; 82];
    quant::quantize_row_iq2_s(&zeros, &mut z_iq2s);
    let mut z_dec = vec![0.0f32; 256];
    quant::dequantize_row(QuantType::IQ2_S, &z_iq2s, &mut z_dec);
    assert!(z_dec.iter().all(|&v| v == 0.0));
}

#[test]
fn test_glm5next_hparams_and_glm4_pretokenizer() {
    use std::io::Write;
    let tmp = std::env::temp_dir().join("airig_test_glm5next_meta.gguf");

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
        push_str(buf, k);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(v));
    }

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    let mut add_str = |b: &mut Vec<u8>, k: &str, v: &str| {
        push_kv_str(b, k, v);
        n_kv += 1;
    };
    add_str(&mut kv, "general.architecture", "glm5-next");
    add_str(&mut kv, "tokenizer.ggml.model", "gpt2");
    add_str(&mut kv, "tokenizer.ggml.pre", "glm4");

    for (k, v) in [
        ("glm5-next.block_count", 4u32),
        ("glm5-next.nextn_predict_layers", 1),
        ("glm5-next.leading_dense_block_count", 1),
        ("glm5-next.context_length", 1048576),
        ("glm5-next.embedding_length", 64),
        ("glm5-next.feed_forward_length", 128),
        ("glm5-next.vocab_size", 10),
        ("glm5-next.attention.head_count", 4),
        ("glm5-next.attention.q_lora_rank", 16),
        ("glm5-next.attention.kv_lora_rank", 32),
        ("glm5-next.attention.key_length_mla", 16),
        ("glm5-next.attention.value_length_mla", 16),
        ("glm5-next.ssm.conv_kernel", 4),
        ("glm5-next.kda.head_dim", 16),
        ("glm5-next.expert_count", 8),
        ("glm5-next.expert_used_count", 2),
        ("glm5-next.expert_shared_count", 1),
        ("glm5-next.expert_feed_forward_length", 64),
        ("glm5-next.hyper_connection.count", 4),
        ("glm5-next.hyper_connection.sinkhorn_iterations", 20),
    ] {
        push_kv_u32(&mut kv, k, v);
        n_kv += 1;
    }
    for (k, v) in [
        ("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("glm5-next.attention.layer_norm_epsilon", 1e-6f32),
        ("glm5-next.kda.gate_lower_bound", -5.0f32),
        ("glm5-next.expert_weights_scale", 2.5f32),
        ("glm5-next.hyper_connection.epsilon", 1e-6f32),
        ("glm5-next.swiglu_limit", 10.0f32),
    ] {
        push_kv_f32(&mut kv, k, v);
        n_kv += 1;
    }
    push_kv_bool(&mut kv, "glm5-next.expert_weights_norm", true);
    n_kv += 1;

    // head_count_kv array [0, 1, 0, 1]
    push_str(&mut kv, "glm5-next.attention.head_count_kv");
    kv.extend_from_slice(&9u32.to_le_bytes());
    kv.extend_from_slice(&5u32.to_le_bytes()); // i32
    kv.extend_from_slice(&4u64.to_le_bytes());
    for v in [0i32, 1, 0, 1] {
        kv.extend_from_slice(&v.to_le_bytes());
    }
    n_kv += 1;

    // Minimal tokenizer vocab containing 3-digit token "123" and multi-EOS tokens
    let toks = ["a", "1", "2", "3", "123", "<|endoftext|>", "<|user|>", "<|observation|>", "b", "c"];
    push_str(&mut kv, "tokenizer.ggml.tokens");
    kv.extend_from_slice(&9u32.to_le_bytes());
    kv.extend_from_slice(&8u32.to_le_bytes());
    kv.extend_from_slice(&(toks.len() as u64).to_le_bytes());
    for t in toks {
        push_str(&mut kv, t);
    }
    n_kv += 1;

    push_str(&mut kv, "tokenizer.ggml.token_type");
    kv.extend_from_slice(&9u32.to_le_bytes());
    kv.extend_from_slice(&5u32.to_le_bytes());
    kv.extend_from_slice(&(toks.len() as u64).to_le_bytes());
    for i in 0..toks.len() {
        let tt = if (5..=7).contains(&i) { 3i32 } else { 1i32 };
        kv.extend_from_slice(&tt.to_le_bytes());
    }
    n_kv += 1;
    push_kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 5);
    n_kv += 1;

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv);
    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }

    {
        let mut f = std::fs::File::create(&tmp).unwrap();
        f.write_all(&hdr).unwrap();
    }

    let gs = GgufModelSet::open(&[&tmp]).unwrap();
    let hp = airig_gguf::Glm5NextHyperParams::from_gguf(&gs).unwrap();
    assert_eq!(hp.block_count, 4);
    assert_eq!(hp.trunk_block_count, 3);
    assert!(hp.is_kda_layer(0));
    assert!(!hp.is_kda_layer(1));
    assert!(hp.is_dense_ffn(0));
    assert!(!hp.is_dense_ffn(1));
    assert_eq!(hp.swiglu_clamp_exp, vec![10.0; 4]);
    assert_eq!(hp.indexer_kpool, 4);

    let tok = BpeTokenizer::from_gguf(&gs).unwrap();
    assert!(tok.is_eos(5));
    assert!(tok.is_eos(6));
    assert!(tok.is_eos(7));
    assert!(!tok.is_eos(0));
    // Under glm4 pre-tokenizer, "123" chunks together -> single token ID 4
    let ids = tok.encode("123", false);
    assert_eq!(ids, vec![4]);

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_imatrix_quant_encoders_and_streaming_writer_roundtrip() {
    use airig_gguf::quant::{dequantize_row, quantize_row_with_imatrix};
    use airig_gguf::{MetaValue, PlannedWriteTensor, QuantType, write_gguf_shards_streaming};
    use std::collections::BTreeMap;
    use std::io::Write;

    let cols = 512usize;
    let src: Vec<f32> = (0..cols)
        .map(|i| {
            let t = i as f32 * 0.137;
            0.35 * t.sin() - 0.18 * (2.3 * t).cos() + if i % 37 == 0 { 0.85 } else { 0.0 }
        })
        .collect();
    let imat: Vec<f32> = (0..cols)
        .map(|i| if i % 37 == 0 { 64.0 } else { 1.0 })
        .collect();

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt())
    };

    for (qt, min_cos) in [
        (QuantType::Q8_0, 0.9995),
        (QuantType::Q4_K, 0.992),
        (QuantType::IQ4_NL, 0.991),
        (QuantType::IQ3_S, 0.980),
        (QuantType::BF16, 0.9999),
    ] {
        let mut qbuf = vec![0u8; qt.row_bytes(cols)];
        let mut dec = vec![0.0f32; cols];
        quantize_row_with_imatrix(qt, &src, Some(&imat), &mut qbuf).unwrap();
        dequantize_row(qt, &qbuf, &mut dec);
        let c = cos_sim(&src, &dec);
        println!("imatrix {:?} cosine = {c:.5}", qt);
        assert!(c >= min_cos, "{:?} cosine {c} < {min_cos}", qt);
    }

    // Verify multi-shard streaming writer + reopen round-trip
    let tmp_dir = std::env::temp_dir().join(format!("airig_writer_smoke_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".to_owned(),
        MetaValue::Str("qwen4exp".to_owned()),
    );
    meta.insert("general.alignment".to_owned(), MetaValue::U64(32));

    let mut q_iq3 = vec![0u8; QuantType::IQ3_S.row_bytes(cols)];
    quantize_row_with_imatrix(QuantType::IQ3_S, &src, Some(&imat), &mut q_iq3).unwrap();
    let mut q_iq4 = vec![0u8; QuantType::IQ4_NL.row_bytes(cols)];
    quantize_row_with_imatrix(QuantType::IQ4_NL, &src, None, &mut q_iq4).unwrap();

    let planned = vec![
        PlannedWriteTensor::new("blk.0.ffn_gate_exps.weight", vec![cols as u64, 1], QuantType::IQ3_S),
        PlannedWriteTensor::new("token_embd.weight", vec![cols as u64, 1], QuantType::IQ4_NL),
    ];

    // Force 2 shards by setting max_shard_bytes = 256
    let paths = write_gguf_shards_streaming(
        &tmp_dir,
        "forged_test",
        &meta,
        planned,
        256,
        32,
        |pt, w| {
            let payload = if pt.name.starts_with("blk.0") {
                &q_iq3[..]
            } else {
                &q_iq4[..]
            };
            w.write_all(payload).unwrap();
            Ok(payload.len())
        },
    )
    .unwrap();
    assert_eq!(paths.len(), 2);

    let reopened = GgufModelSet::open(&paths).unwrap();
    assert_eq!(reopened.total_tensors(), 2);
    assert_eq!(
        reopened.req_tensor("blk.0.ffn_gate_exps.weight").unwrap().as_bytes(),
        &q_iq3[..]
    );
    assert_eq!(
        reopened.req_tensor("token_embd.weight").unwrap().as_bytes(),
        &q_iq4[..]
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_mxfp4_and_mxfp8_dequant_and_quant() {
    use airig_gguf::{ChatMessage, format_deepseek41_chat_prompt};

    // MXFP4: e = 127 => e8m0_to_fp32_half = 0.5; nibbles split-half j in 0..16 (lo), j+16 (hi)
    let mut blk4 = [0u8; 17];
    blk4[0] = 127;
    // j=0: lo=7 (+12 -> 6.0), hi=15 (-12 -> -6.0); j=1: lo=1 (+1 -> 0.5), hi=9 (-1 -> -0.5)
    blk4[1] = 0xF7;
    blk4[2] = 0x91;
    let mut out4 = [0.0f32; 32];
    quant::dequantize_row(QuantType::MXFP4, &blk4, &mut out4);
    assert_eq!(out4[0], 6.0);
    assert_eq!(out4[16], -6.0);
    assert_eq!(out4[1], 0.5);
    assert_eq!(out4[17], -0.5);
    assert_eq!(out4[2], 0.0);

    // Edge scales e=0 (2^-128) and e=1 (2^-127)
    let mut blk4_sub = [0u8; 17];
    blk4_sub[0] = 0;
    blk4_sub[1] = 0x02; // nibble 2 => K=2
    let mut out4_sub = [0.0f32; 32];
    quant::dequantize_row(QuantType::MXFP4, &blk4_sub, &mut out4_sub);
    assert_eq!(out4_sub[0], f32::from_bits(0x0020_0000) * 2.0);
    blk4_sub[0] = 1;
    quant::dequantize_row(QuantType::MXFP4, &blk4_sub, &mut out4_sub);
    assert_eq!(out4_sub[0], f32::from_bits(0x0040_0000) * 2.0);

    // MXFP4 imatrix quantization round-trip cosine similarity check
    let cols = 256usize;
    let src: Vec<f32> = (0..cols)
        .map(|i| (((i * 73 % 199) as f32) - 99.0) * 0.03)
        .collect();
    let imat: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32).collect();
    let mut q4 = vec![0u8; QuantType::MXFP4.row_bytes(cols)];
    quant::quantize_row_with_imatrix(QuantType::MXFP4, &src, Some(&imat), &mut q4).unwrap();
    let mut dec4 = vec![0.0f32; cols];
    quant::dequantize_row(QuantType::MXFP4, &q4, &mut dec4);
    let mut dot = 0.0f64;
    let mut n1 = 0.0f64;
    let mut n2 = 0.0f64;
    for (&a, &b) in src.iter().zip(dec4.iter()) {
        dot += (a * b) as f64;
        n1 += (a * a) as f64;
        n2 += (b * b) as f64;
    }
    let cos = dot / (n1.sqrt() * n2.sqrt());
    assert!(cos > 0.985, "MXFP4 round-trip cosine too low: {cos}");

    // MXFP8: e = 127 (scale=1.0), E4M3FN byte 0x38 = 1.0, 0xBC = -1.5, 0x01 = subnormal 2^-9
    let mut blk8 = [0u8; 33];
    blk8[0] = 127;
    blk8[1] = 0x38; // exp=7, mant=0 => 1.0
    blk8[2] = 0xBC; // sign=1, exp=7, mant=4 => -1.5
    blk8[3] = 0x01; // exp=0, mant=1 => 1/512
    blk8[4] = 0x7E; // exp=15, mant=6 => 448.0
    let mut out8 = [0.0f32; 32];
    quant::dequantize_row(QuantType::MXFP8, &blk8, &mut out8);
    assert_eq!(out8[0], 1.0);
    assert_eq!(out8[1], -1.5);
    assert!((out8[2] - (1.0 / 512.0)).abs() < 1e-12);
    assert_eq!(out8[3], 448.0);
    assert_eq!(out8[4], 0.0);

    // Prompt template sanity check
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "Write add".into(),
    }];
    assert_eq!(
        format_deepseek41_chat_prompt(&msgs, true, false, 75),
        "<｜begin▁of▁sentence｜><｜User｜>Write add<｜Assistant｜></think>"
    );
    assert_eq!(
        format_deepseek41_chat_prompt(&msgs, true, true, 75),
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Write add<｜Assistant｜><think>"
    );
}

#[test]
fn test_deepseek41_joyai_tokenizer_oracle_parity() {
    use airig_gguf::{ChatMessage, format_deepseek41_chat_prompt};

    let base_dir = std::env::var("AIRIG_DSV41_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_default();
            std::path::PathBuf::from(home).join("models/deepseek-v4.1-flash-1214")
        });
    let shard1 = base_dir.join("UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf");
    let oracle_path = std::env::var("AIRIG_DSV41_ORACLE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/dsv41_oracle.json")
        });
    if !shard1.exists() || !oracle_path.exists() {
        eprintln!("skipping live DeepSeek-V4.1 tokenizer parity check (files absent)");
        return;
    }

    let oracle_txt = std::fs::read_to_string(&oracle_path).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(&oracle_txt).unwrap();
    let gguf = GgufModelSet::open(&[shard1.as_path()]).unwrap();
    let tok = BpeTokenizer::from_gguf(&gguf).unwrap();

    for (idx, case) in oracle["tokenize_cases"].as_array().unwrap().iter().enumerate() {
        let text = case["text"].as_str().unwrap();
        let expected: Vec<u32> = case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = tok.encode(text, true);
        assert_eq!(got, expected, "tokenize_cases[{idx}] mismatch for {text:?}");
    }

    let user_prompt = oracle["greedy_chat"]["user_prompt"].as_str().unwrap();
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: user_prompt.to_string(),
    }];

    for (key, thinking) in [
        ("prompt_thinking_False", false),
        ("prompt_thinking_True", true),
    ] {
        let prompt = format_deepseek41_chat_prompt(&msgs, true, thinking, 75);
        assert_eq!(prompt, oracle[key]["prompt"].as_str().unwrap());
        let expected: Vec<u32> = oracle[key]["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(tok.encode(&prompt, true), expected, "{key} token mismatch");
    }
}

#[test]
fn test_live_deepseek41_engram_and_dspark_metadata() {
    use airig_gguf::{DSparkHyperParams, DeepSeekV41HyperParams};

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
    let dspark = base_dir.join("dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf");
    if !shard1.exists() || !engram.exists() || !dspark.exists() {
        eprintln!("skipping live DeepSeek-V4.1 metadata check (files absent)");
        return;
    }

    let mut shard_paths = Vec::new();
    for s in 1..=6 {
        shard_paths.push(base_dir.join(format!(
            "UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-{s:05}-of-00007.gguf"
        )));
    }
    shard_paths.push(engram);

    let trunk = GgufModelSet::open(&shard_paths).unwrap();
    assert_eq!(trunk.total_tensors(), 1043);
    let hp = DeepSeekV41HyperParams::from_gguf(&trunk).unwrap();
    assert_eq!(hp.n_layer, 40);
    assert_eq!(hp.n_embd, 5120);
    assert_eq!(hp.n_expert, 384);
    assert_eq!(hp.n_expert_used, 6);
    assert_eq!(hp.kv_source_layers, vec![2, 8, 14, 20]);
    assert_eq!(hp.index_source_layers, vec![2, 8, 14, 20, 24, 28, 32, 36]);
    assert_eq!(hp.ple_layers, vec![1, 14]);
    assert_eq!(hp.ple_layer_multipliers.len(), 8);
    assert_eq!(hp.ple_head_offsets.len(), 48);
    assert_eq!(hp.engram_token_map.len(), 129280);
    assert_eq!(hp.kv_src_of_layer[19], 14);
    assert_eq!(hp.kv_src_of_layer[39], 20);
    assert_eq!(hp.topk_src_of_layer[39], Some(36));

    let ple_t = trunk.req_tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(ple_t.desc.quant, QuantType::MXFP8);
    assert_eq!(ple_t.desc.ne0(), 256);
    assert_eq!(ple_t.desc.rows_total(), 768_022_850);

    let dspark_set = GgufModelSet::open(&[dspark]).unwrap();
    let dhp = DSparkHyperParams::from_gguf(&dspark_set, &hp).unwrap();
    assert_eq!(dhp.n_layer, 3);
    assert_eq!(dhp.block_size, 5);
    assert_eq!(dhp.target_layers, vec![37, 38, 39]);
    assert_eq!(dhp.n_expert, 128);
    assert_eq!(dhp.n_expert_used, 3);
    assert_eq!(dhp.markov_rank, 256);
    assert!(dhp.has_confidence_head);
    assert!(dhp.sample_from_anchor);
}
