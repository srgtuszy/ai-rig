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
    assert_eq!(model.total_tensors(), 1224);

    let hp = Qwen4ExpHyperParams::from_gguf(&model).expect("parse hparams");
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

    // Spot-check dequantization across real shard tensors of every major quant family.
    let sample_tensors = [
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
    ];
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
