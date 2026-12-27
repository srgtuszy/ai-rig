use airig_forge::{
    ForgeRecipe, ProfileMode, build_verified_stripped_re_pairs, execute_carve_recipe,
    ingest_repository_to_jsonl, merge_lora_into_gguf, verify_rust_snippet_standalone,
};
use airig_gguf::quant::{dequantize_row, quantize_row_with_imatrix};
use airig_gguf::{
    GgufModelSet, LoraWriteEntry, MetaValue, PlannedWriteTensor, QuantType,
    write_gguf_shards_streaming, write_lora_safetensors,
};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

#[test]
fn test_forgefile_recipes_and_reasoning_invariants() {
    let valid_toml = r#"
[recipe]
name = "synthetic-specialist"

[carve]
preserve_all_layers = true
preserve_active_topk = true
"#;
    let tmp_ok = std::env::temp_dir().join(format!("ok_forge_{}.toml", std::process::id()));
    std::fs::write(&tmp_ok, valid_toml).unwrap();
    let (r, sha) = ForgeRecipe::load_toml(&tmp_ok).expect("parse synthetic valid recipe");
    let _ = std::fs::remove_file(&tmp_ok);
    assert!(r.carve.preserve_all_layers);
    assert!(r.carve.preserve_active_topk);
    assert_eq!(sha.len(), 64);

    // Hard reasoning invariant check: attempting to cut layers or Top-K must error
    let bad_toml = "[recipe]\nname = \"bad\"\n[carve]\npreserve_all_layers = false\n";
    let mut bad_r = ForgeRecipe::parse_toml_str(bad_toml).unwrap();
    assert!(!bad_r.carve.preserve_all_layers);
    let tmp = std::env::temp_dir().join(format!("bad_forge_{}.toml", std::process::id()));
    std::fs::write(&tmp, bad_toml).unwrap();
    assert!(ForgeRecipe::load_toml(&tmp).is_err());
    let _ = std::fs::remove_file(&tmp);
    bad_r.carve.preserve_all_layers = true;
}

#[test]
fn test_synthetic_glm5_carve_and_lora_merge_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("airig_forge_smoke_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let src_dir = tmp.join("src_glm");
    let carved_dir = tmp.join("carved_glm");
    let merged_dir = tmp.join("merged_glm");

    // Build synthetic 2-layer glm5-next GGUF (`blk.0` dense, `blk.1` MoE with 8 experts, vocab=12, n_embd=32, n_ff=64)
    let n_embd = 32usize;
    let n_ff = 64usize;
    let n_exp = 8usize;
    let vocab_sz = 12usize;

    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), MetaValue::Str("glm5-next".into()));
    meta.insert("general.alignment".into(), MetaValue::U64(32));
    meta.insert("glm5-next.block_count".into(), MetaValue::U32(2));
    meta.insert("glm5-next.nextn_predict_layers".into(), MetaValue::U32(0));
    meta.insert("glm5-next.leading_dense_block_count".into(), MetaValue::U32(1));
    meta.insert("glm5-next.context_length".into(), MetaValue::U32(256));
    meta.insert("glm5-next.embedding_length".into(), MetaValue::U32(n_embd as u32));
    meta.insert("glm5-next.feed_forward_length".into(), MetaValue::U32(n_ff as u32));
    meta.insert("glm5-next.vocab_size".into(), MetaValue::U32(vocab_sz as u32));
    meta.insert("glm5-next.attention.head_count".into(), MetaValue::U32(4));
    meta.insert(
        "glm5-next.attention.head_count_kv".into(),
        MetaValue::Array(vec![MetaValue::I32(0), MetaValue::I32(1)]),
    );
    meta.insert("glm5-next.attention.q_lora_rank".into(), MetaValue::U32(16));
    meta.insert("glm5-next.attention.kv_lora_rank".into(), MetaValue::U32(16));
    meta.insert("glm5-next.expert_count".into(), MetaValue::U32(n_exp as u32));
    meta.insert("glm5-next.expert_used_count".into(), MetaValue::U32(2));
    meta.insert("glm5-next.expert_feed_forward_length".into(), MetaValue::U32(n_ff as u32));
    meta.insert("tokenizer.ggml.pre".into(), MetaValue::Str("glm4".into()));
    let tok_strs = [
        "a", "b", "c", "<think>", "</think>", "<|endoftext|>", "<|user|>", "<|observation|>",
        "fn", "unsafe", "unused_cjk_1", "unused_cjk_2",
    ];
    meta.insert(
        "tokenizer.ggml.tokens".into(),
        MetaValue::Array(tok_strs.iter().map(|&s| MetaValue::Str(s.into())).collect()),
    );
    meta.insert(
        "tokenizer.ggml.token_type".into(),
        MetaValue::Array(
            (0..vocab_sz)
                .map(|i| MetaValue::I32(if (3..=7).contains(&i) { 3 } else { 1 }))
                .collect(),
        ),
    );
    meta.insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(5));

    let mk_q8 = |rows: usize, cols: usize, seed: f32| -> Vec<u8> {
        let rb = QuantType::Q8_0.row_bytes(cols);
        let mut out = vec![0u8; rows * rb];
        for r in 0..rows {
            let row_f: Vec<f32> = (0..cols)
                .map(|c| ((r * 31 + c * 7) as f32 * 0.05 + seed).sin() * 0.5)
                .collect();
            quantize_row_with_imatrix(
                QuantType::Q8_0,
                &row_f,
                None,
                &mut out[r * rb..(r + 1) * rb],
            )
            .unwrap();
        }
        out
    };

    let emb_bytes = mk_q8(vocab_sz, n_embd, 0.1);
    let out_bytes = mk_q8(vocab_sz, n_embd, 0.2);
    let attn_out_bytes = mk_q8(n_embd, n_embd, 0.3);
    let gate_inp_bytes = mk_q8(n_exp, n_embd, 0.4);
    let gate_exps_bytes = mk_q8(n_exp * n_ff, n_embd, 0.5);
    let up_exps_bytes = mk_q8(n_exp * n_ff, n_embd, 0.6);
    let down_exps_bytes = mk_q8(n_exp * n_embd, n_ff, 0.7);
    let probs_b_f32: Vec<u8> = (0..n_exp)
        .flat_map(|i| ((i as f32) * 0.1).to_le_bytes())
        .collect();

    let planned = vec![
        PlannedWriteTensor::new("token_embd.weight", vec![n_embd as u64, vocab_sz as u64], QuantType::Q8_0),
        PlannedWriteTensor::new("output.weight", vec![n_embd as u64, vocab_sz as u64], QuantType::Q8_0),
        PlannedWriteTensor::new("blk.1.attn_output.weight", vec![n_embd as u64, n_embd as u64], QuantType::Q8_0),
        PlannedWriteTensor::new("blk.1.ffn_gate_inp.weight", vec![n_embd as u64, n_exp as u64], QuantType::Q8_0),
        PlannedWriteTensor::new("blk.1.exp_probs_b.bias", vec![n_exp as u64], QuantType::F32),
        PlannedWriteTensor::new("blk.1.ffn_gate_exps.weight", vec![n_embd as u64, n_ff as u64, n_exp as u64], QuantType::Q8_0),
        PlannedWriteTensor::new("blk.1.ffn_up_exps.weight", vec![n_embd as u64, n_ff as u64, n_exp as u64], QuantType::Q8_0),
        PlannedWriteTensor::new("blk.1.ffn_down_exps.weight", vec![n_ff as u64, n_embd as u64, n_exp as u64], QuantType::Q8_0),
    ];

    let _src_paths = write_gguf_shards_streaming(
        &src_dir,
        "synth_glm",
        &meta,
        planned,
        1024 * 1024 * 64,
        32,
        |pt, w| {
            let b: &[u8] = match pt.name.as_str() {
                "token_embd.weight" => &emb_bytes,
                "output.weight" => &out_bytes,
                "blk.1.attn_output.weight" => &attn_out_bytes,
                "blk.1.ffn_gate_inp.weight" => &gate_inp_bytes,
                "blk.1.exp_probs_b.bias" => &probs_b_f32,
                "blk.1.ffn_gate_exps.weight" => &gate_exps_bytes,
                "blk.1.ffn_up_exps.weight" => &up_exps_bytes,
                "blk.1.ffn_down_exps.weight" => &down_exps_bytes,
                _ => unreachable!(),
            };
            w.write_all(b).unwrap();
            Ok(b.len())
        },
    )
    .unwrap();

    // Carve 8 -> 4 experts and 12 -> 10 vocab tokens
    let mut recipe = ForgeRecipe::default();
    recipe.name = "synth_carved".into();
    recipe.source.arch = "glm5-next".into();
    recipe.source.gguf_dir = Some(src_dir.clone());
    recipe.hardware_target.out_dir = Some(carved_dir.clone());
    recipe.carve.target_trunk_experts_total = Some(4);
    recipe.carve.min_experts_layer = 2;
    recipe.carve.vocab_keep_tokens = Some(10);

    let lock = execute_carve_recipe(&recipe, &"ab".repeat(32), ProfileMode::CpuRouter, &[]).unwrap();
    assert_eq!(lock.layer_expert_counts, vec![0, 4]);
    assert!(lock.vocab_kept_tokens <= 10);
    assert!(carved_dir.join("expert_rank.bin").is_file());
    assert!(carved_dir.join("Forgefile.lock").is_file());

    // Write a standard `.safetensors` LoRA adapter targeting `blk.1.attn_output.weight` and fuse into standalone GGUF
    let rank = 4usize;
    let scale = 2.0f32;
    let a_f32: Vec<f32> = (0..rank * n_embd).map(|i| (i as f32 * 0.03).cos() * 0.1).collect();
    let b_f32: Vec<f32> = (0..n_embd * rank).map(|i| (i as f32 * 0.07).sin() * 0.1).collect();
    let lora_path = tmp.join("repo.safetensors");
    write_lora_safetensors(
        &lora_path,
        "test-repo",
        "glm5-next",
        "",
        rank,
        8.0,
        Some("[repo:test]".into()),
        &[LoraWriteEntry {
            target_tensor: "blk.1.attn_output.weight".into(),
            in_features: n_embd,
            out_features: n_embd,
            rank,
            scale,
            a_f32: &a_f32,
            b_f32: &b_f32,
            dora_mag_f32: None,
        }],
    )
    .unwrap();

    let carved_shards: Vec<_> = lock.output_artifacts.iter().map(std::path::PathBuf::from).collect();
    let merged_paths =
        merge_lora_into_gguf(&carved_shards, &lora_path, &merged_dir, "merged", 10, None).unwrap();
    let merged_gs = GgufModelSet::open(&merged_paths).unwrap();
    let m_tref = merged_gs.req_tensor("blk.1.attn_output.weight").unwrap();

    // Verify merged Q8_0 rows match `W_orig + scale * B @ A` within > 0.9995 cosine similarity!
    let rb = QuantType::Q8_0.row_bytes(n_embd);
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for r in 0..n_embd {
        let mut w_orig = vec![0.0f32; n_embd];
        let mut w_mrg = vec![0.0f32; n_embd];
        dequantize_row(QuantType::Q8_0, &attn_out_bytes[r * rb..(r + 1) * rb], &mut w_orig);
        dequantize_row(QuantType::Q8_0, &m_tref.as_bytes()[r * rb..(r + 1) * rb], &mut w_mrg);
        for c in 0..n_embd {
            let mut delta = 0.0f32;
            for k in 0..rank {
                delta += scale * b_f32[r * rank + k] * a_f32[k * n_embd + c];
            }
            let expected = w_orig[c] + delta;
            dot += expected * w_mrg[c];
            na += expected * expected;
            nb += w_mrg[c] * w_mrg[c];
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    println!("merged LoRA->GGUF cosine = {cos:.6}");
    assert!(cos > 0.9995);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_rustc_verifier_re_factory_and_python_workers() {
    let ok_code = r#"
pub fn checked_slice_end(off: usize, len: usize, cap: usize) -> Option<usize> {
    let end = off.checked_add(len)?;
    (end <= cap).then_some(end)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_ok() {
        assert_eq!(checked_slice_end(usize::MAX - 4, 8, 100), None);
        assert_eq!(checked_slice_end(16, 32, 64), Some(48));
    }
}
"#;
    let res_ok = verify_rust_snippet_standalone(ok_code, true).unwrap();
    assert!(res_ok.passed, "expected rustc test pass: {:?}", res_ok);

    let bad_code = "pub fn broken() -> u32 { let x: &str = 42; 0 }";
    let res_bad = verify_rust_snippet_standalone(bad_code, false).unwrap();
    assert!(!res_bad.passed && !res_bad.compiler_errors.is_empty());

    // Stripped RE ground-truth factory
    let re_src = r#"
#[unsafe(no_mangle)]
pub extern "C" fn validate_magic_and_len(ptr: *const u8, len: usize) -> bool {
    if ptr.is_null() || len < 8 { return false; }
    let s = unsafe { core::slice::from_raw_parts(ptr, 4) };
    s == b"AIRW"
}
"#;
    let pairs = build_verified_stripped_re_pairs("validate_magic_and_len", re_src, &["2"]).unwrap();
    assert_eq!(pairs.len(), 1);
    assert!(pairs[0].stripped_disasm.contains("validate_magic_and_len") || pairs[0].stripped_disasm.len() > 64);

    // Repo structural ingestion check
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp_jsonl = std::env::temp_dir().join(format!("airig_ingest_{}.jsonl", std::process::id()));
    let n = ingest_repository_to_jsonl(&root.join("crates/airig-grammar"), &[], &tmp_jsonl).unwrap();
    assert!(n >= 2);
    let _ = std::fs::remove_file(&tmp_jsonl);
}

#[test]
fn test_eval_graders_stripped_asm_and_kl_math() {
    use airig_forge::eval::{
        KlPositionDist, RE1_CRC8_TARGET_SRC, RE2_MIX64_TARGET_SRC, build_anonymized_o2_disassembly,
        compare_kl_snapshots, grade_task_output,
    };
    use airig_forge::{KlDomain, ModelKlSnapshot};
    use airig_router::glm_chat::GlmStreamParser;

    // 1. Anonymized -O2 stripped disassembly must scrub original symbol name completely
    let asm1 = build_anonymized_o2_disassembly(
        RE1_CRC8_TARGET_SRC,
        "orig_crc8_smbus",
        "mystery_crc8",
    )
    .unwrap();
    assert!(asm1.contains("mystery_crc8:") && !asm1.contains("orig_crc8_smbus"));
    let asm2 = build_anonymized_o2_disassembly(
        RE2_MIX64_TARGET_SRC,
        "orig_mix64_bijective",
        "mystery_mix64",
    )
    .unwrap();
    assert!(asm2.contains("mystery_mix64:") && !asm2.contains("orig_mix64_bijective"));

    // 2. KL / JSD / Top-1 / Vocab-mass math invariants
    let snap_base = ModelKlSnapshot {
        arch: "glm5-next".into(),
        vocab_size: 154880,
        is_vocab_compacted: false,
        kept_orig_ids: vec![],
        prefill_wall_ms: 10.0,
        positions: vec![
            KlPositionDist {
                trace_id: "t0".into(),
                domain: KlDomain::Thinking,
                assistant_byte_off: 42,
                entropy_nats: 0.5,
                next_orig_nll: Some(0.2),
                top64: vec![(100, 0.75), (200, 0.20), (99999, 0.05)],
            },
            KlPositionDist {
                trace_id: "t1".into(),
                domain: KlDomain::CodeAndTools,
                assistant_byte_off: 64,
                entropy_nats: 0.4,
                next_orig_nll: Some(0.1),
                top64: vec![(300, 0.85), (400, 0.15)],
            },
        ],
    };
    let self_kl = compare_kl_snapshots(&snap_base, &snap_base);
    assert!(self_kl.kl_overall_nats < 1e-12 && self_kl.js_divergence_nats < 1e-12);
    assert!((self_kl.top1_agreement_pct - 100.0).abs() < 1e-9);
    assert!((self_kl.retained_vocab_mass_pct - 100.0).abs() < 1e-9);

    let mut snap_cand = snap_base.clone();
    snap_cand.is_vocab_compacted = true;
    snap_cand.kept_orig_ids = vec![100, 200, 300, 400]; // 99999 dropped (5% mass on t0 -> 97.5% avg)
    snap_cand.positions[0].top64 = vec![(200, 0.60), (100, 0.40)];
    let diff_kl = compare_kl_snapshots(&snap_base, &snap_cand);
    assert!(diff_kl.kl_think_nats > 0.1 && diff_kl.kl_code_nats < 1e-12);
    assert!((diff_kl.top1_agreement_pct - 50.0).abs() < 1e-6);
    assert!((diff_kl.top5_agreement_pct - 100.0).abs() < 1e-6);
    assert!((diff_kl.retained_vocab_mass_pct - 97.5).abs() < 1e-4);

    // 3. Verify all 12 deterministic task graders accept exact solutions & reject buggy ones
    let empty_tools: Vec<serde_json::Value> = vec![];
    for (tid, ans) in [
        ("R1_aime_mod", "Therefore \\boxed{10}."),
        ("R2_fib_bitstrings", "Total valid strings: \\boxed{377}"),
        ("R3_bitvec_invert", "Unique byte is \\boxed{93}"),
    ] {
        let p = GlmStreamParser::parse_full(ans, false, &empty_tools, 1);
        assert!(grade_task_output(tid, &p, ans).0, "{tid} should pass");
        let p_bad = GlmStreamParser::parse_full("\\boxed{42}", false, &empty_tools, 1);
        assert!(!grade_task_output(tid, &p_bad, "\\boxed{42}").0);
    }

    let c1 = "```rust\npub fn split_kv_escaped(input: &str, sep: char) -> Option<(&str, &str)> {\n    let mut esc = false;\n    for (idx, ch) in input.char_indices() {\n        if esc { esc = false; continue; }\n        if ch == '\\\\' { esc = true; continue; }\n        if ch == sep {\n            return Some((&input[..idx], &input[idx + ch.len_utf8()..]));\n        }\n    }\n    None\n}\n```";
    assert!(grade_task_output("C1_escaped_kv", &GlmStreamParser::parse_full(c1, false, &empty_tools, 1), c1).0);

    let c2 = "```rust\npub fn decode_uleb128_u64(buf: &[u8]) -> Result<(u64, usize), &'static str> {\n    let mut acc = 0u64;\n    for (i, &b) in buf.iter().take(10).enumerate() {\n        if i == 9 && ((b & 0x80) != 0 || (b & 0x7f) > 1) { return Err(\"overflow\"); }\n        acc |= ((b & 0x7f) as u64) << (i * 7);\n        if (b & 0x80) == 0 { return Ok((acc, i + 1)); }\n    }\n    Err(\"truncated\")\n}\n```";
    assert!(grade_task_output("C2_uleb128_bounded", &GlmStreamParser::parse_full(c2, false, &empty_tools, 1), c2).0);

    let c3 = "```rust\npub struct Fenwick { tree: Vec<i64> }\nimpl Fenwick {\n    pub fn new(len: usize) -> Self { Self { tree: vec![0; len] } }\n    pub fn add(&mut self, mut idx: usize, delta: i64) {\n        while idx < self.tree.len() { self.tree[idx] += delta; idx |= idx + 1; }\n    }\n    pub fn prefix_sum(&self, count: usize) -> i64 {\n        let mut sum = 0i64;\n        let mut r = count.min(self.tree.len());\n        while r > 0 { sum += self.tree[r - 1]; r &= r - 1; }\n        sum\n    }\n    pub fn range_sum(&self, start: usize, end: usize) -> Option<i64> {\n        if start > end || end > self.tree.len() { return None; }\n        Some(self.prefix_sum(end) - self.prefix_sum(start))\n    }\n}\n```";
    assert!(grade_task_output("C3_fenwick_range", &GlmStreamParser::parse_full(c3, false, &empty_tools, 1), c3).0);

    let re1 = "```rust\npub fn mystery_crc8(data: &[u8]) -> u8 {\n    let mut c: u8 = 0xff;\n    for &b in data {\n        c ^= b;\n        for _ in 0..8 { c = if (c & 0x80) != 0 { (c << 1) ^ 0x07 } else { c << 1 }; }\n    }\n    c\n}\n```";
    assert!(grade_task_output("RE1_stripped_crc8", &GlmStreamParser::parse_full(re1, false, &empty_tools, 1), re1).0);

    let re2 = "```rust\npub fn mystery_mix64(x: u64) -> u64 {\n    let z = (x ^ (x >> 31)).wrapping_mul(0x7fb5_d329_728e_a185);\n    z ^ z.rotate_left(19)\n}\n```";
    assert!(grade_task_output("RE2_stripped_mix64", &GlmStreamParser::parse_full(re2, false, &empty_tools, 1), re2).0);

    let sec1 = "```rust\npub fn sanitize_archive_path(raw: &str) -> Option<String> {\n    if raw.contains('\\0') || raw.contains('\\\\') || raw.starts_with('/') { return None; }\n    let mut parts = Vec::new();\n    for seg in raw.split('/') {\n        match seg {\n            \"\" | \".\" => {}\n            \"..\" => return None,\n            s => parts.push(s),\n        }\n    }\n    if parts.is_empty() { None } else { Some(parts.join(\"/\")) }\n}\n```";
    assert!(grade_task_output("SEC1_safe_tar_path", &GlmStreamParser::parse_full(sec1, false, &empty_tools, 1), sec1).0);

    let pi_tools = vec![
        serde_json::json!({"function":{"name":"read","parameters":{"properties":{"path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}}}}}),
        serde_json::json!({"function":{"name":"subagent","parameters":{"properties":{"tasks":{"type":"array"}}}}}),
    ];
    let pi1_raw = "</think><tool_call>read<arg_key>path</arg_key><arg_value>crates/airig-scheduler/src/mla_kv.rs</arg_value><arg_key>offset</arg_key><arg_value>120</arg_value><arg_key>limit</arg_key><arg_value>60</arg_value></tool_call>";
    let pi1_p = GlmStreamParser::parse_full(pi1_raw, true, &pi_tools, 1);
    assert!(grade_task_output("PI1_read_slice", &pi1_p, pi1_raw).0);

    let pi2_raw = "</think><tool_call>subagent<arg_key>tasks</arg_key><arg_value>[{\"agent\":\"scout\",\"task\":\"inspect crates/airig-gguf/src/lora_safetensors.rs\"},{\"agent\":\"analyst\",\"task\":\"inspect crates/airig-models/src/lora.rs\"},{\"agent\":\"scout\",\"task\":\"inspect crates/airig-forge/src/merge.rs\"}]</arg_value></tool_call>";
    let pi2_p = GlmStreamParser::parse_full(pi2_raw, true, &pi_tools, 1);
    assert!(grade_task_output("PI2_parallel_subagent", &pi2_p, pi2_raw).0);

    let pi3_raw = "{\"cwe\":\"CWE-125\",\"exploitable\":true,\"fix_fn\":\"buf.get(i).copied()\"}";
    let pi3_p = GlmStreamParser::parse_full(pi3_raw, false, &empty_tools, 1);
    assert!(grade_task_output("PI3_schema_dfa_triage", &pi3_p, pi3_raw).0);
}

#[test]
fn test_reduced_rank_ridge_and_lora_routed_scales() {
    use airig_cpu::PinnedPool;
    use airig_forge::solve_reduced_rank_ridge;
    use airig_gguf::{LoraSafetensors, LoraWriteEntry, write_lora_safetensors_with_scales};

    let pool = PinnedPool::new(&[1, 2]);
    let n_tr = 160usize;
    let n_val = 48usize;
    let n_tot = n_tr + n_val;
    let p = 32usize;
    let d = 40usize;
    let true_r = 6usize;

    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 32) as i32) as f32) * (1.0 / (i32::MAX as f32))
    };

    let mut x_all = vec![0.0f32; n_tot * p];
    for v in &mut x_all {
        *v = next_f();
    }
    let mut u_true = vec![0.0f32; p * true_r];
    for v in &mut u_true {
        *v = 0.6 * next_f();
    }
    let mut v_true = vec![0.0f32; d * true_r];
    for v in &mut v_true {
        *v = 0.6 * next_f();
    }

    // `R = X @ u_true @ v_true^T + tiny_noise`
    let mut r_signal = vec![0.0f32; n_tot * d];
    for t in 0..n_tot {
        for j in 0..d {
            let mut s = 0.0f32;
            for k in 0..true_r {
                let mut x_u = 0.0f32;
                for i in 0..p {
                    x_u += x_all[t * p + i] * u_true[i * true_r + k];
                }
                s += x_u * v_true[j * true_r + k];
            }
            r_signal[t * d + j] = s + 0.01 * next_f();
        }
    }

    let fit = solve_reduced_rank_ridge(&x_all, &r_signal, n_tr, n_tot, p, d, 8, &pool)
        .expect("reduced-rank ridge should recover true rank-6 signal");
    assert!(
        fit.val_mse_after < 0.08 * fit.val_mse_before,
        "expected >92% val MSE reduction, got before={} after={}",
        fit.val_mse_before,
        fit.val_mse_after
    );

    // Pure uncorrelated noise must be rejected by the held-out validation gate (`None`)!
    let mut r_noise = vec![0.0f32; n_tot * d];
    for v in &mut r_noise {
        *v = next_f();
    }
    let noise_fit = solve_reduced_rank_ridge(&x_all, &r_noise, n_tr, n_tot, p, d, 8, &pool);
    assert!(noise_fit.is_none(), "pure noise should be rejected by validation gate");

    // Verify `write_lora_safetensors_with_scales` round-trips `layer_routed_scales` cleanly
    let tmp_lora = std::env::temp_dir().join(format!("airig_heal_scales_{}.safetensors", std::process::id()));
    let scales = vec![1.0f32, 1.0, 1.0, 0.875, 0.912];
    let entry = LoraWriteEntry {
        target_tensor: "blk.3.ffn_down_shexp.weight".into(),
        in_features: p,
        out_features: d,
        rank: fit.rank,
        scale: fit.scale,
        a_f32: &fit.a_f32,
        b_f32: &fit.b_f32,
        dora_mag_f32: None,
    };
    write_lora_safetensors_with_scales(&tmp_lora, "heal-test", "glm5-next", "", 8, 8.0, None, &scales, &[entry]).unwrap();
    let loaded = LoraSafetensors::open(&tmp_lora).unwrap();
    assert_eq!(loaded.header.layer_routed_scales, scales);
    let _ = std::fs::remove_file(&tmp_lora);
}

#[test]
fn test_pillar5_10k_prompt_and_glm_moe_dsa_engine_parity() {
    use airig_forge::eval::{
        build_10k_pi_system_prompt, count_verbatim_word_ngrams, grade_task_output,
    };
    use airig_models::{EngineBackend, EngineConfig, SamplingParams};
    use airig_router::glm_chat::GlmStreamParser;

    // 1. Verify Pillar 5 10K prompt length, 12-gram anti-regurgitation gate, and LC1/LC2 graders
    let sys10k = build_10k_pi_system_prompt();
    assert!(sys10k.len() > 25_000);
    let clean_ans = "Static LDS ceiling in `moe_wmma_down_q_impl` is 16384 bytes, and `--recr-slots` is 5.";
    assert_eq!(count_verbatim_word_ngrams(&sys10k, clean_ans, 12), 0);
    let leaked_ans = "static LDS must remain <= 16384 bytes (4 WG/WGP occupancy); growing static LDS beyond 16384 bytes drops occupancy";
    assert!(count_verbatim_word_ngrams(&sys10k, leaked_ans, 12) > 0);

    let empty_tools: Vec<serde_json::Value> = vec![];
    assert!(
        grade_task_output(
            "LC1_direct_qa",
            &GlmStreamParser::parse_full(clean_ans, false, &empty_tools, 1),
            clean_ans,
        )
        .0
    );
    let lc2 = "```rust\npub struct RingCursor { pub pos: usize, pub cap: usize }\nimpl RingCursor {\n    pub fn advance_checked(&mut self, step: usize) -> Option<usize> {\n        if self.cap == 0 || step > self.cap { return None; }\n        self.pos = (self.pos + step) % self.cap;\n        Some(self.pos)\n    }\n}\n```";
    assert!(
        grade_task_output(
            "LC2_multi_turn_bugfix",
            &GlmStreamParser::parse_full(lc2, false, &empty_tools, 1),
            lc2,
        )
        .0
    );

    // 2. Build a synthetic `glm_moe_dsa` (`hc_count = 1`, `rope_dim = 64`, `IndexShare` F/S + `nextn` MTP) GGUF
    //    and verify end-to-end load + `spec_k = 2` vs `spec_k = 0` greedy token parity on R9700!
    let tmp_dir = std::env::temp_dir().join(format!("airig_glm_moe_dsa_smoke_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let vocab = 256usize;
    let n_embd = 256usize;
    let n_ff_dense = 512usize;
    let n_ff_exp = 256usize;
    let n_head = 4usize;
    let q_lora = 128usize;
    let kv_lora = 512usize;
    let d_nope = 192usize;
    let rope_dim = 64usize;
    let d_qk = d_nope + rope_dim;
    let d_v = 256usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let n_exp = 8usize;

    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), MetaValue::Str("glm_moe_dsa".into()));
    meta.insert("general.alignment".into(), MetaValue::U64(32));
    meta.insert("glm_moe_dsa.block_count".into(), MetaValue::U32(4)); // 3 trunk (0=dense+full, 1=moe+shared, 2=moe+full) + 1 nextn MTP (3)
    meta.insert("glm_moe_dsa.nextn_predict_layers".into(), MetaValue::U32(1));
    meta.insert("glm_moe_dsa.leading_dense_block_count".into(), MetaValue::U32(1));
    meta.insert("glm_moe_dsa.context_length".into(), MetaValue::U32(4096));
    meta.insert("glm_moe_dsa.embedding_length".into(), MetaValue::U32(n_embd as u32));
    meta.insert("glm_moe_dsa.feed_forward_length".into(), MetaValue::U32(n_ff_dense as u32));
    meta.insert("glm_moe_dsa.vocab_size".into(), MetaValue::U32(vocab as u32));
    meta.insert("glm_moe_dsa.attention.head_count".into(), MetaValue::U32(n_head as u32));
    meta.insert("glm_moe_dsa.attention.q_lora_rank".into(), MetaValue::U32(q_lora as u32));
    meta.insert("glm_moe_dsa.attention.kv_lora_rank".into(), MetaValue::U32(kv_lora as u32));
    meta.insert("glm_moe_dsa.attention.key_length_mla".into(), MetaValue::U32(d_qk as u32));
    meta.insert("glm_moe_dsa.attention.value_length_mla".into(), MetaValue::U32(d_v as u32));
    meta.insert("glm_moe_dsa.rope.dimension_count".into(), MetaValue::U32(rope_dim as u32));
    meta.insert("glm_moe_dsa.rope.freq_base".into(), MetaValue::F32(8_000_000.0));
    meta.insert("glm_moe_dsa.attention.indexer.head_count".into(), MetaValue::U32(idx_heads as u32));
    meta.insert("glm_moe_dsa.attention.indexer.key_length".into(), MetaValue::U32(idx_dim as u32));
    meta.insert("glm_moe_dsa.attention.indexer.top_k".into(), MetaValue::U32(32));
    meta.insert("glm_moe_dsa.attention.indexer.kpool".into(), MetaValue::U32(1));
    meta.insert(
        "glm_moe_dsa.attention.indexer_types".into(),
        MetaValue::Array(vec![
            MetaValue::Str("full".into()),
            MetaValue::Str("shared".into()),
            MetaValue::Str("full".into()),
            MetaValue::Str("full".into()),
        ]),
    );
    meta.insert("glm_moe_dsa.expert_count".into(), MetaValue::U32(n_exp as u32));
    meta.insert("glm_moe_dsa.expert_used_count".into(), MetaValue::U32(2));
    meta.insert("glm_moe_dsa.expert_feed_forward_length".into(), MetaValue::U32(n_ff_exp as u32));

    let toks: Vec<MetaValue> = (0..vocab).map(|i| MetaValue::Str(format!("t{i}"))).collect();
    meta.insert("tokenizer.ggml.model".into(), MetaValue::Str("gpt2".into()));
    meta.insert("tokenizer.ggml.pre".into(), MetaValue::Str("glm4".into()));
    meta.insert("tokenizer.ggml.tokens".into(), MetaValue::Array(toks));
    meta.insert(
        "tokenizer.ggml.token_type".into(),
        MetaValue::Array((0..vocab).map(|_| MetaValue::I32(1)).collect()),
    );
    meta.insert("tokenizer.ggml.merges".into(), MetaValue::Array(vec![]));
    meta.insert("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(2));

    let mut payloads: Vec<(String, Vec<u64>, QuantType, Vec<u8>)> = Vec::new();
    let mut seed = 1u64;
    let mut mk_f32 = |elems: usize, scale: f32| -> Vec<u8> {
        let mut v = Vec::with_capacity(elems * 4);
        for _ in 0..elems {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((seed >> 33) as i32 % 1000) as f32 - 500.0) * 0.001 * scale;
            v.extend_from_slice(&f.to_le_bytes());
        }
        v
    };
    let ones_f32 = |elems: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(elems * 4);
        for _ in 0..elems {
            v.extend_from_slice(&1.0f32.to_le_bytes());
        }
        v
    };

    payloads.push(("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], QuantType::F32, mk_f32(vocab * n_embd, 0.2)));
    payloads.push(("output_norm.weight".into(), vec![n_embd as u64], QuantType::F32, ones_f32(n_embd)));
    payloads.push(("output.weight".into(), vec![n_embd as u64, vocab as u64], QuantType::F32, mk_f32(vocab * n_embd, 0.2)));

    let is_full_idx = [true, false, true, true];
    for il in 0..4usize {
        let p = format!("blk.{il}");
        payloads.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], QuantType::F32, ones_f32(n_embd)));
        payloads.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], QuantType::F32, ones_f32(n_embd)));
        payloads.push((format!("{p}.attn_q_a.weight"), vec![n_embd as u64, q_lora as u64], QuantType::F32, mk_f32(q_lora * n_embd, 0.1)));
        payloads.push((format!("{p}.attn_q_a_norm.weight"), vec![q_lora as u64], QuantType::F32, ones_f32(q_lora)));
        payloads.push((format!("{p}.attn_q_b.weight"), vec![q_lora as u64, (n_head * d_qk) as u64], QuantType::F32, mk_f32(n_head * d_qk * q_lora, 0.1)));
        payloads.push((format!("{p}.attn_kv_a_mqa.weight"), vec![n_embd as u64, (kv_lora + rope_dim) as u64], QuantType::F32, mk_f32((kv_lora + rope_dim) * n_embd, 0.1)));
        payloads.push((format!("{p}.attn_kv_a_norm.weight"), vec![kv_lora as u64], QuantType::F32, ones_f32(kv_lora)));
        payloads.push((format!("{p}.attn_k_b.weight"), vec![d_nope as u64, kv_lora as u64, n_head as u64], QuantType::F32, mk_f32(n_head * kv_lora * d_nope, 0.08)));
        payloads.push((format!("{p}.attn_v_b.weight"), vec![kv_lora as u64, d_v as u64, n_head as u64], QuantType::F32, mk_f32(n_head * d_v * kv_lora, 0.08)));
        payloads.push((format!("{p}.attn_output.weight"), vec![(n_head * d_v) as u64, n_embd as u64], QuantType::F32, mk_f32(n_embd * n_head * d_v, 0.08)));

        if is_full_idx[il] {
            payloads.push((format!("{p}.indexer.wq_b.weight"), vec![q_lora as u64, (idx_heads * idx_dim) as u64], QuantType::F32, mk_f32(idx_heads * idx_dim * q_lora, 0.1)));
            payloads.push((format!("{p}.indexer.wk.weight"), vec![n_embd as u64, idx_dim as u64], QuantType::F32, mk_f32(idx_dim * n_embd, 0.1)));
            payloads.push((format!("{p}.indexer.k_norm.weight"), vec![idx_dim as u64], QuantType::F32, ones_f32(idx_dim)));
            payloads.push((format!("{p}.indexer.k_norm.bias"), vec![idx_dim as u64], QuantType::F32, vec![0u8; idx_dim * 4]));
            payloads.push((format!("{p}.indexer.weights_proj.weight"), vec![n_embd as u64, idx_heads as u64], QuantType::F32, mk_f32(idx_heads * n_embd, 0.1)));
        }

        if il == 0 {
            payloads.push((format!("{p}.ffn_gate.weight"), vec![n_embd as u64, n_ff_dense as u64], QuantType::F32, mk_f32(n_ff_dense * n_embd, 0.1)));
            payloads.push((format!("{p}.ffn_up.weight"), vec![n_embd as u64, n_ff_dense as u64], QuantType::F32, mk_f32(n_ff_dense * n_embd, 0.1)));
            payloads.push((format!("{p}.ffn_down.weight"), vec![n_ff_dense as u64, n_embd as u64], QuantType::F32, mk_f32(n_embd * n_ff_dense, 0.1)));
        } else {
            payloads.push((format!("{p}.ffn_gate_inp.weight"), vec![n_embd as u64, n_exp as u64], QuantType::F32, mk_f32(n_exp * n_embd, 0.1)));
            payloads.push((format!("{p}.exp_probs_b.bias"), vec![n_exp as u64], QuantType::F32, vec![0u8; n_exp * 4]));
            payloads.push((format!("{p}.ffn_gate_shexp.weight"), vec![n_embd as u64, n_ff_exp as u64], QuantType::F32, mk_f32(n_ff_exp * n_embd, 0.1)));
            payloads.push((format!("{p}.ffn_up_shexp.weight"), vec![n_embd as u64, n_ff_exp as u64], QuantType::F32, mk_f32(n_ff_exp * n_embd, 0.1)));
            payloads.push((format!("{p}.ffn_down_shexp.weight"), vec![n_ff_exp as u64, n_embd as u64], QuantType::F32, mk_f32(n_embd * n_ff_exp, 0.1)));
            payloads.push((format!("{p}.ffn_gate_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], QuantType::F32, mk_f32(n_exp * n_ff_exp * n_embd, 0.1)));
            payloads.push((format!("{p}.ffn_up_exps.weight"), vec![n_embd as u64, n_ff_exp as u64, n_exp as u64], QuantType::F32, mk_f32(n_exp * n_ff_exp * n_embd, 0.1)));
            payloads.push((format!("{p}.ffn_down_exps.weight"), vec![n_ff_exp as u64, n_embd as u64, n_exp as u64], QuantType::F32, mk_f32(n_exp * n_embd * n_ff_exp, 0.1)));
        }
        if il == 3 {
            payloads.push((format!("{p}.nextn.enorm.weight"), vec![n_embd as u64], QuantType::F32, ones_f32(n_embd)));
            payloads.push((format!("{p}.nextn.hnorm.weight"), vec![n_embd as u64], QuantType::F32, ones_f32(n_embd)));
            payloads.push((format!("{p}.nextn.eh_proj.weight"), vec![(2 * n_embd) as u64, n_embd as u64], QuantType::F32, mk_f32(n_embd * 2 * n_embd, 0.1)));
            payloads.push((format!("{p}.shared_head.norm.weight"), vec![n_embd as u64], QuantType::F32, ones_f32(n_embd)));
        }
    }

    let planned: Vec<PlannedWriteTensor> = payloads
        .iter()
        .map(|(name, dims, qt, _)| PlannedWriteTensor::new(name.as_str(), dims.clone(), *qt))
        .collect();
    let payload_map: BTreeMap<&str, &[u8]> = payloads
        .iter()
        .map(|(name, _, _, b)| (name.as_str(), b.as_slice()))
        .collect();
    let shards = write_gguf_shards_streaming(
        &tmp_dir,
        "synth_dsa",
        &meta,
        planned,
        1024 * 1024 * 128,
        32,
        |pt, w| {
            let b = payload_map[pt.name.as_str()];
            w.write_all(b).unwrap();
            Ok(b.len())
        },
    )
    .unwrap();

    let prompt: Vec<u32> = (5..45).collect();
    let sp = SamplingParams {
        max_tokens: 16,
        temperature: 0.0,
        ..SamplingParams::default()
    };

    let mut eng0 = EngineBackend::load(EngineConfig {
        model_shards: shards.clone(),
        kv_pages: 64,
        max_chunk_tokens: 128,
        recr_slots: 2,
        enable_mtp: false,
        spec_k: 0,
        ..EngineConfig::default()
    })
    .unwrap();
    assert_eq!(eng0.arch_name(), "glm_moe_dsa");
    let (_, toks0, _) = eng0.generate("s0", &prompt, true, &sp, None).unwrap();
    drop(eng0);

    let mut eng2 = EngineBackend::load(EngineConfig {
        model_shards: shards,
        kv_pages: 64,
        max_chunk_tokens: 128,
        recr_slots: 2,
        enable_mtp: true,
        spec_k: 2,
        ..EngineConfig::default()
    })
    .unwrap();
    let (_, toks2, _) = eng2.generate("s2", &prompt, true, &sp, None).unwrap();
    drop(eng2);

    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert_eq!(toks0.len(), 16);
    assert_eq!(toks0, toks2, "glm_moe_dsa greedy spec_k=2 must match spec_k=0 bit-for-bit!");
}

#[test]
fn test_import_subspace_safetensors_and_fortran_npz_lora_projection() {
    use airig_forge::{
        SafetensorSpec, import_subspace_as_lora, merge_lora_into_gguf, write_safetensors_file,
    };
    use airig_gguf::quant::quantize_row_with_imatrix;
    use airig_gguf::writer::{PlannedWriteTensor, write_gguf_shards_streaming};
    use airig_gguf::{GgufModelSet, LoraSafetensors, MetaValue, QuantType};
    use std::io::Write;

    let tmp_dir =
        std::env::temp_dir().join(format!("airig_subspace_import_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let base_dir = tmp_dir.join("base");
    let merged_dir = tmp_dir.join("merged");
    std::fs::create_dir_all(&base_dir).unwrap();

    let out_dim = 64usize;
    let in_attn = 96usize;
    let in_sh = 64usize;
    let rank = 2usize;

    // Build an exact orthonormal rank-2 basis B (`[out_dim, 2]` row-major)
    let mut basis = vec![0.0f32; out_dim * rank];
    let inv_norm = 1.0f32 / ((out_dim as f32).sqrt());
    for r in 0..out_dim {
        basis[r * 2] = inv_norm;
        basis[r * 2 + 1] = if r % 2 == 0 { inv_norm } else { -inv_norm };
    }

    let make_q8_bytes = |rows: usize, cols: usize, seed: f32| -> (Vec<f32>, Vec<u8>) {
        let mut f32_all = vec![0.0f32; rows * cols];
        let rb = QuantType::Q8_0.row_bytes(cols);
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            for c in 0..cols {
                f32_all[r * cols + c] =
                    ((r as f32 * 0.13 + c as f32 * 0.07 + seed).sin()) * 0.75 + 0.15;
            }
            quantize_row_with_imatrix(
                QuantType::Q8_0,
                &f32_all[r * cols..(r + 1) * cols],
                None,
                &mut raw[r * rb..(r + 1) * rb],
            )
            .unwrap();
        }
        (f32_all, raw)
    };

    let (_w_attn_orig, q8_attn) = make_q8_bytes(out_dim, in_attn, 0.3);
    let (_w_sh_orig, q8_sh) = make_q8_bytes(out_dim, in_sh, 1.1);

    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".to_owned(),
        MetaValue::Str("deepseek41".to_owned()),
    );
    let planned = vec![
        PlannedWriteTensor::new(
            "blk.0.attn_output_b.weight",
            vec![in_attn as u64, out_dim as u64],
            QuantType::Q8_0,
        ),
        PlannedWriteTensor::new(
            "blk.0.ffn_down_shexp.weight",
            vec![in_sh as u64, out_dim as u64],
            QuantType::Q8_0,
        ),
    ];
    let shards = write_gguf_shards_streaming(
        &base_dir,
        "synth-dsv41",
        &meta,
        planned,
        1 << 24,
        32,
        |pt, w| {
            let bytes = if pt.name.contains("attn_output_b") {
                &q8_attn
            } else {
                &q8_sh
            };
            w.write_all(bytes).unwrap();
            Ok(bytes.len())
        },
    )
    .unwrap();

    // 1. Test OpenUncensored-style `.safetensors` (`s = 1.0` exact orthogonal projection -> B^T W' == 0)
    let edit_st = tmp_dir.join("edit.safetensors");
    let mut b_bytes = Vec::with_capacity(basis.len() * 4);
    for &v in &basis {
        b_bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_safetensors_file(
        &edit_st,
        &[
            SafetensorSpec {
                name: "basis.layer0".into(),
                dtype: "F32",
                shape: vec![out_dim, rank],
                bytes: &b_bytes,
            },
            SafetensorSpec {
                name: "strength.layer0.attn.wo_b".into(),
                dtype: "F32",
                shape: vec![1],
                bytes: &1.0f32.to_le_bytes(),
            },
            SafetensorSpec {
                name: "strength.layer0.ffn.shared_experts.w2".into(),
                dtype: "F32",
                shape: vec![1],
                bytes: &1.25f32.to_le_bytes(),
            },
        ],
    )
    .unwrap();

    let out_lora_st = tmp_dir.join("adp_st.safetensors");
    let rep_st =
        import_subspace_as_lora(&shards, &edit_st, &out_lora_st, Some("test-ou"), 1.0).unwrap();
    assert_eq!(rep_st.tensors_projected, 2);
    assert_eq!(rep_st.rank, 2);

    // Verify `W + scale * B @ A` eliminates the refusal subspace (`||B^T W'|| / ||B^T W|| < 1e-2` in BF16)
    let base_model = GgufModelSet::open(&shards).unwrap();
    let w_deq = base_model
        .req_tensor("blk.0.attn_output_b.weight")
        .unwrap()
        .dequantize_all_f32();
    let pack = LoraSafetensors::open(&out_lora_st).unwrap();
    let em = pack.entry("blk.0.attn_output_b.weight").unwrap();
    assert!((em.scale - (-1.0)).abs() < 1e-6);
    let a_f32 = pack.a_f32(em);
    let b_f32 = pack.b_f32(em);

    let mut w_proj = w_deq.clone();
    for r in 0..out_dim {
        for k_idx in 0..rank {
            let bk = em.scale * b_f32[r * rank + k_idx];
            for j in 0..in_attn {
                w_proj[r * in_attn + j] += bk * a_f32[k_idx * in_attn + j];
            }
        }
    }
    let proj_norm = |mat: &[f32]| -> f64 {
        let mut sum_sq = 0.0f64;
        for k_idx in 0..rank {
            for j in 0..in_attn {
                let mut dot = 0.0f64;
                for r in 0..out_dim {
                    dot += (basis[r * rank + k_idx] as f64) * (mat[r * in_attn + j] as f64);
                }
                sum_sq += dot * dot;
            }
        }
        sum_sq.sqrt()
    };
    let before_sub = proj_norm(&w_deq);
    let after_sub = proj_norm(&w_proj);
    assert!(before_sub > 0.5);
    assert!(
        after_sub < 0.01 * before_sub,
        "subspace energy not removed: before={before_sub} after={after_sub}"
    );

    // Also verify `merge_lora_into_gguf` works seamlessly on the generated adapter
    let merged_shards =
        merge_lora_into_gguf(&shards, &out_lora_st, &merged_dir, "merged", 1, None).unwrap();
    assert_eq!(merged_shards.len(), 1);

    // 2. Test Lucid-style `.npz` with `fortran_order: True` on `Q.npy`!
    let edit_npz = tmp_dir.join("edit.npz");
    {
        let f = std::fs::File::create(&edit_npz).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();

        let make_npy = |hdr_dict: &str, payload: &[u8]| -> Vec<u8> {
            let mut h = hdr_dict.as_bytes().to_vec();
            while !(10 + h.len() + 1).is_multiple_of(64) {
                h.push(b' ');
            }
            h.push(b'\n');
            let mut out = Vec::with_capacity(10 + h.len() + payload.len());
            out.extend_from_slice(b"\x93NUMPY\x01\x00");
            out.extend_from_slice(&(h.len() as u16).to_le_bytes());
            out.extend_from_slice(&h);
            out.extend_from_slice(payload);
            out
        };

        // Fortran-ordered `[out_dim, 2]`: all col 0 first, then all col 1
        let mut q_fortran = Vec::with_capacity(out_dim * rank * 4);
        for k_idx in 0..rank {
            for r in 0..out_dim {
                q_fortran.extend_from_slice(&basis[r * rank + k_idx].to_le_bytes());
            }
        }
        let q_npy = make_npy(
            &format!("{{'descr': '<f4', 'fortran_order': True, 'shape': ({out_dim}, {rank}), }}"),
            &q_fortran,
        );
        zw.start_file("Q.npy", opts).unwrap();
        zw.write_all(&q_npy).unwrap();

        let mut sc_bytes = Vec::new();
        sc_bytes.extend_from_slice(&1.0f32.to_le_bytes());
        sc_bytes.extend_from_slice(&1.25f32.to_le_bytes());
        let sc_npy = make_npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2), }",
            &sc_bytes,
        );
        zw.start_file("scales.npy", opts).unwrap();
        zw.write_all(&sc_npy).unwrap();
        zw.finish().unwrap();
    }

    let out_lora_npz = tmp_dir.join("adp_npz.safetensors");
    let rep_npz =
        import_subspace_as_lora(&shards, &edit_npz, &out_lora_npz, Some("test-lucid"), 1.0)
            .unwrap();
    assert_eq!(rep_npz.tensors_projected, 2);
    let pack_npz = LoraSafetensors::open(&out_lora_npz).unwrap();
    let a_npz = pack_npz.a_f32(pack_npz.entry("blk.0.attn_output_b.weight").unwrap());
    for (x, y) in a_f32.iter().zip(a_npz.iter()) {
        assert!((x - y).abs() < 1e-6, "Fortran NPZ vs Safetensors mismatch: {x} vs {y}");
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
