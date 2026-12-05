use airig_gguf::{BpeTokenizer, GgufModelSet, discover_model_shards};
use airig_grammar::{CompiledGrammar, SchemaDfa, VocabBytes};
use std::time::Instant;

fn test_shard1() -> Option<std::path::PathBuf> {
    discover_model_shards().into_iter().next()
}

#[test]
fn test_schema_dfa_and_vocab_masking() {
    let dfa = SchemaDfa::compact_v1_schema().expect("compile compact_v1");
    println!("compact_v1 DFA states = {}", dfa.num_states());
    assert!(dfa.num_states() < 2000);
    assert!(dfa.accepts_str(r#"{"thought":"inspect","tool":"read_file","args":{"path":"Cargo.toml","start":1}}"#));
    assert!(!dfa.accepts_str(r#"{"thought":"a","tool":"b","args":{},}"#));
    assert!(!dfa.accepts_str(r#"{"thought":"oops""#));
    assert!(!dfa.accepts_str("plain text"));

    let Some(shard1) = test_shard1() else {
        eprintln!("Skipping live tokenizer grammar test (shard 1 not present)");
        return;
    };
    let model = GgufModelSet::open(&[shard1]).unwrap();
    let tok = BpeTokenizer::from_gguf(&model).unwrap();
    let vocab = VocabBytes::from_tokenizer(&tok);
    let mut g = CompiledGrammar::new(dfa);

    let mut logits = vec![0.0f32; tok.vocab_size()];
    // Warm-up state 0 -> compiles mask for state 0
    let t0 = Instant::now();
    g.apply_logit_mask(&vocab, &mut logits);
    let cold_us = t0.elapsed().as_secs_f64() * 1e6;

    // Step through `{` -> `"thought"` -> wait for warm cache
    logits.fill(0.0);
    let t1 = Instant::now();
    g.apply_logit_mask(&vocab, &mut logits);
    let hot_us = t1.elapsed().as_secs_f64() * 1e6;

    // Must allow `{` token and block normal alphabetic word `hello` at state 0!
    let brace_id = tok.encode("{", false)[0];
    let hello_id = tok.encode("hello", false)[0];
    assert!(logits[brace_id as usize].is_finite(), "`{{` blocked at state 0");
    assert!(logits[hello_id as usize] == f32::NEG_INFINITY, "`hello` allowed at state 0");
    assert!(g.advance_token(&vocab, brace_id));

    println!("SchemaDfa vocab mask: cold={cold_us:.1} us, cached={hot_us:.1} us");
    assert!(hot_us < 1000.0);
}
