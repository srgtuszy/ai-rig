pub mod corpus;
pub mod dsv41_tap;
pub mod eval;
pub mod heal;
pub mod ingest;
pub mod merge;
pub mod recipe;
pub mod subspace;
pub mod surgeon;

pub use corpus::{BUILTIN_RUST_SECRE_DOMAIN_CORPUS, BUILTIN_THINK_REASONING_CORPUS};
pub use dsv41_tap::{
    Dsv41TapManifest, Dsv41TapOptions, SafetensorSpec, TapShardRecord,
    build_dsv41_calibration_sequences, capture_dsv41_teacher_bundles,
    capture_dsv41_teacher_bundles_with_opts, write_safetensors_file,
};
pub use eval::{
    EvalConfig, EvalPillar, KlDomain, KlParityReport, ModelEvalRun, ModelKlSnapshot,
    TaskEvalResult, build_anonymized_o2_disassembly, build_eval_lock_summary, capture_kl_snapshot,
    compare_kl_snapshots, compile_and_run_rust_tests, evaluate_model_suite, evaluate_shard_dir,
    grade_task_output, render_scorecard_markdown,
};
pub use heal::{HealConfig, HealReport, heal_glm5_specialist, solve_reduced_rank_ridge};
pub use ingest::{
    KnowledgeSeed, ReBinarySeed, VerificationOutcome, build_verified_stripped_re_pairs,
    ingest_repository_to_jsonl, verify_rust_snippet_standalone,
};
pub use merge::merge_lora_into_gguf;
pub use subspace::{SubspaceImportReport, import_subspace_as_lora};
pub use recipe::{
    CarveSpec, DistillSpec, EvalSummaryLock, ForgeLock, ForgeRecipe, GateSpec, SourceSpec,
};
pub use surgeon::{
    LayerCarvePlan, ProfileMode, VocabCarvePlan, discover_gguf_shards_in_dir, execute_carve_recipe,
    plan_reasoning_pinned_experts, plan_vocab_compaction, profile_reap_cpu_router,
};
