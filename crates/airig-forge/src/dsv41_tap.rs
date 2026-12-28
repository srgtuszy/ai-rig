use crate::surgeon::discover_gguf_shards_in_dir;
use airig_gguf::BpeTokenizer;
use airig_models::{DeepSeekV41Engine, EngineConfig, SamplingParams, SwarmStepItem};
use airig_router::dsv41_chat::{
    DSV41_EOS, Dsv41PromptOptions, format_dsv41_prompt, format_dsv41_prompt_opens_think,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn default_tap_start_layer() -> usize {
    36
}

#[derive(Debug, Clone)]
pub struct Dsv41TapOptions {
    pub keep_harex: bool,
    pub dspark_only: bool,
    pub on_policy_rollouts: bool,
    pub rollouts_jsonl: Option<PathBuf>,
    pub mtp_path: Option<PathBuf>,
    pub val_batch_count: usize,
    pub tap_start_layer: usize,
}

impl Default for Dsv41TapOptions {
    fn default() -> Self {
        Self {
            keep_harex: false,
            dspark_only: false,
            on_policy_rollouts: false,
            rollouts_jsonl: None,
            mtp_path: None,
            val_batch_count: 1,
            tap_start_layer: 36,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TapShardRecord {
    pub filename: String,
    pub kind: String,
    pub batch_idx: usize,
    pub split: String,
    pub seq_start: usize,
    pub n_seqs: usize,
    pub seq_len: usize,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dsv41TapManifest {
    pub format_version: u32,
    pub teacher_dir: String,
    pub n_seqs: usize,
    pub seq_len: usize,
    pub batch_seqs: usize,
    #[serde(default = "default_tap_start_layer")]
    pub tap_start_layer: usize,
    pub train_batches: Vec<usize>,
    pub val_batches: Vec<usize>,
    pub top_k_logits: usize,
    pub engram_cols_dim: usize,
    pub parity_top1_matches: usize,
    pub parity_checked: usize,
    pub parity_max_logprob_diff: f32,
    pub capture_wall_seconds: f64,
    pub shards: Vec<TapShardRecord>,
}

pub struct SafetensorSpec<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

#[inline]
fn slice_as_le_bytes<T: Copy>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

/// Write a standard `.safetensors` file (directly loadable via `safetensors.torch.load_file`)
/// and return `(total_bytes, sha256_hex)`.
pub fn write_safetensors_file(
    path: &Path,
    tensors: &[SafetensorSpec<'_>],
) -> Result<(u64, String), String> {
    let mut header_map = Map::new();
    let mut offset = 0usize;
    for t in tensors {
        let end = offset + t.bytes.len();
        let mut entry = Map::new();
        entry.insert("dtype".into(), Value::String(t.dtype.to_owned()));
        entry.insert(
            "shape".into(),
            Value::Array(t.shape.iter().map(|&d| json!(d)).collect()),
        );
        entry.insert("data_offsets".into(), json!([offset, end]));
        header_map.insert(t.name.to_owned(), Value::Object(entry));
        offset = end;
    }
    let mut hdr_bytes =
        serde_json::to_vec(&Value::Object(header_map)).map_err(|e| format!("json header: {e}"))?;
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }

    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
    let mut hasher = Sha256::new();

    let len_le = (hdr_bytes.len() as u64).to_le_bytes();
    w.write_all(&len_le)
        .map_err(|e| format!("write hdr len: {e}"))?;
    hasher.update(len_le);

    w.write_all(&hdr_bytes)
        .map_err(|e| format!("write hdr: {e}"))?;
    hasher.update(&hdr_bytes);

    let mut total = 8u64 + (hdr_bytes.len() as u64);
    for t in tensors {
        w.write_all(t.bytes)
            .map_err(|e| format!("write tensor {}: {e}", t.name))?;
        hasher.update(t.bytes);
        total += t.bytes.len() as u64;
    }
    w.flush().map_err(|e| format!("flush {}: {e}", path.display()))?;
    let digest = format!("{:x}", hasher.finalize());
    Ok((total, digest))
}

fn dsv41_sample_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line slice from a workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path", "start_line", "end_line"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace source files for an exact or regex pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "directory": { "type": "string" }
                    },
                    "required": ["pattern", "directory"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_check",
                "description": "Execute a non-destructive compiler or unit-test verification command.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "timeout_sec": { "type": "integer" }
                    },
                    "required": ["command"]
                }
            }
        }),
    ]
}

fn build_multi_turn_dsv41_doc(
    system: &str,
    turns: &[(&str, &str, &str)],
    with_tools: bool,
    budget: u32,
) -> String {
    let opts = Dsv41PromptOptions {
        tools: if with_tools {
            dsv41_sample_tools()
        } else {
            Vec::new()
        },
        enable_thinking: true,
        reasoning_budget: budget,
        drop_thinking: false,
    };
    let mut msgs = Vec::new();
    if !system.is_empty() {
        msgs.push(json!({ "role": "system", "content": system }));
    }
    let mut rendered = String::with_capacity(6144);
    for (idx, &(user, think, answer)) in turns.iter().enumerate() {
        if idx == 0 {
            msgs.push(json!({ "role": "user", "content": user }));
            let pfx = format_dsv41_prompt(&msgs, &opts, true);
            rendered.push_str(&pfx);
            rendered.push_str(think);
            rendered.push_str("\n</think>\n");
            rendered.push_str(answer);
            rendered.push_str(DSV41_EOS);
        } else {
            rendered.push_str("<｜User｜>");
            rendered.push_str(user);
            rendered.push_str("<｜Assistant｜><think>");
            rendered.push_str(think);
            rendered.push_str("\n</think>\n");
            rendered.push_str(answer);
            rendered.push_str(DSV41_EOS);
        }
    }
    rendered
}

/// Build `n_seqs` (`default 64`) stratified, BOS-anchored `seq_len`-token (`default 512`) calibration
/// sequences with strictly `0%` overlap with `eval.rs` and `deepseek41_fidelity.rs`.
/// Every group of 8 sequences contains 2 Code, 2 `<think>` Math/Algo, 2 STEM/World, and 2 `｜DSML｜` Tool traces.
pub fn build_dsv41_calibration_sequences(
    repo_root: &Path,
    tok: &BpeTokenizer,
    n_seqs: usize,
    seq_len: usize,
) -> Result<Vec<Vec<u32>>, String> {
    // 1. Safe non-benchmark workspace source excerpts for realistic code analysis dialogues
    let safe_files = [
        "README.md",
        "DESIGN.md",
        "docs/HOW_IT_WORKS.md",
        "docs/API_AND_CLI.md",
        "docs/OPERATIONS_AND_TUNING.md",
        "crates/airig-gguf/src/gguf.rs",
        "crates/airig-gguf/src/writer.rs",
        "crates/airig-gguf/src/tokenizer.rs",
        "crates/airig-grammar/src/dfa.rs",
        "crates/airig-scheduler/src/radix_kv.rs",
        "crates/airig-scheduler/src/batch.rs",
        "crates/airig-router/src/server.rs",
        "crates/airig-router/src/config.rs",
        "crates/airig-cpu/src/pool.rs",
        "crates/airig-cpu/src/ple.rs",
        "crates/airig-models/src/common.rs",
    ];
    let mut code_snippets: Vec<(String, String)> = Vec::with_capacity(16);
    for rel in safe_files {
        let p = repo_root.join(rel);
        let raw = fs::read_to_string(&p).unwrap_or_else(|_| {
            "pub struct MatrixTile { pub rows: usize, pub cols: usize, pub ld: usize }\n".repeat(40)
        });
        let excerpt: String = raw.lines().take(95).collect::<Vec<_>>().join("\n");
        code_snippets.push((rel.to_owned(), excerpt));
    }

    let polyglot_followups: [(&str, &str, &str); 4] = [
        (
            "Provide an equivalent Python 3.12 dataclass + memoryview header parser with bounds checks and O(1) slicing.",
            "We avoid copying payload bytes by wrapping the underlying buffer in `memoryview` and unpacking fixed little-endian fields via `struct.unpack_from`. Validate `offset + size <= len(mv)` before returning each view.",
            "```python\nfrom dataclasses import dataclass\nimport struct\n\n@dataclass(slots=True, frozen=True)\nclass TensorView:\n    name: str\n    shape: tuple[int, ...]\n    payload: memoryview\n\ndef slice_checked(buf: memoryview, offset: int, length: int) -> memoryview:\n    if offset < 0 or length < 0 or offset + length > len(buf):\n        raise ValueError('slice out of bounds')\n    return buf[offset:offset + length]\n```",
        ),
        (
            "Now show a C++20 `std::span<const std::byte>` SIMD-aligned chunk iterator without heap allocations.",
            "Using `std::span<const std::byte>` keeps iteration zero-copy. Check pointer alignment via `reinterpret_cast<std::uintptr_t>(sp.data()) % Align == 0` and step in fixed `BlockBytes` increments.",
            "```cpp\n#include <cstddef>\n#include <cstdint>\n#include <span>\n\ntemplate <std::size_t BlockBytes>\nstruct BlockCursor {\n    std::span<const std::byte> data;\n    std::size_t pos = 0;\n    constexpr std::span<const std::byte> next() noexcept {\n        if (pos + BlockBytes > data.size()) return {};\n        auto out = data.subspan(pos, BlockBytes);\n        pos += BlockBytes;\n        return out;\n    }\n};\n```",
        ),
        (
            "Write a strict TypeScript streaming SSE frame splitter that handles arbitrary UTF-8 chunk boundaries and `\\r\\n\\r\\n` or `\\n\\n` delimiters.",
            "Use `TextDecoder` with `{ stream: true }` so split multi-byte UTF-8 sequences buffer cleanly across `Uint8Array` chunks, then split completed events on double-newline boundaries while retaining the trailing partial line.",
            "```typescript\nexport class SseFrameDecoder {\n  private decoder = new TextDecoder('utf-8');\n  private carry = '';\n  push(chunk: Uint8Array): string[] {\n    this.carry += this.decoder.decode(chunk, { stream: true }).replace(/\\r\\n/g, '\\n');\n    const parts = this.carry.split('\\n\\n');\n    this.carry = parts.pop() ?? '';\n    return parts;\n  }\n}\n```",
        ),
        (
            "Analyze asymptotic time/space complexity and cache-line locality under 64-byte Zen 4 L1D lines.",
            "Sequential linear scans touch each 64-byte cache line once, letting the L1D hardware stream prefetcher hide DRAM latency. Keeping hot metadata <= 16 bytes per entry packs 4 descriptors per cache line and eliminates pointer-chasing TLB misses.",
            "Time complexity is `O(N)` with `1` sequential pass and `O(1)` auxiliary workspace; packing contiguous descriptors yields 4 entries per 64-byte L1D line and avoids random page walks.",
        ),
    ];

    let math_topics: [(&str, &str, &str); 16] = [
        (
            "Derive the closed-form sum S_n = sum_{k=1}^n k^2 * 2^k and verify n = 5.",
            "Start from f(x) = sum_{k=0}^n x^k = (x^{n+1} - 1)/(x - 1). Apply the differential operator (x d/dx)^2: first x f'(x) = sum_{k=1}^n k x^k = [n x^{n+2} - (n+1)x^{n+1} + x] / (x - 1)^2. Differentiate again and multiply by x, then evaluate at x = 2 where (x - 1) = 1. At x = 2, sum_{k=1}^n k * 2^k = (n - 1)2^{n+1} + 2. Applying the recurrence via summation by parts on k^2 * 2^k gives (n^2 - 2n + 3)2^{n+1} - 6. Check n = 1: (1 - 2 + 3)*4 - 6 = 2. Check n = 2: (4 - 4 + 3)*8 - 6 = 18 = 2 + 16. Check n = 5: (25 - 10 + 3)*64 - 6 = 18*64 - 6 = 1146.",
            "Using the operator `(x d/dx)^2` on the finite geometric series evaluated at `x = 2`, we obtain `S_n = (n^2 - 2n + 3) * 2^{n+1} - 6`. At `n = 5`, `S_5 = 18 * 64 - 6 = 1146` (matching `2 + 16 + 72 + 256 + 800 = 1146`).",
        ),
        (
            "Prove the Spectral Theorem for real symmetric n x n matrices A = A^T and explain why eigenvectors for distinct eigenvalues are orthogonal.",
            "If A u = lambda u and A v = mu v with lambda != mu, compute <A u, v> = lambda <u, v>. Since A = A^T is real symmetric, <A u, v> = <u, A^T v> = <u, A v> = mu <u, v>. Subtracting gives (lambda - mu)<u, v> = 0, forcing <u, v> = 0. By the Fundamental Theorem of Algebra and self-adjointness on C^n, all eigenvalues are real (lambda * ||z||^2 = z^* A z = (z^* A z)^* = bar(lambda) ||z||^2), and A maps the orthogonal complement of any eigenvector into itself, allowing induction on dimension n.",
            "For real symmetric `A = A^T`, all eigenvalues are real because `z^* A z` equals its conjugate transpose, and `A` preserves the orthogonal complement `span(v)^perp` of every eigenvector `v`. By induction on `n`, `R^n` admits an orthonormal eigenbasis `Q` such that `A = Q Lambda Q^T`.",
        ),
        (
            "Analyze Dinic's maximum-flow algorithm on unit-capacity networks and prove the O(E sqrt(V)) time bound.",
            "Each phase builds the shortest-path level graph via BFS in O(E) and finds a blocking flow in O(E) since every traversed edge is either saturated (removed) or dead-ended. After k = ceil(sqrt(V)) phases, the s-t shortest-path distance in the residual network is at least sqrt(V). Partitioning V into distance layers L_0, L_1, ..., L_d with d >= sqrt(V), by pigeonhole there exist two consecutive layers L_i, L_{i+1} with |L_i| + |L_{i+1}| <= 2V / sqrt(V) = 2 sqrt(V), or more tightly sum |L_i|^2 trick bounds cut capacity by O(sqrt(V)) on simple unit networks and O(V^{2/3}) on general unit-capacity multi-edge graphs.",
            "On unit-capacity networks with simple vertices or bounded cut layers, each blocking-flow phase takes `O(E)` time and strictly increases `dist(s, t)` by at least `1`. After `O(sqrt(V))` phases (or `O(E^{1/2})` / `O(V^{2/3})` for general unit-edge graphs), residual flow is bounded by the narrowest level cut, yielding `O(E * min(V^{2/3}, E^{1/2}))` total runtime.",
        ),
        (
            "Solve the second-order linear inhomogeneous ODE y'' - 4y' + 4y = (x + 1)e^{2x} with y(0) = 1, y'(0) = 3.",
            "Characteristic polynomial r^2 - 4r + 4 = (r - 2)^2 = 0 has double root r = 2, so y_h = (C_1 + C_2 x)e^{2x}. Writing y(x) = u(x)e^{2x}, we get y' = (u' + 2u)e^{2x} and y'' = (u'' + 4u' + 4u)e^{2x}, reducing the ODE directly to u''(x) = x + 1! Integrating twice: u'(x) = x^2/2 + x + C_2 and u(x) = x^3/6 + x^2/2 + C_2 x + C_1. Apply initial conditions: y(0) = u(0) = C_1 = 1. Next y'(0) = u'(0) + 2u(0) = C_2 + 2 = 3 => C_2 = 1.",
            "Substituting `y(x) = u(x) e^{2x}` collapses `(D - 2)^2 y = (x + 1)e^{2x}` into `u''(x) = x + 1`, giving `u(x) = x^3 / 6 + x^2 / 2 + C_2 x + C_1`. Enforcing `y(0) = 1` and `y'(0) = 3` yields `C_1 = 1, C_2 = 1`, so `y(x) = (1 + x + x^2 / 2 + x^3 / 6) e^{2x}`.",
        ),
        (
            "Compute the expected number of coupon draws needed to collect all N = 10 distinct coupons under uniform sampling with replacement.",
            "Once k distinct coupons have been seen, the waiting time T_k for the (k+1)-th new coupon follows a geometric distribution with success probability p_k = (N - k)/N, so E[T_k] = N / (N - k). By linearity of expectation, E[T] = N * H_N = 10 * (1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6 + 1/7 + 1/8 + 1/9 + 1/10). Common denominator LCM(1..10) = 2520: H_10 = (2520 + 1260 + 840 + 630 + 504 + 420 + 360 + 315 + 280 + 252) / 2520 = 7381 / 2520. Multiply by 10: 7381 / 252 ≈ 29.2897.",
            "By linearity of expectation over geometric waiting stages, `E[T] = 10 * H_10 = 10 * (7381 / 2520) = 7381 / 252 ≈ 29.2897` draws.",
        ),
        (
            "Prove Cayley's formula that there are n^{n-2} labeled spanning trees on n >= 2 vertices via Prufer sequences.",
            "Construct a bijection between labeled trees on {1, ..., n} and sequences in {1, ..., n}^{n-2}. At each step for n - 2 steps, pick the leaf with smallest label, record its unique neighbor, and delete the leaf. Conversely, given sequence a_1..a_{n-2}, vertex degrees satisfy deg(v) = 1 + count(v in a); iteratively connect the smallest vertex of degree 1 to a_i and decrement both degrees, finally joining the two remaining degree-1 vertices. Because every map step is invertible, the cardinality is n^{n-2}.",
            "Prufer encoding maps each labeled tree on `n` vertices bijectively to an `(n - 2)`-tuple over `{1, ..., n}` by repeatedly pruning the minimum-label leaf and recording its neighbor; reconstructing via degree tracking `deg(v) = 1 + mult(v)` establishes `|T_n| = n^{n-2}`.",
        ),
        (
            "Find all stationary points of f(x, y) = x^3 + y^3 - 3xy and classify each via the Hessian determinant.",
            "Compute gradient: f_x = 3x^2 - 3y = 0 => y = x^2; f_y = 3y^2 - 3x = 0 => x^4 - x = x(x^3 - 1) = 0. Over R, x = 0 => (0, 0) and x = 1 => (1, 1). Hessian H = [[6x, -3], [-3, 6y]] with det(H) = 36xy - 9. At (0, 0), det(H) = -9 < 0 (saddle point). At (1, 1), det(H) = 27 > 0 and f_xx = 6 > 0 (strict local minimum with f(1, 1) = -1).",
            "The real stationary points are `(0, 0)` (saddle point, `det H = -9 < 0`) and `(1, 1)` (strict local minimum with `f(1, 1) = -1`, `det H = 27 > 0, f_xx = 6 > 0`).",
        ),
        (
            "Derive the stationary distribution of a 3-state birth-death Markov chain on {0, 1, 2} with P(0->1)=1/2, P(1->0)=1/3, P(1->2)=1/3, P(2->1)=1/4 (self-loops otherwise).",
            "Reversible birth-death chains obey detailed balance pi_i P_{i,i+1} = pi_{i+1} P_{i+1,i}. Thus pi_1 = pi_0 * (1/2) / (1/3) = (3/2) pi_0, and pi_2 = pi_1 * (1/3) / (1/4) = (4/3) pi_1 = 2 pi_0. Normalizing pi_0 * (1 + 3/2 + 2) = (9/2) pi_0 = 1 gives pi_0 = 2/9, pi_1 = 3/9 = 1/3, pi_2 = 4/9.",
            "By detailed balance, `pi_1 = (3/2) pi_0` and `pi_2 = 2 pi_0`. Normalizing `pi_0 + pi_1 + pi_2 = 1` gives `pi = (2/9, 1/3, 4/9)`.",
        ),
        (
            "Evaluate the contour/real integral I = integral_0^{infinity} cos(a x) / (x^2 + b^2) dx for a >= 0, b > 0.",
            "By evenness, I = (1/2) Re integral_{-infinity}^{infinity} e^{i a z} / (z^2 + b^2) dz. Close in the upper half-plane (Jordan's lemma applies since a >= 0 and e^{i a z} decays for Im z > 0). The sole pole inside the upper contour is z = i b (simple pole) with residue e^{i a (i b)} / (2 i b) = e^{-a b} / (2 i b). Multiplying by 2 pi i * (1/2) yields (pi / (2 b)) e^{-a b}.",
            "Closing the contour of `e^{i a z} / (z^2 + b^2)` in the upper half-plane picks up the simple pole at `z = i b` with residue `e^{-a b} / (2 i b)`, yielding `I = (pi / (2 b)) e^{-a b}`.",
        ),
        (
            "Design an O(N log N) convex-hull algorithm (Monotone Chain) and explain collinear boundary point handling.",
            "Sort points lexicographically by (x, y) in O(N log N) and deduplicate identical coordinates. Build the lower hull left-to-right, popping the last point while cross(H[-2], H[-1], p) <= 0 (use `< 0` if keeping interior collinear boundary points, `<= 0` for strict extreme vertices). Symmetrically build the upper hull right-to-left and concatenate without duplicating the two endpoints.",
            "Andrew's Monotone Chain sorts points in `O(N log N)` and runs two linear stack scans (`O(N)`), popping whenever `cross(o, a, b) <= 0` for strict extreme vertices (or `< 0` to retain collinear edge points).",
        ),
        (
            "Prove the Sherman-Morrison rank-1 inverse update formula (A + u v^T)^{-1} = A^{-1} - (A^{-1} u v^T A^{-1}) / (1 + v^T A^{-1} u).",
            "Multiply (A + u v^T) on the right by the candidate expression: (A + u v^T)[A^{-1} - A^{-1} u v^T A^{-1} / (1 + s)] where s = v^T A^{-1} u. Expanding gives I - u v^T A^{-1}/(1+s) + u v^T A^{-1} - u (v^T A^{-1} u) v^T A^{-1}/(1+s) = I + u v^T A^{-1} [1 - 1/(1+s) - s/(1+s)] = I, valid whenever 1 + v^T A^{-1} u != 0.",
            "Direct multiplication shows the cross terms cancel because `1 - (1 + s)/(1 + s) = 0` for `s = v^T A^{-1} u != -1`, confirming exact inversion in `O(n^2)` once `A^{-1}` is known.",
        ),
        (
            "Compute the number of surjections from a 7-element set onto a 4-element set using Inclusion-Exclusion.",
            "Surjections(m, k) = sum_{j=0}^k (-1)^j * C(k, j) * (k - j)^m. For m = 7, k = 4: C(4,0)*4^7 - C(4,1)*3^7 + C(4,2)*2^7 - C(4,3)*1^7 + 0 = 1*16384 - 4*2187 + 6*128 - 4*1 = 16384 - 8748 + 768 - 4 = 8400.",
            "By Inclusion-Exclusion, `4! * S(7, 4) = 4^7 - 4 * 3^7 + 6 * 2^7 - 4 * 1^7 = 16384 - 8748 + 768 - 4 = 8400`.",
        ),
        (
            "Prove that in any simple finite graph G, the number of vertices of odd degree is even, and compute max edges in a bipartite graph on n = 13 vertices.",
            "By the Handshaking Lemma, sum_{v in V} deg(v) = 2|E| is even. Partitioning V into V_even and V_odd, sum_{v in V_odd} deg(v) = 2|E| - sum_{v in V_even} deg(v) is even; a sum of odd integers is even iff the number of terms |V_odd| is even. For a bipartite graph K_{a, 13-a}, |E| = a(13 - a) is maximized at a = 6, b = 7, giving 6 * 7 = 42 edges.",
            "Summing vertex degrees yields `2|E|`, forcing an even count of odd-degree vertices; a 13-vertex bipartite graph maximizes edges at `K_{6,7}` with `6 * 7 = 42` edges.",
        ),
        (
            "Derive the variance of the Hypergeometric distribution Hypergeom(N, K, n) via indicator variables.",
            "Let X = sum_{i=1}^n I_i where I_i indicates the i-th draw without replacement is a success. E[I_i] = p = K/N, Var(I_i) = p(1 - p). For i != j, E[I_i I_j] = (K/N)*((K - 1)/(N - 1)), so Cov(I_i, I_j) = p*(K - 1)/(N - 1) - p^2 = -p(1 - p)/(N - 1). Summing n variances and n(n - 1) covariances gives Var(X) = n p(1 - p) * [1 - (n - 1)/(N - 1)] = n (K/N)((N - K)/N)((N - n)/(N - 1)).",
            "Combining `n` indicator variances `p(1 - p)` with `n(n - 1)` pairwise negative covariances `-p(1 - p)/(N - 1)` yields the finite-population correction `Var(X) = n * (K/N) * ((N - K)/N) * ((N - n)/(N - 1))`.",
        ),
        (
            "Explain Karatsuba's polynomial multiplication reduction from 4 to 3 recursive sub-products and derive its exponent log_2(3).",
            "Split degree-n polynomials A(x) = A_1 x^m + A_0 and B(x) = B_1 x^m + B_0 with m = n/2. Compute P_0 = A_0 B_0, P_2 = A_1 B_1, and P_1 = (A_0 + A_1)(B_0 + B_1). The middle coefficient block is A_0 B_1 + A_1 B_0 = P_1 - P_2 - P_0, trading one O(m^2) multiplication for O(m) additions. By the Master Theorem on T(n) = 3 T(n/2) + O(n), T(n) = Theta(n^{log_2 3}) ≈ Theta(n^{1.585}).",
            "Recovering the cross term via `(A_0 + A_1)(B_0 + B_1) - A_1 B_1 - A_0 B_0` yields `T(n) = 3 T(n/2) + O(n)`, solving to `Theta(n^{log_2 3}) ≈ Theta(n^{1.585})`.",
        ),
        (
            "Prove the Cauchy-Schwarz inequality |<u, v>|^2 <= ||u||^2 ||v||^2 in any complex inner-product space and characterize equality.",
            "If v = 0 both sides vanish. Otherwise set w = u - (<u, v> / ||v||^2) v (assuming linearity in the first argument). Observe <w, v> = <u, v> - (<u, v>/||v||^2)<v, v> = 0. By Pythagoras, ||u||^2 = ||w||^2 + ||(<u, v>/||v||^2)v||^2 = ||w||^2 + |<u, v>|^2 / ||v||^2 >= |<u, v>|^2 / ||v||^2, with equality iff ||w|| = 0, i.e., u and v are linearly dependent.",
            "Orthogonal projection `w = u - (<u, v>/||v||^2) v` satisfies `||u||^2 = ||w||^2 + |<u, v>|^2 / ||v||^2`, proving `|<u, v>|^2 <= ||u||^2 ||v||^2` with equality iff `u` and `v` are collinear.",
        ),
    ];

    let stem_topics: [(&str, &str, &str); 16] = [
        (
            "Explain how Maxwell's displacement current term fixes charge conservation in Ampere's law and predicts electromagnetic waves in vacuum.",
            "Taking the divergence of curl B = mu_0 J gives 0 = mu_0 div J, which contradicts the continuity equation div J = -d(rho)/dt during capacitor charging. Substituting rho = eps_0 div E yields div(J + eps_0 dE/dt) = 0, motivating curl B = mu_0 J + mu_0 eps_0 dE/dt. In source-free vacuum (rho = 0, J = 0), curl(curl E) = grad(div E) - laplacian(E) = -d(curl B)/dt = -mu_0 eps_0 d^2E/dt^2, giving the 3D wave equation with speed c = 1/sqrt(mu_0 eps_0).",
            "Maxwell's `mu_0 * eps_0 * dE/dt` displacement current restores consistency with `div J + d(rho)/dt = 0`; taking the curl of Faraday's law in vacuum then yields `laplacian(E) = mu_0 eps_0 d^2E/dt^2` propagating at `c = 1 / sqrt(mu_0 eps_0)`.",
        ),
        (
            "Compare the CNO cycle and proton-proton chain in main-sequence stars, explaining the core-temperature crossover around 1.3 solar masses.",
            "Both fuse 4 ^1H into ^4He + 2 e^+ + 2 nu_e (~26.7 MeV), but pp starts via weak-interaction p + p -> ^2H + e^+ + nu_e with mild Gamow temperature sensitivity (~T^4 at 15 MK), whereas CNO uses ^12C/^14N/^16O catalysts whose highest Coulomb barrier (^14N + p -> ^15O + gamma) scales steeply as ~T^{16..18}. Around T_c ≈ 17-18 MK (stellar mass ~1.3 M_sun), CNO luminosity overtakes pp and drives a convective core due to extreme central energy concentration.",
            "The `pp` chain (~`T^4`) dominates solar-mass cores (`15 MK`), whereas the steeper `^14N(p, gamma)^15O` Coulomb barrier gives the `CNO` cycle `~T^{17}` scaling, overtaking `pp` above `~1.3 M_sun` and inducing core convection.",
        ),
        (
            "Describe the molecular mechanism of eukaryotic pre-mRNA splicing by the spliceosome via two transesterification reactions.",
            "U1 snRNP recognizes the 5' GU splice site while U2 binds the branch-point adenosine (A) upstream of the polypyrimidine tract and 3' AG site; U4/U6.U5 tri-snRNP assembly and U1/U4 release activate the catalytic RNA core (U2/U6). First transesterification: the 2'-OH of the branch-point adenosine attacks the 5' splice-site phosphodiester bond, freeing the 5' exon's 3'-OH and forming an intron lariat. Second transesterification: that 3'-OH attacks the 3' splice site, ligating the exons and releasing the lariat without net ATP hydrolysis for bond exchange (ATP drives RNA helicase rearrangements).",
            "Spliceosomal catalysis proceeds via two `SN2` in-line RNA transesterifications inside the `U2/U6` active site: branch-point `2'-OH` nucleophilic attack at the `5' GU` junction forms a `2'-5'` lariat, followed by `5'-exon 3'-OH` attack at the `3' AG` junction to ligate the exons.",
        ),
        (
            "Explain the MESI cache-coherence state machine on multi-core processors and why the Exclusive (E) state reduces interconnect traffic.",
            "MESI tracks each 64-byte cache line in Modified (dirty, sole copy), Exclusive (clean, sole copy), Shared (clean, potentially replicated), or Invalid. Without E (i.e., MSI), a core reading a private variable and immediately incrementing it must issue a BusRd (-> S) followed by an invalidation broadcast BusUpgr (-> M) even when no other core holds the line! With E, if no peer snoops hit on BusRd, the line enters E and silently upgrades E -> M on write with zero bus traffic.",
            "`Exclusive (E)` distinguishes an unshared clean cache line from `Shared (S)`, allowing silent `E -> M` transitions on subsequent writes to thread-local data without broadcasting bus invalidations.",
        ),
        (
            "Analyze the Le Chatelier and thermodynamic response of the Haber-Bosch equilibrium N2(g) + 3 H2(g) <-> 2 NH3(g) (Delta H = -92 kJ/mol) to temperature and pressure.",
            "Four moles of gas yield two moles (Delta n_gas = -2 < 0) exothermically (Delta H < 0, Delta S < 0). High pressure increases reaction quotient denominator more than numerator, raising equilibrium NH3 mole fraction, while high temperature decreases K_p via van 't Hoff d(ln K)/dT = Delta H / (R T^2) < 0. Industrially, 400-500 C is chosen not for equilibrium yield—which favors low T—but because N≡N triple-bond dissociation over promoted Fe catalysts is kinetically frozen at room temperature, compensated by 150-250 bar pressure and continuous NH3 condensation.",
            "Thermodynamics favors low temperature (`Delta H = -92 kJ/mol`) and high pressure (`4 -> 2` gas moles), whereas `N≡N` activation kinetics requires `400–500 C` over promoted iron catalysts, balanced industrially by `150–250 bar` pressure and condenser recycling.",
        ),
        (
            "Explain Raft leader election safety and why the Up-to-Date log rule prevents an elected leader from overwriting committed entries.",
            "Raft avoids transferring missing committed entries to a new leader by restricting votes: a voter grants RequestVote only if the candidate's last log entry has a strictly higher term, or equal term and >= log length. Since every committed entry was replicated to a majority M_1 in term T, and any future leader must win votes from a majority M_2, pigeonhole intersection M_1 cap M_2 != empty contains at least one voter holding that entry, blocking any candidate lacking it.",
            "Majority quorum intersection between the commit quorum `M_1` and election quorum `M_2` guarantees at least one overlapping voter rejects any candidate whose `(lastLogTerm, lastLogIndex)` lags behind a committed entry.",
        ),
        (
            "Compare SN1 and SN2 nucleophilic substitution kinetics, stereochemistry, and solvent polarity effects in organic chemistry.",
            "SN2 is concerted bimolecular (rate = k[R-LG][Nu]), proceeding via backside attack through a pentacoordinate transition state with complete Walden inversion, favored by unhindered primary/methyl substrates and polar aprotic solvents (DMSO, DMF) that leave anionic nucleophiles unencumbered by H-bond cages. SN1 is stepwise unimolecular (rate = k[R-LG]), forming a planar sp^2 carbocation intermediate stabilized by tertiary/allylic/benzylic substitution and polar protic solvents, yielding racemization plus partial ion-pair inversion.",
            "`SN2` exhibits second-order kinetics, concerted backside Walden inversion, and polar-aprotic acceleration on primary substrates; `SN1` exhibits first-order carbocation-limited kinetics, racemization, and polar-protic stabilization on tertiary substrates.",
        ),
        (
            "Explain mid-ocean ridge seafloor spreading, magnetic stripe reversals, and subduction-driven slab pull in plate tectonics.",
            "Decompression melting of upwelling asthenospheric peridotite at divergent ridges produces basaltic crust; as magma cools below the Curie temperature (~580 C for magnetite), thermoremanent magnetization locks in Earth's ambient geomagnetic polarity, recording symmetric normal/reversed chron stripes on both flanks. As lithosphere conducts heat away over tens of millions of years, it thickens and becomes denser than underlying asthenosphere, making negative buoyancy at convergent subduction zones (slab pull) the primary tectonic driving force over ridge push.",
            "Symmetric geomagnetic polarity chrons locked below magnetite's Curie point record oceanic crust creation at ridges, while thermal cooling densifies aging lithosphere so negative-buoyancy `slab pull` at subduction trenches dominates plate motion.",
        ),
        (
            "Explain SSA (Static Single Assignment) form, dominance frontiers, and minimal phi-node insertion in optimizing compilers.",
            "SSA assigns each variable version exactly once so def-use chains become explicit pointers. A join block Y needs a phi function for variable x iff two distinct definitions reach Y along converging paths—formally captured by the iterated dominance frontier DF^+(Defs(x)), where Y in DF(X) means X dominates a predecessor of Y without strictly dominating Y. Cytron's worklist algorithm computes dominator trees and DF sets in near-linear time before Sparse Conditional Constant Propagation and GVN.",
            "Placing `phi` nodes along the iterated dominance frontier `DF^+(Defs(x))` yields minimal SSA form, turning reaching-definition dataflow graphs into direct `O(1)` def-use edges for SCCP and dead-code elimination.",
        ),
        (
            "Explain the impossible trinity (Mundell-Fleming trilemma) in international macroeconomics with historical regime examples.",
            "Uncovered interest parity under free capital mobility ties domestic interest rates i to foreign rates i* plus expected depreciation. If a central bank also pegs a fixed exchange rate (expected depreciation = 0), then i must equal i*, forfeiting independent monetary policy to stabilize domestic output/inflation. Bretton Woods maintained fixed pegs + autonomous policy via capital controls; the Eurozone chose fixed rates + free capital (shared ECB policy); floating inflation-targeters (US, UK, Japan) keep free capital + monetary autonomy while letting FX float.",
            "An open economy can sustain at most two of `{fixed exchange rate, free capital mobility, independent monetary policy}` because arbitrage across open capital markets forces domestic rates to track the anchor currency under a peg.",
        ),
        (
            "Describe action-potential propagation and saltatory conduction along myelinated vertebrate axons.",
            "Depolarization past threshold (~-55 mV) triggers regenerative voltage-gated Na_v channel opening (Na^+ influx), followed by fast Na_v inactivation and delayed rectifier K_v opening (K^+ efflux) restoring the resting potential (~-70 mV). Myelin sheaths wrapped by Schwann cells or oligodendrocytes drastically lower membrane capacitance C_m and raise transverse resistance R_m, increasing the electrotonic length constant lambda = sqrt(r_m / r_i) so passive current spreads rapidly between dense Na_v clusters at Nodes of Ranvier.",
            "Myelination slashes membrane capacitance `C_m` and raises transverse resistance `R_m`, lengthening the space constant `lambda` so depolarization leaps electrotonically between `Na_v`-rich Nodes of Ranvier (`saltatory conduction`).",
        ),
        (
            "Explain Grimm's Law and Verner's Law in Indo-European historical phonology.",
            "Grimm's First Germanic Sound Shift systematically rotated Proto-Indo-European stops: voiceless *p, *t, *k -> voiceless fricatives *f, *th, *h (pater -> father); voiced *b, *d, *g -> voiceless *p, *t, *k (decem -> ten); voiced aspirates *bh, *dh, *gh -> voiced stops/fricatives *b, *d, *g. Apparent exceptions (*pater -> PGmc *fader with voiced *d rather than *th) were solved by Karl Verner (1875): medial voiceless fricatives voiced whenever the preceding PIE syllable did NOT carry the mobile pitch accent.",
            "Grimm's Law rotates PIE `{voiceless -> fricative, voiced -> voiceless, aspirate -> voiced}`, while Verner's Law explains medial voicing (`*t -> *d` in `*fader`) as conditioned by the absence of PIE accent on the immediately preceding syllable.",
        ),
        (
            "Explain elliptic-curve scalar multiplication over F_p, point doubling formulas, and why Montgomery ladders resist timing/power side channels.",
            "On short Weierstrass y^2 = x^3 + a x + b (mod p), chord-and-tangent addition branches differently for P + Q (slope (y_2 - y_1)/(x_2 - x_1)), P + P (tangent (3x_1^2 + a)/(2y_1)), and identity O. Naive double-and-add leaks secret scalar bits because additions execute only on '1' bits. Montgomery curves B y^2 = x^3 + A x^2 + x update (R_0, R_1) = (kP, (k+1)P) using identical x-only differential addition + doubling per bit, performing only a constant-time register conditional swap.",
            "Standard double-and-add leaks scalar bits through data-dependent branches, whereas the `x`-only Montgomery ladder executes one differential add and one double on every bit `(R_0, R_1) = (mP, (m+1)P)` using branchless conditional swaps.",
        ),
        (
            "Explain virtual memory 4-level x86-64 page walks, TLB shootdowns, and why 2 MiB transparent huge pages reduce translation overhead.",
            "A 48-bit x86-64 canonical virtual address splits into 9-bit indices across PML4, PDPT, PD, and PT plus a 12-bit 4 KiB offset, requiring up to 4 memory accesses on a TLB miss (up to 24 in nested guest/host virtualization). Mapping 32 GiB of model weights with 4 KiB pages spans 8,388,608 PTEs, thrashing ~1,500-entry L2 STLB. Collapsing the final PT level via 2 MiB huge pages (PS=1 in PD) shrinks TLB footprint 512x (16,384 entries) and cuts page-walk depth from 4 to 3 levels.",
            "Promoting `4 KiB` pages to `2 MiB` huge pages terminates the `x86-64` walk at the Page Directory (`3` levels instead of `4`) and expands each STLB entry's coverage `512x`, slashing page-walk stall cycles on multi-gigabyte tensors.",
        ),
        (
            "Explain Fourier transform convolution theorem, spectral leakage, and Hann windowing in discrete-time signal processing.",
            "For N-point DFT, circular convolution in time equals pointwise product X[k] H[k] in frequency; zero-padding both signals to >= L_x + L_h - 1 recovers exact linear convolution in O(N log N). Truncating a non-periodic sinusoid to N samples multiplies by a rectangular window whose sinc-like Dirichlet kernel (-13 dB first sidelobe) smears energy across all bins. Applying a raised-cosine Hann window w[n] = 0.5*(1 - cos(2 pi n / (N - 1))) widens the main lobe to 4 bins while suppressing sidelobes below -31.5 dB with 18 dB/octave roll-off.",
            "Zero-padded FFT computes linear convolution in `O(N log N)`, while Hann windowing trades a `2x` wider main lobe for `-31.5 dB` sidelobe suppression and rapid `18 dB/octave` spectral leakage decay.",
        ),
        (
            "Explain CRISPR-Cas9 PAM recognition, R-loop directional strand invasion, and HNH vs RuvC nuclease cleavage.",
            "SpCas9 loaded with sgRNA scans duplex DNA via 3D diffusion strictly for NGG PAM motifs on the non-target strand before attempting unwinding; PAM binding bends the duplex and initiates directional seed-region (bases 1-10 proximal to PAM) R-loop zipping. Only complete base-pairing propagation past base ~16 triggers conformational docking of the HNH domain to cleave the target (complementary) strand 3 bp upstream of PAM while allosterically activating RuvC to cleave the displaced non-target strand, creating a blunt double-strand break.",
            "`SpCas9` interrogates `5'-NGG-3'` PAM sites first, nucleating unidirectional seed-to-distal `R-loop` zipping that allosterically unlocks concerted `HNH` (target strand) and `RuvC` (non-target strand) cleavage `3 bp` upstream of the PAM.",
        ),
    ];

    let tool_targets: [(&str, &str, i32, i32, &str); 16] = [
        ("crates/airig-gguf/src/gguf.rs", "GgufModelSet", 1, 55, "GGUF v3 multi-shard mmap reader and metadata lookup."),
        ("crates/airig-gguf/src/writer.rs", "write_gguf_shards_streaming", 1, 60, "Streaming aligned GGUF v3 shard writer with zero full-file buffering."),
        ("crates/airig-grammar/src/dfa.rs", "SchemaDfa", 1, 55, "Byte-level JSON Schema to deterministic finite automaton compiler."),
        ("crates/airig-scheduler/src/radix_kv.rs", "SwarmStatePool", 1, 60, "Copy-on-Write refcounted paged FP8 KV session manager."),
        ("crates/airig-scheduler/src/batch.rs", "CoalescingBatcher", 1, 50, "Arrival-window request coalescer for batched prefill and decode."),
        ("crates/airig-router/src/server.rs", "TelemetrySnapshot", 1, 60, "Lock-free status snapshot served independently of the GPU owner thread."),
        ("crates/airig-router/src/config.rs", "GatewayConfig", 1, 55, "TOML node and hot-swappable model registry loader."),
        ("crates/airig-cpu/src/pool.rs", "PinnedPool", 1, 60, "Zen 4 physical-core pinned worker pool with spin-barrier dispatch."),
        ("crates/airig-cpu/src/ple.rs", "PleGatherer", 1, 60, "Seqlock-cached per-layer embedding and MXFP8 Engram n-gram gatherer."),
        ("crates/airig-models/src/common.rs", "ScreenedLmHead", 1, 60, "2-bit Lloyd-Max WMMA vocabulary screening with Top-512 exact rescoring."),
        ("crates/airig-models/src/lora.rs", "GpuLoraRegistry", 1, 55, "Low-rank GPU adapter upload and fused GEMM accumulation."),
        ("crates/airig-hip/src/runtime.rs", "PinnedHostBuffer", 1, 60, "Driver-owned ROCm GTT pinned memory wrapper."),
        ("crates/airig-hip/src/ops.rs", "HipKernels", 1, 60, "gfx1201 HSACO kernel function table and typed launch wrappers."),
        ("bins/airig/src/serve_cmd.rs", "run_serve", 1, 55, "Local HTTP/SSE inference gateway CLI entrypoint."),
        ("docs/HOW_IT_WORKS.md", "Prefill", 1, 60, "End-to-end prefill, speculative verification, and CoW fork pipeline."),
        ("docs/OPERATIONS_AND_TUNING.md", "AREX", 1, 60, "Linux kernel, TTM, IRQ, and AREX rank calibration procedures."),
    ];

    let mut seqs = Vec::with_capacity(n_seqs);
    for seq_idx in 0..n_seqs {
        let batch_slot = seq_idx % 8;
        let item_idx = ((seq_idx / 8) * 2 + (batch_slot % 2)) % 16;

        let mut doc = match batch_slot / 2 {
            // Stratum 0: Systems & Polyglot Code (2 per 8-seq batch)
            0 => {
                let (ref rel, ref excerpt) = code_snippets[item_idx];
                let (fu_q, fu_thk, fu_ans) = polyglot_followups[item_idx % polyglot_followups.len()];
                let u1 = format!(
                    "Review this excerpt from `{rel}`, summarize its core invariants and data layout, and highlight any subtle bounds or performance considerations:\n```\n{excerpt}\n```"
                );
                let t1 = format!(
                    "Let's inspect the types, memory ownership, and invariants in `{rel}`. We should verify alignment, lifetime/borrowing boundaries, error propagation without panics, and cache-friendly contiguous storage."
                );
                let a1 = format!(
                    "`{rel}` enforces deterministic layout, explicit error propagation, and zero-copy or cache-aligned buffer access so hot paths stay allocation-free and thread-safe."
                );
                build_multi_turn_dsv41_doc(
                    "You are a principal systems and polyglot software engineer. Reason carefully and give exact, production-grade code.",
                    &[(&u1, &t1, &a1), (fu_q, fu_thk, fu_ans)],
                    false,
                    75,
                )
            }
            // Stratum 1: Multi-Step `<think>` Math & Algorithms (2 per 8-seq batch)
            1 => {
                let (q1, t1, a1) = math_topics[item_idx];
                let (q2, t2, a2) = math_topics[(item_idx + 5) % 16];
                let (q3, t3, a3) = math_topics[(item_idx + 11) % 16];
                build_multi_turn_dsv41_doc(
                    "You are a rigorous mathematician and theoretical computer scientist. Derive every step cleanly from first principles.",
                    &[(q1, t1, a1), (q2, t2, a2), (q3, t3, a3)],
                    false,
                    80,
                )
            }
            // Stratum 2: General Non-Coding STEM & World Knowledge (2 per 8-seq batch)
            2 => {
                let (q1, t1, a1) = stem_topics[item_idx];
                let (q2, t2, a2) = stem_topics[(item_idx + 7) % 16];
                let (q3, t3, a3) = stem_topics[(item_idx + 13) % 16];
                build_multi_turn_dsv41_doc(
                    "You are an encyclopedic scientific and scholarly assistant. Explain underlying mechanisms accurately and clearly.",
                    &[(q1, t1, a1), (q2, t2, a2), (q3, t3, a3)],
                    false,
                    70,
                )
            }
            // Stratum 3: `｜DSML｜` Multi-Turn Agentic Tool Trajectories (2 per 8-seq batch)
            _ => {
                let (path, sym, s_line, e_line, summary) = tool_targets[item_idx];
                let (_, ref excerpt) = code_snippets[item_idx];
                let snippet_short: String = excerpt.lines().take(32).collect::<Vec<_>>().join("\n");
                let opts = Dsv41PromptOptions {
                    tools: dsv41_sample_tools(),
                    enable_thinking: true,
                    reasoning_budget: 65,
                    drop_thinking: false,
                };
                let msgs = vec![
                    json!({
                        "role": "system",
                        "content": "You are an autonomous software engineering agent. Inspect files via tools before answering and verify changes cleanly."
                    }),
                    json!({
                        "role": "user",
                        "content": format!("Locate `{sym}` inside `{path}`, read lines {s_line}..{e_line}, and explain its responsibility and verification check.")
                    }),
                    json!({
                        "role": "assistant",
                        "reasoning_content": format!("First search `{path}` or read lines {s_line}..{e_line} directly with `read_file` to inspect `{sym}` without guessing."),
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json!({
                                    "path": path,
                                    "start_line": s_line,
                                    "end_line": e_line
                                }).to_string()
                            }
                        }]
                    }),
                    json!({
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": snippet_short
                    }),
                ];
                let pfx = format_dsv41_prompt(&msgs, &opts, true);
                let mut s = pfx;
                s.push_str(&format!(
                    "We inspected lines {s_line}..{e_line} of `{path}`. `{sym}` handles: {summary} Next let's invoke `run_check` to compile-verify the crate with zero warnings.\n</think>\n\
                     <｜DSML｜function_calls>\n<｜DSML｜invoke name=\"run_check\">\n<｜DSML｜parameter name=\"command\" string=\"true\">cargo check --workspace</｜DSML｜parameter>\n<｜DSML｜parameter name=\"timeout_sec\" string=\"false\">60</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>{DSV41_EOS}\
                     <｜User｜><tool_result>Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.42s (0 warnings)</tool_result><｜Assistant｜><think>Workspace check succeeded cleanly with zero warnings; summarize findings concisely.\n</think>\n\
                     `{sym}` in `{path}` implements: {summary} Workspace compilation check passed with 0 warnings.{DSV41_EOS}"
                ));
                s
            }
        };

        // Pad deterministically with an additional domain turn if needed to reach `seq_len` tokens.
        let mut ids = tok.encode(&doc, true);
        let mut pad_round = 0usize;
        while ids.len() < seq_len {
            let (pq, pt, pa) = stem_topics[(item_idx + pad_round * 3) % 16];
            doc.push_str("<｜User｜>");
            doc.push_str(pq);
            doc.push_str("<｜Assistant｜><think>");
            doc.push_str(pt);
            doc.push_str("\n</think>\n");
            doc.push_str(pa);
            doc.push_str(DSV41_EOS);
            ids = tok.encode(&doc, true);
            pad_round += 1;
        }
        ids.truncate(seq_len);
        seqs.push(ids);
    }
    Ok(seqs)
}

struct OnPolicyRolloutSpec {
    system: &'static str,
    user1: String,
    user2: String,
    tool_result_turn2: Option<String>,
    with_tools: bool,
    enable_thinking: bool,
    reasoning_budget: u32,
}

/// Build `n_seqs` (`default 64`) stratified on-policy rollout specifications with strictly `0%`
/// overlap with `eval.rs`, `deepseek41_fidelity.rs`, `deepseek41_smoke.rs`, and `airig-ctl bench`.
/// Every 8-sequence batch covers:
///   0: Systems Rust `<think>` (`budget=65`)
///   1: Low-Level Parsers / Codecs / Protocols `<think>` (`budget=50`)
///   2: Polyglot Systems & Async Engineering `<think>` (`budget=50`)
///   3: Math, Combinatorics & Bit-Manipulation `<think>` (`budget=75`)
///   4: `｜DSML｜` Multi-Turn Tool-Calling `<think>` (`budget=50`, `with_tools=true`)
///   5: Effort-Aware Terse `<think>` (`budget=15`, `minimal` effort phase-transition focus)
///   6: Direct Non-`<think>` Code & Structured Output (`enable_thinking=false`)
///   7: Computer Architecture, Hardware & Scientific Mechanisms `<think>` (`budget=65`)
fn build_on_policy_rollout_specs(repo_root: &Path, n_seqs: usize) -> Vec<OnPolicyRolloutSpec> {
    let rust_systems: [(&str, &str); 8] = [
        (
            "Implement a safe Rust `ArenaSlab<T>` fixed-capacity freelist slab allocator with `insert(&mut self, val: T) -> Option<u32>`, `get(&self, key: u32) -> Option<&T>`, and `remove(&mut self, key: u32) -> Option<T>` using generation counters to prevent ABA stale-handle aliasing.",
            "Add an `iter(&self)` method yielding `(u32, &T)` for occupied generation-tagged slots in `O(cap)` without heap allocation.",
        ),
        (
            "Implement a safe Rust `RobinHoodMap<u64, u64>` open-addressing hash table with power-of-two capacity, backward-shift deletion (no tombstones), and probe-distance tracking.",
            "Write a deterministic property test verifying `insert`, `get`, and backward-shift `remove` across 64 colliding keys.",
        ),
        (
            "Implement a safe Rust `SeqlockCell<T: Copy>` using an `AtomicUsize` odd/even sequence counter and `UnsafeCell<T>` (or safe `[AtomicU64; N]` words) with optimistic `read(&self) -> T` retry and single-writer `write(&self, val: T)`.",
            "Explain the exact `Ordering::Acquire` / `Ordering::Release` fence requirements that prevent reader load tearing on weakly-ordered architectures.",
        ),
        (
            "Implement a safe Rust `HierarchicalTimerWheel` with 4 levels of 64-slot bitmasked wheels (`u64::trailing_zeros`), `schedule(deadline: u64, id: u32)`, and `advance(now: u64) -> Vec<u32>`.",
            "Analyze the `O(1)` amortized cascade cost when advancing across a 64-tick wheel boundary.",
        ),
        (
            "Implement a safe Rust `RoaringRunContainer` supporting sorted `[start, len]` `u16` interval runs with binary-search `contains(x: u16) -> bool` and coalescing `insert(x: u16)`.",
            "Add `cardinality(&self) -> u32` and `intersect(&self, other: &Self) -> Self` in `O(R_1 + R_2)` two-pointer time.",
        ),
        (
            "Implement a safe Rust `BPlusLeaf<K: Ord + Copy, V: Copy, const B: usize>` fixed-array sorted leaf node supporting `search(&self, k: &K) -> Option<V>`, `insert(&mut self, k: K, v: V)`, and `split(&mut self) -> (K, Self)` when full.",
            "Verify the split pivot invariant `left.max_key() < pivot <= right.min_key()` on even and odd `B`.",
        ),
        (
            "Implement a safe Rust `CountMinSketch` with 4 pairwise-independent 64-bit multiply-shift hash rows, saturating `u32` counters, `add(&mut self, item: u64, count: u32)`, and `estimate(&self, item: u64) -> u32`.",
            "Derive the `(epsilon, delta)` overestimation error bound as a function of width `W` and depth `D = 4`.",
        ),
        (
            "Implement a safe Rust `BuddyAllocator` managing power-of-two blocks inside a `[0 .. 1 << MAX_ORDER)` address range using per-order bitmaps/freelists, `alloc(order: usize) -> Option<usize>`, and recursive coalescing `free(offset: usize, order: usize)`.",
            "Show how `buddy = offset ^ (1 << order)` maintains alignment invariants during multi-level coalescing.",
        ),
    ];

    let parsers_codecs: [(&str, &str); 8] = [
        (
            "Implement a streaming Rust HTTP/1.1 chunked transfer-encoding state-machine parser `ChunkedDecoder::feed(&mut self, src: &[u8], out: &mut Vec<u8>) -> Result<bool, &'static str>` handling split hex sizes, chunk extensions (`;ext=val`), CRLF validation, and terminal `0\\r\\n\\r\\n`.",
            "Handle overflow protection when malicious hex chunk headers exceed `usize::MAX / 16`.",
        ),
        (
            "Implement signed 64-bit ZigZag + Protobuf base-128 varint `encode_sint64(v: i64, out: &mut [u8; 10]) -> usize` and `decode_sint64(buf: &[u8]) -> Option<(i64, usize)>` in branch-minimal safe Rust.",
            "Verify roundtrip boundary values `0`, `-1`, `1`, `i64::MIN`, and `i64::MAX`.",
        ),
        (
            "Implement a zero-copy Rust `PcapNgSectionIter<'a>` binary framing parser reading little-endian `(block_type: u32, total_len: u32, body, trailing_len: u32)` blocks with 4-byte padding alignment and strict corrupted-length rejection.",
            "Ensure `total_len < 12`, unaligned `total_len % 4 != 0`, and mismatched trailing block length return `Err` without panicking.",
        ),
        (
            "Implement RFC 4648 URL-safe Base64 (`-` and `_`, optional no-pad) `encode_b64url(input: &[u8]) -> String` and `decode_b64url(s: &str) -> Result<Vec<u8>, &'static str>` rejecting non-canonical trailing bits in 2- and 3-char final quanta.",
            "Explain why rejecting non-zero unused pad bits prevents malleable token encodings.",
        ),
        (
            "Implement Myers `O(N D)` shortest-edit-script diff distance `myers_edit_distance<T: Eq>(a: &[T], b: &[T], max_d: usize) -> Option<usize>` using a flat `2 * max_d + 1` diagonal frontier array.",
            "Trace the `k = -d ..= d` step-by-2 loop for `a = b\"ABCABBA\"` and `b = b\"CBABAC\"`.",
        ),
        (
            "Implement an Aho-Corasick trie builder `AhoAutomaton::build(patterns: &[&[u8]])` over byte alphabets (`[u32; 256]` transitions or compact sorted edges) with BFS failure links and output-link union.",
            "Show how `find_all(&self, haystack: &[u8]) -> Vec<(usize, usize)>` runs in linear `O(|haystack| + matches)` time.",
        ),
        (
            "Implement an RFC 6901 JSON Pointer evaluator `resolve_pointer<'a>(root: &'a serde_json::Value, ptr: &str) -> Option<&'a serde_json::Value>` supporting `~1` -> `/` and `~0` -> `~` unescaping and strict array index rules (no leading zeros except `\"0\"`).",
            "Explain why `~1` must be unescaped before `~0` so `~01` decodes to `~1` rather than `/`.",
        ),
        (
            "Implement Castagnoli CRC-32C (`poly = 0x82F63B78` reflected) with a `const fn` 256-entry lookup table `CRC32C_TABLE: [u32; 256]` and `pub fn crc32c(init: u32, data: &[u8]) -> u32`.",
            "Show how slice-by-4 table lookup increases ILP on superscalar cores.",
        ),
    ];

    let polyglot_specs: [(&str, &str); 8] = [
        (
            "Write a Python 3.12 `AsyncTokenBucket` rate limiter using `asyncio.Condition` and `time.monotonic()` supporting `acquire(tokens: float) -> None` with fair FIFO waiter wakeup and burst clamping.",
            "Add an `async with limiter.scoped(cost):` async context manager and cancellation safety if a waiter task is cancelled.",
        ),
        (
            "Write a C++20 header-only `SmallVec<T, N>` supporting inline `std::aligned_storage` / union placement-new up to `N` elements, exception-safe heap spill growth, move semantics, and `constexpr` element access.",
            "Verify strict-aliasing compliance via `std::launder` when reading inline elements.",
        ),
        (
            "Write a TypeScript deterministic LRU-TTL cache `TtlLruCache<K, V>` backed by `Map<K, Entry<V>>` + monotonic clock injection, `get`, `set`, lazy expiration, and `pruneExpired(nowMs: number): number`.",
            "Show how `Map` insertion-order re-insertion gives `O(1)` LRU promotion in V8 without wrapper node allocations.",
        ),
        (
            "Write a Python 3.12 zero-dependency `TarHeaderReader` parsing 512-byte POSIX `ustar` headers (`name`, `prefix`, octal `size`, `typeflag`, unsigned byte `chksum` verification with space-filled checksum field).",
            "Handle GNU base-256 high-bit size encoding when `size_field[0] & 0x80 != 0`.",
        ),
        (
            "Write a C++20 lock-free `MpscIntrusiveStack<Node>` using `std::atomic<Node*>` `compare_exchange_weak` for `push(Node*)` and single-consumer list-reversal `pop_all_fifo() -> Node*`.",
            "Explain why `pop_all_fifo` via `exchange(nullptr, std::memory_order_acquire)` avoids the ABA problem completely.",
        ),
        (
            "Write a TypeScript incremental Myers line-diff hunk formatter `buildUnifiedPatch(oldText: string, newText: string, contextLines: number): string` emitting standard `@@ -l,s +l,s @@` hunks.",
            "Handle files without trailing newlines (`\\ No newline at end of file`) cleanly.",
        ),
        (
            "Write a Python 3.12 SQLite varint & record-header decoder `decode_sqlite_record(payload: memoryview) -> tuple[object, ...]` supporting 9-byte big-endian SQLite varints (full 8 bits in byte 9) and serial types `0..9`, blobs, and UTF-8 strings.",
            "Highlight the difference between SQLite's big-endian 9th-byte varint and Protobuf's little-endian 10-byte varint.",
        ),
        (
            "Write a C++20 `BitStreamReader` over `std::span<const uint8_t>` supporting cross-byte MSB-first `peek_bits(unsigned n) -> uint64_t` (`0 <= n <= 56`) and `consume_bits(unsigned n)` using a 64-bit refill reservoir.",
            "Prove why `n <= 56` always fits after refilling whole bytes whenever `bit_count <= 56`.",
        ),
    ];

    let math_bit_specs: [(&str, &str); 8] = [
        (
            "Derive Gosper's hack `c = x & -x; r = x + c; next = (((r ^ x) >> 2) / c) | r` for advancing to the next lexicographically larger `n`-bit integer with the exact same popcount `k`, and trace `x = 0b001110`.",
            "Show how to replace the integer division `/ c` with `>> c.trailing_zeros()` (`tzcnt`) in 1 cycle on x86-64.",
        ),
        (
            "Prove that the Vandermonde determinant `det([x_i^{j-1}]_{1<=i,j<=n})` equals `prod_{1 <= i < j <= n} (x_j - x_i)` and evaluate it for `x = [1, 2, 4, 7]`.",
            "Explain why polynomial interpolation on `n` distinct nodes has a unique degree `< n` solution.",
        ),
        (
            "Derive Barrett modular reduction for computing `a mod m` (`0 <= a < m^2`) using precomputed `mu = floor(2^{2k} / m)` with at most 2 conditional subtractions of `m`.",
            "Verify the tight error bound `q - 2 <= q_hat <= q` for `k = ceil(log_2 m)`.",
        ),
        (
            "Use André's reflection principle on lattice paths from `(0, 0)` to `(2n, 0)` to prove the `n`-th Catalan number is `C_n = (1 / (n + 1)) * binom(2n, n)` and compute `C_6`.",
            "Give the recurrence `C_{n+1} = sum_{i=0}^n C_i C_{n-i}` and verify `C_6 = 132`.",
        ),
        (
            "Design a linear-time `O(N)` multiplicative sieve computing Euler's totient `phi(1..=N)` where every composite integer is struck exactly once by its smallest prime factor `spf`.",
            "Prove why `phi(i * p) = phi(i) * p` when `p | i` versus `phi(i) * (p - 1)` when `p` does not divide `i`.",
        ),
        (
            "Derive Hensel's Lemma quadratic Newton iteration lifting a 64-bit odd modular inverse `x_0 * a = 1 (mod 2^4)` to `mod 2^{64}` in 4 steps `x_{k+1} = x_k * (2 - a * x_k)`.",
            "Trace `a = 13` starting from `x_0 = 5` (`13 * 5 = 65 = 1 mod 16`) up to `mod 65536`.",
        ),
        (
            "Derive the closed-form matrix exponentiation solution for `a_n = 4 a_{n-1} - 3 a_{n-2} + 2^n` with `a_0 = 1, a_1 = 5`, and compute `a_6`.",
            "Check `a_2, a_3, a_4, a_5, a_6` directly from the recurrence to confirm the closed form.",
        ),
        (
            "Prove Lucas's Theorem `binom(m, n) = prod_i binom(m_i, n_i) (mod p)` for prime `p` using `(1 + X)^p = 1 + X^p (mod p)` in `F_p[X]`, and compute `binom(1000, 300) mod 7`.",
            "Convert `1000` and `300` to base `7` and multiply the digit binomials modulo `7`.",
        ),
    ];

    let tool_files: [(&str, &str, i32, i32); 8] = [
        ("crates/airig-gguf/src/quant.rs", "QuantType", 1, 55),
        ("crates/airig-cpu/src/pool.rs", "PinnedPool", 1, 55),
        ("crates/airig-scheduler/src/batch.rs", "CoalescingBatcher", 1, 50),
        ("crates/airig-router/src/config.rs", "GatewayConfig", 1, 50),
        ("crates/airig-hip/src/runtime.rs", "PinnedHostBuffer", 1, 55),
        ("crates/airig-models/src/common.rs", "ScreenedLmHead", 1, 55),
        ("crates/airig-trace/src/lib.rs", "TraceLane", 1, 55),
        ("crates/airig-media/src/lib.rs", "MediaAsset", 1, 55),
    ];

    let terse_specs: [(&str, &str); 8] = [
        (
            "Write a succinct safe Rust `fn next_power_of_two_aligned(off: usize, align: usize) -> Option<usize>` requiring `align.is_power_of_two()` and returning `None` on overflow.",
            "Now write `fn padding_needed(off: usize, align: usize) -> usize` assuming `align` is a valid power of two.",
        ),
        (
            "In 4 bullet points, compare `epoll` level-triggered vs edge-triggered (`EPOLLET`) readiness semantics and why `EAGAIN` drain loops are mandatory under `EPOLLET`.",
            "Give the 6-line non-blocking `accept4(..., SOCK_NONBLOCK | SOCK_CLOEXEC)` drain loop pattern.",
        ),
        (
            "Write a concise Rust `fn parse_ipv4_octets(s: &str) -> Option<[u8; 4]>` rejecting leading zeros (like `01`), signs (`+1`), and more or fewer than 4 dot-separated octets.",
            "Add `fn ipv4_in_cidr(ip: [u8; 4], net: [u8; 4], prefix_len: u8) -> Option<bool>` handling `prefix_len == 0` without a 32-bit shift panic.",
        ),
        (
            "Write a concise Rust `fn utf8_truncate_floor(s: &str, max_bytes: usize) -> &str` returning the longest valid UTF-8 prefix of `s` with byte length `<= max_bytes` without panicking.",
            "Show how UTF-8 continuation bytes (`(b & 0b1100_0000) == 0b1000_0000`) let you back up at most 3 bytes.",
        ),
        (
            "Explain in 5 sentences why binary search `mid = (lo + hi) / 2` overflows signed/unsigned index types and compare `lo + (hi - lo) / 2` vs `(lo & hi) + ((lo ^ hi) >> 1)`.",
            "Give a clean generic Rust `pub fn lower_bound<T: Ord>(xs: &[T], key: &T) -> usize`.",
        ),
        (
            "Write a concise Rust `pub struct WelfordStats` computing numerically stable running `count`, `mean`, and sample `variance` via Welford's single-pass update.",
            "Add `pub fn merge(&mut self, other: &Self)` using Chan's parallel variance combination formula.",
        ),
        (
            "Write a safe Rust `pub fn hex_decode_into(hex: &str, dst: &mut [u8]) -> Result<usize, &'static str>` decoding even-length ASCII hex into `dst` without heap allocations.",
            "Provide a branchless or `match`-LUT `nibble(b: u8) -> Option<u8>` helper.",
        ),
        (
            "Explain why IEEE-754 `f32::total_cmp` defines a total order across `-0.0`, `+0.0`, and `-NaN`/`+NaN` via sign-magnitude bit flipping.",
            "Write the exact 4-line bit-manipulation mapping `f32_order_key(x: f32) -> i32`.",
        ),
    ];

    let direct_no_think: [(&str, &str); 8] = [
        (
            "Write a production-ready safe Rust `LruVecCache<K: Eq + Clone, V>` for small `N <= 32` associative sets using flat `Vec<(K, V)>` move-to-front ordering, `get(&mut self, k: &K) -> Option<&V>`, and `put(&mut self, k: K, v: V)`.",
            "Add `remove(&mut self, k: &K) -> Option<V>` and `clear(&mut self)`.",
        ),
        (
            "Write a clean Python 3.12 ` TopologicalSorter` using Kahn's in-degree queue algorithm that returns topological layers `list[list[str]]` for parallel DAG execution and raises `ValueError` naming a cycle node if cyclic.",
            "Include a short runnable doctest/assertion block testing a 6-node build DAG.",
        ),
        (
            "Write a clean TypeScript `CsvStreamParser` handling RFC 4180 quoted fields, escaped `\"\"` quotes, embedded newlines inside quotes, and configurable delimiter.",
            "Add header-row object mapping `parseRecordsAsObjects(chunks: Iterable<string>): Record<string, string>[]`.",
        ),
        (
            "Write a safe Rust `BitSet256([u64; 4])` with `insert(bit: u8)`, `remove(bit: u8)`, `contains(bit: u8) -> bool`, `count(&self) -> u32`, `union(&self, other: &Self) -> Self`, and `Iter` yielding set bit indices via `trailing_zeros`.",
            "Implement `BitOr` and `BitAnd` traits cleanly for `BitSet256`.",
        ),
        (
            "Output a clean Rust module implementing a minimal INI configuration parser `parse_ini(src: &str) -> Result<BTreeMap<String, BTreeMap<String, String>>, usize>` supporting `[section]`, `key = value`, `#`/`;` comments, and 1-based error line numbers.",
            "Add typed helpers `get_u64` and `get_bool` (`true/false/1/0/yes/no`).",
        ),
        (
            "Write a C++20 `RingLogBuffer` storing variable-length `[uint16_t len][payload]` records inside a fixed `std::array<uint8_t, 4096>`, evicting oldest whole records in FIFO order when space is needed.",
            "Add `for_each_record(Fn&& cb) const` iterating oldest-to-newest valid records.",
        ),
        (
            "Write a safe Rust `ExponentialHistogram` latency tracker with 64 power-of-sqrt(2) buckets, `record_ns(ns: u64)`, `p50_ns(&self) -> u64`, `p99_ns(&self) -> u64`, and `reset(&mut self)`.",
            "Show how `u64::leading_zeros` maps `ns` to its bucket index in `O(1)` without floating-point `log2`.",
        ),
        (
            "Write a Python 3.12 `MerkleTree` over SHA-256 leaf payloads with domain-separated leaf (`0x00 || data`) and internal (`0x01 || left || right`) prefixes to prevent second-preimage tree-depth attacks, plus `proof(idx)` and `verify_proof(...)`.",
            "Explain in 3 lines why omitting `0x00` / `0x01` domain separation allows a 64-byte leaf to impersonate two 32-byte children.",
        ),
    ];

    let arch_stem_specs: [(&str, &str); 8] = [
        (
            "Explain PCIe Gen4/Gen5 posted (`MWr`) vs non-posted (`MRd`) transaction-layer packet (TLP) flow-control credits, split-transaction completion tags, and how read-completion boundary (RCB) sizing affects DMA throughput.",
            "Calculate maximum sustained payload bandwidth on PCIe 4.0 x16 (`31.5 GB/s` raw post-128b/130b) with 256-byte MaxPayloadSize and 24-byte TLP/DLLP overhead.",
        ),
        (
            "Explain NVMe submission/completion queue circular rings, phase-bit inversion wrap detection without head-pointer MMIO reads, and PRP1/PRP2 4 KiB page-boundary alignment constraints.",
            "Compare `O_DIRECT` `io_uring` `IORING_OP_READ_FIXED` pre-registered DMA buffers against dynamic `get_user_pages_fast` page pinning per I/O.",
        ),
        (
            "Explain DDR5 dual 32-bit sub-channels per DIMM, bank-group (`tCCD_L` vs `tCCD_S`) interleaving, row-buffer hit/conflict latency (`tRCD + tRP`), and same-bank refresh (`REFsb`).",
            "Explain why 64-byte cache-line strided accesses at `2^k` multiples cause bank-conflict thrashing.",
        ),
        (
            "Explain AMD RDNA Wave32 SIMT execution mask (`EXEC_LO`) management across divergent `if/else` branches, scalar (`SGPR`) vs vector (`VGPR`) register files, and LDS 32-bank 4-byte conflict swizzling.",
            "Show why XOR-swizzling `col ^ (row & 31)` eliminates 32-way LDS bank conflicts on transposed `f32`/`bf16` matrix tiles.",
        ),
        (
            "Explain Finite State Entropy (tANS / Asymmetric Numeral Systems) used in Zstandard: state invariant `x in [L, 2L)`, symbol renormalization bit emission, and why table-driven decoding avoids division.",
            "Contrast tANS single-state fractional-bit coding efficiency with Huffman integer-bit floor loss on skewed `p = 0.92` binary sources.",
        ),
        (
            "Explain the TLS 1.3 (RFC 8446) 1-RTT ECDHE key schedule using HKDF-Extract and `HKDF-Expand-Label` from `(Early Secret -> Handshake Secret -> Master Secret)` and why RSA static key transport was removed.",
            "Explain forward secrecy and transcript-hash binding against downgrade attacks.",
        ),
        (
            "Explain IEEE-754 BFloat16 (`1` sign, `8` exponent, `7` mantissa bits) vs FP16 (`1-5-10`) dynamic range, round-to-nearest-even (`RNE`) tie breaking `(bits + 0x7FFF + ((bits >> 16) & 1)) >> 16`, and Kahan/FP32 accumulation in matrix engines.",
            "Compute the maximum relative rounding error (machine epsilon) of BF16 and show an example tie value rounded to even.",
        ),
        (
            "Explain Linux `io_uring` shared memory ring architecture (`sq_ring`, `cq_ring`, `sqes` array), `smp_store_release` / `smp_load_acquire` tail-head synchronization, and why `IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_SINGLE_ISSUER` eliminates cross-CPU IPIs.",
            "Explain how batching multiple 1 MiB `O_DIRECT` SQEs per `io_uring_enter` syscall saturates dual NVMe queues.",
        ),
    ];

    let mut out = Vec::with_capacity(n_seqs);
    for seq_idx in 0..n_seqs {
        let slot = seq_idx % 8;
        let item = (seq_idx / 8) % 8;
        let spec = match slot {
            0 => {
                let (u1, u2) = rust_systems[item];
                OnPolicyRolloutSpec {
                    system: "You are a principal Rust systems engineer. Think concisely and write clean, safe, zero-warning Rust.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: true,
                    reasoning_budget: 65,
                }
            }
            1 => {
                let (u1, u2) = parsers_codecs[item];
                OnPolicyRolloutSpec {
                    system: "You are a low-level protocol and codec engineer. Reason step-by-step and give exact boundary-checked code.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: true,
                    reasoning_budget: 50,
                }
            }
            2 => {
                let (u1, u2) = polyglot_specs[item];
                OnPolicyRolloutSpec {
                    system: "You are a principal polyglot software architect proficient in Python 3.12, C++20, TypeScript, and Rust.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: true,
                    reasoning_budget: 50,
                }
            }
            3 => {
                let (u1, u2) = math_bit_specs[item];
                OnPolicyRolloutSpec {
                    system: "You are a mathematician and algorithms specialist. Derive results rigorously and verify with concrete examples.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: true,
                    reasoning_budget: 75,
                }
            }
            4 => {
                let (rel, sym, s_l, e_l) = tool_files[item];
                let raw = fs::read_to_string(repo_root.join(rel)).unwrap_or_default();
                let excerpt: String = raw.lines().take(28).collect::<Vec<_>>().join("\n");
                OnPolicyRolloutSpec {
                    system: "You are an autonomous coding agent. Always inspect source files with tools before summarizing invariants.",
                    user1: format!(
                        "Inspect `{sym}` in `{rel}` (lines {s_l}..{e_l}) using `read_file`, then verify compilation with `run_check`."
                    ),
                    user2: "Summarize the type's invariants in 3 concise bullet points.".to_owned(),
                    tool_result_turn2: Some(excerpt),
                    with_tools: true,
                    enable_thinking: true,
                    reasoning_budget: 50,
                }
            }
            5 => {
                let (u1, u2) = terse_specs[item];
                OnPolicyRolloutSpec {
                    system: "Be concise, direct, and exact.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: true,
                    reasoning_budget: 15,
                }
            }
            6 => {
                let (u1, u2) = direct_no_think[item];
                OnPolicyRolloutSpec {
                    system: "You are a senior software engineer. Output clean, self-contained production code and concise notes.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: false,
                    reasoning_budget: 50,
                }
            }
            _ => {
                let (u1, u2) = arch_stem_specs[item];
                OnPolicyRolloutSpec {
                    system: "You are a computer architecture and systems hardware specialist. Give precise quantitative explanations.",
                    user1: u1.to_owned(),
                    user2: u2.to_owned(),
                    tool_result_turn2: None,
                    with_tools: false,
                    enable_thinking: true,
                    reasoning_budget: 65,
                }
            }
        };
        out.push(spec);
    }
    out
}

/// Generate `n_seqs` true greedy (`temperature=0`) on-policy multi-turn rollout trajectories of
/// exact length `seq_len` directly on `engine`, returning `(seqs, loss_masks)` where each token's
/// `loss_mask` is:
///   - `0`: prompt / system / user / tool-result prefill token
///   - `1`: on-policy generated non-`<think>` assistant token (code / answer / `｜DSML｜` tool call / EOS)
///   - `2`: on-policy generated `<think>...</think>` scratchpad token
fn harvest_on_policy_rollout_sequences(
    repo_root: &Path,
    engine: &mut DeepSeekV41Engine,
    n_seqs: usize,
    seq_len: usize,
    spec_k: usize,
) -> Result<(Vec<Vec<u32>>, Vec<Vec<u8>>), String> {
    let specs = build_on_policy_rollout_specs(repo_root, n_seqs);
    let greedy_params = SamplingParams {
        max_tokens: 1,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingParams::default()
    };

    struct ActiveSlot {
        seq_idx: usize,
        sid: String,
        toks: Vec<u32>,
        mask: Vec<u8>,
        anchor_tok: u32,
        in_think: bool,
        think_toks_in_turn: usize,
        gen_acc: String,
        turn_idx: usize,
    }

    let par_slots = 1usize;
    let max_think_per_turn = (seq_len * 38) / 100; // ~194 tokens: balances ~52% <think> + ~48% code/DSML & mirrors server.rs effort ceiling
    let mut seqs_out = vec![Vec::new(); n_seqs];
    let mut masks_out = vec![Vec::new(); n_seqs];
    let mut next_seq = 0usize;
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(par_slots);
    let t0 = Instant::now();
    let mut total_gen_toks = 0usize;
    let mut total_think_toks = 0usize;
    let mut total_code_toks = 0usize;

    let classify_and_push = |tok: u32,
                             toks: &mut Vec<u32>,
                             mask: &mut Vec<u8>,
                             in_think: &mut bool,
                             gen_acc: &mut String,
                             tokenizer: &BpeTokenizer,
                             think_cnt: &mut usize,
                             code_cnt: &mut usize| {
        if toks.len() >= seq_len {
            return;
        }
        let m = if *in_think { 2u8 } else { 1u8 };
        toks.push(tok);
        mask.push(m);
        if m == 2 {
            *think_cnt += 1;
        } else {
            *code_cnt += 1;
        }
        if *in_think {
            gen_acc.push_str(&tokenizer.decode(&[tok], false));
            if gen_acc.contains("</think>") {
                *in_think = false;
                gen_acc.clear();
            }
        }
    };

    while next_seq < n_seqs || !active.is_empty() {
        while active.len() < par_slots && next_seq < n_seqs {
            let s_idx = next_seq;
            next_seq += 1;
            let sp = &specs[s_idx];
            let opts = Dsv41PromptOptions {
                tools: if sp.with_tools {
                    dsv41_sample_tools()
                } else {
                    Vec::new()
                },
                enable_thinking: sp.enable_thinking,
                reasoning_budget: sp.reasoning_budget,
                drop_thinking: false,
            };
            let mut msgs = Vec::new();
            if !sp.system.is_empty() {
                msgs.push(json!({ "role": "system", "content": sp.system }));
            }
            msgs.push(json!({ "role": "user", "content": sp.user1 }));
            let opens_think = format_dsv41_prompt_opens_think(&msgs, &opts);
            let pfx = format_dsv41_prompt(&msgs, &opts, true);
            let mut p_ids = engine.tokenizer.encode(&pfx, true);
            // Leave at least 192 tokens of generation runway in `seq_len`.
            let max_prompt = seq_len.saturating_sub(192).max(64);
            if p_ids.len() > max_prompt {
                p_ids = p_ids[..max_prompt].to_vec();
            }
            let sid = format!("__tap_onpol_{s_idx}__");
            let (first_tok, _) = engine
                .prefill_session(&sid, &p_ids, true, &greedy_params, None)
                .map_err(|e| format!("on-policy prefill seq {s_idx}: {e}"))?;

            let mut toks = Vec::with_capacity(seq_len);
            let mut mask = vec![0u8; p_ids.len()];
            toks.extend_from_slice(&p_ids);
            let mut in_think = opens_think;
            let mut think_toks_in_turn = usize::from(in_think);
            let mut gen_acc = String::new();
            classify_and_push(
                first_tok,
                &mut toks,
                &mut mask,
                &mut in_think,
                &mut gen_acc,
                &engine.tokenizer,
                &mut total_think_toks,
                &mut total_code_toks,
            );
            if !in_think {
                think_toks_in_turn = 0;
            }
            total_gen_toks += 1;

            if toks.len() >= seq_len {
                engine.release_session(&sid);
                seqs_out[s_idx] = toks;
                masks_out[s_idx] = mask;
            } else {
                active.push(ActiveSlot {
                    seq_idx: s_idx,
                    sid,
                    toks,
                    mask,
                    anchor_tok: first_tok,
                    in_think,
                    think_toks_in_turn,
                    gen_acc,
                    turn_idx: 0,
                });
            }
        }

        if active.is_empty() {
            break;
        }

        let mut step_items: Vec<SwarmStepItem<'_>> = active
            .iter()
            .map(|a| SwarmStepItem {
                session_id: a.sid.clone(),
                anchor_tok: a.anchor_tok,
                max_new_tokens: seq_len.saturating_sub(a.toks.len()).max(1),
                spec_k,
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repetition_penalty: 1.0,
                penalty_tokens: &[],
                grammar: None,
            })
            .collect();

        let step_outs = engine
            .step_swarm_batch(&mut step_items)
            .map_err(|e| format!("on-policy step_swarm_batch: {e}"))?;
        drop(step_items);

        let mut next_active = Vec::with_capacity(active.len());
        for (mut slot, out) in active.into_iter().zip(step_outs.into_iter()) {
            for &et in &out.emitted_tokens {
                if slot.toks.len() >= seq_len {
                    break;
                }
                let was_think = slot.in_think;
                classify_and_push(
                    et,
                    &mut slot.toks,
                    &mut slot.mask,
                    &mut slot.in_think,
                    &mut slot.gen_acc,
                    &engine.tokenizer,
                    &mut total_think_toks,
                    &mut total_code_toks,
                );
                if was_think && slot.in_think {
                    slot.think_toks_in_turn += 1;
                } else if !slot.in_think {
                    slot.think_toks_in_turn = 0;
                }
                total_gen_toks += 1;
            }
            slot.anchor_tok = out.next_anchor_tok;

            // Mirror `server.rs` effort-aware `<think>` ceiling so long reasoning chains also transition cleanly
            // into on-policy code / `｜DSML｜` tool / answer tokens within `seq_len`.
            if !out.finished
                && slot.in_think
                && slot.think_toks_in_turn >= max_think_per_turn
                && slot.toks.len() + 16 < seq_len
            {
                let close_ids = engine.tokenizer.encode("\n</think>\n", false);
                let mut append_ids = Vec::with_capacity(1 + close_ids.len());
                append_ids.push(slot.anchor_tok);
                append_ids.extend_from_slice(&close_ids);
                if slot.toks.len() + close_ids.len() + 2 < seq_len {
                    // Note: `slot.anchor_tok` was already pushed to `slot.toks` when emitted,
                    // while `engine.session_tokens(&slot.sid)` does not yet include `slot.anchor_tok`.
                    let (next_first, _) = engine
                        .prefill_session(&slot.sid, &append_ids, false, &greedy_params, None)
                        .map_err(|e| format!("on-policy think-close prefill seq {}: {e}", slot.seq_idx))?;
                    slot.toks.extend_from_slice(&close_ids);
                    slot.mask.extend(std::iter::repeat_n(0u8, close_ids.len()));
                    slot.in_think = false;
                    slot.think_toks_in_turn = 0;
                    slot.gen_acc.clear();
                    classify_and_push(
                        next_first,
                        &mut slot.toks,
                        &mut slot.mask,
                        &mut slot.in_think,
                        &mut slot.gen_acc,
                        &engine.tokenizer,
                        &mut total_think_toks,
                        &mut total_code_toks,
                    );
                    total_gen_toks += 1;
                    slot.anchor_tok = next_first;
                }
            }

            if slot.toks.len() >= seq_len {
                engine.release_session(&slot.sid);
                let done_cnt = seqs_out.iter().filter(|v| !v.is_empty()).count() + 1;
                if done_cnt.is_multiple_of(4) || done_cnt == n_seqs {
                    let dt = t0.elapsed().as_secs_f64().max(1e-3);
                    println!(
                        "  [on-policy {done_cnt}/{n_seqs}] gen={total_gen_toks} toks ({:.1} agg tok/s | think={total_think_toks}, code/tool={total_code_toks})",
                        total_gen_toks as f64 / dt,
                    );
                }
                seqs_out[slot.seq_idx] = slot.toks;
                masks_out[slot.seq_idx] = slot.mask;
                continue;
            }

            if out.finished {
                // `out.next_anchor_tok` is EOS and not yet in `engine.session_tokens(&slot.sid)`.
                // Append EOS (`mask=1`) + multi-turn follow-up prompt (`mask=0`) into the live KV session!
                let eos_id = out.next_anchor_tok;
                let sp = &specs[slot.seq_idx];
                slot.turn_idx += 1;
                let followup_str = if slot.turn_idx == 1
                    && let Some(ref tr) = sp.tool_result_turn2
                {
                    let think_tag = if sp.enable_thinking { "<think>" } else { "" };
                    format!(
                        "<｜User｜><tool_result>{tr}</tool_result>\n{}<｜Assistant｜>{think_tag}",
                        sp.user2
                    )
                } else if slot.turn_idx == 1 {
                    let think_tag = if sp.enable_thinking { "<think>" } else { "" };
                    format!("<｜User｜>{}<｜Assistant｜>{think_tag}", sp.user2)
                } else {
                    let think_tag = if sp.enable_thinking { "<think>" } else { "" };
                    format!(
                        "<｜User｜>Provide a concise asymptotic time/space complexity check and edge-case summary.<｜Assistant｜>{think_tag}"
                    )
                };
                let fu_ids = engine.tokenizer.encode(&followup_str, false);
                let mut append_ids = Vec::with_capacity(1 + fu_ids.len());
                append_ids.push(eos_id);
                append_ids.extend_from_slice(&fu_ids);

                let rem_space = seq_len - slot.toks.len();
                if append_ids.len() >= rem_space {
                    // Fill remaining tail strictly with `[eos_id, fu_ids..]` and finish cleanly.
                    slot.toks.push(eos_id);
                    slot.mask.push(1u8);
                    total_code_toks += 1;
                    let take_fu = (seq_len - slot.toks.len()).min(fu_ids.len());
                    slot.toks.extend_from_slice(&fu_ids[..take_fu]);
                    slot.mask.extend(std::iter::repeat_n(0u8, take_fu));
                    while slot.toks.len() < seq_len {
                        slot.toks.push(eos_id);
                        slot.mask.push(0u8);
                    }
                    engine.release_session(&slot.sid);
                    let done_cnt = seqs_out.iter().filter(|v| !v.is_empty()).count() + 1;
                    if done_cnt.is_multiple_of(4) || done_cnt == n_seqs {
                        let dt = t0.elapsed().as_secs_f64().max(1e-3);
                        println!(
                            "  [on-policy {done_cnt}/{n_seqs}] gen={total_gen_toks} toks ({:.1} agg tok/s | think={total_think_toks}, code/tool={total_code_toks})",
                            total_gen_toks as f64 / dt,
                        );
                    }
                    seqs_out[slot.seq_idx] = slot.toks;
                    masks_out[slot.seq_idx] = slot.mask;
                    continue;
                }

                let (next_first, _) = engine
                    .prefill_session(&slot.sid, &append_ids, false, &greedy_params, None)
                    .map_err(|e| format!("on-policy turn-{} prefill seq {}: {e}", slot.turn_idx, slot.seq_idx))?;
                slot.toks.push(eos_id);
                slot.mask.push(1u8);
                total_code_toks += 1;
                slot.toks.extend_from_slice(&fu_ids);
                slot.mask.extend(std::iter::repeat_n(0u8, fu_ids.len()));
                slot.in_think = sp.enable_thinking;
                slot.think_toks_in_turn = usize::from(slot.in_think);
                slot.gen_acc.clear();

                classify_and_push(
                    next_first,
                    &mut slot.toks,
                    &mut slot.mask,
                    &mut slot.in_think,
                    &mut slot.gen_acc,
                    &engine.tokenizer,
                    &mut total_think_toks,
                    &mut total_code_toks,
                );
                if !slot.in_think {
                    slot.think_toks_in_turn = 0;
                }
                total_gen_toks += 1;
                slot.anchor_tok = next_first;

                if slot.toks.len() >= seq_len {
                    engine.release_session(&slot.sid);
                    let done_cnt = seqs_out.iter().filter(|v| !v.is_empty()).count() + 1;
                    if done_cnt.is_multiple_of(4) || done_cnt == n_seqs {
                        let dt = t0.elapsed().as_secs_f64().max(1e-3);
                        println!(
                            "  [on-policy {done_cnt}/{n_seqs}] gen={total_gen_toks} toks ({:.1} agg tok/s | think={total_think_toks}, code/tool={total_code_toks})",
                            total_gen_toks as f64 / dt,
                        );
                    }
                    seqs_out[slot.seq_idx] = slot.toks;
                    masks_out[slot.seq_idx] = slot.mask;
                    continue;
                }
            }

            next_active.push(slot);
        }
        active = next_active;
    }

    let dt = t0.elapsed().as_secs_f64().max(1e-3);
    println!(
        "dsv41-tap: harvested {n_seqs} on-policy rollouts ({total_gen_toks} assistant tokens: think={total_think_toks}, code/tool={total_code_toks}) in {:.2}s ({:.1} agg tok/s)",
        dt,
        total_gen_toks as f64 / dt,
    );
    Ok((seqs_out, masks_out))
}

/// Run the read-only Mega-Slab teacher tapper against `teacher_dir` (`AREX-MXFP4_LOSSLESS`) and emit
/// chunked `<= 165 MiB` `.safetensors` shards (`dspark`, `pilot`, and `full40`) + `manifest.json`.
pub fn capture_dsv41_teacher_bundles(
    repo_root: &Path,
    teacher_dir: &Path,
    out_dir: &Path,
    n_seqs: usize,
    seq_len: usize,
    batch_seqs: usize,
    top_k_logits: usize,
) -> Result<Dsv41TapManifest, String> {
    capture_dsv41_teacher_bundles_with_opts(
        repo_root,
        teacher_dir,
        out_dir,
        n_seqs,
        seq_len,
        batch_seqs,
        top_k_logits,
        &Dsv41TapOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
#[derive(Debug, Clone, Deserialize)]
struct RolloutJsonlRecord {
    prompt: String,
    completion: String,
    #[serde(default)]
    advantage: f32,
    #[serde(default)]
    reward: f32,
    #[serde(default)]
    is_replay: bool,
}

struct LoadedRlRollouts {
    seqs: Vec<Vec<u32>>,
    action_masks: Vec<u8>,
    advantages: Vec<f32>,
    rewards: Vec<f32>,
}

/// Load scored RLVR rollout JSONL (`prompt`, `completion`, `advantage`, `reward`, `is_replay`),
/// tokenize with DeepSeek-V4.1's exact BPE tokenizer, align to `seq_len` (preserving full completion
/// tokens and maximum prompt prefix), and emit per-token `action_mask`:
/// `0` = prompt/pad, `1` = `<think>` rollout token, `2` = post-`</think>` tool/answer rollout token,
/// `3` = replay KL/SFT anchor token.
fn load_rl_rollout_sequences(
    path: &Path,
    tok: &BpeTokenizer,
    target_n_seqs: usize,
    seq_len: usize,
) -> Result<LoadedRlRollouts, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut records: Vec<RolloutJsonlRecord> = Vec::new();
    for (ln, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let rec: RolloutJsonlRecord = serde_json::from_str(t)
            .map_err(|e| format!("parse {} line {}: {e}", path.display(), ln + 1))?;
        records.push(rec);
    }
    if records.is_empty() {
        return Err(format!("rollouts JSONL {} contained 0 records", path.display()));
    }

    let bos_id = tok.bos_token_id;
    let eos_id = tok.eos_token_id;
    let end_think_id = tok.token_id("</think>");
    let n_out = if target_n_seqs > 0 {
        target_n_seqs.min(records.len())
    } else {
        records.len()
    };

    let mut seqs = Vec::with_capacity(n_out);
    let mut action_masks = Vec::with_capacity(n_out * seq_len);
    let mut advantages = Vec::with_capacity(n_out);
    let mut rewards = Vec::with_capacity(n_out);

    for rec in records.iter().take(n_out) {
        let mut p_ids = tok.encode(&rec.prompt, true);
        let c_ids = tok.encode(&rec.completion, false);
        if p_ids.first().copied() != Some(bos_id) {
            p_ids.insert(0, bos_id);
        }

        // Preserve completion tail + BOS-anchored prompt within `seq_len`.
        let max_comp = seq_len.saturating_sub(16);
        let comp_slice = if c_ids.len() > max_comp {
            &c_ids[..max_comp]
        } else {
            &c_ids[..]
        };
        let avail_prompt = seq_len.saturating_sub(comp_slice.len());
        let mut seq = Vec::with_capacity(seq_len);
        let mut mask = Vec::with_capacity(seq_len);

        if p_ids.len() <= avail_prompt {
            seq.extend_from_slice(&p_ids);
            mask.resize(p_ids.len(), 0u8);
        } else if avail_prompt >= 1 {
            // Keep BOS + trailing prompt context (closest to tool call)
            seq.push(bos_id);
            let tail_take = avail_prompt - 1;
            let p_start = p_ids.len() - tail_take;
            seq.extend_from_slice(&p_ids[p_start..]);
            mask.resize(avail_prompt, 0u8);
        }

        let mut in_think = rec.prompt.ends_with("<think>");
        for &tid in comp_slice {
            seq.push(tid);
            if rec.is_replay {
                mask.push(3u8);
            } else if in_think {
                mask.push(1u8);
                if Some(tid) == end_think_id {
                    in_think = false;
                }
            } else {
                mask.push(2u8);
            }
        }
        while seq.len() < seq_len {
            seq.push(eos_id);
            mask.push(0u8);
        }
        seq.truncate(seq_len);
        mask.truncate(seq_len);

        seqs.push(seq);
        action_masks.extend_from_slice(&mask);
        advantages.push(rec.advantage);
        rewards.push(rec.reward);
    }

    Ok(LoadedRlRollouts {
        seqs,
        action_masks,
        advantages,
        rewards,
    })
}

pub fn capture_dsv41_teacher_bundles_with_opts(
    repo_root: &Path,
    teacher_dir: &Path,
    out_dir: &Path,
    n_seqs: usize,
    seq_len: usize,
    batch_seqs: usize,
    top_k_logits: usize,
    opts: &Dsv41TapOptions,
) -> Result<Dsv41TapManifest, String> {
    if n_seqs == 0 || !n_seqs.is_multiple_of(batch_seqs) || batch_seqs == 0 {
        return Err(format!(
            "n_seqs ({n_seqs}) must be a positive multiple of batch_seqs ({batch_seqs})"
        ));
    }
    if seq_len == 0 || !seq_len.is_multiple_of(2) || seq_len > 4096 {
        return Err(format!("seq_len ({seq_len}) must be even and <= 4096"));
    }
    if !(21..=39).contains(&opts.tap_start_layer) {
        return Err(format!(
            "tap_start_layer ({}) must be in 21..=39",
            opts.tap_start_layer
        ));
    }

    let shards = discover_gguf_shards_in_dir(teacher_dir)?;
    let rank_path = teacher_dir.join("expert_rank.bin");
    let engram_path = teacher_dir
        .parent()
        .map(|p| p.join("engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"))
        .filter(|p| p.exists())
        .or_else(|| {
            teacher_dir
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.join("engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"))
                .filter(|p| p.exists())
        });

    if !opts.keep_harex {
        // Disable H-AREX fast-tier companion during lossless teacher capture.
        unsafe {
            std::env::set_var("AIRIG_DISABLE_HAREX", "1");
        }
    }

    let use_mtp = opts.on_policy_rollouts && opts.mtp_path.is_some();
    let recr_slots = 1usize;
    let kv_pages = 16384usize;
    let spec_k = if use_mtp { 4 } else { 0 };

    let cfg = EngineConfig {
        model_shards: shards,
        mtp_path: if use_mtp { opts.mtp_path.clone() } else { None },
        engram_path,
        expert_rank_path: rank_path.exists().then_some(rank_path),
        kv_pages,
        page_size: 16,
        recr_slots,
        max_chunk_tokens: seq_len.max(512),
        enable_mtp: use_mtp,
        spec_k,
        spec_min_p: 0.0,
        ..EngineConfig::default()
    };

    let t0 = Instant::now();
    println!(
        "dsv41-tap: loading teacher from {} (keep_harex={}, on_policy={}, enable_mtp={}, recr_slots={})...",
        teacher_dir.display(),
        opts.keep_harex,
        opts.on_policy_rollouts,
        use_mtp,
        recr_slots,
    );
    let mut engine =
        DeepSeekV41Engine::load(cfg).map_err(|e| format!("load teacher DeepSeekV41Engine: {e}"))?;
    let st = engine.stats();
    println!(
        "dsv41-tap: teacher loaded in {:.2}s | GPU MoE={}/{} | free_vram={} MiB",
        t0.elapsed().as_secs_f64(),
        st.moe_gpu_experts,
        st.moe_total_experts,
        st.free_vram_mb,
    );

    let (seqs, opt_masks, rl_adv_rew): (
        Vec<Vec<u32>>,
        Option<Vec<u8>>,
        Option<(Vec<f32>, Vec<f32>)>,
    ) = if let Some(ref rpath) = opts.rollouts_jsonl {
        let loaded = load_rl_rollout_sequences(rpath, &engine.tokenizer, n_seqs, seq_len)?;
        (
            loaded.seqs,
            Some(loaded.action_masks),
            Some((loaded.advantages, loaded.rewards)),
        )
    } else if opts.on_policy_rollouts {
        let (s_vec, m_vec) =
            harvest_on_policy_rollout_sequences(repo_root, &mut engine, n_seqs, seq_len, spec_k)?;
        let mut flat_m = Vec::with_capacity(n_seqs * seq_len);
        for m in m_vec {
            assert_eq!(m.len(), seq_len);
            flat_m.extend_from_slice(&m);
        }
        (s_vec, Some(flat_m), None)
    } else {
        (
            build_dsv41_calibration_sequences(repo_root, &engine.tokenizer, n_seqs, seq_len)?,
            None,
            None,
        )
    };
    let eff_n_seqs = seqs.len();
    let eff_batch_seqs = batch_seqs.min(eff_n_seqs).max(1);
    let eff_n_batches = eff_n_seqs / eff_batch_seqs;
    let used_n_seqs = eff_n_batches * eff_batch_seqs;
    let seqs = &seqs[..used_n_seqs];
    let n_batches = eff_n_batches;
    let batch_seqs = eff_batch_seqs;
    let n_seqs = used_n_seqs;
    let b_toks = batch_seqs * seq_len;
    // Stream in <= 32,768-token Mega-Slab super-chunks so host RAM stays <= ~2.6 GiB
    // regardless of `n_seqs` (512..2048+) while preserving 1-sweep/32K cold-NVMe throughput.
    let batches_per_super = ((32_768usize / b_toks.max(1)).max(1)).min(n_batches.max(1));
    println!(
        "dsv41-tap: built {} BOS-anchored sequences x {} tokens = {} total tokens (rl_mode={}, tap_start_layer=L{:02}, super_batches={}); running streamed Mega-Slab capture...",
        seqs.len(),
        seq_len,
        seqs.len() * seq_len,
        rl_adv_rew.is_some(),
        opts.tap_start_layer,
        batches_per_super,
    );

    fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    let mut shard_records = Vec::with_capacity(n_batches * 3);
    let mut train_batches = Vec::new();
    let mut val_batches = Vec::new();
    let val_cnt = opts.val_batch_count.clamp(1, n_batches.saturating_sub(1).max(1));

    let t_cap = Instant::now();
    let mut cap_secs = 0.0f64;
    let mut cols_dim = 0usize;
    let mut tk = top_k_logits;
    let mut parity_top1_matches = 0usize;
    let mut parity_checked = 0usize;
    let mut parity_max_logprob_diff = 0.0f32;

    let mut b0 = 0usize;
    while b0 < n_batches {
        let b1 = (b0 + batches_per_super).min(n_batches);
        let seq_s0 = b0 * batch_seqs;
        let seq_s1 = b1 * batch_seqs;
        let t_sub = Instant::now();
        let tap = engine
            .capture_calibration_slab_with_opts(
                &seqs[seq_s0..seq_s1],
                seq_len,
                top_k_logits,
                opts.tap_start_layer,
                b0 == 0,
            )
            .map_err(|e| format!("capture_calibration_slab (batches {b0}..{b1}): {e}"))?;
        let sub_secs = t_sub.elapsed().as_secs_f64();
        cap_secs += sub_secs;
        cols_dim = tap.engram_cols_dim;
        tk = tap.top_k_logits;
        if b0 == 0 {
            parity_top1_matches = tap.parity_top1_matches;
            parity_checked = tap.parity_checked;
            parity_max_logprob_diff = tap.parity_max_logprob_diff;
            if parity_checked > 0 && parity_top1_matches + 2 < parity_checked {
                return Err(format!(
                    "independent Mega-Slab parity check failed: only {}/{} Top-1 matches (max |Δlogp|={})",
                    parity_top1_matches, parity_checked, parity_max_logprob_diff
                ));
            }
        }
        println!(
            "dsv41-tap: [batches {b0}..{b1}/{n_batches}] captured {} tokens in {:.2}s ({:.1} tok/s)",
            (seq_s1 - seq_s0) * seq_len,
            sub_secs,
            ((seq_s1 - seq_s0) * seq_len) as f64 / sub_secs.max(1e-6),
        );

        for b in b0..b1 {
            let local_b = b - b0;
            let is_val = n_batches >= 2 && b + val_cnt >= n_batches;
            let split = if is_val { "val" } else { "train" };
            if is_val {
                val_batches.push(b);
            } else {
                train_batches.push(b);
            }
            let t0_off = local_b * b_toks;
            let t1_off = t0_off + b_toks;
            let g_t0_off = b * b_toks;
            let g_t1_off = g_t0_off + b_toks;

            let tok_sl = &tap.token_ids[t0_off..t1_off];
            let top_ids_sl = &tap.topk_ids[t0_off * tk..t1_off * tk];
            let top_lps_sl = &tap.topk_logprobs[t0_off * tk..t1_off * tk];

            if let Some((ref advs, ref rews)) = rl_adv_rew {
                let s0 = b * batch_seqs;
                let s1 = s0 + batch_seqs;
                let rl_name = format!("rl_batch_{b:02}.safetensors");
                let rl_path = out_dir.join(&rl_name);
                let ckv_fp8_sl = &tap.comp_kv_20_fp8[t0_off * 512..t1_off * 512];
                let ckv_sc_sl = &tap.comp_kv_20_scale[t0_off..t1_off];
                let idx_fp8_sl = &tap.idx_k_20_fp8[t0_off * 128..t1_off * 128];
                let idx_sc_sl = &tap.idx_k_20_scale[t0_off..t1_off];
                let pre35_sl = &tap.hc_pre_ffn_35[t0_off * 4..t1_off * 4];
                let xhc36_sl = &tap.x_hc_36[t0_off * 20480..t1_off * 20480];
                let mask_sl = opt_masks
                    .as_ref()
                    .map(|m| &m[g_t0_off..g_t1_off])
                    .unwrap_or(&[]);
                let (rl_bytes, rl_sha) = write_safetensors_file(
                    &rl_path,
                    &[
                        SafetensorSpec {
                            name: "token_ids",
                            dtype: "I32",
                            shape: vec![batch_seqs, seq_len],
                            bytes: slice_as_le_bytes(tok_sl),
                        },
                        SafetensorSpec {
                            name: "action_mask",
                            dtype: "U8",
                            shape: vec![batch_seqs, seq_len],
                            bytes: mask_sl,
                        },
                        SafetensorSpec {
                            name: "advantage",
                            dtype: "F32",
                            shape: vec![batch_seqs],
                            bytes: slice_as_le_bytes(&advs[s0..s1]),
                        },
                        SafetensorSpec {
                            name: "reward",
                            dtype: "F32",
                            shape: vec![batch_seqs],
                            bytes: slice_as_le_bytes(&rews[s0..s1]),
                        },
                        SafetensorSpec {
                            name: "comp_kv_20_fp8",
                            dtype: "U8",
                            shape: vec![batch_seqs, seq_len, 512],
                            bytes: ckv_fp8_sl,
                        },
                        SafetensorSpec {
                            name: "comp_kv_20_scale",
                            dtype: "F32",
                            shape: vec![batch_seqs, seq_len],
                            bytes: slice_as_le_bytes(ckv_sc_sl),
                        },
                        SafetensorSpec {
                            name: "idx_k_20_fp8",
                            dtype: "U8",
                            shape: vec![batch_seqs, seq_len, 128],
                            bytes: idx_fp8_sl,
                        },
                        SafetensorSpec {
                            name: "idx_k_20_scale",
                            dtype: "F32",
                            shape: vec![batch_seqs, seq_len],
                            bytes: slice_as_le_bytes(idx_sc_sl),
                        },
                        SafetensorSpec {
                            name: "hc_pre_ffn_35",
                            dtype: "F32",
                            shape: vec![batch_seqs, seq_len, 4],
                            bytes: slice_as_le_bytes(pre35_sl),
                        },
                        SafetensorSpec {
                            name: "x_hc_36",
                            dtype: "BF16",
                            shape: vec![batch_seqs, seq_len, 20480],
                            bytes: slice_as_le_bytes(xhc36_sl),
                        },
                        SafetensorSpec {
                            name: "teacher_topk_ids",
                            dtype: "I32",
                            shape: vec![batch_seqs, seq_len, tk],
                            bytes: slice_as_le_bytes(top_ids_sl),
                        },
                        SafetensorSpec {
                            name: "teacher_topk_logprobs",
                            dtype: "F32",
                            shape: vec![batch_seqs, seq_len, tk],
                            bytes: slice_as_le_bytes(top_lps_sl),
                        },
                    ],
                )?;
                shard_records.push(TapShardRecord {
                    filename: rl_name,
                    kind: "rl_pilot".into(),
                    batch_idx: b,
                    split: split.into(),
                    seq_start: s0,
                    n_seqs: batch_seqs,
                    seq_len,
                    bytes: rl_bytes,
                    sha256: rl_sha,
                });
                continue;
            }

            // 1. DSpark bundle (`~122 MiB` per 8x512 batch)
            let dsp_name = format!("dspark_batch_{b:02}.safetensors");
            let dsp_path = out_dir.join(&dsp_name);
            let tap0_sl = &tap.dspark_taps[0][t0_off * 5120..t1_off * 5120];
            let tap1_sl = &tap.dspark_taps[1][t0_off * 5120..t1_off * 5120];
            let tap2_sl = &tap.dspark_taps[2][t0_off * 5120..t1_off * 5120];
            let mut dsp_specs = vec![
                SafetensorSpec {
                    name: "token_ids",
                    dtype: "I32",
                    shape: vec![batch_seqs, seq_len],
                    bytes: slice_as_le_bytes(tok_sl),
                },
                SafetensorSpec {
                    name: "dspark_tap_l37",
                    dtype: "BF16",
                    shape: vec![batch_seqs, seq_len, 5120],
                    bytes: slice_as_le_bytes(tap0_sl),
                },
                SafetensorSpec {
                    name: "dspark_tap_l38",
                    dtype: "BF16",
                    shape: vec![batch_seqs, seq_len, 5120],
                    bytes: slice_as_le_bytes(tap1_sl),
                },
                SafetensorSpec {
                    name: "dspark_tap_l39",
                    dtype: "BF16",
                    shape: vec![batch_seqs, seq_len, 5120],
                    bytes: slice_as_le_bytes(tap2_sl),
                },
                SafetensorSpec {
                    name: "teacher_topk_ids",
                    dtype: "I32",
                    shape: vec![batch_seqs, seq_len, tk],
                    bytes: slice_as_le_bytes(top_ids_sl),
                },
                SafetensorSpec {
                    name: "teacher_topk_logprobs",
                    dtype: "F32",
                    shape: vec![batch_seqs, seq_len, tk],
                    bytes: slice_as_le_bytes(top_lps_sl),
                },
            ];
            if let Some(ref fm) = opt_masks {
                dsp_specs.push(SafetensorSpec {
                    name: "loss_mask",
                    dtype: "U8",
                    shape: vec![batch_seqs, seq_len],
                    bytes: &fm[g_t0_off..g_t1_off],
                });
            }
            let (dsp_bytes, dsp_sha) = write_safetensors_file(&dsp_path, &dsp_specs)?;
            shard_records.push(TapShardRecord {
                filename: dsp_name,
                kind: "dspark".into(),
                batch_idx: b,
                split: split.into(),
                seq_start: b * batch_seqs,
                n_seqs: batch_seqs,
                seq_len,
                bytes: dsp_bytes,
                sha256: dsp_sha,
            });

            if opts.dspark_only {
                continue;
            }

            // 2. Pilot L{tap_start_layer}..L39 exact-KL bundle
            let pil_name = format!("pilot_batch_{b:02}.safetensors");
            let pil_path = out_dir.join(&pil_name);
            let ckv_fp8_sl = &tap.comp_kv_20_fp8[t0_off * 512..t1_off * 512];
            let ckv_sc_sl = &tap.comp_kv_20_scale[t0_off..t1_off];
            let idx_fp8_sl = &tap.idx_k_20_fp8[t0_off * 128..t1_off * 128];
            let idx_sc_sl = &tap.idx_k_20_scale[t0_off..t1_off];
            let pre35_sl = &tap.hc_pre_ffn_35[t0_off * 4..t1_off * 4];
            let xhc36_sl = &tap.x_hc_36[t0_off * 20480..t1_off * 20480];
            let (pil_bytes, pil_sha) = write_safetensors_file(
                &pil_path,
                &[
                    SafetensorSpec {
                        name: "token_ids",
                        dtype: "I32",
                        shape: vec![batch_seqs, seq_len],
                        bytes: slice_as_le_bytes(tok_sl),
                    },
                    SafetensorSpec {
                        name: "comp_kv_20_fp8",
                        dtype: "U8",
                        shape: vec![batch_seqs, seq_len, 512],
                        bytes: ckv_fp8_sl,
                    },
                    SafetensorSpec {
                        name: "comp_kv_20_scale",
                        dtype: "F32",
                        shape: vec![batch_seqs, seq_len],
                        bytes: slice_as_le_bytes(ckv_sc_sl),
                    },
                    SafetensorSpec {
                        name: "idx_k_20_fp8",
                        dtype: "U8",
                        shape: vec![batch_seqs, seq_len, 128],
                        bytes: idx_fp8_sl,
                    },
                    SafetensorSpec {
                        name: "idx_k_20_scale",
                        dtype: "F32",
                        shape: vec![batch_seqs, seq_len],
                        bytes: slice_as_le_bytes(idx_sc_sl),
                    },
                    SafetensorSpec {
                        name: "hc_pre_ffn_35",
                        dtype: "F32",
                        shape: vec![batch_seqs, seq_len, 4],
                        bytes: slice_as_le_bytes(pre35_sl),
                    },
                    SafetensorSpec {
                        name: "x_hc_36",
                        dtype: "BF16",
                        shape: vec![batch_seqs, seq_len, 20480],
                        bytes: slice_as_le_bytes(xhc36_sl),
                    },
                    SafetensorSpec {
                        name: "teacher_topk_ids",
                        dtype: "I32",
                        shape: vec![batch_seqs, seq_len, tk],
                        bytes: slice_as_le_bytes(top_ids_sl),
                    },
                    SafetensorSpec {
                        name: "teacher_topk_logprobs",
                        dtype: "F32",
                        shape: vec![batch_seqs, seq_len, tk],
                        bytes: slice_as_le_bytes(top_lps_sl),
                    },
                ],
            )?;
            shard_records.push(TapShardRecord {
                filename: pil_name,
                kind: "pilot".into(),
                batch_idx: b,
                split: split.into(),
                seq_start: b * batch_seqs,
                n_seqs: batch_seqs,
                seq_len,
                bytes: pil_bytes,
                sha256: pil_sha,
            });

            // 3. Full 40-layer sweep bundle
            let f40_name = format!("full40_batch_{b:02}.safetensors");
            let f40_path = out_dir.join(&f40_name);
            let eng1_sl = &tap.engram_in_l1[t0_off * cols_dim..t1_off * cols_dim];
            let eng14_sl = &tap.engram_in_l14[t0_off * cols_dim..t1_off * cols_dim];
            let (f40_bytes, f40_sha) = write_safetensors_file(
                &f40_path,
                &[
                    SafetensorSpec {
                        name: "token_ids",
                        dtype: "I32",
                        shape: vec![batch_seqs, seq_len],
                        bytes: slice_as_le_bytes(tok_sl),
                    },
                    SafetensorSpec {
                        name: "engram_in_l1",
                        dtype: "BF16",
                        shape: vec![batch_seqs, seq_len, cols_dim],
                        bytes: slice_as_le_bytes(eng1_sl),
                    },
                    SafetensorSpec {
                        name: "engram_in_l14",
                        dtype: "BF16",
                        shape: vec![batch_seqs, seq_len, cols_dim],
                        bytes: slice_as_le_bytes(eng14_sl),
                    },
                    SafetensorSpec {
                        name: "teacher_topk_ids",
                        dtype: "I32",
                        shape: vec![batch_seqs, seq_len, tk],
                        bytes: slice_as_le_bytes(top_ids_sl),
                    },
                    SafetensorSpec {
                        name: "teacher_topk_logprobs",
                        dtype: "F32",
                        shape: vec![batch_seqs, seq_len, tk],
                        bytes: slice_as_le_bytes(top_lps_sl),
                    },
                ],
            )?;
            shard_records.push(TapShardRecord {
                filename: f40_name,
                kind: "full40".into(),
                batch_idx: b,
                split: split.into(),
                seq_start: b * batch_seqs,
                n_seqs: batch_seqs,
                seq_len,
                bytes: f40_bytes,
                sha256: f40_sha,
            });
        }
        b0 = b1;
    }

    drop(engine);
    unsafe {
        std::env::remove_var("AIRIG_DISABLE_HAREX");
    }
    println!(
        "dsv41-tap: captured {} tokens total in {:.2}s ({:.1} tok/s, wall {:.2}s incl. disk) | eval_tail_logits parity: {}/{} Top-1 (max |Δlogp| = {:.5})",
        n_seqs * seq_len,
        cap_secs,
        (n_seqs * seq_len) as f64 / cap_secs.max(1e-6),
        t_cap.elapsed().as_secs_f64(),
        parity_top1_matches,
        parity_checked,
        parity_max_logprob_diff,
    );

    let manifest = Dsv41TapManifest {
        format_version: 1,
        teacher_dir: teacher_dir.to_string_lossy().into_owned(),
        n_seqs,
        seq_len,
        batch_seqs,
        tap_start_layer: opts.tap_start_layer,
        train_batches,
        val_batches,
        top_k_logits: tk,
        engram_cols_dim: cols_dim,
        parity_top1_matches,
        parity_checked,
        parity_max_logprob_diff,
        capture_wall_seconds: cap_secs,
        shards: shard_records,
    };
    let manifest_path = out_dir.join("manifest.json");
    let mf_json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(&manifest_path, mf_json)
        .map_err(|e| format!("write {}: {e}", manifest_path.display()))?;
    println!(
        "dsv41-tap: wrote {} chunked safetensors shards + {}",
        manifest.shards.len(),
        manifest_path.display()
    );
    Ok(manifest)
}
