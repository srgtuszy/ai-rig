use airig_router::glm_chat::{GlmPromptOptions, format_glm5_prompt};
use airig_router::qwen_chat::{QwenPromptOptions, format_qwen38_prompt};
use serde_json::{Value, json};

pub struct CalibTurnSpec {
    pub effort: &'static str,
    pub system: &'static str,
    pub user: &'static str,
    pub think: &'static str,
    pub answer: &'static str,
    pub with_sample_tools: bool,
}

/// Strictly held-out `<think>` deductive reasoning anchor turns (`0%` overlap with `eval.rs`).
pub const THINK_ANCHOR_TURNS: &[CalibTurnSpec] = &[
    CalibTurnSpec {
        effort: "low",
        system: "Solve concisely and put the final integer inside \\boxed{N}.",
        user: "How many ordered triples of positive integers (a, b, c) with a <= b <= c satisfy a*b*c = a + b + c + 5?",
        think: "Since a <= b <= c, a*b*c = a + b + c + 5 <= 3c + 5, so a*b <= 3 + 5/c <= 8.\nIf a >= 2, then b >= 2 so a*b >= 4. For c >= 3, 3 + 5/c < 5, forcing a = 2, b = 2 => 4c = c + 9 => c = 3. Check: 12 = 12. (c = 2 gives 8 != 11.)\nIf a = 1, b*c = b + c + 6 => (b - 1)(c - 1) = 7. Since 7 is prime and b <= c, b - 1 = 1, c - 1 = 7 => (1, 2, 8). Check: 16 = 16.\nTotal valid triples: 2.",
        answer: "The valid ordered triples are `(1, 2, 8)` and `(2, 2, 3)`, giving \\boxed{2}.",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Solve concisely and put the final integer inside \\boxed{N}.",
        user: "Compute Euler's totient function phi(360), the count of integers in 1..=360 coprime to 360.",
        think: "Factor 360 = 36 * 10 = 2^3 * 3^2 * 5^1.\nBy multiplicativity, phi(360) = 360 * (1 - 1/2) * (1 - 1/3) * (1 - 1/5) = 360 * (1/2) * (2/3) * (4/5) = 180 * (2/3) * (4/5) = 120 * 4 / 5 = 96.",
        answer: "\\boxed{96}",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Solve concisely and put the final integer inside \\boxed{N}.",
        user: "Find the number of derangements D_6 (permutations of 6 elements with zero fixed points).",
        think: "Use the recurrence D_n = (n - 1)(D_{n-1} + D_{n-2}) with D_1 = 0, D_2 = 1:\nD_3 = 2*(1 + 0) = 2\nD_4 = 3*(2 + 1) = 9\nD_5 = 4*(9 + 2) = 44\nD_6 = 5*(44 + 9) = 5 * 53 = 265.",
        answer: "\\boxed{265}",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "high",
        system: "Prove concurrency and memory-model invariants rigorously.",
        user: "Prove why a bounded power-of-two MPMC ring buffer using per-slot sequence counters needs Acquire/Release rather than Relaxed.",
        think: "Producer P writes `slot.value` non-atomically, then executes `slot.seq.store(pos + 1, Ordering::Release)`. Consumer C polls `slot.seq.load(Ordering::Acquire) == pos + 1` before reading `slot.value`.\nRelease-Acquire establishes a happens-before edge from P's payload write to C's payload read. With `Relaxed`, weak memory models or compiler reordering could hoist C's read or sink P's write past the sequence update, causing a data race. Wrapping `pos.wrapping_add(cap)` modulo `2^64` preserves exact slot residue since `cap` is a power of two.",
        answer: "`Ordering::Release` on `seq.store(pos + 1)` paired with `Ordering::Acquire` on `seq.load()` forms a happens-before chain protecting non-atomic `slot.value` accesses across wrap-around.",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "high",
        system: "Analyze Rust type-system soundness rigorously.",
        user: "Explain the three invariants required for safe structural `Pin<&mut T>` field projection in Rust.",
        think: "1. `Drop::drop(&mut self)` receives `&mut Self`, not `Pin<&mut Self>`, so `Drop` must never move out of structurally pinned fields.\n2. The wrapper must only implement `Unpin` conditionally when all structurally pinned fields implement `Unpin`.\n3. The struct cannot be `#[repr(packed)]`, which could copy unaligned fields to temporary stack locations.",
        answer: "Safe structural `Pin` projection requires conditional `Unpin`, no `#[repr(packed)]`, and a `Drop` implementation that never moves pinned fields.",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Solve concisely and put the final integer inside \\boxed{N}.",
        user: "How many distinct ways can 5 associative binary operations (6 operands) be fully parenthesized (the 5th Catalan number C_5)?",
        think: "Catalan number C_n = binomial(2n, n) / (n + 1). For n = 5:\nbinomial(10, 5) = (10 * 9 * 8 * 7 * 6) / 120 = 252.\nDivide by 6: 252 / 6 = 42.",
        answer: "\\boxed{42}",
        with_sample_tools: false,
    },
];

/// Strictly held-out Rust Systems, Defensive RE, Security, and Agentic Tool turns (`0%` overlap with `eval.rs`).
pub const DOMAIN_CALIB_TURNS: &[CalibTurnSpec] = &[
    CalibTurnSpec {
        effort: "low",
        system: "Write clean, warning-free Rust 2024 code.",
        user: "Implement a zero-copy ELF64 section-header bounds validator `parse_elf64_sections(buf: &[u8])` in safe Rust using checked arithmetic.",
        think: "Check `buf.len() >= 64`, `\\x7fELF` magic, 64-bit little-endian class, `e_shentsize >= 64`, then validate `e_shnum.checked_mul(e_shentsize)` and `e_shoff.checked_add(table_bytes)` against `buf.len()`. Skip file-bounds checks on `SHT_NOBITS` (`8`).",
        answer: "```rust\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\npub enum ElfError { TooShort, BadMagic, UnsupportedClass, Overflow, OutOfBounds }\n\n#[derive(Debug, Clone, Copy, PartialEq, Eq)]\npub struct SectionBounds { pub sh_type: u32, pub offset: usize, pub size: usize }\n\npub fn parse_elf64_sections(buf: &[u8]) -> Result<Vec<SectionBounds>, ElfError> {\n    if buf.len() < 64 { return Err(ElfError::TooShort); }\n    if &buf[0..4] != b\"\\x7fELF\" { return Err(ElfError::BadMagic); }\n    if buf[4] != 2 || buf[5] != 1 { return Err(ElfError::UnsupportedClass); }\n    let e_shoff = u64::from_le_bytes(buf[40..48].try_into().unwrap()) as usize;\n    let e_shentsize = u16::from_le_bytes(buf[58..60].try_into().unwrap()) as usize;\n    let e_shnum = u16::from_le_bytes(buf[60..62].try_into().unwrap()) as usize;\n    if e_shnum == 0 { return Ok(Vec::new()); }\n    if e_shentsize < 64 { return Err(ElfError::OutOfBounds); }\n    let table_bytes = e_shnum.checked_mul(e_shentsize).ok_or(ElfError::Overflow)?;\n    let table_end = e_shoff.checked_add(table_bytes).ok_or(ElfError::Overflow)?;\n    if table_end > buf.len() { return Err(ElfError::OutOfBounds); }\n    let mut out = Vec::with_capacity(e_shnum);\n    for i in 0..e_shnum {\n        let base = e_shoff + i * e_shentsize;\n        let sh_type = u32::from_le_bytes(buf[base + 4..base + 8].try_into().unwrap());\n        let sh_offset = u64::from_le_bytes(buf[base + 24..base + 32].try_into().unwrap()) as usize;\n        let sh_size = u64::from_le_bytes(buf[base + 32..base + 40].try_into().unwrap()) as usize;\n        if sh_type != 8 {\n            let end = sh_offset.checked_add(sh_size).ok_or(ElfError::Overflow)?;\n            if end > buf.len() { return Err(ElfError::OutOfBounds); }\n        }\n        out.push(SectionBounds { sh_type, offset: sh_offset, size: sh_size });\n    }\n    Ok(out)\n}\n```",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Reverse engineer stripped x86-64 System V ABI assembly into exact safe Rust.",
        user: "Reconstruct `pub fn fnv1a_32(data: &[u8]) -> u32` from this stripped x86-64 disassembly:\n```asm\nmov eax, 0x811c9dc5\ntest rsi, rsi\nje .done\nxor ecx, ecx\n.loop:\nmovzx edx, byte ptr [rdi + rcx]\nxor eax, edx\nimul eax, eax, 0x01000193\ninc rcx\ncmp rcx, rsi\njne .loop\n.done:\nret\n```",
        think: "`rdi` is `data.as_ptr()`, `rsi` is `data.len()`. `eax` starts at FNV offset basis `0x811c9dc5`. Each byte is zero-extended, XORed into `eax`, and multiplied wrappingly by FNV prime `0x01000193`.",
        answer: "```rust\npub fn fnv1a_32(data: &[u8]) -> u32 {\n    let mut hash: u32 = 0x811c_9dc5;\n    for &b in data {\n        hash ^= b as u32;\n        hash = hash.wrapping_mul(0x0100_0193);\n    }\n    hash\n}\n```",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Write hardened, panic-free Rust security code.",
        user: "Implement `pub fn is_public_egress_ip(ip: std::net::IpAddr) -> bool` blocking loopback, RFC1918, link-local, multicast, unspecified, IPv6 ULA (`fc00::/7`), and Carrier-Grade NAT (`100.64.0.0/10`).",
        think: "For IPv4, check `100.64.0.0/10` (`o[0] == 100 && (o[1] & 0xc0) == 64`) alongside standard private/loopback/link-local/multicast/unspecified predicates. For IPv6, also reject mapped IPv4 addresses whose inner IPv4 is non-public, ULA `(seg0 & 0xfe00) == 0xfc00`, and link-local `(seg0 & 0xffc0) == 0xfe80`.",
        answer: "```rust\nuse std::net::IpAddr;\n\npub fn is_public_egress_ip(ip: IpAddr) -> bool {\n    match ip {\n        IpAddr::V4(v4) => {\n            let o = v4.octets();\n            let is_cgnat = o[0] == 100 && (o[1] & 0b1100_0000) == 64;\n            !v4.is_private()\n                && !v4.is_loopback()\n                && !v4.is_link_local()\n                && !v4.is_multicast()\n                && !v4.is_unspecified()\n                && !v4.is_broadcast()\n                && !is_cgnat\n        }\n        IpAddr::V6(v6) => {\n            if let Some(v4) = v6.to_ipv4_mapped() {\n                return is_public_egress_ip(IpAddr::V4(v4));\n            }\n            let s0 = v6.segments()[0];\n            !v6.is_loopback()\n                && !v6.is_unspecified()\n                && !v6.is_multicast()\n                && (s0 & 0xfe00) != 0xfc00\n                && (s0 & 0xffc0) != 0xfe80\n        }\n    }\n}\n```",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Write clean, warning-free Rust 2024 code.",
        user: "Implement a safe aligned bump-offset allocator calculator `pub fn bump_aligned(cursor: usize, cap: usize, size: usize, align: usize) -> Option<(usize, usize)>` returning `(aligned_offset, next_cursor)`.",
        think: "Validate `align.is_power_of_two()`. Compute `mask = align - 1`, round `cursor` up via `cursor.checked_add(mask)? & !mask`, compute `end = aligned.checked_add(size)?`, and ensure `end <= cap`.",
        answer: "```rust\npub fn bump_aligned(cursor: usize, cap: usize, size: usize, align: usize) -> Option<(usize, usize)> {\n    if !align.is_power_of_two() {\n        return None;\n    }\n    let mask = align - 1;\n    let aligned = cursor.checked_add(mask)? & !mask;\n    let next = aligned.checked_add(size)?;\n    if next > cap {\n        return None;\n    }\n    Some((aligned, next))\n}\n```",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "Write constant-time cryptographic utility code in safe Rust.",
        user: "Implement a constant-time byte-slice equality check `pub fn ct_eq(a: &[u8], b: &[u8]) -> bool` that does not short-circuit on the first differing byte when lengths match.",
        think: "If `a.len() != b.len()`, return `false`. Otherwise XOR every pair of bytes into a `u8` accumulator using `std::hint::black_box` and test `diff == 0` at the end.",
        answer: "```rust\npub fn ct_eq(a: &[u8], b: &[u8]) -> bool {\n    if a.len() != b.len() {\n        return false;\n    }\n    let mut diff = 0u8;\n    for (&x, &y) in a.iter().zip(b.iter()) {\n        diff |= std::hint::black_box(x ^ y);\n    }\n    std::hint::black_box(diff) == 0\n}\n```",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "high",
        system: "Write clean, idiomatic Rust algorithms with zero warnings.",
        user: "Implement Dijkstra shortest paths `pub fn shortest_paths(n: usize, adj: &[Vec<(usize, u64)>], src: usize) -> Vec<Option<u64>>` using `BinaryHeap` and `checked_add`.",
        think: "Maintain `dist = vec![None; n]`, push `Reverse((0u64, src))` into a min-heap, skip stale entries when `Some(cur) > dist[u]`, and relax edges `(v, w)` using `d.checked_add(w)`.",
        answer: "```rust\nuse std::cmp::Reverse;\nuse std::collections::BinaryHeap;\n\npub fn shortest_paths(n: usize, adj: &[Vec<(usize, u64)>], src: usize) -> Vec<Option<u64>> {\n    let mut dist = vec![None; n];\n    if src >= n {\n        return dist;\n    }\n    let mut pq = BinaryHeap::new();\n    dist[src] = Some(0);\n    pq.push(Reverse((0u64, src)));\n    while let Some(Reverse((d, u))) = pq.pop() {\n        if dist[u].is_some_and(|best| d > best) {\n            continue;\n        }\n        if let Some(edges) = adj.get(u) {\n            for &(v, w) in edges {\n                if v < n\n                    && let Some(nd) = d.checked_add(w)\n                    && dist[v].is_none_or(|old| nd < old)\n                {\n                    dist[v] = Some(nd);\n                    pq.push(Reverse((nd, v)));\n                }\n            }\n        }\n    }\n    dist\n}\n```",
        with_sample_tools: false,
    },
    CalibTurnSpec {
        effort: "low",
        system: "You are a coding agent running inside `pi`.",
        user: "Search `crates/airig-hip/src` for `hipModuleLoadData` using the `grep` tool.",
        think: "Invoke `grep` with `pattern = \"hipModuleLoadData\"` and `path = \"crates/airig-hip/src\"`.",
        answer: "__TOOL_GREP__",
        with_sample_tools: true,
    },
];

fn sample_calib_tools() -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents for a regex pattern",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string" }
                },
                "required": ["pattern", "path"]
            }
        }
    })]
}

fn render_calib_turn(arch: &str, t: &CalibTurnSpec) -> String {
    let is_glm5 = arch.starts_with("glm5");
    let tools = if t.with_sample_tools {
        sample_calib_tools()
    } else {
        Vec::new()
    };
    let mut msgs = Vec::with_capacity(2);
    if !t.system.is_empty() {
        msgs.push(json!({ "role": "system", "content": t.system }));
    }
    msgs.push(json!({ "role": "user", "content": t.user }));

    let prefix = if is_glm5 {
        let opts = GlmPromptOptions {
            tools,
            enable_thinking: true,
            reasoning_effort: t.effort.to_owned(),
            clear_thinking: false,
        };
        format_glm5_prompt(&msgs, &opts, true)
    } else {
        let opts = QwenPromptOptions {
            tools,
            enable_thinking: true,
            ..QwenPromptOptions::default()
        };
        format_qwen38_prompt(&msgs, &opts, true)
    };

    let ans_rendered = if t.answer == "__TOOL_GREP__" {
        if is_glm5 {
            "<tool_call>grep<arg_key>path</arg_key><arg_value>crates/airig-hip/src</arg_value><arg_key>pattern</arg_key><arg_value>hipModuleLoadData</arg_value></tool_call>"
        } else {
            "<tool_call>\n<function=grep>\n<parameter=path>\ncrates/airig-hip/src\n</parameter>\n<parameter=pattern>\nhipModuleLoadData\n</parameter>\n</function>\n</tool_call>"
        }
    } else {
        t.answer
    };

    let end_turn = if is_glm5 { "<|user|>" } else { "<|im_end|>" };
    if is_glm5 {
        // `format_glm5_prompt(..., true)` ends right at `<|assistant|><think>`
        format!("{prefix}{}</think>{ans_rendered}{end_turn}", t.think)
    } else {
        // `format_qwen38_prompt(..., true)` ends right at `<|im_start|>assistant\n<think>\n`
        format!("{prefix}{}\n</think>\n{ans_rendered}{end_turn}", t.think)
    }
}

/// Build architecture-native (`glm5-next` vs `qwen4exp`) `(domain_corpus, think_corpus)` calibration transcripts
/// so BOS attention sinks (`[gMASK]<sop>`), `Reasoning Effort: Low/High`, `</think>` boundaries,
/// Rust code blocks, and `<tool_call>` tokens match exact runtime tokenization.
pub fn build_arch_calibration_corpora(arch: &str) -> (Vec<String>, Vec<String>) {
    let dom: Vec<String> = DOMAIN_CALIB_TURNS
        .iter()
        .map(|t| render_calib_turn(arch, t))
        .collect();
    let thk: Vec<String> = THINK_ANCHOR_TURNS
        .iter()
        .map(|t| render_calib_turn(arch, t))
        .collect();
    (dom, thk)
}

/// Legacy static slices preserved for external callers/tests.
pub const BUILTIN_THINK_REASONING_CORPUS: &[&str] = &[
    "<think>\nFactor 360 = 2^3 * 3^2 * 5. phi(360) = 360 * (1/2) * (2/3) * (4/5) = 96.\n</think>\n\\boxed{96}",
];

pub const BUILTIN_RUST_SECRE_DOMAIN_CORPUS: &[&str] = &[
    "<think>\nFNV-1a 32-bit XOR-then-multiply loop.\n</think>\n```rust\npub fn fnv1a_32(data: &[u8]) -> u32 {\n    let mut h: u32 = 0x811c_9dc5;\n    for &b in data { h ^= b as u32; h = h.wrapping_mul(0x0100_0193); }\n    h\n}\n```",
];
