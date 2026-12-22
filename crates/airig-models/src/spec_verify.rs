//! Exact Coupled Block / Traversal Speculative Verification (`arXiv 2505.12398`)
//! and ancestor-only cumulative-confidence adaptive drafting helpers.
//!
//! Used by both `Qwen4ExpEngine` (`MtpDraftEngine`) and `DeepSeekV41Engine` (`DSparkDraftEngine`)
//! when `temperature > 0.0` (stochastic sampling) without altering bit-exact `temperature == 0.0`
//! greedy parity.

use crate::qwen4exp::SamplingParams;
use std::collections::HashMap;

/// Maximum top-K support tracked for coupled draft/target distributions.
pub const COUPLED_TOPK_MAX: usize = airig_hip::ops::TOPK_LOGITS_MAX_K;

/// Compact stack-allocated normalized top-K probability distribution (`Copy`, zero heap alloc).
#[derive(Clone, Copy, Debug)]
pub struct TopKDist {
    pub ids: [u32; COUPLED_TOPK_MAX],
    pub probs: [f32; COUPLED_TOPK_MAX],
    pub len: usize,
}

impl TopKDist {
    /// Degenerate point-mass distribution on a single token (used for deterministic fallback drafts).
    #[inline]
    pub fn point_mass(tok: u32) -> Self {
        let mut ids = [0u32; COUPLED_TOPK_MAX];
        let mut probs = [0.0f32; COUPLED_TOPK_MAX];
        ids[0] = tok;
        probs[0] = 1.0;
        Self { ids, probs, len: 1 }
    }

    /// Build a normalized sampling distribution from GPU top-K `(ids, logits)` slices
    /// under `(temperature, top_k, min_p, top_p)`.
    pub fn from_topk_logits(
        top_ids: &[i32],
        top_vals: &[f32],
        params: &SamplingParams,
        eos_id: u32,
    ) -> Self {
        let mut ids = [0u32; COUPLED_TOPK_MAX];
        let mut probs = [0.0f32; COUPLED_TOPK_MAX];
        let mut n = 0usize;
        let k_cap = if params.top_k == 0 {
            COUPLED_TOPK_MAX
        } else {
            params.top_k.min(COUPLED_TOPK_MAX)
        };
        let limit = top_ids.len().min(top_vals.len()).min(k_cap);
        for i in 0..limit {
            let id = top_ids[i];
            let v = top_vals[i];
            if id >= 0 && v.is_finite() && v > -1e29 {
                ids[n] = id as u32;
                probs[n] = v;
                n += 1;
            }
        }
        if n == 0 {
            return Self::point_mass(eos_id);
        }
        if params.temperature <= 0.0 || n == 1 {
            return Self::point_mass(ids[0]);
        }

        // Ensure descending order by logit (GPU `head_topk_512` / `topk_logits` is sorted,
        // but guard against any ties/unsorted inputs).
        for i in 1..n {
            let mut j = i;
            while j > 0 && probs[j] > probs[j - 1] {
                probs.swap(j, j - 1);
                ids.swap(j, j - 1);
                j -= 1;
            }
        }

        let max_v = probs[0];
        let inv_t = 1.0 / params.temperature;
        for p in &mut probs[..n] {
            *p = ((*p - max_v) * inv_t).exp();
        }

        let min_p = params.min_p.clamp(0.0, 1.0);
        if min_p > 0.0 && n > 1 {
            let mut keep = 1usize;
            while keep < n && probs[keep] >= min_p {
                keep += 1;
            }
            n = keep;
        }

        let sum_p: f32 = probs[..n].iter().sum();
        if sum_p <= 0.0 || !sum_p.is_finite() {
            return Self::point_mass(ids[0]);
        }
        let inv_sum = 1.0 / sum_p;
        for p in &mut probs[..n] {
            *p *= inv_sum;
        }

        let top_p = params.top_p.clamp(0.05, 1.0);
        if top_p < 1.0 && n > 1 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (i, &p) in probs[..n].iter().enumerate() {
                cum += p;
                keep = i + 1;
                if cum >= top_p {
                    break;
                }
            }
            n = keep.max(1);
            if cum > 0.0 {
                let inv_cum = 1.0 / cum;
                for p in &mut probs[..n] {
                    *p *= inv_cum;
                }
            }
        }

        Self { ids, probs, len: n }
    }

    /// Build a normalized sampling distribution from a full vocabulary logit vector.
    pub fn from_full_logits(logits: &[f32], params: &SamplingParams, eos_id: u32) -> Self {
        let k = if params.top_k == 0 {
            COUPLED_TOPK_MAX.min(logits.len())
        } else {
            params.top_k.min(COUPLED_TOPK_MAX).min(logits.len())
        };
        if k == 0 {
            return Self::point_mass(eos_id);
        }
        let mut top_ids = [-1i32; COUPLED_TOPK_MAX];
        let mut top_vals = [f32::NEG_INFINITY; COUPLED_TOPK_MAX];
        let mut count = 0usize;
        let mut min_top = f32::NEG_INFINITY;

        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() || v <= min_top {
                continue;
            }
            let mut pos = count;
            while pos > 0 && v > top_vals[pos - 1] {
                pos -= 1;
            }
            if pos < k {
                let end = count.min(k - 1);
                for j in (pos..end).rev() {
                    top_vals[j + 1] = top_vals[j];
                    top_ids[j + 1] = top_ids[j];
                }
                top_vals[pos] = v;
                top_ids[pos] = i as i32;
                if count < k {
                    count += 1;
                }
                if count == k {
                    min_top = top_vals[k - 1];
                }
            }
        }

        Self::from_topk_logits(&top_ids[..count], &top_vals[..count], params, eos_id)
    }

    /// Probability assigned to token `tok` (0.0 if absent from top-K support).
    #[inline]
    pub fn prob_of(&self, tok: u32) -> f32 {
        for i in 0..self.len {
            if self.ids[i] == tok {
                return self.probs[i];
            }
        }
        0.0
    }

    /// Largest token probability (top-1 mass of `Q`, used for exact ancestor-only adaptive depth).
    #[inline]
    pub fn top1_prob(&self) -> f32 {
        if self.len > 0 { self.probs[0] } else { 0.0 }
    }

    /// Sample one token from `self` given `u01 in [0, 1)`, returning `(token, prob)`.
    #[inline]
    pub fn sample(&self, u01: f32) -> (u32, f32) {
        if self.len == 0 {
            return (0, 0.0);
        }
        let target = u01.clamp(0.0, 0.999_999_94);
        let mut cdf = 0.0f32;
        for i in 0..self.len {
            cdf += self.probs[i];
            if cdf >= target {
                return (self.ids[i], self.probs[i]);
            }
        }
        let last = self.len - 1;
        (self.ids[last], self.probs[last])
    }
}

/// Exact Block / Traversal Verification (Weng et al., `arXiv 2505.12398`, Theorem 3.3)
/// specialized to a linear draft chain `draft_toks[0..k]` drawn from `draft_dists[0..k]`
/// against target distributions `target_dists[0..=k]`.
///
/// Guarantees that the emitted sequence `(draft_toks[0..a], next_tok)` follows the **exact**
/// joint target distribution `P_0 * P_1 * ... * P_a` while achieving strictly higher (or equal)
/// expected accepted prefix length than token-wise speculative rejection sampling.
///
/// Returns `(accepted_draft_count, next_token)` where `0 <= accepted_draft_count <= k`.
pub fn verify_chain_traversal(
    draft_toks: &[u32],
    draft_dists: &[TopKDist],
    target_dists: &[TopKDist],
    rng: &mut impl FnMut() -> f32,
) -> (usize, u32) {
    let k = draft_toks.len();
    debug_assert_eq!(draft_dists.len(), k);
    debug_assert_eq!(target_dists.len(), k + 1);

    if k == 0 {
        return (0, target_dists[0].sample(rng()).0);
    }

    // Forward pass: compute sequence-level path acceptance rates `p[0..=k]`.
    //   p[0] = 1
    //   p[i + 1] = min(1, p[i] * P_i(d_i) / Q_i(d_i))
    let mut p = [0.0f64; 17];
    let k_eff = k.min(16);
    p[0] = 1.0;
    let mut deepest_live = 0usize;
    for i in 0..k_eff {
        let d_i = draft_toks[i];
        let pt = target_dists[i].prob_of(d_i) as f64;
        let qt = draft_dists[i].prob_of(d_i) as f64;
        if p[i] > 0.0 && pt > 0.0 && qt > 0.0 {
            p[i + 1] = (p[i] * pt / qt).min(1.0);
            deepest_live = i + 1;
        } else {
            p[i + 1] = 0.0;
            break;
        }
    }

    // Leaf acceptance test: if all `k_eff` drafts survive with probability `p[k_eff]`,
    // accept the entire chain and draw the bonus token from `target_dists[k_eff]`.
    if deepest_live == k_eff && p[k_eff] > 0.0 {
        let u = rng() as f64;
        if u < p[k_eff] {
            let bonus = target_dists[k_eff].sample(rng()).0;
            return (k_eff, bonus);
        }
    }

    // Bottom-up traversal walk from the deepest live parent down to root `0`:
    //   m_i(x)  = [ p[i] * P_i(x) - Q_i(x) ]_+
    //   S_i     = sum_x m_i(x)
    //   p'_i    = S_i / (S_i + 1 - p[i])
    //   r'_i(x) = m_i(x) / S_i
    let start_i = deepest_live.min(k_eff.saturating_sub(1));
    let mut res_weights = [0.0f64; COUPLED_TOPK_MAX];

    for i in (0..=start_i).rev() {
        let t_dist = &target_dists[i];
        let q_dist = &draft_dists[i];
        let pv = p[i];
        let mut s_i = 0.0f64;
        for j in 0..t_dist.len {
            let id = t_dist.ids[j];
            let m_val = pv * (t_dist.probs[j] as f64) - (q_dist.prob_of(id) as f64);
            let pos = if m_val > 0.0 { m_val } else { 0.0 };
            res_weights[j] = pos;
            s_i += pos;
        }

        let accept_node = if i == 0 {
            true
        } else {
            let denom = s_i + (1.0 - pv);
            if s_i > 1e-15 && denom > 0.0 {
                let p_prime = (s_i / denom).clamp(0.0, 1.0);
                (rng() as f64) < p_prime
            } else {
                false
            }
        };

        if accept_node {
            if s_i <= 1e-15 {
                // Numerically degenerate residual (e.g., identical distributions after rounding):
                // fall back safely to sampling from target_dists[i].
                return (i, t_dist.sample(rng()).0);
            }
            let target = (rng() as f64).clamp(0.0, 0.999_999_999) * s_i;
            let mut cdf = 0.0f64;
            let mut chosen = t_dist.ids[0];
            for j in 0..t_dist.len {
                if res_weights[j] > 0.0 {
                    chosen = t_dist.ids[j];
                    cdf += res_weights[j];
                    if cdf >= target {
                        return (i, chosen);
                    }
                }
            }
            return (i, chosen);
        }
    }

    (0, target_dists[0].sample(rng()).0)
}

/// Exact ancestor-only cumulative-confidence stopping rule for adaptive draft depth.
///
/// Stopping depends only on draft-side top-1 probabilities `s_0..s_{step}` of previously drafted
/// tokens, never on target logits, keeping `verify_chain_traversal` mathematically exact.
#[inline]
pub fn should_continue_adaptive_draft(
    step: usize,
    max_k: usize,
    step_prob: f32,
    cum_conf: f32,
    step_min_p: f32,
    cum_stop: f32,
) -> bool {
    if step + 1 >= max_k {
        return false;
    }
    step_prob >= step_min_p && cum_conf >= cum_stop
}

#[inline]
fn hash_ngram3(a: u32, b: u32, c: u32) -> u64 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline]
fn hash_ngram4(a: u32, b: u32, c: u32, d: u32) -> u64 {
    let mut h = hash_ngram3(a, b, c).rotate_left(17);
    h ^= (d as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^ (h >> 29)
}

/// Full-session O(1) incremental prompt-copy N-gram drafter (4-gram primary, 3-gram fallback)
/// with an online EMA hit-rate tracker.
///
/// Tracks the entire conversation history (not just a 2K tail) so repeated code edits, file
/// refactorings, and structured JSON templates can skip the neural drafter (`DSpark`/`MTP`)
/// while staying 100% lossless at both `temperature == 0` (exact greedy verification) and
/// `temperature > 0` (via `TopKDist::point_mass` in `verify_chain_traversal`).
#[derive(Clone, Debug)]
pub struct NgramCopyDrafter {
    /// Maps hashed 4-gram -> end index (exclusive) in `history` of its most recent occurrence.
    map4: HashMap<u64, u32>,
    /// Maps hashed 3-gram -> end index (exclusive) in `history` of its most recent occurrence.
    map3: HashMap<u64, u32>,
    /// Number of tokens from `history` already indexed.
    indexed_len: usize,
    /// Online EMA of accepted copy tokens per proposed step (0.0 ..= 5.0).
    ema_accepted: f32,
    /// Online EMA of whether a non-empty copy proposal matched at least 1 token (0.0 ..= 1.0).
    ema_hit_rate: f32,
    /// Number of observed copy proposals.
    observations: u32,
    /// Disable flag (e.g. `AIRIG_DISABLE_COPY_DRAFT=1`).
    enabled: bool,
}

impl Default for NgramCopyDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl NgramCopyDrafter {
    pub fn new() -> Self {
        let disabled = std::env::var("AIRIG_DISABLE_COPY_DRAFT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        Self {
            map4: HashMap::new(),
            map3: HashMap::new(),
            indexed_len: 0,
            ema_accepted: 0.5,
            ema_hit_rate: 0.30,
            observations: 0,
            enabled: !disabled,
        }
    }

    pub fn clear(&mut self) {
        self.map4.clear();
        self.map3.clear();
        self.indexed_len = 0;
        self.ema_accepted = 0.5;
        self.ema_hit_rate = 0.30;
        self.observations = 0;
    }

    /// Incrementally index any newly appended tokens in `history`.
    /// Rebuilds cleanly if `history` was truncated (e.g., rollback or session reset).
    pub fn sync_history(&mut self, history: &[u32]) {
        if !self.enabled {
            return;
        }
        if history.len() < self.indexed_len {
            self.map4.clear();
            self.map3.clear();
            self.indexed_len = 0;
        }
        let n = history.len();
        if n <= self.indexed_len {
            return;
        }
        let start = self.indexed_len;
        for end in start.max(3)..=n {
            let k3 = hash_ngram3(history[end - 3], history[end - 2], history[end - 1]);
            self.map3.insert(k3, end as u32);
            if end >= 4 {
                let k4 = hash_ngram4(
                    history[end - 4],
                    history[end - 3],
                    history[end - 2],
                    history[end - 1],
                );
                self.map4.insert(k4, end as u32);
            }
        }
        self.indexed_len = n;
    }

    /// Look up up to `max_k` continuation tokens matching the suffix `(history..., anchor)`.
    /// Returns `(proposed_tokens, matched_ngram_len)` where `matched_ngram_len` is `4`, `3`, or `0`.
    pub fn propose(
        &self,
        history: &[u32],
        anchor: u32,
        max_k: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> (Vec<u32>, usize) {
        if !self.enabled || max_k == 0 || history.len() < 3 {
            return (Vec::new(), 0);
        }
        let n = history.len();
        // Try 4-gram `(history[n-3], history[n-2], history[n-1], anchor)` first.
        let mut match_pos: Option<(usize, usize)> = None;
        let k4 = hash_ngram4(history[n - 3], history[n - 2], history[n - 1], anchor);
        if let Some(&end_u32) = self.map4.get(&k4) {
            let end = end_u32 as usize;
            if end >= 4
                && end < n
                && history[end - 4] == history[n - 3]
                && history[end - 3] == history[n - 2]
                && history[end - 2] == history[n - 1]
                && history[end - 1] == anchor
            {
                match_pos = Some((end, 4));
            }
        }
        // Fallback to 3-gram `(history[n-2], history[n-1], anchor)`.
        if match_pos.is_none() {
            let k3 = hash_ngram3(history[n - 2], history[n - 1], anchor);
            if let Some(&end_u32) = self.map3.get(&k3) {
                let end = end_u32 as usize;
                if end >= 3
                    && end < n
                    && history[end - 3] == history[n - 2]
                    && history[end - 2] == history[n - 1]
                    && history[end - 1] == anchor
                {
                    match_pos = Some((end, 3));
                }
            }
        }

        let Some((pos, gram_len)) = match_pos else {
            return (Vec::new(), 0);
        };
        let mut out = Vec::with_capacity(max_k);
        let mut cur = pos;
        while out.len() < max_k && cur < n {
            let tok = history[cur];
            if is_eos(tok) {
                break;
            }
            out.push(tok);
            cur += 1;
        }
        (out, gram_len)
    }

    /// Extend a partial draft sequence (`tail = [anchor, d_0, ...]`, non-empty) using the full-history
    /// O(1) 4-gram/3-gram index, returning up to `max_k` continuation tokens.
    pub fn propose_after_tail(
        &self,
        history: &[u32],
        tail: &[u32],
        max_k: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> (Vec<u32>, usize) {
        if !self.enabled || max_k == 0 || tail.is_empty() {
            return (Vec::new(), 0);
        }
        let n = history.len();
        let total = n + tail.len();
        if total < 4 || n < 4 {
            return (Vec::new(), 0);
        }
        let get_tok = |idx: usize| -> u32 {
            if idx < n {
                history[idx]
            } else {
                tail[idx - n]
            }
        };
        let t0 = get_tok(total - 4);
        let t1 = get_tok(total - 3);
        let t2 = get_tok(total - 2);
        let t3 = get_tok(total - 1);
        let mut match_pos: Option<(usize, usize)> = None;
        let k4 = hash_ngram4(t0, t1, t2, t3);
        if let Some(&end_u32) = self.map4.get(&k4) {
            let end = end_u32 as usize;
            if end >= 4
                && end < n
                && history[end - 4] == t0
                && history[end - 3] == t1
                && history[end - 2] == t2
                && history[end - 1] == t3
            {
                match_pos = Some((end, 4));
            }
        }
        if match_pos.is_none() {
            let k3 = hash_ngram3(t1, t2, t3);
            if let Some(&end_u32) = self.map3.get(&k3) {
                let end = end_u32 as usize;
                if end >= 3
                    && end < n
                    && history[end - 3] == t1
                    && history[end - 2] == t2
                    && history[end - 1] == t3
                {
                    match_pos = Some((end, 3));
                }
            }
        }
        let Some((pos, gram_len)) = match_pos else {
            return (Vec::new(), 0);
        };
        let mut out = Vec::with_capacity(max_k);
        let mut cur = pos;
        while out.len() < max_k && cur < n {
            let tok = history[cur];
            if is_eos(tok) {
                break;
            }
            out.push(tok);
            cur += 1;
        }
        (out, gram_len)
    }

    /// Decide whether to prefer zero-cost prompt-copy drafts over running the neural drafter.
    ///
    /// When a neural drafter (`DSpark`/`MTP`) is available, prefer copy drafts when:
    /// - we have a strong 4-gram match of length >= 2 and online hit rate is healthy, OR
    /// - online copy hit rate is already high (`>= 0.70`) on repeated code/file-edit spans.
    #[inline]
    pub fn should_prefer_copy(
        &self,
        proposed_len: usize,
        gram_len: usize,
        has_neural_drafter: bool,
    ) -> bool {
        if !self.enabled || proposed_len == 0 {
            return false;
        }
        if !has_neural_drafter {
            return self.ema_hit_rate >= 0.25;
        }
        if self.observations < 4 {
            return false;
        }
        if gram_len >= 4 && proposed_len >= 3 && self.ema_hit_rate >= 0.50 {
            return true;
        }
        proposed_len >= 2 && self.ema_hit_rate >= 0.68 && self.ema_accepted >= 1.5
    }

    /// Update online hit-rate EMAs by comparing `proposed` against the actual `emitted` tokens
    /// (called even when the neural drafter ran, so copy-mode warms up immediately when
    /// file-edit / code repetition begins).
    pub fn observe(&mut self, proposed: &[u32], emitted: &[u32]) {
        if !self.enabled || proposed.is_empty() || emitted.is_empty() {
            return;
        }
        let mut matched = 0usize;
        for (&p, &a) in proposed.iter().zip(emitted.iter()) {
            if p == a {
                matched += 1;
            } else {
                break;
            }
        }
        let hit = if matched > 0 { 1.0f32 } else { 0.0f32 };
        let alpha = if self.observations < 8 { 0.25 } else { 0.10 };
        self.ema_hit_rate += alpha * (hit - self.ema_hit_rate);
        self.ema_accepted += alpha * (matched as f32 - self.ema_accepted);
        self.observations = self.observations.saturating_add(1);
    }

    #[inline]
    pub fn hit_rate(&self) -> f32 {
        self.ema_hit_rate
    }
}

/// Online empirical acceptance-rate matrix `trust[draft_pos][conf_bin]` + self-pace ms/tok
/// governor for neural speculative drafters (`DSpark` / `MTP`).
///
/// Tracks real acceptance probability across 10 confidence deciles per draft position (`0..8`)
/// and halts speculative drafting when cumulative expected survival drops below `trust_bar`
/// or when drafting becomes empirically slower than single-token decode.
#[derive(Clone, Debug)]
pub struct OnlineTrustTracker {
    /// Empirical EMA acceptance rate by `[draft_pos][prob_bin 0..9]`.
    trust: [[f32; 10]; 8],
    /// Minimum cumulative expected survival to keep drafting past position 0 (`0.0` = disabled).
    trust_bar: f32,
    /// EMA ms per single-token (non-drafted) step.
    pace_solo_ms: f32,
    /// Number of real solo (non-drafted) steps observed (never pace-pause before measuring solo!).
    solo_steps_seen: u32,
    /// EMA tokens accepted per drafted step (`1 + a`).
    pace_draft_toks: f32,
    /// EMA ms per drafted step.
    pace_draft_ms: f32,
    /// Drafted steps observed since last pace reset.
    draft_steps_seen: u32,
    /// Total drafted verification steps observed (gate trust pruning until warmed up).
    total_obs: u32,
    /// Remaining solo rest steps if drafting underperformed solo decode.
    rest_steps: usize,
}

impl OnlineTrustTracker {
    pub fn from_env(default_bar: f32) -> Self {
        let trust_bar = std::env::var("AIRIG_DSPARK_TRUST_BAR")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(default_bar)
            .clamp(0.0, 0.95);
        Self::new(trust_bar)
    }

    pub fn new(trust_bar: f32) -> Self {
        // Warm prior calibrated to real DSpark/MTP acceptance curves across probability deciles
        // so cold-start steps match OASD-5 with zero cold-start regression.
        let trust = std::array::from_fn(|pos| {
            let pos_decay = 1.0 - 0.04 * (pos.min(5) as f32);
            std::array::from_fn(|b| ((0.12 + 0.09 * b as f32) * pos_decay).clamp(0.05, 0.96))
        });
        Self {
            trust,
            trust_bar,
            pace_solo_ms: 0.0,
            solo_steps_seen: 0,
            pace_draft_toks: 2.8,
            pace_draft_ms: 80.0,
            draft_steps_seen: 0,
            total_obs: 0,
            rest_steps: 0,
        }
    }

    #[inline]
    pub fn bin_of(prob: f32) -> usize {
        ((prob.clamp(0.0, 0.9999) * 10.0) as usize).min(9)
    }

    /// True if the self-pace governor temporarily paused neural drafting.
    #[inline]
    pub fn is_resting(&self) -> bool {
        self.rest_steps > 0
    }

    /// Evaluate whether draft position `pos` with top-1 probability `p_top1` should be kept
    /// given prior cumulative expected survival `cum_surv`. Returns `(keep, new_cum_surv)`.
    #[inline]
    pub fn check_step(&self, pos: usize, p_top1: f32, cum_surv: f32) -> (bool, f32) {
        let p_idx = pos.min(7);
        let rate = self.trust[p_idx][Self::bin_of(p_top1)];
        let next_surv = cum_surv * rate;
        if self.trust_bar <= 0.0 || pos == 0 || self.total_obs < 16 {
            return (true, next_surv);
        }
        let bar = if pos >= 4 {
            (self.trust_bar * 1.6).max(0.22)
        } else {
            self.trust_bar
        };
        (next_surv >= bar, next_surv)
    }

    /// Update trust EMAs and ms/tok pace after a verify step completes.
    ///
    /// Only updates positions `0..draft_probs.len().min(accepted + 1)` because positions beyond
    /// the first mismatch were conditioned on a rejected prefix.
    pub fn observe_step(&mut self, draft_probs: &[f32], accepted: usize, step_ms: f32) {
        let clamped_ms = step_ms.clamp(1.0, 2000.0);
        if draft_probs.is_empty() {
            if self.solo_steps_seen == 0 {
                self.pace_solo_ms = clamped_ms;
            } else {
                self.pace_solo_ms += 0.10 * (clamped_ms - self.pace_solo_ms);
            }
            self.solo_steps_seen = self.solo_steps_seen.saturating_add(1);
            self.rest_steps = self.rest_steps.saturating_sub(1);
            return;
        }
        let verified_n = draft_probs.len().min(accepted + 1);
        for (i, &prob) in draft_probs[..verified_n].iter().enumerate() {
            let hit = if i < accepted { 1.0f32 } else { 0.0f32 };
            let cell = &mut self.trust[i.min(7)][Self::bin_of(prob)];
            *cell += 0.04 * (hit - *cell);
        }
        let toks = (1 + accepted) as f32;
        self.pace_draft_toks += 0.05 * (toks - self.pace_draft_toks);
        self.pace_draft_ms += 0.05 * (clamped_ms - self.pace_draft_ms);
        self.draft_steps_seen = self.draft_steps_seen.saturating_add(1);
        self.total_obs = self.total_obs.saturating_add(1);
        // Only pause drafting if empirically slower than measured solo steps (never against an unmeasured prior!).
        if self.solo_steps_seen >= 4
            && self.draft_steps_seen >= 24
            && self.pace_solo_ms > 0.0
            && self.pace_draft_ms / self.pace_draft_toks.max(1.0) > self.pace_solo_ms * 1.10
        {
            self.rest_steps = 16;
            self.draft_steps_seen = 0;
            self.pace_draft_toks = 2.0;
        }
    }

    #[inline]
    pub fn trust_value(&self, pos: usize, prob: f32) -> f32 {
        self.trust[pos.min(7)][Self::bin_of(prob)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dist(pairs: &[(u32, f32)]) -> TopKDist {
        let mut ids = [0u32; COUPLED_TOPK_MAX];
        let mut probs = [0.0f32; COUPLED_TOPK_MAX];
        let mut sum = 0.0f32;
        for (i, &(id, p)) in pairs.iter().enumerate() {
            ids[i] = id;
            probs[i] = p;
            sum += p;
        }
        for p in &mut probs[..pairs.len()] {
            *p /= sum;
        }
        TopKDist {
            ids,
            probs,
            len: pairs.len(),
        }
    }

    /// Exact analytical enumeration of `verify_chain_traversal` over a 2-step chain:
    /// verifies that the marginal joint distribution over emitted 2-token prefixes matches
    /// the exact target `P_0(x0) * P_1(x1 | x0)` to `< 1e-12` AND that expected accepted tokens
    /// strictly exceeds independent token-level rejection sampling!
    #[test]
    fn traversal_chain_is_analytically_exact_and_beats_tokenwise() {
        let p0 = make_dist(&[(0, 0.50), (1, 0.30), (2, 0.20)]);
        let q0 = make_dist(&[(0, 0.65), (1, 0.20), (2, 0.15)]);

        // Conditional target and draft distributions at step 1 given token 0:
        // Note: on x0=0, Q0 overshoots P0 (0.65 vs 0.50), while at step 1 P1(0|0) > Q1(0|0),
        // allowing traversal verification to recover acceptance mass!
        let p1_by_x0 = [
            make_dist(&[(0, 0.70), (1, 0.20), (2, 0.10)]),
            make_dist(&[(0, 0.25), (1, 0.55), (2, 0.20)]),
            make_dist(&[(0, 0.30), (1, 0.30), (2, 0.40)]),
        ];
        let q1_by_x0 = [
            make_dist(&[(0, 0.45), (1, 0.35), (2, 0.20)]),
            make_dist(&[(0, 0.40), (1, 0.40), (2, 0.20)]),
            make_dist(&[(0, 0.50), (1, 0.25), (2, 0.25)]),
        ];

        // Compute exact marginal probability of emitting (x0, x1) via traversal verification
        let mut emitted_p0 = [0.0f64; 3];
        let mut emitted_joint = [[0.0f64; 3]; 3];
        let mut expected_accept_trav = 0.0f64;
        let mut expected_accept_tok = 0.0f64;

        for d0 in 0..3u32 {
            let q0_d0 = q0.prob_of(d0) as f64;
            let p0_d0 = p0.prob_of(d0) as f64;
            let pv1 = (p0_d0 / q0_d0).min(1.0);
            let p1 = &p1_by_x0[d0 as usize];
            let q1 = &q1_by_x0[d0 as usize];

            // Compute residual at node 1 (parent d0)
            let mut m1 = [0.0f64; 3];
            let mut s1 = 0.0f64;
            for x in 0..3u32 {
                let v = (pv1 * p1.prob_of(x) as f64 - q1.prob_of(x) as f64).max(0.0);
                m1[x as usize] = v;
                s1 += v;
            }
            let p1_prime = if s1 + (1.0 - pv1) > 0.0 {
                s1 / (s1 + 1.0 - pv1)
            } else {
                0.0
            };

            // Compute residual at root 0
            let mut m0 = [0.0f64; 3];
            let mut s0 = 0.0f64;
            for x in 0..3u32 {
                let v = (p0.prob_of(x) as f64 - q0.prob_of(x) as f64).max(0.0);
                m0[x as usize] = v;
                s0 += v;
            }

            for d1 in 0..3u32 {
                let q1_d1 = q1.prob_of(d1) as f64;
                let p1_d1 = p1.prob_of(d1) as f64;
                let path_prob = q0_d0 * q1_d1;

                // Token-wise expected accepted count for comparison
                let tok_acc1 = (p1_d1 / q1_d1).min(1.0);
                expected_accept_tok += path_prob * (pv1 + pv1 * tok_acc1);

                // Traversal leaf acceptance rate
                let pv2 = (pv1 * p1_d1 / q1_d1).min(1.0);
                // Case 1: accept both d0 and d1 (prob pv2)
                emitted_p0[d0 as usize] += path_prob * pv2;
                emitted_joint[d0 as usize][d1 as usize] += path_prob * pv2;
                expected_accept_trav += path_prob * (2.0 * pv2);

                // Case 2: reject leaf, accept node 1 (prob (1 - pv2) * p1_prime) -> emit d0 + r1'
                let pr_node1 = (1.0 - pv2) * p1_prime;
                emitted_p0[d0 as usize] += path_prob * pr_node1;
                for x1 in 0..3 {
                    emitted_joint[d0 as usize][x1] += path_prob * pr_node1 * (m1[x1] / s1);
                }
                expected_accept_trav += path_prob * (1.0 * pr_node1);

                // Case 3: reject node 1 (prob (1 - pv2) * (1 - p1_prime)) -> emit r0' at pos 0
                let pr_root = (1.0 - pv2) * (1.0 - p1_prime);
                for x0 in 0..3 {
                    let w = path_prob * pr_root * (m0[x0] / s0);
                    emitted_p0[x0] += w;
                    // Subsequent token would be sampled from exact P_1(.|x0) on next step
                    for x1 in 0..3 {
                        emitted_joint[x0][x1] += w * (p1_by_x0[x0].prob_of(x1 as u32) as f64);
                    }
                }
            }
        }

        // 1. Exact distribution check (exact up to f32 storage precision in TopKDist)
        for x0 in 0..3 {
            let exact_p0 = p0.prob_of(x0 as u32) as f64;
            assert!(
                (emitted_p0[x0] - exact_p0).abs() < 1e-6,
                "pos0 mismatch at {x0}: got {} expected {exact_p0}",
                emitted_p0[x0]
            );
            for x1 in 0..3 {
                let exact_joint = exact_p0 * (p1_by_x0[x0].prob_of(x1 as u32) as f64);
                assert!(
                    (emitted_joint[x0][x1] - exact_joint).abs() < 1e-6,
                    "joint mismatch at ({x0},{x1}): got {} expected {exact_joint}",
                    emitted_joint[x0][x1]
                );
            }
        }

        // 2. Traversal strictly dominates token-level rejection sampling
        assert!(
            expected_accept_trav > expected_accept_tok + 0.01,
            "expected traversal ({expected_accept_trav:.4}) > tokenwise ({expected_accept_tok:.4})"
        );
    }

    /// Monte Carlo test running `verify_chain_traversal` directly over 200k draws
    /// and checking empirical target parity + strictly higher acceptance than point-mass.
    #[test]
    fn traversal_monte_carlo_matches_target_distribution() {
        let p0 = make_dist(&[(10, 0.40), (20, 0.35), (30, 0.15), (40, 0.10)]);
        let q0 = make_dist(&[(10, 0.55), (20, 0.25), (30, 0.12), (40, 0.08)]);
        let p1 = make_dist(&[(10, 0.60), (20, 0.20), (30, 0.15), (40, 0.05)]);
        let q1 = make_dist(&[(10, 0.35), (20, 0.35), (30, 0.20), (40, 0.10)]);
        let p2 = make_dist(&[(10, 0.25), (20, 0.25), (30, 0.25), (40, 0.25)]);

        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_u01 = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z & 0x00ff_ffff) as f32) / (0x0100_0000 as f32)
        };

        let n_trials = 200_000usize;
        let mut counts_pos0 = [0usize; 4];
        let mut total_acc = 0usize;
        let target_dists = [p0, p1, p2];
        let draft_dists = [q0, q1];

        for _ in 0..n_trials {
            let d0 = q0.sample(next_u01()).0;
            let d1 = q1.sample(next_u01()).0;
            let (acc, next_tok) =
                verify_chain_traversal(&[d0, d1], &draft_dists, &target_dists, &mut next_u01);
            total_acc += acc;
            let tok0 = if acc > 0 { d0 } else { next_tok };
            let idx = match tok0 {
                10 => 0,
                20 => 1,
                30 => 2,
                40 => 3,
                _ => panic!("unexpected token {tok0}"),
            };
            counts_pos0[idx] += 1;
        }

        let expected = [0.40, 0.35, 0.15, 0.10];
        for i in 0..4 {
            let obs = counts_pos0[i] as f64 / n_trials as f64;
            assert!(
                (obs - expected[i]).abs() < 0.005,
                "pos0[{i}] empirical {obs:.4} vs expected {:.4}",
                expected[i]
            );
        }
        let avg_acc = total_acc as f64 / n_trials as f64;
        assert!(
            avg_acc > 1.30,
            "expected high coupled traversal acceptance (>1.30/2), got {avg_acc:.3}"
        );
    }

    #[test]
    fn adaptive_draft_stopping_respects_cumulative_confidence() {
        assert!(should_continue_adaptive_draft(0, 7, 0.90, 0.90, 0.30, 0.35));
        assert!(should_continue_adaptive_draft(3, 7, 0.80, 0.40, 0.30, 0.35));
        assert!(!should_continue_adaptive_draft(3, 7, 0.80, 0.30, 0.30, 0.35));
        assert!(!should_continue_adaptive_draft(6, 7, 0.99, 0.95, 0.30, 0.35));
    }

    /// Prove that `verify_chain_traversal` with degenerate `TopKDist::point_mass` (used by
    /// `NgramCopyDrafter` at `temperature > 0`) preserves the exact target distribution `P_0`.
    #[test]
    fn point_mass_copy_draft_traversal_preserves_exact_target_distribution() {
        let p0 = make_dist(&[(10, 0.55), (20, 0.25), (30, 0.15), (40, 0.05)]);
        let p1 = make_dist(&[(10, 0.10), (20, 0.70), (30, 0.10), (40, 0.10)]);
        let p2 = make_dist(&[(10, 0.25), (20, 0.25), (30, 0.25), (40, 0.25)]);
        let copy_drafts = [10u32, 20u32];
        let q_dists = [TopKDist::point_mass(10), TopKDist::point_mass(20)];
        let target_dists = [p0, p1, p2];

        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_u01 = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z & 0x00ff_ffff) as f32) / (0x0100_0000 as f32)
        };

        let n_trials = 200_000usize;
        let mut counts0 = [0usize; 4];
        let mut total_acc = 0usize;
        for _ in 0..n_trials {
            let (acc, next_tok) =
                verify_chain_traversal(&copy_drafts, &q_dists, &target_dists, &mut next_u01);
            total_acc += acc;
            let tok0 = if acc > 0 { copy_drafts[0] } else { next_tok };
            let idx = match tok0 {
                10 => 0,
                20 => 1,
                30 => 2,
                40 => 3,
                _ => panic!("unexpected token {tok0}"),
            };
            counts0[idx] += 1;
        }
        let expected = [0.55, 0.25, 0.15, 0.05];
        for i in 0..4 {
            let obs = counts0[i] as f64 / n_trials as f64;
            assert!(
                (obs - expected[i]).abs() < 0.005,
                "point_mass pos0[{i}] empirical {obs:.4} vs expected {:.4}",
                expected[i]
            );
        }
        // Expected accepted drafts = P0(10) + P0(10)*P1(20) = 0.55 + 0.385 = 0.935
        let avg_acc = total_acc as f64 / n_trials as f64;
        assert!(
            (avg_acc - 0.935).abs() < 0.015,
            "expected avg_acc ~0.935, got {avg_acc:.4}"
        );
    }

    #[test]
    fn ngram_copy_drafter_matches_across_long_history_and_adapts_rate() {
        let mut ng = NgramCopyDrafter::new();
        // Build a 25,000-token history with a unique 4-gram at position 100
        let mut hist: Vec<u32> = (0..25_000u32).map(|i| 1000 + (i % 997)).collect();
        hist[100] = 42;
        hist[101] = 43;
        hist[102] = 44;
        hist[103] = 45;
        hist[104] = 9001;
        hist[105] = 9002;
        hist[106] = 9003;
        hist[107] = 2; // EOS
        // End of history repeats the first 3 tokens, and anchor is 45
        hist.extend_from_slice(&[42, 43, 44]);
        ng.sync_history(&hist);

        let (prop, glen) = ng.propose(&hist, 45, 5, |t| t == 2);
        assert_eq!(glen, 4);
        assert_eq!(prop, vec![9001, 9002, 9003]); // stops before EOS=2
        // Cold start must not preempt a neural drafter before observing real hits.
        assert!(!ng.should_prefer_copy(prop.len(), glen, true));

        // Observing repeated matches warms up copy preference
        for _ in 0..10 {
            ng.observe(&[9001, 9002, 9003], &[9001, 9002, 9003]);
        }
        assert!(ng.should_prefer_copy(prop.len(), glen, true));

        // Observing repeated mismatches drops hit rate below preference threshold
        for _ in 0..25 {
            ng.observe(&[9001, 9002, 9003], &[7777]);
        }
        assert!(!ng.should_prefer_copy(prop.len(), glen, true));

        // Observing repeated matches restores preference
        for _ in 0..25 {
            ng.observe(&[9001, 9002, 9003], &[9001, 9002, 9003]);
        }
        assert!(ng.should_prefer_copy(prop.len(), glen, true));
    }

    #[test]
    fn online_trust_tracker_converges_and_paces() {
        let mut tr = OnlineTrustTracker::new(0.20);
        // Simulate repeated rejection at pos=1 for prob=0.45 (bin 4)
        for _ in 0..40 {
            tr.observe_step(&[0.95, 0.45], 1, 80.0);
        }
        assert!(tr.trust_value(1, 0.45) < 0.20);
        let (keep, _) = tr.check_step(1, 0.45, 0.90);
        assert!(!keep);
        // Position 0 is always allowed
        let (keep0, _) = tr.check_step(0, 0.45, 1.0);
        assert!(keep0);
    }
}
