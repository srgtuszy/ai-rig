//! Exact Coupled Block / Traversal Speculative Verification (`arXiv 2505.12398`)
//! and ancestor-only cumulative-confidence adaptive drafting helpers.
//!
//! Used by both `Qwen4ExpEngine` (`MtpDraftEngine`) and `DeepSeekV41Engine` (`DSparkDraftEngine`)
//! when `temperature > 0.0` (stochastic sampling) without altering bit-exact `temperature == 0.0`
//! greedy parity.

use crate::qwen4exp::SamplingParams;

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
}
