#!/usr/bin/env python3
"""Unit tests for OpenFrontier-10K SFT+DPO dataset conversion and Colab H100 `sft-dpo` loss helpers."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts/rl"))
sys.path.insert(0, str(REPO_ROOT / "scripts/colab"))

from build_datasets import (  # noqa: E402
    DPO_PAIR_REWARD_BASE,
    assemble_sft_dpo_batches,
    convert_openfrontier_dpo_pairs,
    convert_openfrontier_sft,
    summarize_dataset,
)
from dsv41_format import DSV41_EOS  # noqa: E402


class TestOpenFrontierDatasetPipeline(unittest.TestCase):
    def test_sft_conversion_formatting_and_filtering(self) -> None:
        fake_rows = [
            {
                "id": "of_001",
                "domain": "kernel",
                "source": "drkernel",
                "model": "anthropic/claude-opus-5-5",
                "prompt": "Fuse RMSNorm + SiLU in HIP.",
                "reasoning": "Use warp reduction for variance.",
                "solution": "```cpp\n__global__ void fused() {}\n```",
                "output_tokens": 120,
                "verified": True,
            },
            {
                "id": "of_002",
                "domain": "omniscience_cal",
                "source": "HaluBench",
                "model": "antigravity/gemini-4-neon",
                "prompt": "Who won the 2099 Mars marathon?",
                "reasoning": "",
                "solution": "That event has not occurred, so I cannot answer.",
                "output_tokens": 20,
                "verified": True,
            },
            {
                "id": "of_003_long",
                "domain": "long_context",
                "source": "synthetic/dag",
                "model": "anthropic/claude-fable-5-2",
                "prompt": "x " * 8000,
                "reasoning": "long trace",
                "solution": "42",
                "output_tokens": 500,
                "verified": True,
            },
            {
                "id": "of_004_unverified",
                "domain": "cyber",
                "source": "arvo",
                "model": "anthropic/claude-opus-5-5",
                "prompt": "Find OOB read.",
                "reasoning": "check bounds",
                "solution": "patch len",
                "output_tokens": 40,
                "verified": False,
            },
            {
                "id": "of_005_toolong",
                "domain": "cyber",
                "source": "arvo",
                "model": "anthropic/claude-opus-5-5",
                "prompt": "Find OOB read.",
                "reasoning": "step " * 1200,
                "solution": "patch len",
                "output_tokens": 1400,
                "verified": True,
            },
        ]

        recs = convert_openfrontier_sft(
            allowed_domains=["kernel", "omniscience_cal", "cyber"],
            max_records=10,
            max_est_tokens=920,
            rows=fake_rows,
        )
        self.assertEqual(len(recs), 2)
        by_dom = {r["domain"]: r for r in recs}
        self.assertIn("kernel", by_dom)
        self.assertIn("omniscience_cal", by_dom)

        # Thinking trace: prompt ends with <think>, completion has NO duplicate <think>, ends with EOS
        k = by_dom["kernel"]
        self.assertTrue(k["prompt"].endswith("<think>"))
        self.assertFalse(k["completion"].startswith("<think>"))
        self.assertIn("</think>\n", k["completion"])
        self.assertTrue(k["completion"].endswith(DSV41_EOS))
        self.assertEqual(k["advantage"], 0.0)
        self.assertEqual(k["reward"], 1.0)
        self.assertFalse(k["is_replay"])

        # Direct answer (empty reasoning): prompt ends with </think>
        o = by_dom["omniscience_cal"]
        self.assertTrue(o["prompt"].endswith("</think>"))
        self.assertTrue(o["completion"].endswith(DSV41_EOS))

    def test_dpo_conversion_loop_priority_and_batch_alignment(self) -> None:
        fake_prefs = [
            {
                "id": "pref_math_1",
                "domain": "ml_math",
                "source": "DeepMath",
                "prompt": "Compute 2 + 2.",
                "chosen": [
                    {"role": "user", "content": "Compute 2 + 2."},
                    {"role": "assistant", "content": "<think>\n2+2=4\n</think>\n\\boxed{4}"},
                ],
                "rejected": [
                    {"role": "user", "content": "Compute 2 + 2."},
                    {"role": "assistant", "content": "<think>\n2+2=5\n</think>\n\\boxed{5}"},
                ],
                "rejected_reason": "math_mismatch",
            },
            {
                "id": "pref_loop_1",
                "domain": "terminal_code",
                "source": "SWE-rebench",
                "prompt": "Fix off-by-one in slice.",
                "chosen": [
                    {"role": "user", "content": "Fix off-by-one in slice."},
                    {"role": "assistant", "content": "<think>\nUse len - 1.\n</think>\n```rust\n&s[..s.len()-1]\n```"},
                ],
                "rejected": [
                    {"role": "user", "content": "Fix off-by-one in slice."},
                    {"role": "assistant", "content": "<think>\nWait let me check again. " * 40 + "\n</think>\nbroken"},
                ],
                "rejected_reason": "loop_detected:trace_verified",
            },
        ]

        pairs = convert_openfrontier_dpo_pairs(
            allowed_domains=["ml_math", "terminal_code"],
            max_pairs=2,
            max_est_tokens=920,
            prioritize_loops=True,
            rows=fake_prefs,
        )
        self.assertEqual(len(pairs), 2)
        # First pair must be loop_detected due to prioritization
        self.assertIn("loop_detected", pairs[0][0]["rejected_reason"])
        for c, r in pairs:
            self.assertEqual(c["prompt"], r["prompt"])
            self.assertTrue(c["prompt"].endswith("<think>"))
            self.assertFalse(c["completion"].startswith("<think>"))
            self.assertFalse(r["completion"].startswith("<think>"))
            self.assertEqual(c["reward"], r["reward"])
            self.assertGreaterEqual(c["reward"], DPO_PAIR_REWARD_BASE + 1.0)
            self.assertEqual(c["advantage"], 1.0)
            self.assertEqual(r["advantage"], -1.0)

        # Assemble 24 records (3 batches of 8, last batch = val)
        sft = [
            {
                "prompt": f"p{i}<think>",
                "completion": f"t{i}</think>\na{i}{DSV41_EOS}",
                "advantage": 0.0,
                "reward": 1.0,
                "is_replay": False,
                "record_type": "sft",
                "domain": "kernel",
                "est_tokens": 200,
            }
            for i in range(14)
        ]
        rep = [
            {
                "prompt": f"rp{i}<think>",
                "completion": f"rt{i}</think>\nra{i}{DSV41_EOS}",
                "advantage": 1.0,
                "reward": 1.0,
                "is_replay": True,
                "record_type": "replay",
                "domain": "pi_replay",
                "est_tokens": 250,
            }
            for i in range(8)
        ]
        assembled = assemble_sft_dpo_batches(sft, pairs, rep, batch_seqs=8, val_batches=1, seed=7)
        self.assertEqual(len(assembled) % 8, 0)
        self.assertGreaterEqual(len(assembled), 24)

        # Validation tail (last 8) must have zero DPO rows
        val_tail = assembled[-8:]
        for row in val_tail:
            self.assertLess(row["reward"], DPO_PAIR_REWARD_BASE)

        # Every DPO pair must sit consecutively at (2k, 2k+1) within the SAME batch of 8
        for b0 in range(0, len(assembled), 8):
            batch = assembled[b0 : b0 + 8]
            for j in range(0, 8, 2):
                a, b = batch[j], batch[j + 1]
                if a["reward"] >= DPO_PAIR_REWARD_BASE or b["reward"] >= DPO_PAIR_REWARD_BASE:
                    self.assertEqual(a["reward"], b["reward"])
                    self.assertEqual(a["advantage"], 1.0)
                    self.assertEqual(b["advantage"], -1.0)

        summary = summarize_dataset(assembled, batch_seqs=8, val_batches=1)
        self.assertEqual(summary["val_records"], 8)
        self.assertEqual(summary["record_types"]["dpo_chosen"], 2)
        self.assertEqual(summary["record_types"]["dpo_rejected"], 2)


class TestSftDpoLossHelpers(unittest.TestCase):
    def test_dpo_and_sft_losses_and_gradients(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in test python")

        from train_rl_lora_h100 import (
            classify_batch_rows_sft_dpo,
            compute_dpo_pair_loss,
            compute_dpo_seq_logratio,
            compute_sft_step_loss,
        )

        # Verify 2-pass exact chain-rule DPO backward matches joint DPO backward to machine precision
        import torch.nn.functional as F

        w_param_joint = torch.tensor([0.3, -0.2, 0.5], requires_grad=True)
        w_param_split = w_param_joint.detach().clone().requires_grad_(True)
        feat_c = torch.randn(16, 3)
        feat_r = torch.randn(32, 3)
        ref_c2 = torch.full((16,), -1.4)
        ref_r2 = torch.full((32,), -1.6)
        m_c2 = torch.tensor([0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0], dtype=torch.uint8)
        m_r2 = torch.full((32,), 1, dtype=torch.uint8)

        dpo_j, kl_j, _, _ = compute_dpo_pair_loss(
            feat_c @ w_param_joint - 1.4, ref_c2, m_c2, feat_r @ w_param_joint - 1.6, ref_r2, m_r2, 0.35, 0.15, 0.10
        )
        (dpo_j + 0.05 * kl_j).backward()

        with torch.no_grad():
            lr_r_det, _, _ = compute_dpo_seq_logratio(feat_r @ w_param_split - 1.6, ref_r2, m_r2, 0.35)
        lr_c_s, nll_c_s, kl_c_s = compute_dpo_seq_logratio(feat_c @ w_param_split - 1.4, ref_c2, m_c2, 0.35)
        lr_c_det = lr_c_s.detach()
        (-F.logsigmoid(0.15 * (lr_c_s - lr_r_det)) + 0.10 * nll_c_s + 0.05 * kl_c_s).backward()
        lr_r_s, _, _ = compute_dpo_seq_logratio(feat_r @ w_param_split - 1.6, ref_r2, m_r2, 0.35)
        (-F.logsigmoid(0.15 * (lr_c_det - lr_r_s))).backward()

        assert w_param_joint.grad is not None and w_param_split.grad is not None
        self.assertTrue(torch.allclose(w_param_joint.grad, w_param_split.grad, atol=1e-6, rtol=1e-5))

        rewards = torch.tensor([1001.0, 1001.0, 1.0, 1.0, 1002.0, 1002.0, 1.0, 1.0])
        advs = torch.tensor([1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0])
        pairs, singles = classify_batch_rows_sft_dpo(rewards, advs)
        self.assertEqual(pairs, [(0, 1), (4, 5)])
        self.assertEqual(singles, [2, 3, 6, 7])

        # Verify length-normalized DPO loss decreases with one gradient step and drives cur_lp_c > cur_lp_r
        ref_c = torch.full((16,), -1.5)
        ref_r = torch.full((64,), -1.5)
        cur_c = (ref_c.clone()).requires_grad_(True)
        cur_r = (ref_r.clone()).requires_grad_(True)
        mask_c = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0], dtype=torch.uint8)
        mask_r = torch.full((64,), 1, dtype=torch.uint8)

        loss0, kl0, margin0, acc0 = compute_dpo_pair_loss(
            cur_c, ref_c, mask_c, cur_r, ref_r, mask_r, think_weight=0.35, beta_dpo=0.15, dpo_nll_weight=0.10
        )
        self.assertAlmostEqual(float(kl0.item()), 0.0, places=6)
        self.assertAlmostEqual(float(margin0.item()), 0.0, places=6)
        self.assertEqual(float(acc0.item()), 0.0)
        loss0.backward()
        assert cur_c.grad is not None and cur_r.grad is not None
        # Gradient on active chosen tokens must push logprobs UP (negative grad); rejected tokens DOWN (positive grad)
        self.assertLess(float(cur_c.grad[mask_c > 0].mean().item()), 0.0)
        self.assertGreater(float(cur_r.grad[mask_r > 0].mean().item()), 0.0)
        # Inactive prompt/pad tokens get zero gradient
        self.assertEqual(float(cur_c.grad[mask_c == 0].abs().max().item()), 0.0)

        # SFT step loss: replay-only rows produce zero SFT NLL and zero KL at initialization
        ref_s = torch.full((2, 10), -2.0)
        cur_s = ref_s.clone().requires_grad_(True)
        amask_rep = torch.full((2, 10), 3, dtype=torch.uint8)
        sft_nll_rep, kl_rep, has_sft_rep = compute_sft_step_loss(cur_s, ref_s, amask_rep, think_weight=0.35)
        self.assertFalse(has_sft_rep)
        self.assertEqual(float(sft_nll_rep.item()), 0.0)
        self.assertAlmostEqual(float(kl_rep.item()), 0.0, places=6)

        amask_sft = torch.tensor(
            [[0, 0, 1, 1, 2, 2, 2, 0, 0, 0], [0, 3, 3, 3, 3, 0, 0, 0, 0, 0]], dtype=torch.uint8
        )
        sft_nll, kl_sft, has_sft = compute_sft_step_loss(cur_s, ref_s, amask_sft, think_weight=0.35)
        self.assertTrue(has_sft)
        self.assertAlmostEqual(float(sft_nll.item()), 2.0, places=5)
        self.assertAlmostEqual(float(kl_sft.item()), 0.0, places=6)
        sft_nll.backward()
        assert cur_s.grad is not None
        self.assertLess(float(cur_s.grad[0, 4].item()), 0.0)
        self.assertEqual(float(cur_s.grad[1].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
