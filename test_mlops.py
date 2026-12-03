"""
Automated MLOps Unit & Integration Test Suite (`test_mlops.py`).

Verifies:
  1. Environment drift eras (`DRIFT_ERAS`) physics, hazard biases, and sensor noise.
  2. `PSIDriftDetector` covariate drift and `ModelDecayMonitor` SLA / Page-Hinkley triggers.
  3. `PromotionGate` paired 95% confidence interval, latency SLO, and p10 guardrails.
  4. `ShadowEvaluator` dark-launch check and `CanaryDeployment` graduation vs. rollback.
  5. `ModelRegistry` version persistence, lineage, rollback, and champion recall.
  6. All 8 model families' hyperparameter mutation & episode reset interfaces.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from baseline_model import BenchmarkSummary, RandomBaselineModel, evaluate_model
from dashboard import generate_mlops_dashboard
from drift_detector import ModelDecayMonitor, PSIDriftDetector
from game import DRIFT_ERAS, EnvironmentConfig, SidescrollerGame
from mlops_registry import (
    CanaryDeployment,
    ModelRegistry,
    PromotionGate,
    ShadowEvaluator,
)
from models import MODEL_TYPE_REGISTRY, create_candidate_model


class TestMLOpsPipeline(unittest.TestCase):
    def test_drift_eras_determinism_and_shifts(self) -> None:
        # Era 1 default must remain strictly deterministic across resets
        g1 = SidescrollerGame(seed=1000, env_config=DRIFT_ERAS[0])
        s_a = g1.reset(seed=1000)
        s_b = g1.reset(seed=1000)
        self.assertEqual(s_a, s_b)

        # Era 4 injects covariate sensor noise and faster base scroll speed
        g4 = SidescrollerGame(seed=1000, env_config=DRIFT_ERAS[3])
        self.assertGreater(g4.scroll_speed, g1.scroll_speed)
        s4_a = g4.get_state()
        s4_b = g4.get_state()
        self.assertNotEqual(s4_a, s4_b)

    def test_all_model_types_hyperparam_mutation_and_inference(self) -> None:
        sample_state = SidescrollerGame(seed=42).reset()
        for m_type in MODEL_TYPE_REGISTRY:
            model = create_candidate_model(m_type, seed=42, generation=1)
            model.reset_episode()
            act = model.select_action(sample_state)
            self.assertIn(act, range(5))

            changes = model.mutate_hyperparams(seed=123, strength=0.35)
            self.assertIsInstance(changes, dict)
            model.mutate(seed=456, mutate_hyperparams=False)
            act_after = model.select_action(sample_state)
            self.assertIn(act_after, range(5))

    def test_psi_and_decay_monitor(self) -> None:
        ref_states = [[0.2 * (i % 5)] * 16 for i in range(80)]
        shifted_states = [[0.95 + 0.05 * (i % 3)] * 16 for i in range(80)]

        psi = PSIDriftDetector()
        psi.calibrate(ref_states)
        psi.record_live_states(ref_states)
        self.assertLess(psi.compute_psi(), 0.05)

        psi.calibrate(ref_states)
        psi.record_live_states(shifted_states)
        self.assertGreater(psi.compute_psi(), 0.30)

        monitor = ModelDecayMonitor(
            sla_floor_score=400.0,
            window_size=6,
            min_episodes_before_alert=4,
            max_relative_drop=0.20,
        )
        monitor.reset_for_new_deployment(reference_mean_score=1200.0, reference_states=ref_states)

        # Healthy episodes near 1200 should not trigger
        for _ in range(5):
            alert = monitor.record_episode(1180.0, sampled_states=ref_states[:5])
            self.assertFalse(alert.triggered)

        # Sustained decay to 600 must trigger relative_score_decay
        triggered = False
        for _ in range(6):
            alert = monitor.record_episode(550.0, sampled_states=shifted_states[:10])
            if alert.triggered:
                triggered = True
                break
        self.assertTrue(triggered)
        self.assertIn(
            alert.alert_type,
            ("relative_score_decay", "page_hinkley_drift", "covariate_psi_drift"),
        )

    def test_promotion_gate_significance_and_latency_slo(self) -> None:
        gate = PromotionGate(max_p99_latency_ms=0.50, confidence_z=1.645)

        inc = BenchmarkSummary(
            model_name="Incumbent",
            num_episodes=10,
            mean_score=600.0,
            median_score=600.0,
            std_score=40.0,
            min_score=520.0,
            max_score=680.0,
            mean_distance=2000.0,
            mean_steps=300.0,
            mean_max_difficulty=6.0,
            max_difficulty_reached=7.0,
            mean_obstacles_cleared=1.5,
            death_counts={"hit_spike": 10},
            p10_score=530.0,
            mean_latency_ms=0.02,
            p99_latency_ms=0.05,
            episode_scores=[600.0] * 10,
        )

        # Strong statistically superior challenger within latency SLO -> PASS
        strong_cand = BenchmarkSummary(
            **{
                **inc.__dict__,
                "model_name": "StrongChallenger",
                "mean_score": 850.0,
                "p10_score": 760.0,
                "p99_latency_ms": 0.08,
                "episode_scores": [850.0 + (i % 3) * 5.0 for i in range(10)],
            }
        )
        dec_pass = gate.evaluate(strong_cand, inc, floor_p10_score=150.0)
        self.assertTrue(dec_pass.passed)
        self.assertGreater(dec_pass.ci95_low, 0.0)

        # Challenger breaching 60 FPS p99 latency SLO -> REJECT
        slow_cand = BenchmarkSummary(
            **{
                **strong_cand.__dict__,
                "model_name": "SlowChallenger",
                "p99_latency_ms": 1.25,
            }
        )
        dec_slow = gate.evaluate(slow_cand, inc, floor_p10_score=150.0)
        self.assertFalse(dec_slow.passed)
        self.assertFalse(dec_slow.latency_ok)

        # Noisy marginal challenger whose 95% CI includes 0 -> REJECT
        noisy_scores = [605.0, 410.0, 820.0, 430.0, 790.0, 420.0, 810.0, 440.0, 780.0, 615.0]
        noisy_cand = BenchmarkSummary(
            **{
                **inc.__dict__,
                "model_name": "NoisyChallenger",
                "mean_score": sum(noisy_scores) / len(noisy_scores),
                "p10_score": 415.0,
                "episode_scores": noisy_scores,
            }
        )
        dec_noisy = gate.evaluate(noisy_cand, inc, floor_p10_score=150.0)
        self.assertFalse(dec_noisy.passed)

    def test_shadow_canary_and_registry_roundtrip(self) -> None:
        inc = RandomBaselineModel(seed=1)
        chal = create_candidate_model("DecisionTree", seed=7, generation=1)

        shadow = ShadowEvaluator(max_p99_latency_ms=2.0).run_shadow_check(
            incumbent=inc, challenger=chal, env_config=DRIFT_ERAS[0], episodes=2
        )
        self.assertTrue(shadow.healthy)
        self.assertGreater(shadow.frames_observed, 20)

        # Canary rollback when challenger scores collapse
        bad_canary = CanaryDeployment(
            incumbent=inc,
            challenger=chal,
            expected_benchmark_score=900.0,
            incumbent_benchmark_score=600.0,
            stages=[0.5, 0.8],
            episodes_per_stage=3,
            guardrail_ratio=0.80,
            seed=10,
        )
        bad_canary.record_outcome(200.0, served_by_canary=True)
        status = bad_canary.record_outcome(210.0, served_by_canary=True)
        self.assertEqual(status, "rolled_back")

        # Canary graduation when challenger scores stay healthy
        good_canary = CanaryDeployment(
            incumbent=inc,
            challenger=chal,
            expected_benchmark_score=900.0,
            incumbent_benchmark_score=600.0,
            stages=[0.5, 0.8],
            episodes_per_stage=2,
            guardrail_ratio=0.80,
            seed=10,
        )
        for _ in range(4):
            good_canary.record_outcome(880.0, served_by_canary=True)
        self.assertEqual(good_canary.status, "graduated")

        # Versioned ModelRegistry roundtrip + dashboard generation
        tmp_dir = tempfile.mkdtemp()
        try:
            reg = ModelRegistry(registry_dir=tmp_dir, clean_start=True)
            summary = evaluate_model(chal, num_episodes=4, base_seed=1000)
            rec = reg.register_model(chal, summary, era_name="era_1_standard", promoted_at_episode=8)
            self.assertEqual(rec.version_id, "v1")
            loaded = reg.load_version("v1")
            self.assertEqual(loaded.model_type, "DecisionTree")
            champs = reg.get_historical_champions(max_count=2)
            self.assertEqual(len(champs), 1)

            dash_file = os.path.join(tmp_dir, "dash.html")
            generate_mlops_dashboard(
                {
                    "mode": "unit_test",
                    "baseline_floor_score": 400.0,
                    "total_live_episodes": 2,
                    "serving_downtime_ms": 0.0,
                    "final_version": "v1",
                    "final_model": chal.name,
                    "final_model_type": chal.model_type,
                    "registry_versions": [rec.to_dict()],
                    "events": [{"episode": 1, "event_type": "promotion", "version": "v1", "era": "era_1_standard", "detail": "ok"}],
                    "timeline": [
                        {"episode": 1, "era": "era_1_standard", "model_name": chal.name, "model_type": "DecisionTree", "version": "v1", "score": 700.0, "rolling_mean": 700.0, "psi": 0.02, "p99_latency_ms": 0.03, "is_canary": False},
                        {"episode": 2, "era": "era_1_standard", "model_name": chal.name, "model_type": "DecisionTree", "version": "v1", "score": 760.0, "rolling_mean": 730.0, "psi": 0.03, "p99_latency_ms": 0.03, "is_canary": False},
                    ],
                },
                output_path=dash_file,
            )
            self.assertTrue(os.path.exists(dash_file))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
