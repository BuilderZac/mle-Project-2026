"""
Statistical Model Decay & Data Drift Monitoring (`drift_detector.py`).

Replaces naive single-crash redeployment triggers with production MLOps
observability and statistical change-point detection:
  1. `PopulationStabilityIndex (PSI)`: Measures covariate shift across the 16-D
     live state feature distribution vs. the deployed model's reference profile.
  2. `Page-Hinkley Change-Point Detector`: Sequential cumulative test detecting
     sustained downward shifts in production episode rewards.
  3. `Rolling Window SLA Guardrail`: Tracks sliding-window mean & p10 scores
     against both the deployed model's baseline reference and the global floor.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, List, Optional


@dataclass
class DecayAlert:
    """Structured telemetry emitted on every production episode check."""
    triggered: bool
    alert_type: str  # "healthy" | "sla_floor_breach" | "relative_score_decay" | "page_hinkley_drift" | "covariate_psi_drift"
    reason: str
    episodes_since_deploy: int
    rolling_mean_score: float
    rolling_p10_score: float
    reference_mean_score: float
    relative_drop_pct: float
    psi_score: float
    page_hinkley_stat: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PSIDriftDetector:
    """
    Computes Population Stability Index (PSI) across state features between
    a reference state distribution (collected when a model is promoted) and a
    sliding window of live production states.
    """

    def __init__(self, num_bins: int = 8, max_live_samples: int = 600):
        self.num_bins = max(4, num_bins)
        self.max_live_samples = max_live_samples
        self.bin_edges: List[List[float]] = []
        self.ref_probs: List[List[float]] = []
        self.live_states: Deque[List[float]] = deque(maxlen=max_live_samples)
        self.calibrated = False

    def calibrate(self, reference_states: List[List[float]]) -> None:
        """Fit quantile bin edges and reference bin probabilities."""
        self.live_states.clear()
        if len(reference_states) < 20:
            self.calibrated = False
            return

        dim = len(reference_states[0])
        self.bin_edges = []
        self.ref_probs = []
        n = len(reference_states)

        for d in range(dim):
            col = sorted(s[d] for s in reference_states)
            edges: List[float] = []
            for b in range(1, self.num_bins):
                idx = min(n - 1, int(round((b / self.num_bins) * (n - 1))))
                edges.append(col[idx])
            self.bin_edges.append(edges)
            self.ref_probs.append(self._compute_probs([s[d] for s in reference_states], edges))

        self.calibrated = True

    def record_live_states(self, states: List[List[float]]) -> None:
        for s in states:
            self.live_states.append(s)

    def compute_psi(self) -> float:
        """
        Return the average PSI across key continuous environment channels
        (scroll_speed, platform deltas, obstacle coordinates & overhead ratio).
        """
        if not self.calibrated or len(self.live_states) < 30:
            return 0.0

        monitored_dims = [2, 5, 7, 8, 9, 10, 11, 12, 13]
        psi_vals: List[float] = []
        eps = 1e-4

        for d in monitored_dims:
            if d >= len(self.bin_edges):
                continue
            live_col = [s[d] for s in self.live_states]
            live_p = self._compute_probs(live_col, self.bin_edges[d])
            ref_p = self.ref_probs[d]
            dim_psi = 0.0
            for p_act, p_ref in zip(live_p, ref_p):
                a_c = max(eps, p_act)
                r_c = max(eps, p_ref)
                dim_psi += (a_c - r_c) * math.log(a_c / r_c)
            psi_vals.append(dim_psi)

        return round(statistics.mean(psi_vals), 4) if psi_vals else 0.0

    def _compute_probs(self, values: List[float], edges: List[float]) -> List[float]:
        counts = [0] * (len(edges) + 1)
        for v in values:
            placed = False
            for idx, edge in enumerate(edges):
                if v <= edge:
                    counts[idx] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1
        total = max(1, len(values))
        return [c / total for c in counts]


class ModelDecayMonitor:
    """
    Production SLA, Page-Hinkley Change-Point, and PSI Covariate Drift Monitor.

    Evaluates live production episodes over a sliding window and triggers a
    redeployment alert when:
      1. Rolling mean score breaches the hard SLA floor (`sla_floor_score`),
      2. Rolling mean score decays by more than `max_relative_drop` (e.g. 22%)
         below the deployed model's calibrated baseline (`reference_mean_score`),
      3. Page-Hinkley sequential test detects sustained downward drift, OR
      4. Covariate PSI exceeds `psi_drift_threshold` while performance softens.
    """

    def __init__(
        self,
        sla_floor_score: float = 405.0,
        window_size: int = 10,
        min_episodes_before_alert: int = 6,
        max_relative_drop: float = 0.22,
        psi_drift_threshold: float = 0.30,
        page_hinkley_lambda: float = 950.0,
        page_hinkley_delta: float = 35.0,
    ):
        self.sla_floor_score = sla_floor_score
        self.window_size = max(4, window_size)
        self.min_episodes_before_alert = max(3, min_episodes_before_alert)
        self.max_relative_drop = max_relative_drop
        self.psi_drift_threshold = psi_drift_threshold
        self.page_hinkley_lambda = page_hinkley_lambda
        self.page_hinkley_delta = page_hinkley_delta

        self.psi_detector = PSIDriftDetector()
        self.recent_scores: Deque[float] = deque(maxlen=self.window_size)
        self.reference_mean_score: float = sla_floor_score
        self.reference_p10_score: float = sla_floor_score * 0.4
        self.episodes_since_deploy: int = 0

        # Page-Hinkley downward drift accumulators
        self._ph_cum_diff: float = 0.0
        self._ph_max_cum_diff: float = 0.0

    def reset_for_new_deployment(
        self,
        reference_mean_score: float,
        reference_p10_score: float = 0.0,
        reference_states: Optional[List[List[float]]] = None,
    ) -> None:
        """Calibrate monitor baselines right after a new production model is promoted."""
        self.reference_mean_score = max(self.sla_floor_score, reference_mean_score)
        self.reference_p10_score = reference_p10_score
        self.recent_scores.clear()
        self.episodes_since_deploy = 0
        self._ph_cum_diff = 0.0
        self._ph_max_cum_diff = 0.0
        if reference_states:
            self.psi_detector.calibrate(reference_states)

    def record_episode(
        self,
        episode_score: float,
        sampled_states: Optional[List[List[float]]] = None,
    ) -> DecayAlert:
        """Record a completed production episode and evaluate decay/drift triggers."""
        self.episodes_since_deploy += 1
        self.recent_scores.append(episode_score)
        if sampled_states:
            self.psi_detector.record_live_states(sampled_states)

        scores_list = list(self.recent_scores)
        rolling_mean = statistics.mean(scores_list)
        sorted_sc = sorted(scores_list)
        p10_idx = max(0, int(round(0.10 * (len(sorted_sc) - 1))))
        rolling_p10 = sorted_sc[p10_idx]

        # Downward Page-Hinkley test: accumulates when episode_score < reference_mean - delta
        self._ph_cum_diff += (episode_score - self.reference_mean_score + self.page_hinkley_delta)
        self._ph_max_cum_diff = max(self._ph_max_cum_diff, self._ph_cum_diff)
        ph_stat = max(0.0, self._ph_max_cum_diff - self._ph_cum_diff)

        rel_drop = (
            (self.reference_mean_score - rolling_mean) / max(1e-6, self.reference_mean_score)
        )
        psi_val = self.psi_detector.compute_psi()

        if self.episodes_since_deploy < self.min_episodes_before_alert:
            return DecayAlert(
                triggered=False,
                alert_type="healthy",
                reason="Warmup window active",
                episodes_since_deploy=self.episodes_since_deploy,
                rolling_mean_score=round(rolling_mean, 2),
                rolling_p10_score=round(rolling_p10, 2),
                reference_mean_score=round(self.reference_mean_score, 2),
                relative_drop_pct=round(rel_drop * 100.0, 2),
                psi_score=psi_val,
                page_hinkley_stat=round(ph_stat, 2),
            )

        # Check 1: Hard SLA floor breach
        if rolling_mean <= self.sla_floor_score * 1.05:
            return DecayAlert(
                triggered=True,
                alert_type="sla_floor_breach",
                reason=(
                    f"Rolling mean ({rolling_mean:.1f}) breached SLA floor "
                    f"({self.sla_floor_score:.1f})"
                ),
                episodes_since_deploy=self.episodes_since_deploy,
                rolling_mean_score=round(rolling_mean, 2),
                rolling_p10_score=round(rolling_p10, 2),
                reference_mean_score=round(self.reference_mean_score, 2),
                relative_drop_pct=round(rel_drop * 100.0, 2),
                psi_score=psi_val,
                page_hinkley_stat=round(ph_stat, 2),
            )

        # Check 2: Relative performance decay vs. deployed baseline
        if rel_drop >= self.max_relative_drop:
            return DecayAlert(
                triggered=True,
                alert_type="relative_score_decay",
                reason=(
                    f"Rolling mean decayed -{rel_drop * 100.0:.1f}% "
                    f"({rolling_mean:.1f} vs ref {self.reference_mean_score:.1f})"
                ),
                episodes_since_deploy=self.episodes_since_deploy,
                rolling_mean_score=round(rolling_mean, 2),
                rolling_p10_score=round(rolling_p10, 2),
                reference_mean_score=round(self.reference_mean_score, 2),
                relative_drop_pct=round(rel_drop * 100.0, 2),
                psi_score=psi_val,
                page_hinkley_stat=round(ph_stat, 2),
            )

        # Check 3: Page-Hinkley sequential change-point detection
        if ph_stat >= self.page_hinkley_lambda:
            return DecayAlert(
                triggered=True,
                alert_type="page_hinkley_drift",
                reason=(
                    f"Page-Hinkley statistic ({ph_stat:.1f}) exceeded threshold "
                    f"({self.page_hinkley_lambda:.1f})"
                ),
                episodes_since_deploy=self.episodes_since_deploy,
                rolling_mean_score=round(rolling_mean, 2),
                rolling_p10_score=round(rolling_p10, 2),
                reference_mean_score=round(self.reference_mean_score, 2),
                relative_drop_pct=round(rel_drop * 100.0, 2),
                psi_score=psi_val,
                page_hinkley_stat=round(ph_stat, 2),
            )

        # Check 4: Proactive PSI covariate drift alert when accompanied by mild softening (>10%)
        if psi_val >= self.psi_drift_threshold and rel_drop >= 0.10:
            return DecayAlert(
                triggered=True,
                alert_type="covariate_psi_drift",
                reason=(
                    f"Proactive covariate drift PSI={psi_val:.3f} >= {self.psi_drift_threshold} "
                    f"with -{rel_drop * 100.0:.1f}% score softening"
                ),
                episodes_since_deploy=self.episodes_since_deploy,
                rolling_mean_score=round(rolling_mean, 2),
                rolling_p10_score=round(rolling_p10, 2),
                reference_mean_score=round(self.reference_mean_score, 2),
                relative_drop_pct=round(rel_drop * 100.0, 2),
                psi_score=psi_val,
                page_hinkley_stat=round(ph_stat, 2),
            )

        return DecayAlert(
            triggered=False,
            alert_type="healthy",
            reason="Operating within SLA and drift bounds",
            episodes_since_deploy=self.episodes_since_deploy,
            rolling_mean_score=round(rolling_mean, 2),
            rolling_p10_score=round(rolling_p10, 2),
            reference_mean_score=round(self.reference_mean_score, 2),
            relative_drop_pct=round(rel_drop * 100.0, 2),
            psi_score=psi_val,
            page_hinkley_stat=round(ph_stat, 2),
        )
