"""
MLOps Governance, Deployment Safety, & Versioned Model Registry (`mlops_registry.py`).

Implements production-grade deployment mechanics to safely replace decaying models:
  1. `PromotionGate`: Paired bootstrap / paired t-interval statistical significance
     gating, real-time 60 FPS p99 inference latency SLO enforcement, and p10 tail-risk
     guardrails.
  2. `ShadowEvaluator`: Dark-launches candidate models in shadow mode alongside the
     incumbent on live states, measuring action agreement, shadow latency, and
     verifying zero runtime errors before routing live traffic.
  3. `CanaryDeployment`: Routes staged percentages of live traffic (e.g. 35% -> 70% -> 100%)
     to a newly promoted challenger with an automated circuit-breaker rollback (`regress`)
     if live canary scores degrade.
  4. `ModelRegistry`: Versioned persistent artifact store (`model_registry/`) tracking
     immutable model snapshots, parent lineage, hyperparameters, era metadata, and
     enabling historical champion recall to prevent catastrophic forgetting.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import random
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from baseline_model import BaseModel, BenchmarkSummary
from game import EnvironmentConfig, SidescrollerGame


# ---------------------------------------------------------------------------
# 1. Paired Statistical Promotion Gate + Real-Time Latency SLO
# ---------------------------------------------------------------------------

@dataclass
class GateDecision:
    """Result of evaluating a challenger against the incumbent in `PromotionGate`."""
    passed: bool
    candidate_name: str
    incumbent_name: str
    cand_mean: float
    inc_mean: float
    mean_delta: float
    ci95_low: float
    ci95_high: float
    t_stat: float
    cand_p99_latency_ms: float
    latency_slo_ms: float
    latency_ok: bool
    p10_ok: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PromotionGate:
    """
    Multi-objective MLOps promotion gate combining:
      1. Paired episode score superiority (one-sided 95% confidence interval lower bound > 0,
         or decisive mean improvement when incumbent has severely decayed),
      2. Real-time inference p99 latency SLO compliance (`<= max_p99_latency_ms`),
      3. Tail-risk p10 score non-collapse guardrail.
    """

    def __init__(
        self,
        max_p99_latency_ms: float = 0.50,
        confidence_z: float = 1.645,  # 95% one-sided normal/t critical value
        min_relative_gain: float = 0.02,
        p10_min_ratio_of_floor: float = 0.70,
    ):
        self.max_p99_latency_ms = max_p99_latency_ms
        self.confidence_z = confidence_z
        self.min_relative_gain = min_relative_gain
        self.p10_min_ratio_of_floor = p10_min_ratio_of_floor

    def evaluate(
        self,
        candidate_summary: BenchmarkSummary,
        incumbent_summary: BenchmarkSummary,
        floor_p10_score: float = 100.0,
    ) -> GateDecision:
        cand_scores = candidate_summary.episode_scores
        inc_scores = incumbent_summary.episode_scores

        cand_mean = candidate_summary.mean_score
        inc_mean = incumbent_summary.mean_score
        mean_delta = cand_mean - inc_mean

        # Paired differences across identical benchmark episode seeds
        if cand_scores and inc_scores and len(cand_scores) == len(inc_scores) and len(cand_scores) > 1:
            diffs = [c - i for c, i in zip(cand_scores, inc_scores)]
            n = len(diffs)
            d_mean = statistics.mean(diffs)
            d_std = statistics.stdev(diffs)
            se = (d_std / math.sqrt(n)) if d_std > 0 else 0.0
            t_stat = (d_mean / se) if se > 1e-9 else (10.0 if d_mean > 0 else -10.0)
            ci_low = d_mean - self.confidence_z * se
            ci_high = d_mean + self.confidence_z * se
        else:
            # Fallback pooled estimate if raw arrays were omitted
            n = max(2, candidate_summary.num_episodes)
            se = math.sqrt((candidate_summary.std_score ** 2 + incumbent_summary.std_score ** 2) / n)
            t_stat = (mean_delta / se) if se > 1e-9 else 0.0
            ci_low = mean_delta - self.confidence_z * se
            ci_high = mean_delta + self.confidence_z * se

        latency_ok = candidate_summary.p99_latency_ms <= self.max_p99_latency_ms
        p10_ok = candidate_summary.p10_score >= (floor_p10_score * self.p10_min_ratio_of_floor)

        rel_gain = mean_delta / max(1e-6, abs(inc_mean))
        statistically_superior = (ci_low > 0.0) and (rel_gain >= self.min_relative_gain)

        if not latency_ok:
            reason = (
                f"Rejected by Latency SLO: p99={candidate_summary.p99_latency_ms:.3f}ms "
                f"> {self.max_p99_latency_ms:.3f}ms"
            )
            passed = False
        elif not p10_ok:
            reason = (
                f"Rejected by p10 Tail Guardrail: p10={candidate_summary.p10_score:.1f} "
                f"< {floor_p10_score * self.p10_min_ratio_of_floor:.1f}"
            )
            passed = False
        elif not statistically_superior:
            reason = (
                f"Rejected by Statistical Gate: delta={mean_delta:+.2f} "
                f"(95% CI [{ci_low:+.2f}, {ci_high:+.2f}], t={t_stat:.2f})"
            )
            passed = False
        else:
            reason = (
                f"Passed all gates: delta={mean_delta:+.2f} "
                f"(95% CI [{ci_low:+.2f}, {ci_high:+.2f}], t={t_stat:.2f}, "
                f"p99={candidate_summary.p99_latency_ms:.3f}ms)"
            )
            passed = True

        return GateDecision(
            passed=passed,
            candidate_name=candidate_summary.model_name,
            incumbent_name=incumbent_summary.model_name,
            cand_mean=round(cand_mean, 2),
            inc_mean=round(inc_mean, 2),
            mean_delta=round(mean_delta, 2),
            ci95_low=round(ci_low, 2),
            ci95_high=round(ci_high, 2),
            t_stat=round(t_stat, 2),
            cand_p99_latency_ms=round(candidate_summary.p99_latency_ms, 4),
            latency_slo_ms=self.max_p99_latency_ms,
            latency_ok=latency_ok,
            p10_ok=p10_ok,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# 2. Shadow Mode (Dark Launch) Validator
# ---------------------------------------------------------------------------

@dataclass
class ShadowReport:
    """Telemetry from running a challenger in Shadow Mode alongside production."""
    candidate_name: str
    frames_observed: int
    action_agreement_rate: float
    shadow_p99_latency_ms: float
    errors: int
    healthy: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ShadowEvaluator:
    """
    Runs a candidate model silently alongside the active production model on live
    environment frames without giving the candidate control over the player.
    Verifies operational health and latency SLO before canary traffic routing.
    """

    def __init__(self, max_p99_latency_ms: float = 0.50):
        self.max_p99_latency_ms = max_p99_latency_ms

    def run_shadow_check(
        self,
        incumbent: BaseModel,
        challenger: BaseModel,
        env_config: EnvironmentConfig,
        episodes: int = 2,
        base_seed: int = 9100,
    ) -> ShadowReport:
        game = SidescrollerGame(env_config=env_config)
        agreements = 0
        total_frames = 0
        errors = 0
        latencies_ms: List[float] = []

        for ep in range(episodes):
            incumbent.reset_episode()
            challenger.reset_episode()
            state = game.reset(seed=base_seed + ep)

            while not game.done:
                inc_action = incumbent.select_action(state)
                try:
                    t0 = time.perf_counter_ns()
                    cand_action = challenger.select_action(state)
                    lat_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                    latencies_ms.append(lat_ms)
                    if cand_action == inc_action:
                        agreements += 1
                except Exception:
                    errors += 1
                total_frames += 1
                state, _, _, _ = game.step(inc_action)

        sorted_lat = sorted(latencies_ms)
        p99_idx = max(0, min(len(sorted_lat) - 1, int(round(0.99 * (len(sorted_lat) - 1))))) if sorted_lat else 0
        p99_lat = sorted_lat[p99_idx] if sorted_lat else 0.0
        agree_rate = (agreements / max(1, total_frames))

        healthy = (errors == 0) and (p99_lat <= self.max_p99_latency_ms)
        return ShadowReport(
            candidate_name=challenger.name,
            frames_observed=total_frames,
            action_agreement_rate=round(agree_rate, 3),
            shadow_p99_latency_ms=round(p99_lat, 4),
            errors=errors,
            healthy=healthy,
        )


# ---------------------------------------------------------------------------
# 3. Staged Canary Rollout with Automated Circuit-Breaker Rollback
# ---------------------------------------------------------------------------

class CanaryDeployment:
    """
    Manages staged live traffic routing between an incumbent backup model and a
    newly promoted canary challenger:
      - Stage 0: 40% live episodes routed to canary
      - Stage 1: 75% live episodes routed to canary
      - Graduation: 100% General Availability (GA) if canary score holds above
        guardrail; instant automated rollback (`rolled_back`) if canary underperforms.
    """

    def __init__(
        self,
        incumbent: BaseModel,
        challenger: BaseModel,
        expected_benchmark_score: float,
        incumbent_benchmark_score: float,
        stages: Optional[List[float]] = None,
        episodes_per_stage: int = 4,
        guardrail_ratio: float = 0.80,
        seed: int = 42,
    ):
        self.incumbent = incumbent
        self.challenger = challenger
        self.expected_benchmark_score = expected_benchmark_score
        self.incumbent_benchmark_score = incumbent_benchmark_score
        self.stages = stages or [0.40, 0.75]
        self.episodes_per_stage = max(2, episodes_per_stage)
        self.guardrail_ratio = guardrail_ratio
        self.rng = random.Random(seed)

        self.stage_index = 0
        self.episodes_in_stage = 0
        self.canary_scores: List[float] = []
        self.incumbent_scores: List[float] = []
        self.status: str = "active"  # "active" | "graduated" | "rolled_back"
        self.status_reason: str = ""

    @property
    def current_traffic_share(self) -> float:
        if self.status == "graduated":
            return 1.0
        if self.status == "rolled_back":
            return 0.0
        return self.stages[min(self.stage_index, len(self.stages) - 1)]

    def select_serving_model(self) -> Tuple[BaseModel, bool]:
        """Return `(model_to_serve, is_canary)` for the upcoming live episode."""
        if self.status != "active":
            return (self.challenger, True) if self.status == "graduated" else (self.incumbent, False)
        use_canary = self.rng.random() < self.current_traffic_share
        # Guarantee at least one canary sample in each stage
        if self.episodes_in_stage == self.episodes_per_stage - 1 and not self.canary_scores:
            use_canary = True
        return (self.challenger, True) if use_canary else (self.incumbent, False)

    def record_outcome(self, score: float, served_by_canary: bool) -> str:
        """Update canary telemetry and advance stage, graduate, or trigger rollback."""
        if self.status != "active":
            return self.status

        if served_by_canary:
            self.canary_scores.append(score)
        else:
            self.incumbent_scores.append(score)

        self.episodes_in_stage += 1

        # Evaluate guardrail once we have at least 2 canary episodes
        if len(self.canary_scores) >= 2:
            canary_mean = statistics.mean(self.canary_scores)
            baseline_guard = max(
                self.incumbent_benchmark_score * self.guardrail_ratio,
                (statistics.mean(self.incumbent_scores) * self.guardrail_ratio)
                if self.incumbent_scores
                else 0.0,
            )
            if canary_mean < baseline_guard:
                self.status = "rolled_back"
                self.status_reason = (
                    f"Canary live mean ({canary_mean:.1f}) fell below guardrail "
                    f"({baseline_guard:.1f})"
                )
                return self.status

        if self.episodes_in_stage >= self.episodes_per_stage:
            self.stage_index += 1
            self.episodes_in_stage = 0
            if self.stage_index >= len(self.stages) and len(self.canary_scores) >= 2:
                canary_mean = statistics.mean(self.canary_scores)
                self.status = "graduated"
                self.status_reason = (
                    f"Canary graduated to 100% GA across {len(self.canary_scores)} "
                    f"canary episodes (live_mean={canary_mean:.1f})"
                )

        return self.status


# ---------------------------------------------------------------------------
# 4. Versioned Model Registry & Lineage Store
# ---------------------------------------------------------------------------

@dataclass
class ModelVersionRecord:
    """Immutable metadata record for a registered production model version."""
    version_id: str
    version_num: int
    parent_version: Optional[str]
    model_name: str
    model_type: str
    era_name: str
    hyperparams: Dict[str, Any]
    benchmark_mean_score: float
    benchmark_p10_score: float
    p99_latency_ms: float
    paired_mean_delta: float
    ci95_low: float
    shadow_agreement_rate: float
    promoted_at_episode: int
    status: str  # "active" | "superseded" | "rolled_back"
    artifact_file: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    """
    Persistent versioned model registry storing serialized artifacts and lineage
    metadata on disk (`model_registry/`). Supports instant rollback to any prior
    version and historical champion recall across recurring drift regimes.
    """

    def __init__(self, registry_dir: str = "model_registry", clean_start: bool = False):
        self.registry_dir = registry_dir
        os.makedirs(self.registry_dir, exist_ok=True)
        self.index_path = os.path.join(self.registry_dir, "registry_index.json")
        self.records: List[ModelVersionRecord] = []
        self._models_in_memory: Dict[str, BaseModel] = {}

        if clean_start:
            self._clear_registry()
        else:
            self._load_index()

    def _clear_registry(self) -> None:
        self.records = []
        self._models_in_memory = {}
        for fname in os.listdir(self.registry_dir):
            if fname.endswith(".pkl") or fname == "registry_index.json":
                try:
                    os.remove(os.path.join(self.registry_dir, fname))
                except OSError:
                    pass

    def _load_index(self) -> None:
        if not os.path.exists(self.index_path):
            return
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                raw_list = json.load(f)
            self.records = [ModelVersionRecord(**item) for item in raw_list]
        except Exception:
            self.records = []

    def _save_index(self) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in self.records], f, indent=2)

    @property
    def active_version_id(self) -> Optional[str]:
        for r in reversed(self.records):
            if r.status == "active":
                return r.version_id
        return None

    def register_model(
        self,
        model: BaseModel,
        summary: BenchmarkSummary,
        era_name: str,
        promoted_at_episode: int,
        gate: Optional[GateDecision] = None,
        shadow: Optional[ShadowReport] = None,
    ) -> ModelVersionRecord:
        """Persist a newly promoted production model as the next semantic version."""
        parent_ver = self.active_version_id
        for r in self.records:
            if r.status == "active":
                r.status = "superseded"

        ver_num = len(self.records) + 1
        ver_id = f"v{ver_num}"
        artifact_fname = f"{ver_id}_{model.model_type}.pkl"
        artifact_path = os.path.join(self.registry_dir, artifact_fname)

        cloned = model.clone()
        with open(artifact_path, "wb") as f:
            pickle.dump(cloned, f)
        self._models_in_memory[ver_id] = cloned

        record = ModelVersionRecord(
            version_id=ver_id,
            version_num=ver_num,
            parent_version=parent_ver,
            model_name=model.name,
            model_type=model.model_type,
            era_name=era_name,
            hyperparams=model.get_hyperparams(),
            benchmark_mean_score=summary.mean_score,
            benchmark_p10_score=summary.p10_score,
            p99_latency_ms=summary.p99_latency_ms,
            paired_mean_delta=gate.mean_delta if gate else 0.0,
            ci95_low=gate.ci95_low if gate else 0.0,
            shadow_agreement_rate=shadow.action_agreement_rate if shadow else 1.0,
            promoted_at_episode=promoted_at_episode,
            status="active",
            artifact_file=artifact_fname,
        )
        self.records.append(record)
        self._save_index()
        return record

    def mark_rolled_back(self, version_id: str, restore_version_id: Optional[str] = None) -> None:
        for r in self.records:
            if r.version_id == version_id:
                r.status = "rolled_back"
            elif restore_version_id and r.version_id == restore_version_id:
                r.status = "active"
        self._save_index()

    def load_version(self, version_id: str) -> BaseModel:
        if version_id in self._models_in_memory:
            return self._models_in_memory[version_id].clone()
        rec = next((r for r in self.records if r.version_id == version_id), None)
        if rec is None:
            raise KeyError(f"Model version '{version_id}' not found in registry.")
        artifact_path = os.path.join(self.registry_dir, rec.artifact_file)
        with open(artifact_path, "rb") as f:
            loaded: BaseModel = pickle.load(f)
        self._models_in_memory[version_id] = loaded
        return loaded.clone()

    def get_historical_champions(self, max_count: int = 2) -> List[BaseModel]:
        """
        Retrieve top distinct historical production champions from the registry
        to seed candidate pools during drift recovery (preventing catastrophic forgetting).
        """
        valid = [r for r in self.records if r.status in ("active", "superseded")]
        valid.sort(key=lambda r: r.benchmark_mean_score, reverse=True)
        seen_types = set()
        champions: List[BaseModel] = []
        for r in valid:
            if r.model_type not in seen_types:
                try:
                    champions.append(self.load_version(r.version_id))
                    seen_types.add(r.model_type)
                except Exception:
                    continue
            if len(champions) >= max_count:
                break
        return champions
