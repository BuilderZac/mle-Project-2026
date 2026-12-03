"""
Production Model Evolution & Zero-Downtime Redeployment Harness (`harness.py`).

Addresses production model decay (concept drift, physics drift, and covariate
sensor drift) through MLOps observability and automated evolutionary replacement:

1. `evoHarness`:
   - Evaluates live production windows across shifting `DRIFT_ERAS` using
     `ModelDecayMonitor` (rolling SLA floor, relative score drop, Page-Hinkley
     change-point detection, and proactive PSI covariate drift).
   - Generates heterogeneous multi-model `candidateModels` (seeded from the
     incumbent, `MODEL_TYPE_REGISTRY`, and historical `ModelRegistry` champions)
     with mutated hyperparameters adapted to the active drift era.
   - Enforces `PromotionGate` (paired 95% confidence interval > 0, 60 FPS p99
     inference latency SLO, and p10 tail-risk guardrail), `ShadowEvaluator`
     dark-launch checks, and `CanaryDeployment` staged rollouts with automatic
     `regress()` rollback.

2. `ZeroDowntimeMLOpsSimulator`:
   - Runs an uninterrupted foreground stream of live production episodes (`0.0 ms`
     serving downtime) while a background `ThreadPoolExecutor` worker evolves,
     benchmarks, and shadow-tests replacement candidates asynchronously whenever
     decay or drift is detected, transitioning winners through staged Canary
     rollout to 100% General Availability (GA).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

from baseline_model import (
    BaseModel,
    BenchmarkSummary,
    RandomBaselineModel,
    evaluate_model,
    run_baseline_benchmark,
)
from drift_detector import DecayAlert, ModelDecayMonitor
from game import DRIFT_ERAS, EnvironmentConfig, SidescrollerGame
from mlops_registry import (
    CanaryDeployment,
    GateDecision,
    ModelRegistry,
    PromotionGate,
    ShadowEvaluator,
    ShadowReport,
)
from models import (
    CLI_MODEL_ALIASES,
    MODEL_TYPE_REGISTRY,
    create_candidate_model,
)


class modelFailure(Exception):
    """Raised when statistical decay or drift triggers model redeployment."""


def _format_hp_changes(changes: Dict[str, Tuple[Any, Any]]) -> str:
    if not changes:
        return "none"
    parts = []
    for k, (old_v, new_v) in changes.items():
        if isinstance(old_v, float) and isinstance(new_v, float):
            parts.append(f"{k}:{old_v:.3g}->{new_v:.3g}")
        else:
            parts.append(f"{k}:{old_v}->{new_v}")
    return ", ".join(parts)


class evoHarness:
    def __init__(
        self,
        benchmarkEpisodes: int = 30,
        maxEvolutions: int = 5,
        maxAttemptsPerEvolution: int = 10,
        candidatesPerEvolution: int = 4,
        candidateModelTypes: Optional[List[str]] = None,
        mutateHyperparamsProb: float = 0.85,
        hyperparamMutationStrength: float = 0.25,
        adaptBudgetEpisodes: int = 16,
        enableDriftEras: bool = True,
        liveWindowEpisodes: int = 8,
        latencySloMs: float = 0.50,
        enableCanary: bool = True,
        registryDir: str = "model_registry",
        seed: int = 42,
        # Optional snake_case keyword aliases for backwards compatibility
        benchmark_episodes: Optional[int] = None,
        max_evolutions: Optional[int] = None,
        max_attempts_per_evolution: Optional[int] = None,
    ):
        if benchmark_episodes is not None:
            benchmarkEpisodes = benchmark_episodes
        if max_evolutions is not None:
            maxEvolutions = max_evolutions
        if max_attempts_per_evolution is not None:
            maxAttemptsPerEvolution = max_attempts_per_evolution

        self.needToEvolve = False
        self.seed = seed
        self.benchmarkEpisodes = benchmarkEpisodes
        self.maxEvolutions = maxEvolutions
        self.maxAttemptsPerEvolution = maxAttemptsPerEvolution
        self.candidatesPerEvolution = max(1, candidatesPerEvolution)
        self.mutateHyperparamsProb = max(0.0, min(1.0, mutateHyperparamsProb))
        self.hyperparamMutationStrength = hyperparamMutationStrength
        self.adaptBudgetEpisodes = max(0, adaptBudgetEpisodes)
        self.enableDriftEras = enableDriftEras
        self.liveWindowEpisodes = max(4, liveWindowEpisodes)
        self.enableCanary = enableCanary

        if candidateModelTypes is None:
            self.candidateModelTypes: List[str] = list(MODEL_TYPE_REGISTRY.keys())
        else:
            resolved: List[str] = []
            for t in candidateModelTypes:
                canon = CLI_MODEL_ALIASES.get(t.lower(), t)
                if canon not in MODEL_TYPE_REGISTRY:
                    raise ValueError(
                        f"Unknown candidate model type '{t}'. "
                        f"Available: {list(MODEL_TYPE_REGISTRY.keys())}"
                    )
                if canon not in resolved:
                    resolved.append(canon)
            if not resolved:
                raise ValueError("candidateModelTypes cannot be empty.")
            self.candidateModelTypes = resolved

        self.evolutionsCompleted = 0
        self.productionCyclesRun = 0
        self.totalLiveEpisodes = 0
        self.totalRollbacks = 0
        self.canaryRollbacks = 0
        self.mutationAttempt = 0
        self.attemptsInCurrentCycle = 0
        self.architectureSwitches = 0
        self.hyperparamMutationsApplied = 0

        # Active Environment Drift Era
        self.eraSchedule: List[EnvironmentConfig] = (
            list(DRIFT_ERAS) + [DRIFT_ERAS[0]] if enableDriftEras else [DRIFT_ERAS[0]]
        )
        self.currentEnvConfig: EnvironmentConfig = self.eraSchedule[0]

        # 1. Establish Random Baseline Floor
        self.baselineModel = RandomBaselineModel(seed=seed)
        self.baselineSummary: BenchmarkSummary = run_baseline_benchmark(
            num_episodes=benchmarkEpisodes,
            base_seed=1000,
            save_path="baselineFloor.json",
            env_config=self.currentEnvConfig,
        )
        self.baselineFloorScore: float = self.baselineSummary.mean_score

        # MLOps Subsystems: Decay Monitor, Promotion Gate, Shadow Evaluator, Model Registry
        self.decayMonitor = ModelDecayMonitor(
            sla_floor_score=self.baselineFloorScore,
            window_size=self.liveWindowEpisodes,
            min_episodes_before_alert=min(5, self.liveWindowEpisodes),
            max_relative_drop=0.20,
            psi_drift_threshold=0.28,
        )
        self.promotionGate = PromotionGate(max_p99_latency_ms=latencySloMs)
        self.shadowEvaluator = ShadowEvaluator(max_p99_latency_ms=latencySloMs)
        self.registry = ModelRegistry(registry_dir=registryDir, clean_start=True)

        # Start production with the Random Baseline Model as the initial floor
        self.productionModel: BaseModel = self.baselineModel
        self.backupModel: BaseModel = self.productionModel.clone()
        self.incumbentEraSummary: BenchmarkSummary = self.baselineSummary
        self._eraBaselineEvaluatedForCycle: int = -1

        # Heterogeneous candidate pool + primary candidate pointer
        self.candidateModels: List[BaseModel] = []
        self.candidateModel: Optional[BaseModel] = None
        self.candidateHyperparamChanges: Dict[int, Dict[str, Tuple[Any, Any]]] = {}

        # Per-architecture elite archive
        self.typeArchive: Dict[str, Tuple[float, BaseModel]] = {}

        self.bestBenchmarkScore: float = self.baselineFloorScore
        self.timelineEpisodes: List[Dict[str, Any]] = []
        self.lifecycleEvents: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = [
            {
                "stage": "baseline_floor",
                "version": "v0_floor",
                "era": self.currentEnvConfig.name,
                "model": self.baselineModel.name,
                "model_type": self.baselineModel.model_type,
                "hyperparams": self.baselineModel.get_hyperparams(),
                "mean_score": self.baselineSummary.mean_score,
                "p10_score": self.baselineSummary.p10_score,
                "p99_latency_ms": self.baselineSummary.p99_latency_ms,
                "mean_distance": self.baselineSummary.mean_distance,
                "mean_difficulty": self.baselineSummary.mean_max_difficulty,
            }
        ]

    # Snake-case compatibility properties
    @property
    def production_model(self) -> BaseModel:
        return self.productionModel

    @property
    def baseline_summary(self) -> BenchmarkSummary:
        return self.baselineSummary

    @property
    def baseline_floor_score(self) -> float:
        return self.baselineFloorScore

    @property
    def best_benchmark_score(self) -> float:
        return self.bestBenchmarkScore

    @property
    def total_rollbacks(self) -> int:
        return self.totalRollbacks

    @property
    def candidate_models(self) -> List[BaseModel]:
        return self.candidateModels

    def _advance_era_for_cycle(self) -> None:
        if not self.enableDriftEras:
            return
        era_idx = min(self.evolutionsCompleted, len(self.eraSchedule) - 1)
        next_era = self.eraSchedule[era_idx]
        if next_era.name != self.currentEnvConfig.name:
            print(
                f"\n>>> [ENVIRONMENT DRIFT SHIFT] Entering {next_era.name}: "
                f"{next_era.description}"
            )
            self.currentEnvConfig = next_era
            self.lifecycleEvents.append(
                {
                    "episode": self.totalLiveEpisodes + 1,
                    "event_type": "era_shift",
                    "era": next_era.name,
                    "detail": next_era.description,
                }
            )

    def run(self) -> bool:
        """
        Serve a rolling window of live production episodes under the active
        environment era and monitor statistical model decay (`ModelDecayMonitor`).
        """
        if self.evolutionsCompleted >= self.maxEvolutions:
            return True

        self._advance_era_for_cycle()
        self.productionCyclesRun += 1

        try:
            game = SidescrollerGame(env_config=self.currentEnvConfig)
            window_scores: List[float] = []
            triggered_alert: Optional[DecayAlert] = None

            for ep_offset in range(self.liveWindowEpisodes):
                self.totalLiveEpisodes += 1
                ep_seed = self.seed + self.totalLiveEpisodes * 37
                if isinstance(self.productionModel, RandomBaselineModel):
                    self.productionModel.reset_rng(seed=ep_seed * 13 + 5)
                if hasattr(self.productionModel, "reset_episode"):
                    self.productionModel.reset_episode()

                state = game.reset(seed=ep_seed)
                sampled_states: List[List[float]] = []
                tick = 0
                latencies_ms: List[float] = []
                while not game.done:
                    if tick % 10 == 0:
                        sampled_states.append(list(state))
                    t0 = time.perf_counter_ns()
                    action = self.productionModel.select_action(state)
                    latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                    state, _, _, info = game.step(action)
                    tick += 1

                ep_score = float(info["score"])
                window_scores.append(ep_score)
                alert = self.decayMonitor.record_episode(ep_score, sampled_states=sampled_states)
                p99_lat = sorted(latencies_ms)[int(0.99 * (len(latencies_ms) - 1))] if latencies_ms else 0.0

                self.timelineEpisodes.append(
                    {
                        "episode": self.totalLiveEpisodes,
                        "era": self.currentEnvConfig.name,
                        "model_name": self.productionModel.name,
                        "model_type": self.productionModel.model_type,
                        "version": self.registry.active_version_id or "v0_floor",
                        "score": round(ep_score, 2),
                        "rolling_mean": alert.rolling_mean_score,
                        "psi": alert.psi_score,
                        "p99_latency_ms": round(p99_lat, 4),
                        "is_canary": False,
                    }
                )

                if alert.triggered and triggered_alert is None:
                    triggered_alert = alert

            mean_win = statistics.mean(window_scores)
            print(
                f"[PRODUCTION WINDOW #{self.productionCyclesRun}] "
                f"Era={self.currentEnvConfig.name} | "
                f"Model={self.productionModel.name} ({self.registry.active_version_id or 'v0_floor'}) | "
                f"RollingMean={mean_win:.2f} (Ref={self.decayMonitor.reference_mean_score:.2f}) | "
                f"PSI={alert.psi_score:.3f}"
            )

            # Trigger redeployment if decay monitor fired OR if still on initial RandomBaselineModel
            if triggered_alert is not None:
                self.lifecycleEvents.append(
                    {
                        "episode": self.totalLiveEpisodes,
                        "event_type": "decay_alert",
                        "era": self.currentEnvConfig.name,
                        "alert_type": triggered_alert.alert_type,
                        "detail": triggered_alert.reason,
                    }
                )
                raise modelFailure(f"[{triggered_alert.alert_type}] {triggered_alert.reason}")

            if isinstance(self.productionModel, RandomBaselineModel):
                raise modelFailure("Initial RandomBaselineModel floor requires upgrade")

            # Even if SLA held, check if drift era shifted so we benchmark incumbent in new era
            era_check = evaluate_model(
                self.productionModel,
                num_episodes=self.benchmarkEpisodes,
                base_seed=1000,
                env_config=self.currentEnvConfig,
            )
            if era_check.mean_score < self.decayMonitor.reference_mean_score * 0.88:
                raise modelFailure(
                    f"[era_drift_degradation] Benchmark in {self.currentEnvConfig.name} dropped to "
                    f"{era_check.mean_score:.2f} vs ref {self.decayMonitor.reference_mean_score:.2f}"
                )

            # Model remained healthy; advance cycle counter if no decay needed
            self.evolutionsCompleted += 1
            return self.evolutionsCompleted >= self.maxEvolutions

        except modelFailure as exc:
            print(f"  -> modelFailure / Decay Alert: {exc}")
            self.needToEvolve = True
            self._eraBaselineEvaluatedForCycle = -1
            return False

    def _spawn_or_mutate_candidate(
        self,
        base_model: Optional[BaseModel],
        model_type: str,
        cand_seed: int,
        rng: random.Random,
        env_config: EnvironmentConfig,
    ) -> Tuple[BaseModel, Dict[str, Tuple[Any, Any]]]:
        if base_model is not None:
            cand = base_model.clone()
        else:
            cand = create_candidate_model(model_type, seed=cand_seed, generation=1)

        hp_changes: Dict[str, Tuple[Any, Any]] = {}
        if rng.random() < self.mutateHyperparamsProb:
            hp_changes = cand.mutate_hyperparams(
                seed=rng.randrange(1_000_000_000),
                strength=self.hyperparamMutationStrength,
            )
            if not hp_changes:
                hp_changes = cand.mutate_hyperparams(
                    seed=rng.randrange(1_000_000_000),
                    strength=max(0.35, self.hyperparamMutationStrength),
                )
            if hp_changes:
                self.hyperparamMutationsApplied += 1

        cand.mutate(seed=cand_seed + 31, mutate_hyperparams=False)
        if self.adaptBudgetEpisodes > 0:
            cand.adapt_in_harness(
                seed=cand_seed + 67,
                budget_episodes=self.adaptBudgetEpisodes,
                env_config=env_config,
            )

        return cand, hp_changes

    def evolve(self) -> None:
        """
        Build `self.candidateModels` combining:
          1. Hyperparameter-mutated offspring of the incumbent `productionModel`,
          2. Historical champions recalled from `ModelRegistry` (preventing catastrophic forgetting),
          3. Diverse challenger model architectures adapted to `self.currentEnvConfig`.
        """
        if not self.needToEvolve:
            return

        self.mutationAttempt += 1
        self.attemptsInCurrentCycle += 1
        self.backupModel = self.productionModel.clone()

        attempt_seed = self.seed + self.mutationAttempt * 1009
        rng = random.Random(attempt_seed)

        self.candidateModels = []
        self.candidateHyperparamChanges = {}

        planned: List[Tuple[str, Optional[BaseModel]]] = []

        incumbent_is_evolvable = (
            not isinstance(self.productionModel, RandomBaselineModel)
            and self.productionModel.model_type in self.candidateModelTypes
        )
        if incumbent_is_evolvable and (self.candidatesPerEvolution > 1 or rng.random() < 0.65):
            planned.append((self.productionModel.model_type, self.productionModel))

        # Seed up to 1 historical champion from ModelRegistry if available
        if len(planned) < self.candidatesPerEvolution:
            for hist_champ in self.registry.get_historical_champions(max_count=2):
                if (
                    hist_champ.model_type in self.candidateModelTypes
                    and all(hist_champ.model_type != t for t, _ in planned)
                ):
                    planned.append((hist_champ.model_type, hist_champ))
                    break

        other_types = [
            t for t in self.candidateModelTypes
            if all(t != existing_t for existing_t, _ in planned)
        ]
        rng.shuffle(other_types)
        type_pool = other_types if other_types else list(self.candidateModelTypes)

        idx = 0
        while len(planned) < self.candidatesPerEvolution:
            chosen_type = type_pool[idx % len(type_pool)]
            idx += 1
            archived_base: Optional[BaseModel] = None
            if chosen_type in self.typeArchive and rng.random() < 0.60:
                archived_base = self.typeArchive[chosen_type][1]
            planned.append((chosen_type, archived_base))

        for slot_idx, (m_type, base_m) in enumerate(planned):
            c_seed = attempt_seed + (slot_idx + 1) * 131
            cand, hp_changes = self._spawn_or_mutate_candidate(
                base_model=base_m,
                model_type=m_type,
                cand_seed=c_seed,
                rng=rng,
                env_config=self.currentEnvConfig,
            )
            self.candidateModels.append(cand)
            self.candidateHyperparamChanges[id(cand)] = hp_changes

        self.candidateModel = self.candidateModels[0] if self.candidateModels else None

    def _run_canary_validation(
        self,
        challenger: BaseModel,
        challenger_summary: BenchmarkSummary,
        incumbent_summary: BenchmarkSummary,
    ) -> bool:
        """Execute a staged Canary rollout on live episodes before 100% GA promotion."""
        canary = CanaryDeployment(
            incumbent=self.productionModel,
            challenger=challenger,
            expected_benchmark_score=challenger_summary.mean_score,
            incumbent_benchmark_score=incumbent_summary.mean_score,
            stages=[0.50, 0.80],
            episodes_per_stage=3,
            guardrail_ratio=0.78,
            seed=self.seed + self.mutationAttempt,
        )
        game = SidescrollerGame(env_config=self.currentEnvConfig)

        while canary.status == "active":
            self.totalLiveEpisodes += 1
            ep_seed = self.seed + self.totalLiveEpisodes * 37
            serving_model, is_canary = canary.select_serving_model()
            if isinstance(serving_model, RandomBaselineModel):
                serving_model.reset_rng(seed=ep_seed * 13 + 5)
            serving_model.reset_episode()

            state = game.reset(seed=ep_seed)
            lats: List[float] = []
            while not game.done:
                t0 = time.perf_counter_ns()
                act = serving_model.select_action(state)
                lats.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                state, _, _, info = game.step(act)

            ep_sc = float(info["score"])
            canary.record_outcome(ep_sc, served_by_canary=is_canary)
            p99_lat = sorted(lats)[int(0.99 * (len(lats) - 1))] if lats else 0.0

            self.timelineEpisodes.append(
                {
                    "episode": self.totalLiveEpisodes,
                    "era": self.currentEnvConfig.name,
                    "model_name": serving_model.name,
                    "model_type": serving_model.model_type,
                    "version": "canary" if is_canary else (self.registry.active_version_id or "v0_floor"),
                    "score": round(ep_sc, 2),
                    "rolling_mean": round(
                        statistics.mean(canary.canary_scores) if canary.canary_scores else ep_sc, 2
                    ),
                    "psi": self.decayMonitor.psi_detector.compute_psi(),
                    "p99_latency_ms": round(p99_lat, 4),
                    "is_canary": is_canary,
                }
            )

        if canary.status == "graduated":
            print(f"    [CANARY GRADUATED] {canary.status_reason}")
            return True

        print(f"    [CANARY CIRCUIT-BREAKER ROLLBACK] {canary.status_reason}")
        self.canaryRollbacks += 1
        self.lifecycleEvents.append(
            {
                "episode": self.totalLiveEpisodes,
                "event_type": "canary_rollback",
                "era": self.currentEnvConfig.name,
                "detail": f"{challenger.name}: {canary.status_reason}",
            }
        )
        return False

    def benchmark(self) -> bool:
        """
        Evaluate `self.candidateModels` in `self.currentEnvConfig`, enforce
        `PromotionGate` (paired 95% CI + p99 latency SLO), `ShadowEvaluator`,
        and `CanaryDeployment`, and register promoted versions in `ModelRegistry`.
        """
        if not self.candidateModels and self.candidateModel is not None:
            self.candidateModels = [self.candidateModel]
        if not self.candidateModels:
            return False

        # Measure incumbent's true benchmark performance in the CURRENT drift era once per cycle
        if self._eraBaselineEvaluatedForCycle != self.productionCyclesRun:
            self.incumbentEraSummary = evaluate_model(
                self.productionModel,
                num_episodes=self.benchmarkEpisodes,
                base_seed=1000,
                env_config=self.currentEnvConfig,
            )
            self.bestBenchmarkScore = self.incumbentEraSummary.mean_score
            self._eraBaselineEvaluatedForCycle = self.productionCyclesRun

        evaluated: List[Tuple[float, BenchmarkSummary, BaseModel, List[List[float]]]] = []
        pool_log_entries: List[Dict[str, Any]] = []

        print(
            f"  [CANDIDATE POOL #{self.mutationAttempt} | Era={self.currentEnvConfig.name}] "
            f"Incumbent={self.incumbentEraSummary.mean_score:.2f} | "
            f"Testing {[c.model_type for c in self.candidateModels]}:"
        )

        for cand in self.candidateModels:
            ref_states: List[List[float]] = []
            summary = evaluate_model(
                cand,
                num_episodes=self.benchmarkEpisodes,
                base_seed=1000,
                env_config=self.currentEnvConfig,
                collect_states=ref_states,
            )
            score = summary.mean_score
            hp_diff = self.candidateHyperparamChanges.get(id(cand), {})
            print(
                f"    - {cand.name:<38} [{cand.model_type:<17}] | "
                f"mean={score:7.2f} | p99={summary.p99_latency_ms:.3f}ms | "
                f"hp_mutated=({_format_hp_changes(hp_diff)})"
            )

            prev_arch = self.typeArchive.get(cand.model_type)
            if prev_arch is None or score > prev_arch[0]:
                self.typeArchive[cand.model_type] = (score, cand.clone())

            evaluated.append((score, summary, cand, ref_states))
            pool_log_entries.append(
                {
                    "name": cand.name,
                    "model_type": cand.model_type,
                    "mean_score": score,
                    "p99_latency_ms": summary.p99_latency_ms,
                    "hyperparam_changes": {
                        k: [old_v, new_v] for k, (old_v, new_v) in hp_diff.items()
                    },
                }
            )

        evaluated.sort(key=lambda item: item[0], reverse=True)
        bestScore, bestSummary, bestCand, bestRefStates = evaluated[0]
        self.candidateModel = bestCand

        # 1. Paired Statistical Significance & Latency SLO Gate
        gate: GateDecision = self.promotionGate.evaluate(
            candidate_summary=bestSummary,
            incumbent_summary=self.incumbentEraSummary,
            floor_p10_score=self.baselineSummary.p10_score,
        )

        if gate.passed:
            # 2. Shadow Mode (Dark Launch) Validation
            shadow: ShadowReport = self.shadowEvaluator.run_shadow_check(
                incumbent=self.productionModel,
                challenger=bestCand,
                env_config=self.currentEnvConfig,
                episodes=2,
            )
            if not shadow.healthy:
                print(
                    f"  [SHADOW MODE REJECT] {bestCand.name} failed shadow check "
                    f"(errors={shadow.errors}, shadow_p99={shadow.shadow_p99_latency_ms:.3f}ms)"
                )
                gate_ok = False
            elif self.enableCanary:
                # 3. Staged Canary Rollout
                gate_ok = self._run_canary_validation(
                    challenger=bestCand,
                    challenger_summary=bestSummary,
                    incumbent_summary=self.incumbentEraSummary,
                )
            else:
                gate_ok = True

            if gate_ok:
                prev_type = self.productionModel.model_type
                switched_arch = (
                    not isinstance(self.productionModel, RandomBaselineModel)
                    and bestCand.model_type != prev_type
                )
                if switched_arch:
                    self.architectureSwitches += 1
                switch_tag = (
                    f" [ARCH SWITCH: {prev_type} -> {bestCand.model_type}]"
                    if switched_arch
                    else ""
                )

                rec = self.registry.register_model(
                    model=bestCand,
                    summary=bestSummary,
                    era_name=self.currentEnvConfig.name,
                    promoted_at_episode=self.totalLiveEpisodes,
                    gate=gate,
                    shadow=shadow,
                )

                print(
                    f"  [PROMOTED -> {rec.version_id}] {bestCand.name} [{bestCand.model_type}] "
                    f"mean={bestScore:.2f} | {gate.reason}{switch_tag}\n"
                    f"    Shadow Agree={shadow.action_agreement_rate:.1%} | "
                    f"Active Hyperparams: {bestCand.format_hyperparams()}"
                )

                self.productionModel = bestCand
                self.incumbentEraSummary = bestSummary
                self.bestBenchmarkScore = bestScore
                self.decayMonitor.reset_for_new_deployment(
                    reference_mean_score=bestSummary.mean_score,
                    reference_p10_score=bestSummary.p10_score,
                    reference_states=bestRefStates,
                )
                self.needToEvolve = False
                self.attemptsInCurrentCycle = 0
                self.evolutionsCompleted += 1

                self.lifecycleEvents.append(
                    {
                        "episode": self.totalLiveEpisodes,
                        "event_type": "promotion",
                        "version": rec.version_id,
                        "era": self.currentEnvConfig.name,
                        "model_name": bestCand.name,
                        "model_type": bestCand.model_type,
                        "mean_score": bestScore,
                        "detail": gate.reason,
                    }
                )
                self.history.append(
                    {
                        "stage": f"evolution_{self.evolutionsCompleted}",
                        "version": rec.version_id,
                        "era": self.currentEnvConfig.name,
                        "model": self.productionModel.name,
                        "model_type": self.productionModel.model_type,
                        "hyperparams": self.productionModel.get_hyperparams(),
                        "mean_score": bestSummary.mean_score,
                        "p10_score": bestSummary.p10_score,
                        "p99_latency_ms": bestSummary.p99_latency_ms,
                        "paired_ci95": [gate.ci95_low, gate.ci95_high],
                        "shadow_agreement": shadow.action_agreement_rate,
                        "mean_distance": bestSummary.mean_distance,
                        "mean_difficulty": bestSummary.mean_max_difficulty,
                        "candidates_evaluated": pool_log_entries,
                    }
                )
                return True

        print(f"  [BENCHMARK / GATE REJECT] {bestCand.name}: {gate.reason} -> rolling back (regress)")

        if self.attemptsInCurrentCycle >= self.maxAttemptsPerEvolution:
            print(
                f"  [MAX ATTEMPTS REACHED] Retaining current best model ({self.productionModel.name}, "
                f"era_mean={self.bestBenchmarkScore:.2f}) after {self.attemptsInCurrentCycle} attempts."
            )
            self.regress()
            self.needToEvolve = False
            self.attemptsInCurrentCycle = 0
            self.evolutionsCompleted += 1
            return True

        return False

    def regress(self) -> None:
        """Roll back the failed candidate pool to the previous production model."""
        self.productionModel = self.backupModel.clone()
        self.candidateModel = None
        self.candidateModels = []
        self.candidateHyperparamChanges = {}
        self.totalRollbacks += 1

    def export_lifecycle_report(self, path: str = "mlopsLifecycleReport.json") -> Dict[str, Any]:
        report = {
            "mode": "synchronous_mlops_harness",
            "total_live_episodes": self.totalLiveEpisodes,
            "serving_downtime_ms": 0.0,
            "baseline_floor_score": self.baselineFloorScore,
            "final_model": self.productionModel.name,
            "final_model_type": self.productionModel.model_type,
            "final_version": self.registry.active_version_id or "v0_floor",
            "final_benchmark_score": self.bestBenchmarkScore,
            "architecture_switches": self.architectureSwitches,
            "hyperparam_mutations_applied": self.hyperparamMutationsApplied,
            "total_rollbacks": self.totalRollbacks,
            "canary_rollbacks": self.canaryRollbacks,
            "registry_versions": [r.to_dict() for r in self.registry.records],
            "events": self.lifecycleEvents,
            "timeline": self.timelineEpisodes,
            "history": self.history,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report


# ---------------------------------------------------------------------------
# True Zero-Downtime Asynchronous Background Redeployment Simulator
# ---------------------------------------------------------------------------

class ZeroDowntimeMLOpsSimulator:
    """
    Demonstrates true zero-downtime MLOps redeployment under continuous concept
    and covariate drift:
      - The foreground loop continuously serves live production episodes across
        5 Drift Era phases (`era_1 -> era_2 -> era_3 -> era_4 -> era_1_recurrence`)
        with **0.0 ms serving downtime**.
      - Whenever `ModelDecayMonitor` triggers a decay/drift alert, a background
        `ThreadPoolExecutor` worker asynchronously evolves, benchmarks, gates
        (`PromotionGate`), and dark-launches (`ShadowEvaluator`) multi-model
        candidates while the incumbent model keeps serving live frames!
      - Validated challengers enter staged `CanaryDeployment` traffic splitting
        and graduate to `100%` GA in `ModelRegistry`.
    """

    def __init__(
        self,
        episodes_per_era: int = 22,
        benchmark_episodes: int = 25,
        candidates_per_job: int = 5,
        latency_slo_ms: float = 0.50,
        seed: int = 42,
    ):
        self.episodes_per_era = max(10, episodes_per_era)
        self.benchmark_episodes = benchmark_episodes
        self.candidates_per_job = candidates_per_job
        self.latency_slo_ms = latency_slo_ms
        self.seed = seed

        self.era_plan: List[EnvironmentConfig] = list(DRIFT_ERAS) + [DRIFT_ERAS[0]]
        self.baseline_summary = run_baseline_benchmark(
            num_episodes=benchmark_episodes,
            base_seed=1000,
            save_path="baselineFloor.json",
            env_config=self.era_plan[0],
        )
        self.floor_score = self.baseline_summary.mean_score

        self.registry = ModelRegistry(registry_dir="model_registry", clean_start=True)
        self.promotion_gate = PromotionGate(max_p99_latency_ms=latency_slo_ms)
        self.shadow_evaluator = ShadowEvaluator(max_p99_latency_ms=latency_slo_ms)
        self.decay_monitor = ModelDecayMonitor(
            sla_floor_score=self.floor_score,
            window_size=8,
            min_episodes_before_alert=4,
            max_relative_drop=0.18,
            psi_drift_threshold=0.26,
        )

        self.production_model: BaseModel = RandomBaselineModel(seed=seed)
        self.type_archive: Dict[str, Tuple[float, BaseModel]] = {}

        self.timeline: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.bg_jobs_launched = 0
        self.promotions = 0
        self.arch_switches = 0
        self.hp_mutations = 0
        self.gate_rejections = 0
        self.canary_rollbacks = 0

    def _background_evolution_job(
        self,
        job_id: int,
        incumbent_snapshot: BaseModel,
        era_cfg: EnvironmentConfig,
        historical_champions: List[BaseModel],
    ) -> Dict[str, Any]:
        """Runs on a background worker thread while live serving continues uninterrupted."""
        rng = random.Random(self.seed + job_id * 1777)
        inc_summary = evaluate_model(
            incumbent_snapshot,
            num_episodes=self.benchmark_episodes,
            base_seed=1000,
            env_config=era_cfg,
        )

        all_types = list(MODEL_TYPE_REGISTRY.keys())
        rng.shuffle(all_types)

        # Evaluate up to 2 fast waves inside the background worker to find a statistically superior challenger
        for wave in range(2):
            planned: List[Tuple[str, Optional[BaseModel]]] = []
            if not isinstance(incumbent_snapshot, RandomBaselineModel):
                planned.append((incumbent_snapshot.model_type, incumbent_snapshot))
            for champ in historical_champions:
                if all(champ.model_type != t for t, _ in planned):
                    planned.append((champ.model_type, champ))
            for t in all_types:
                if len(planned) >= self.candidates_per_job:
                    break
                if all(t != pt for pt, _ in planned):
                    planned.append((t, None))

            best_tuple: Optional[Tuple[float, BenchmarkSummary, BaseModel, List[List[float]], int]] = None
            hp_mut_count = 0

            for idx, (m_type, base_m) in enumerate(planned[: self.candidates_per_job]):
                c_seed = self.seed + job_id * 991 + wave * 313 + idx * 47
                cand = base_m.clone() if base_m is not None else create_candidate_model(m_type, seed=c_seed, generation=1)
                hp_diff = cand.mutate_hyperparams(seed=c_seed + 11, strength=0.28)
                if hp_diff:
                    hp_mut_count += 1
                cand.mutate(seed=c_seed + 23, mutate_hyperparams=False)
                cand.adapt_in_harness(seed=c_seed + 41, budget_episodes=14, env_config=era_cfg)

                ref_states: List[List[float]] = []
                cand_summary = evaluate_model(
                    cand,
                    num_episodes=self.benchmark_episodes,
                    base_seed=1000,
                    env_config=era_cfg,
                    collect_states=ref_states,
                )
                if best_tuple is None or cand_summary.mean_score > best_tuple[0]:
                    best_tuple = (cand_summary.mean_score, cand_summary, cand, ref_states, hp_mut_count)

            assert best_tuple is not None
            _, best_sum, best_cand, best_states, wave_hp = best_tuple
            gate = self.promotion_gate.evaluate(
                candidate_summary=best_sum,
                incumbent_summary=inc_summary,
                floor_p10_score=self.baseline_summary.p10_score,
            )
            if gate.passed:
                shadow = self.shadow_evaluator.run_shadow_check(
                    incumbent=incumbent_snapshot,
                    challenger=best_cand,
                    env_config=era_cfg,
                    episodes=2,
                )
                if shadow.healthy:
                    return {
                        "accepted": True,
                        "candidate": best_cand,
                        "summary": best_sum,
                        "inc_summary": inc_summary,
                        "gate": gate,
                        "shadow": shadow,
                        "ref_states": best_states,
                        "hp_mutations": wave_hp,
                    }

        return {
            "accepted": False,
            "gate": gate,
            "hp_mutations": wave_hp,
        }

    def run_simulation(
        self,
        report_path: str = "mlopsLifecycleReport.json",
        dashboard_path: str = "mlops_dashboard.html",
    ) -> Dict[str, Any]:
        print("====================================================================================")
        print("     ZERO-DOWNTIME ASYNCHRONOUS MLOps LIFECYCLE SIMULATION (5 DRIFT PHASES)")
        print("====================================================================================")
        print(f"  Baseline Random Floor : {self.floor_score:.2f} | Latency SLO: <= {self.latency_slo_ms:.2f} ms/tick")

        total_ep = 0
        active_canary: Optional[CanaryDeployment] = None
        pending_canary_meta: Optional[Dict[str, Any]] = None
        bg_future: Optional[Future] = None

        with ThreadPoolExecutor(max_workers=1) as executor:
            for phase_idx, era_cfg in enumerate(self.era_plan):
                phase_label = (
                    f"{era_cfg.name}_recurrence"
                    if (phase_idx == len(self.era_plan) - 1 and phase_idx > 0)
                    else era_cfg.name
                )
                print(f"\n>>> [PHASE {phase_idx + 1}/{len(self.era_plan)}] Era={phase_label} — {era_cfg.description}")
                self.events.append(
                    {
                        "episode": total_ep + 1,
                        "event_type": "era_shift",
                        "era": phase_label,
                        "detail": era_cfg.description,
                    }
                )
                game = SidescrollerGame(env_config=era_cfg)

                for _ in range(self.episodes_per_era):
                    total_ep += 1
                    ep_seed = self.seed + total_ep * 43

                    # 1. Non-blocking poll on background evolution worker (0 ms blocking wait!)
                    if bg_future is not None and bg_future.done():
                        result = bg_future.result()
                        bg_future = None
                        self.hp_mutations += int(result.get("hp_mutations", 0))

                        if result["accepted"]:
                            cand: BaseModel = result["candidate"]
                            c_sum: BenchmarkSummary = result["summary"]
                            i_sum: BenchmarkSummary = result["inc_summary"]
                            gate: GateDecision = result["gate"]
                            shadow: ShadowReport = result["shadow"]

                            active_canary = CanaryDeployment(
                                incumbent=self.production_model,
                                challenger=cand,
                                expected_benchmark_score=c_sum.mean_score,
                                incumbent_benchmark_score=i_sum.mean_score,
                                stages=[0.50, 0.80],
                                episodes_per_stage=3,
                                guardrail_ratio=0.78,
                                seed=self.seed + total_ep,
                            )
                            pending_canary_meta = result
                            print(
                                f"  [Ep {total_ep:3d} | ASYNC READY -> CANARY START] {cand.name} [{cand.model_type}] | "
                                f"{gate.reason} | ShadowAgree={shadow.action_agreement_rate:.1%}"
                            )
                            self.events.append(
                                {
                                    "episode": total_ep,
                                    "event_type": "canary_start",
                                    "era": phase_label,
                                    "model_name": cand.name,
                                    "model_type": cand.model_type,
                                    "detail": gate.reason,
                                }
                            )
                        else:
                            self.gate_rejections += 1
                            print(f"  [Ep {total_ep:3d} | ASYNC GATE REJECT] {result['gate'].reason}")

                    # 2. Select foreground serving model (Canary split vs. 100% GA Production)
                    is_canary_ep = False
                    if active_canary is not None:
                        serving_model, is_canary_ep = active_canary.select_serving_model()
                    else:
                        serving_model = self.production_model

                    if isinstance(serving_model, RandomBaselineModel):
                        serving_model.reset_rng(seed=ep_seed * 17 + 3)
                    serving_model.reset_episode()

                    # 3. Serve live episode with ZERO downtime
                    state = game.reset(seed=ep_seed)
                    sampled_states: List[List[float]] = []
                    lats_ms: List[float] = []
                    tick = 0
                    while not game.done:
                        if tick % 10 == 0:
                            sampled_states.append(list(state))
                        t0 = time.perf_counter_ns()
                        act = serving_model.select_action(state)
                        lats_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
                        state, _, _, info = game.step(act)
                        tick += 1

                    ep_score = float(info["score"])
                    p99_lat = sorted(lats_ms)[int(0.99 * (len(lats_ms) - 1))] if lats_ms else 0.0
                    alert = self.decay_monitor.record_episode(ep_score, sampled_states=sampled_states)

                    self.timeline.append(
                        {
                            "episode": total_ep,
                            "era": phase_label,
                            "model_name": serving_model.name,
                            "model_type": serving_model.model_type,
                            "version": "canary" if is_canary_ep else (self.registry.active_version_id or "v0_floor"),
                            "score": round(ep_score, 2),
                            "rolling_mean": alert.rolling_mean_score,
                            "psi": alert.psi_score,
                            "p99_latency_ms": round(p99_lat, 4),
                            "is_canary": is_canary_ep,
                        }
                    )

                    # 4. Advance Canary state if active
                    if active_canary is not None and pending_canary_meta is not None:
                        c_status = active_canary.record_outcome(ep_score, served_by_canary=is_canary_ep)
                        if c_status == "graduated":
                            cand = pending_canary_meta["candidate"]
                            c_sum = pending_canary_meta["summary"]
                            gate = pending_canary_meta["gate"]
                            shadow = pending_canary_meta["shadow"]
                            ref_states = pending_canary_meta["ref_states"]

                            prev_type = self.production_model.model_type
                            if not isinstance(self.production_model, RandomBaselineModel) and cand.model_type != prev_type:
                                self.arch_switches += 1

                            rec = self.registry.register_model(
                                model=cand,
                                summary=c_sum,
                                era_name=phase_label,
                                promoted_at_episode=total_ep,
                                gate=gate,
                                shadow=shadow,
                            )
                            self.production_model = cand
                            self.promotions += 1
                            self.decay_monitor.reset_for_new_deployment(
                                reference_mean_score=c_sum.mean_score,
                                reference_p10_score=c_sum.p10_score,
                                reference_states=ref_states,
                            )
                            print(
                                f"  [Ep {total_ep:3d} | CANARY -> GA {rec.version_id}] "
                                f"Promoted {cand.name} [{cand.model_type}] (bench={c_sum.mean_score:.1f})"
                            )
                            self.events.append(
                                {
                                    "episode": total_ep,
                                    "event_type": "promotion",
                                    "version": rec.version_id,
                                    "era": phase_label,
                                    "model_name": cand.name,
                                    "model_type": cand.model_type,
                                    "mean_score": c_sum.mean_score,
                                    "detail": active_canary.status_reason,
                                }
                            )
                            active_canary = None
                            pending_canary_meta = None
                        elif c_status == "rolled_back":
                            self.canary_rollbacks += 1
                            print(f"  [Ep {total_ep:3d} | CANARY ROLLBACK] {active_canary.status_reason}")
                            self.events.append(
                                {
                                    "episode": total_ep,
                                    "event_type": "canary_rollback",
                                    "era": phase_label,
                                    "detail": active_canary.status_reason,
                                }
                            )
                            active_canary = None
                            pending_canary_meta = None

                    # 5. Launch asynchronous background evolution if decay/drift detected (and none in flight)
                    should_trigger = (
                        active_canary is None
                        and bg_future is None
                        and (alert.triggered or isinstance(self.production_model, RandomBaselineModel))
                    )
                    if should_trigger:
                        self.bg_jobs_launched += 1
                        trig_reason = (
                            "Initial RandomBaselineModel floor upgrade"
                            if isinstance(self.production_model, RandomBaselineModel)
                            else f"[{alert.alert_type}] {alert.reason}"
                        )
                        print(
                            f"  [Ep {total_ep:3d} | DECAY ALERT -> ASYNC JOB #{self.bg_jobs_launched}] "
                            f"{trig_reason} (0ms downtime)"
                        )
                        self.events.append(
                            {
                                "episode": total_ep,
                                "event_type": "decay_alert",
                                "era": phase_label,
                                "detail": trig_reason,
                            }
                        )
                        champions = self.registry.get_historical_champions(max_count=2)
                        bg_future = executor.submit(
                            self._background_evolution_job,
                            self.bg_jobs_launched,
                            self.production_model.clone(),
                            era_cfg,
                            champions,
                        )

                    # Simulate real-time 60 FPS episode wall-clock pacing (releasing Python's GIL)
                    # while a background evolution worker is active, so live foreground episodes
                    # continue uninterrupted (~2-4 episodes) until async candidate validation completes.
                    if bg_future is not None and not bg_future.done():
                        time.sleep(0.45)

        overall_mean = statistics.mean(ep["score"] for ep in self.timeline)
        report = {
            "mode": "zero_downtime_async_mlops",
            "total_live_episodes": total_ep,
            "serving_downtime_ms": 0.0,
            "availability_pct": 100.0,
            "baseline_floor_score": self.floor_score,
            "overall_live_mean_score": round(overall_mean, 2),
            "final_model": self.production_model.name,
            "final_model_type": self.production_model.model_type,
            "final_version": self.registry.active_version_id or "v0_floor",
            "background_jobs_launched": self.bg_jobs_launched,
            "promotions": self.promotions,
            "architecture_switches": self.arch_switches,
            "hyperparam_mutations_applied": self.hp_mutations,
            "gate_rejections": self.gate_rejections,
            "canary_rollbacks": self.canary_rollbacks,
            "registry_versions": [r.to_dict() for r in self.registry.records],
            "events": self.events,
            "timeline": self.timeline,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        from dashboard import generate_mlops_dashboard
        generate_mlops_dashboard(report, output_path=dashboard_path)

        print("\n=== Zero-Downtime MLOps Simulation Summary ===")
        print(f"  Total Live Episodes Served : {total_ep} (Availability: 100.0%, Downtime: 0.00 ms)")
        print(f"  Overall Live Mean Score    : {overall_mean:.2f} (vs Random Floor {self.floor_score:.2f})")
        print(f"  Active Final Model Version : {report['final_version']} — {self.production_model.name} [{self.production_model.model_type}]")
        print(f"  Promotions / Arch Switches : {self.promotions} promotions | {self.arch_switches} arch switches | {self.canary_rollbacks} canary rollbacks")
        print(f"  Artifacts Generated        : {report_path}, {dashboard_path}, model_registry/registry_index.json")
        return report
