"""
Baseline Random Input Model, Hyperparameter-Mutating BaseModel Interface,
and Benchmarking Suite.

Provides:
  - `BaseModel`: Standard interface for all game-playing models, including
    hyperparameter introspection (`get_hyperparams`), hyperparameter mutation
    (`mutate_hyperparams`), parameter mutation (`mutate`), and episode state
    reset (`reset_episode`).
  - `RandomBaselineModel`: Pure random-input model used as the performance floor
    to compare all future models against.
  - `EvolvableLinearModel`: Lightweight linear policy model with mutable weights
    and mutable hyperparameters.
  - `evaluate_model` / `run_baseline_benchmark`: Reproducible multi-episode
    evaluation functions that compute floor metrics (mean, median, std, min, max).
"""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from game import (
    ACTION_JUMP,
    ACTION_NAMES,
    EnvironmentConfig,
    NUM_ACTIONS,
    SidescrollerGame,
)


def perturb_numeric(
    val: float,
    rng: random.Random,
    low: float,
    high: float,
    strength: float = 0.25,
    log_scale: bool = False,
) -> float:
    """Perturb a continuous hyperparameter within [low, high]."""
    if log_scale and val > 0.0 and low > 0.0:
        mutated = val * math.exp(rng.gauss(0.0, strength))
    else:
        span = high - low
        mutated = val + rng.gauss(0.0, strength * span * 0.35)
    return round(max(low, min(high, mutated)), 5)


def perturb_int(
    val: int,
    rng: random.Random,
    low: int,
    high: int,
    max_step: int = 4,
) -> int:
    """Perturb an integer hyperparameter within [low, high], ensuring a change when possible."""
    if low >= high:
        return low
    delta = rng.randint(-max_step, max_step)
    if delta == 0:
        delta = rng.choice([-1, 1])
    return max(low, min(high, val + delta))


class BaseModel:
    """Interface for all models evaluated in the sidescroller benchmark."""

    name: str = "BaseModel"
    model_type: str = "BaseModel"

    def __init__(self) -> None:
        self.generation: int = 0
        self.hyperparams: Dict[str, Any] = {}

    def select_action(self, state: List[float]) -> int:
        """Select a discrete action in [0, NUM_ACTIONS - 1] given the state vector."""
        raise NotImplementedError

    def reset_episode(self) -> None:
        """Reset any internal per-episode state (e.g., recurrent hidden state)."""
        pass

    def clone(self) -> "BaseModel":
        """Return a deep copy of this model (used for rollback / regression)."""
        return copy.deepcopy(self)

    def get_hyperparams(self) -> Dict[str, Any]:
        """Return a copy of the model's current hyperparameters."""
        return dict(getattr(self, "hyperparams", {}))

    def format_hyperparams(self) -> str:
        """Compact human-readable string of current hyperparameters."""
        hp = self.get_hyperparams()
        if not hp:
            return "{}"
        parts = []
        for k, v in hp.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.3g}")
            else:
                parts.append(f"{k}={v}")
        return "{" + ", ".join(parts) + "}"

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        """
        Mutate the model's hyperparameters in-place and return a dictionary of
        `{param_name: (old_value, new_value)}` for all changed hyperparameters.
        Subclasses override this to define their hyperparameter search spaces.
        """
        return {}

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        """Mutate model parameters (and optionally hyperparameters) in-place."""
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=seed)

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 16,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        """
        Optional lightweight micro-training / adaptation step executed when a
        candidate is spawned or mutated inside `evoHarness`, allowing mutated
        training hyperparameters and the current environment drift regime to
        actively shape candidate parameters.
        """
        pass


class RandomBaselineModel(BaseModel):
    """
    Baseline model that ignores state observations and selects uniformly random
    inputs at every game tick. Serves as the performance floor against which all
    future evolved or trained models are compared.
    """

    model_type = "RandomBaseline"

    def __init__(self, seed: Optional[int] = None):
        super().__init__()
        self.name = "RandomBaselineModel"
        self.seed = seed
        self.rng = random.Random(seed)
        self.hyperparams = {}

    def reset_rng(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = random.Random(seed)
        elif self.seed is not None:
            self.rng = random.Random(self.seed)

    def select_action(self, state: List[float]) -> int:
        return self.rng.randrange(NUM_ACTIONS)


class EvolvableLinearModel(BaseModel):
    """
    A lightweight linear policy model (`action = argmax(W @ state + b)`) with
    mutable weights and mutable hyperparameters (`mutation_rate`, `mutation_scale`,
    `weight_clip`, `jump_prior`).
    """

    STATE_DIM = 16
    model_type = "EvolvableLinear"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "mutation_rate": 0.35,
            "mutation_scale": 0.60,
            "weight_clip": 5.0,
            "jump_prior": 0.0,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)

        self._refresh_name()
        rng = random.Random(seed)
        self.weights: List[List[float]] = [
            [rng.gauss(0.0, 0.5) for _ in range(self.STATE_DIM)]
            for _ in range(NUM_ACTIONS)
        ]
        self.biases: List[float] = [rng.gauss(0.0, 0.2) for _ in range(NUM_ACTIONS)]
        self._mutation_rng = random.Random(seed)

    def _refresh_name(self) -> None:
        self.name = f"EvolvableLinearModel(gen={self.generation})"

    def select_action(self, state: List[float]) -> int:
        best_action = 0
        best_score = -float("inf")
        jump_prior = float(self.hyperparams.get("jump_prior", 0.0))
        for a in range(NUM_ACTIONS):
            w_row = self.weights[a]
            logit = self.biases[a] + sum(w * s for w, s in zip(w_row, state))
            if a == ACTION_JUMP:
                logit += jump_prior
            if logit > best_score:
                best_score = logit
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}
        specs = [
            ("mutation_rate", 0.05, 0.85, False),
            ("mutation_scale", 0.05, 2.00, True),
            ("weight_clip", 1.50, 12.0, False),
            ("jump_prior", -0.75, 0.75, False),
        ]
        for key, low, high, log_s in specs:
            if rng.random() < 0.7:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed) if seed is not None else self._mutation_rng
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))

        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])
        clip = float(self.hyperparams.get("weight_clip", 5.0))

        self.generation += 1
        self._refresh_name()
        for a in range(NUM_ACTIONS):
            for i in range(self.STATE_DIM):
                if rng.random() < rate:
                    val = self.weights[a][i] + rng.gauss(0.0, scale)
                    self.weights[a][i] = max(-clip, min(clip, val))
            if rng.random() < rate:
                val = self.biases[a] + rng.gauss(0.0, scale)
                self.biases[a] = max(-clip, min(clip, val))


@dataclass
class BenchmarkSummary:
    """Aggregated benchmark statistics, tail risk, and latency SLO telemetry over N episodes."""
    model_name: str
    num_episodes: int
    mean_score: float
    median_score: float
    std_score: float
    min_score: float
    max_score: float
    mean_distance: float
    mean_steps: float
    mean_max_difficulty: float
    max_difficulty_reached: float
    mean_obstacles_cleared: float
    death_counts: Dict[str, int]
    p10_score: float = 0.0
    mean_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    era_name: str = "era_1_standard"
    episode_scores: List[float] = field(default_factory=list)

    def to_report_dict(self) -> Dict[str, Any]:
        """Serializable summary dict omitting bulky raw per-episode score arrays."""
        d = asdict(self)
        d.pop("episode_scores", None)
        return d

    def format_report(self) -> str:
        lines = [
            f"=== Benchmark Report: {self.model_name} ({self.num_episodes} episodes, era={self.era_name}) ===",
            f"  Score (Floor Metric) : mean={self.mean_score:.2f} | median={self.median_score:.2f} | p10={self.p10_score:.2f} | std={self.std_score:.2f} | max={self.max_score:.2f}",
            f"  Distance & Survival  : mean_dist={self.mean_distance:.1f} px | mean_steps={self.mean_steps:.1f} ticks",
            f"  Difficulty Reached   : mean={self.mean_max_difficulty:.3f}x | max={self.max_difficulty_reached:.3f}x",
            f"  Obstacles & Latency  : cleared={self.mean_obstacles_cleared:.2f} | mean_lat={self.mean_latency_ms:.4f} ms | p99_lat={self.p99_latency_ms:.4f} ms",
            f"  Failure Breakdown    : {self.death_counts}",
        ]
        return "\n".join(lines)


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def evaluate_model(
    model: BaseModel,
    num_episodes: int = 50,
    base_seed: int = 1000,
    env_config: Optional[EnvironmentConfig] = None,
    collect_states: Optional[List[List[float]]] = None,
) -> BenchmarkSummary:
    """
    Evaluate `model` across `num_episodes` deterministic level seeds (optionally
    under a specific `env_config` drift era), profiling per-tick inference latency
    and recording paired episode scores for statistical significance testing.
    """
    scores: List[float] = []
    distances: List[float] = []
    steps_list: List[int] = []
    difficulties: List[float] = []
    obstacles_list: List[int] = []
    latencies_ms: List[float] = []
    death_counts: Dict[str, int] = {}

    cfg = env_config or EnvironmentConfig()
    game = SidescrollerGame(env_config=cfg)

    for ep in range(num_episodes):
        ep_seed = base_seed + ep
        if isinstance(model, RandomBaselineModel):
            model.reset_rng(seed=ep_seed * 31 + 7)
        if hasattr(model, "reset_episode"):
            model.reset_episode()

        state = game.reset(seed=ep_seed)
        tick = 0
        while not game.done:
            if collect_states is not None and tick % 10 == 0:
                collect_states.append(list(state))
            t0_ns = time.perf_counter_ns()
            action = model.select_action(state)
            dt_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            latencies_ms.append(dt_ms)

            state, _, _, info = game.step(action)
            tick += 1

        scores.append(float(info["score"]))
        distances.append(float(info["distance"]))
        steps_list.append(int(info["steps"]))
        difficulties.append(float(info["difficulty"]))
        obstacles_list.append(int(info["obstacles_cleared"]))
        reason = str(info["death_reason"])
        death_counts[reason] = death_counts.get(reason, 0) + 1

    std_score = statistics.stdev(scores) if len(scores) > 1 else 0.0
    sorted_scores = sorted(scores)
    sorted_lats = sorted(latencies_ms)
    p10_sc = _percentile(sorted_scores, 10.0)
    mean_lat = statistics.mean(sorted_lats) if sorted_lats else 0.0
    p99_lat = _percentile(sorted_lats, 99.0)

    return BenchmarkSummary(
        model_name=model.name,
        num_episodes=num_episodes,
        mean_score=round(statistics.mean(scores), 2),
        median_score=round(statistics.median(scores), 2),
        std_score=round(std_score, 2),
        min_score=round(min(scores), 2),
        max_score=round(max(scores), 2),
        mean_distance=round(statistics.mean(distances), 2),
        mean_steps=round(statistics.mean(steps_list), 2),
        mean_max_difficulty=round(statistics.mean(difficulties), 3),
        max_difficulty_reached=round(max(difficulties), 3),
        mean_obstacles_cleared=round(statistics.mean(obstacles_list), 2),
        death_counts=death_counts,
        p10_score=round(p10_sc, 2),
        mean_latency_ms=round(mean_lat, 5),
        p99_latency_ms=round(p99_lat, 5),
        era_name=cfg.name,
        episode_scores=[round(s, 2) for s in scores],
    )


def run_baseline_benchmark(
    num_episodes: int = 100,
    base_seed: int = 1000,
    save_path: Optional[str] = "baselineFloor.json",
    env_config: Optional[EnvironmentConfig] = None,
) -> BenchmarkSummary:
    """
    Run the `RandomBaselineModel` across `num_episodes` episodes to establish
    the baseline floor and optionally save the results to JSON.
    """
    baseline = RandomBaselineModel(seed=base_seed)
    summary = evaluate_model(
        baseline,
        num_episodes=num_episodes,
        base_seed=base_seed,
        env_config=env_config,
    )

    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(summary.to_report_dict(), f, indent=2)

    return summary


if __name__ == "__main__":
    summary = run_baseline_benchmark(num_episodes=100, base_seed=1000)
    print(summary.format_report())
