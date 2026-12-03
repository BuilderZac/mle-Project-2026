"""
Train and Benchmark 7 Distinct Models Against the Random Baseline Floor.

Models compared:
  0. Baseline: `RandomBaselineModel` (Uniformly random inputs - Floor)
  1. Model 1 : `GeneticLinearModel` (Linear Policy + Genetic Algorithm)
  2. Model 2 : `QLearningModel` (Value-Based n-Step TD Q-Learning)
  3. Model 3 : `NeuroEvolutionMLPModel` (2-Layer Nonlinear MLP + Cross-Entropy Method)
  4. Model 4 : `DecisionTreePolicyModel` (Hierarchical Binary Decision Tree + Evolution)
  5. Model 5 : `PolicyGradientREINFORCEModel` (Softmax REINFORCE Policy Gradient + Entropy)
  6. Model 6 : `KNNMemoryModel` (Non-Parametric k-NN Episodic Memory Controller)
  7. Model 7 : `RecurrentElmanModel` (Stateful Leaky Elman Recurrent Neural Network)

All models are evaluated on the exact same 100-episode test suite (`base_seed=1000..1099`),
strictly disjoint from their training episodes, and results are saved to `modelComparison.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Dict, List

from baseline_model import (
    BaseModel,
    BenchmarkSummary,
    RandomBaselineModel,
    evaluate_model,
)
from models import (
    DecisionTreePolicyModel,
    GeneticLinearModel,
    KNNMemoryModel,
    NeuroEvolutionMLPModel,
    PolicyGradientREINFORCEModel,
    QLearningModel,
    RecurrentElmanModel,
    save_trained_models,
)


def formatComparisonTable(
    baselineSummary: BenchmarkSummary,
    modelSummaries: List[BenchmarkSummary],
    trainingTimes: Dict[str, float],
) -> str:
    floorScore = baselineSummary.mean_score
    allSummaries = [baselineSummary] + modelSummaries

    header = (
        f"{'Model Name':<28} | {'Mean Score':>10} | {'vs Floor':>9} | "
        f"{'Median':>8} | {'Max Score':>9} | {'Mean Dist':>9} | "
        f"{'Mean Steps':>10} | {'Max Diff':>8} | {'Obs Clrd':>8} | {'Train Time':>10}"
    )
    sep = "-" * len(header)
    lines = [
        "\n" + "=" * len(header),
        f"{'MODEL BENCHMARK COMPARISON (Test Episodes, Seed=1000..)':^{len(header)}}",
        "=" * len(header),
        header,
        sep,
    ]

    for s in allSummaries:
        if s.model_name == baselineSummary.model_name:
            vsFloorStr = "FLOOR"
        else:
            pct = ((s.mean_score - floorScore) / max(1e-6, floorScore)) * 100.0
            vsFloorStr = f"{pct:+8.1f}%"

        tSec = trainingTimes.get(s.model_name, 0.0)
        tStr = f"{tSec:.2f}s" if tSec > 0 else "0.00s"

        lines.append(
            f"{s.model_name:<28} | {s.mean_score:10.2f} | {vsFloorStr:>9} | "
            f"{s.median_score:8.2f} | {s.max_score:9.2f} | {s.mean_distance:9.1f} | "
            f"{s.mean_steps:10.1f} | {s.max_difficulty_reached:7.2f}x | "
            f"{s.mean_obstacles_cleared:8.2f} | {tStr:>10}"
        )

    lines.append(sep)
    lines.append("\nDetailed Per-Model Failure Breakdown:")
    for s in allSummaries:
        lines.append(f"  - {s.model_name:<28}: {s.death_counts}")

    return "\n".join(lines)


def runTrainingAndComparison(
    evalEpisodes: int = 100,
    evalSeed: int = 1000,
) -> Dict[str, object]:
    trainingTimes: Dict[str, float] = {}
    trainedModels: Dict[str, BaseModel] = {}
    modelSummaries: List[BenchmarkSummary] = []

    print(f"1. Evaluating RandomBaselineModel (Floor) on {evalEpisodes} test episodes...")
    baselineModel = RandomBaselineModel(seed=evalSeed)
    baselineSummary = evaluate_model(
        baselineModel, num_episodes=evalEpisodes, base_seed=evalSeed
    )
    trainingTimes[baselineModel.name] = 0.0

    trainingPlan = [
        ("2. Model 1: GeneticLinearModel (Genetic Algorithm)", "linear", GeneticLinearModel(seed=42), {"generations": 16, "population_size": 28, "episodes_per_eval": 8, "seed": 42}),
        ("3. Model 2: QLearningModel (n-Step TD Q-Learning)", "qlearning", QLearningModel(seed=42), {"num_episodes": 300, "seed": 42}),
        ("4. Model 3: NeuroEvolutionMLPModel (2-Layer MLP + CEM)", "mlp", NeuroEvolutionMLPModel(seed=42), {"generations": 16, "population_size": 28, "episodes_per_eval": 8, "seed": 42}),
        ("5. Model 4: DecisionTreePolicyModel (Evolutionary Binary Decision Tree)", "tree", DecisionTreePolicyModel(seed=42), {"generations": 16, "population_size": 28, "episodes_per_eval": 8, "seed": 42}),
        ("6. Model 5: PolicyGradientREINFORCEModel (Softmax REINFORCE + Entropy)", "reinforce", PolicyGradientREINFORCEModel(seed=42), {"num_episodes": 300, "seed": 42}),
        ("7. Model 6: KNNMemoryModel (Non-Parametric k-NN Episodic Memory)", "knn", KNNMemoryModel(seed=42), {"num_episodes": 250, "seed": 42}),
        ("8. Model 7: RecurrentElmanModel (Stateful Leaky Elman RNN)", "rnn", RecurrentElmanModel(seed=42), {"generations": 16, "population_size": 24, "episodes_per_eval": 8, "seed": 42}),
    ]

    for label, key, modelObj, trainKwargs in trainingPlan:
        print(f"\n{label}...")
        t0 = time.perf_counter()
        modelObj.train(verbose=True, **trainKwargs)
        trainingTimes[modelObj.name] = round(time.perf_counter() - t0, 2)
        summary = evaluate_model(
            modelObj, num_episodes=evalEpisodes, base_seed=evalSeed
        )
        trainedModels[key] = modelObj
        modelSummaries.append(summary)

    # Save all 7 trained models (parameters + hyperparameters)
    save_trained_models(trainedModels, path="trainedModels.json")

    tableStr = formatComparisonTable(baselineSummary, modelSummaries, trainingTimes)
    print(tableStr)

    comparisonData = {
        "benchmarkEpisodes": evalEpisodes,
        "evalBaseSeed": evalSeed,
        "baselineFloor": baselineSummary.to_report_dict(),
        "models": {
            s.model_name: {
                **s.to_report_dict(),
                "hyperparams": next(
                    (m.get_hyperparams() for m in trainedModels.values() if m.name == s.model_name),
                    {},
                ),
                "improvementOverFloorPct": round(
                    ((s.mean_score - baselineSummary.mean_score) / baselineSummary.mean_score) * 100.0,
                    2,
                ),
                "trainingTimeSec": trainingTimes[s.model_name],
            }
            for s in modelSummaries
        },
    }
    with open("modelComparison.json", "w", encoding="utf-8") as f:
        json.dump(comparisonData, f, indent=2)

    return comparisonData


# Snake-case alias for backwards compatibility
run_training_and_comparison = runTrainingAndComparison


if __name__ == "__main__":
    runTrainingAndComparison(evalEpisodes=100, evalSeed=1000)
