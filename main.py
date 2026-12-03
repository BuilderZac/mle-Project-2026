import argparse
import webbrowser
from pathlib import Path
from typing import List, Optional

import harness
from baseline_model import run_baseline_benchmark
from dashboard import generate_mlops_dashboard
from game import DRIFT_ERA_MAP, SidescrollerGame, TkinterGameViewer
from models import CLI_MODEL_ALIASES, MODEL_TYPE_REGISTRY


WATCHABLE_MODELS = ["random"] + list(CLI_MODEL_ALIASES.keys())


def __main__(
    benchmark_episodes: int = 25,
    max_evolutions: int = 5,
    candidates_per_evolution: int = 4,
    candidate_model_types: Optional[List[str]] = None,
    hp_mutation_prob: float = 0.85,
    enable_drift_eras: bool = True,
    enable_canary: bool = True,
    watch: bool = False,
    open_dashboard: bool = False,
):
    model = harness.evoHarness(
        benchmarkEpisodes=benchmark_episodes,
        maxEvolutions=max_evolutions,
        candidatesPerEvolution=candidates_per_evolution,
        candidateModelTypes=candidate_model_types,
        mutateHyperparamsProb=hp_mutation_prob,
        enableDriftEras=enable_drift_eras,
        enableCanary=enable_canary,
    )

    print(model.baselineSummary.format_report())
    print(
        f"\n--- Starting MLOps Production Model Evolution Loop ---\n"
        f"  Candidate Pool Size / Step : {model.candidatesPerEvolution}\n"
        f"  Enabled Model Types        : {model.candidateModelTypes}\n"
        f"  Hyperparam Mutation Prob   : {model.mutateHyperparamsProb:.0%}\n"
        f"  Drift Eras Enabled         : {model.enableDriftEras}\n"
        f"  Canary Rollouts Enabled    : {model.enableCanary}\n"
    )

    while not model.run():
        model.evolve()
        while not model.benchmark():
            model.regress()
            model.evolve()

    report = model.export_lifecycle_report("mlopsLifecycleReport.json")
    dash_path = generate_mlops_dashboard(report, output_path="mlops_dashboard.html")

    print("\n=== MLOps Evolution Summary vs. Random Baseline Floor ===")
    print(f"  Random Baseline Floor Mean Score : {model.baselineFloorScore:.2f}")
    print(
        f"  Final Production Model           : {model.productionModel.name} "
        f"[{model.productionModel.model_type}] ({model.registry.active_version_id or 'v0'})"
    )
    print(f"  Final Active Hyperparameters     : {model.productionModel.format_hyperparams()}")
    print(f"  Final Era Benchmark Mean Score   : {model.bestBenchmarkScore:.2f} (Era={model.currentEnvConfig.name})")
    improvement_pct = (
        ((model.bestBenchmarkScore - model.baselineFloorScore) / max(1e-6, model.baselineFloorScore))
        * 100.0
    )
    print(f"  Improvement Over Random Floor    : {improvement_pct:+.1f}%")
    print(f"  Registered Versions              : {len(model.registry.records)} (model_registry/registry_index.json)")
    print(f"  Architecture Switches            : {model.architectureSwitches}")
    print(f"  Hyperparameter Mutations Applied : {model.hyperparamMutationsApplied}")
    print(f"  Gate / Canary Rollbacks          : {model.totalRollbacks} gate rollbacks | {model.canaryRollbacks} canary rollbacks")
    print(f"  Observability Dashboard          : {dash_path}")

    if open_dashboard:
        webbrowser.open(Path(dash_path).resolve().as_uri())

    if watch:
        viewer = TkinterGameViewer(
            SidescrollerGame(env_config=model.currentEnvConfig),
            model=model.productionModel,
            human_mode=False,
        )
        viewer.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MLE 2026: Production Model Decay & Automated Redeployment System"
    )
    parser.add_argument(
        "--zero-downtime",
        "--mlops",
        dest="zero_downtime",
        action="store_true",
        help="Run the multi-threaded Zero-Downtime Asynchronous Redeployment simulation across 5 drift phases.",
    )
    parser.add_argument(
        "--era-episodes",
        type=int,
        default=20,
        help="Live production episodes per drift era in --zero-downtime mode.",
    )
    parser.add_argument(
        "--open-dashboard",
        action="store_true",
        help="Open mlops_dashboard.html in the default browser after completion.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run only the Random Baseline Model benchmark to establish the floor.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Train all 7 standalone models and compare them against the Random Baseline Floor.",
    )
    parser.add_argument(
        "--watch-model",
        choices=WATCHABLE_MODELS,
        help="Watch a specific model in the 60 FPS GUI window.",
    )
    parser.add_argument(
        "--era",
        choices=list(DRIFT_ERA_MAP.keys()),
        default="era_1_standard",
        help="Initial drift era when launching GUI viewer (--play or --watch-model).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=25,
        help="Number of benchmark episodes per model evaluation in the harness.",
    )
    parser.add_argument(
        "--evolutions",
        type=int,
        default=5,
        help="Number of production era/evolution cycles to run in the harness.",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=4,
        help="Number of heterogeneous candidate models evaluated per evolution attempt.",
    )
    parser.add_argument(
        "--model-types",
        nargs="+",
        default=None,
        help=(
            "Subset of candidate model types to allow in the harness. "
            f"Choices: {list(MODEL_TYPE_REGISTRY.keys())} or aliases {list(CLI_MODEL_ALIASES.keys())}."
        ),
    )
    parser.add_argument(
        "--hp-mutation-prob",
        type=float,
        default=0.85,
        help="Probability [0..1] of mutating candidate hyperparameters during evolve().",
    )
    parser.add_argument(
        "--no-drift-eras",
        action="store_true",
        help="Disable shifting environment drift eras in synchronous harness mode.",
    )
    parser.add_argument(
        "--no-canary",
        action="store_true",
        help="Skip staged canary rollout validation and promote directly to 100%% GA.",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Open the 2D sidescroller GUI window after evolution to watch the winning model play.",
    )
    parser.add_argument(
        "--watch-random",
        action="store_true",
        help="Immediately open the 2D sidescroller GUI window watching the Random Baseline Model.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Play the 2D sidescroller manually using keyboard controls.",
    )
    args = parser.parse_args()

    selected_era = DRIFT_ERA_MAP[args.era]

    if args.play:
        viewer = TkinterGameViewer(SidescrollerGame(env_config=selected_era), human_mode=True)
        viewer.run()
    elif args.watch_model:
        from baseline_model import EvolvableLinearModel, RandomBaselineModel
        from models import load_trained_models

        if args.watch_model == "random":
            chosen = RandomBaselineModel(seed=42)
        elif args.watch_model == "evolinear":
            chosen = EvolvableLinearModel(seed=42, generation=1)
        else:
            trained = load_trained_models()
            if not trained or args.watch_model not in trained:
                from trainAndCompare import runTrainingAndComparison
                runTrainingAndComparison(evalEpisodes=50, evalSeed=1000)
                trained = load_trained_models()
            chosen = trained[args.watch_model]
        viewer = TkinterGameViewer(SidescrollerGame(env_config=selected_era), model=chosen, human_mode=False)
        viewer.run()
    elif args.watch_random:
        from baseline_model import RandomBaselineModel
        viewer = TkinterGameViewer(
            SidescrollerGame(env_config=selected_era),
            model=RandomBaselineModel(seed=42),
            human_mode=False,
        )
        viewer.run()
    elif args.zero_downtime:
        sim = harness.ZeroDowntimeMLOpsSimulator(
            episodes_per_era=args.era_episodes,
            benchmark_episodes=args.episodes,
            candidates_per_job=max(4, args.candidates),
        )
        sim.run_simulation(
            report_path="mlopsLifecycleReport.json",
            dashboard_path="mlops_dashboard.html",
        )
        if args.open_dashboard:
            webbrowser.open(Path("mlops_dashboard.html").resolve().as_uri())
    elif args.compare:
        from trainAndCompare import runTrainingAndComparison
        runTrainingAndComparison(evalEpisodes=100, evalSeed=1000)
    elif args.baseline_only:
        summary = run_baseline_benchmark(num_episodes=args.episodes, env_config=selected_era)
        print(summary.format_report())
    else:
        __main__(
            benchmark_episodes=args.episodes,
            max_evolutions=args.evolutions,
            candidates_per_evolution=args.candidates,
            candidate_model_types=args.model_types,
            hp_mutation_prob=args.hp_mutation_prob,
            enable_drift_eras=not args.no_drift_eras,
            enable_canary=not args.no_canary,
            watch=args.watch,
            open_dashboard=args.open_dashboard,
        )
