"""
Diverse Model Zoo for the 2D Infinite-Scaling Sidescroller Platformer.

Provides 7 distinct trained model families (plus `EvolvableLinearModel` and
`RandomBaselineModel` from `baseline_model.py`):

1. `GeneticLinearModel` (`linear`):
   - Direct linear policy over the 16-D raw state vector trained via a (mu, lambda)
     Genetic Algorithm with crossover, L2 weight decay, and Gaussian mutation.
2. `QLearningModel` (`qlearning`):
   - Value-based Reinforcement Learning agent using tactical time-to-contact state
     abstraction and n-step Temporal-Difference Q-Learning.
3. `NeuroEvolutionMLPModel` (`mlp`):
   - 2-layer Feedforward Neural Network with mutable hidden layer size and
     activation (`tanh`, `relu`, `gelu`), trained via the Cross-Entropy Method (CEM).
4. `DecisionTreePolicyModel` (`tree`):
   - Hierarchical Binary Decision Tree policy with mutable `max_depth` and split
     feature space (`kinematic` vs `raw`), trained via evolutionary subtree search.
5. `PolicyGradientREINFORCEModel` (`reinforce`):
   - Differentiable Softmax Policy Gradient RL agent trained via Monte-Carlo
     REINFORCE with moving-average baseline subtraction and entropy regularization.
6. `KNNMemoryModel` (`knn`):
   - Non-parametric instance-based k-Nearest Neighbors episodic memory controller
     using inverse-distance-weighted Q-value voting over prototype centroids.
7. `RecurrentElmanModel` (`rnn`):
   - Stateful Leaky Elman Recurrent Neural Network with persistent temporal memory
     across frames within an episode, trained via neuroevolution.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from baseline_model import (
    BaseModel,
    EvolvableLinearModel,
    perturb_int,
    perturb_numeric,
)
from game import (
    ACTION_DUCK,
    ACTION_JUMP,
    ACTION_LEFT,
    ACTION_NOOP,
    ACTION_RIGHT,
    EnvironmentConfig,
    NUM_ACTIONS,
    SidescrollerGame,
)


# ---------------------------------------------------------------------------
# Shared Feature Engineering Helpers
# ---------------------------------------------------------------------------

def extract_kinematic_features(state: List[float]) -> List[float]:
    """
    Compute 10 normalized speed-adjusted kinematic sensors from the 16-D raw state:
      [0] on_ground (1 or 0)
      [1] airborne (1 or 0)
      [2] vy_norm
      [3] gap_jump_signal: high when a pit gap or upward step-wall is within jump lead time
      [4] ground_hazard_jump_signal: high when a spike/saw is within jump lead time
      [5] overhead_duck_signal: high when passing under or approaching an overhead barrier
      [6] second_hazard_close: proximity of second obstacle
      [7] safe_runway: 1.0 when no immediate hazard or gap requires action
      [8] player_x_offset: normalized horizontal offset from center-left
      [9] speed_scale: normalized scroll speed
    """
    px = state[0] * 800.0
    vy_norm = state[2]
    on_ground = state[3]
    is_ducking = state[4] > 0.5
    airborne = 1.0 - on_ground
    scroll_speed = max(4.5, state[5] * 20.0)
    dist_to_edge = state[7] * 500.0
    next_plat_dx = state[8] * 500.0
    next_plat_dy = state[9] * 200.0
    obs1_dx = state[10] * 500.0
    obs1_dy = state[11] * 200.0
    obs1_overhead = state[13]
    obs2_dx = state[14] * 500.0

    player_h = 22.0 if is_ducking else 42.0
    plat_step_dy = next_plat_dy - player_h

    has_gap_or_wall = ((next_plat_dx - dist_to_edge) > 5.0) or (plat_step_dy < -4.0)
    ttc_edge = (dist_to_edge - 25.0) / scroll_speed
    if has_gap_or_wall and -1.5 <= ttc_edge <= 9.5:
        gap_jump_signal = max(0.2, 1.0 - abs(ttc_edge - 4.0) / 6.0)
    else:
        gap_jump_signal = 0.0

    ttc_obs1 = (obs1_dx - 28.0) / scroll_speed
    if obs1_overhead < 0.5 and abs(obs1_dy - (player_h - 30.0)) < 75.0 and -1.0 <= ttc_obs1 <= 9.0:
        ground_hazard_jump_signal = max(0.2, 1.0 - abs(ttc_obs1 - 3.8) / 5.5)
    else:
        ground_hazard_jump_signal = 0.0

    if obs1_overhead > 0.5 and -45.0 <= obs1_dx <= 38.0 + 4.5 * scroll_speed:
        overhead_duck_signal = 1.0
    else:
        overhead_duck_signal = 0.0

    ttc_obs2 = (obs2_dx - 28.0) / scroll_speed
    second_hazard_close = max(0.0, min(1.0, (18.0 - ttc_obs2) / 18.0)) if ttc_obs2 > 0 else 0.0

    safe_runway = 1.0 if (
        gap_jump_signal == 0.0
        and ground_hazard_jump_signal == 0.0
        and overhead_duck_signal == 0.0
    ) else 0.0

    return [
        on_ground,
        airborne,
        vy_norm,
        gap_jump_signal,
        ground_hazard_jump_signal,
        overhead_duck_signal,
        second_hazard_close,
        safe_runway,
        (px - 160.0) / 160.0,
        scroll_speed / 15.0,
    ]


def extract_policy_basis(state: List[float]) -> List[float]:
    """
    14-dimensional nonlinear basis features (10 kinematic sensors + 4 conjunctive
    interaction terms) for differentiable policy-gradient learning.
    """
    kf = extract_kinematic_features(state)
    on_ground = kf[0]
    airborne = kf[1]
    gap_sig = kf[3]
    ground_sig = kf[4]
    duck_sig = kf[5]
    second_sig = kf[6]
    return kf + [
        on_ground * max(gap_sig, ground_sig),
        on_ground * duck_sig,
        airborne * duck_sig,
        airborne * second_sig,
    ]


def _apply_activation(z: float, kind: str) -> float:
    if kind == "relu":
        return z if z > 0.0 else 0.01 * z
    if kind == "gelu":
        z_clip = max(-6.0, min(6.0, z))
        return z_clip / (1.0 + math.exp(-1.702 * z_clip))
    return math.tanh(max(-15.0, min(15.0, z)))


def _micro_evolution_step(
    model: BaseModel,
    seed: int,
    candidates: int = 3,
    eval_episodes: int = 3,
    env_config: Optional[EnvironmentConfig] = None,
) -> None:
    """
    Lightweight (1 + lambda) micro-evolutionary refinement used inside `evoHarness`
    so a candidate's mutated hyperparameters immediately guide parameter search.
    """
    game = SidescrollerGame(env_config=env_config)
    eval_seeds = [8000 + ((seed * 7 + i * 19) % 450) for i in range(eval_episodes)]

    def _score_candidate(cand: BaseModel) -> float:
        total = 0.0
        for ep_s in eval_seeds:
            cand.reset_episode()
            st = game.reset(seed=ep_s)
            while not game.done:
                act = cand.select_action(st)
                st, _, _, inf = game.step(act)
            total += float(inf["score"])
        return total / len(eval_seeds)

    best_score = _score_candidate(model)
    best_clone: Optional[BaseModel] = None

    for c_idx in range(candidates):
        trial = model.clone()
        trial.mutate(seed=seed + (c_idx + 1) * 997, mutate_hyperparams=False)
        sc = _score_candidate(trial)
        if sc > best_score:
            best_score = sc
            best_clone = trial

    if best_clone is not None:
        gen = model.generation
        hp = model.get_hyperparams()
        model.__dict__.update(copy.deepcopy(best_clone.__dict__))
        model.generation = gen
        model.hyperparams.update(hp)


# ---------------------------------------------------------------------------
# Model 1: Genetic Linear Policy Model (trained via Genetic Algorithm)
# ---------------------------------------------------------------------------

class GeneticLinearModel(BaseModel):
    """
    Linear policy model `a = argmax(W @ s + b)` over the 16-D raw state vector,
    trained with a Genetic Algorithm (tournament selection, uniform crossover,
    L2 regularization, and Gaussian weight mutation).
    """

    STATE_DIM = 16
    model_type = "GeneticLinear"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "mutation_rate": 0.30,
            "mutation_scale": 0.50,
            "crossover_prob": 0.50,
            "population_size": 28,
            "l2_decay": 0.005,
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
        self.training_history: List[float] = []

    def _refresh_name(self) -> None:
        self.name = (
            f"GeneticLinearModel"
            if self.generation == 0
            else f"GeneticLinearModel(gen={self.generation})"
        )

    def select_action(self, state: List[float]) -> int:
        best_action = 0
        best_logit = -float("inf")
        for a in range(NUM_ACTIONS):
            w_row = self.weights[a]
            logit = self.biases[a] + sum(w * s for w, s in zip(w_row, state))
            if logit > best_logit:
                best_logit = logit
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}
        for key, low, high, log_s in [
            ("mutation_rate", 0.05, 0.80, False),
            ("mutation_scale", 0.05, 1.80, True),
            ("crossover_prob", 0.15, 0.85, False),
            ("l2_decay", 0.0005, 0.08, True),
        ]:
            if rng.random() < 0.7:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)
        if rng.random() < 0.5:
            old_p = int(self.hyperparams["population_size"])
            new_p = perturb_int(old_p, rng, 12, 44, max_step=6)
            if new_p != old_p:
                self.hyperparams["population_size"] = new_p
                changes["population_size"] = (old_p, new_p)
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])
        shrink = 1.0 - float(self.hyperparams.get("l2_decay", 0.0))

        self.generation += 1
        self._refresh_name()
        for a in range(NUM_ACTIONS):
            for i in range(self.STATE_DIM):
                self.weights[a][i] *= shrink
                if rng.random() < rate:
                    self.weights[a][i] += rng.gauss(0.0, scale)
            if rng.random() < rate:
                self.biases[a] += rng.gauss(0.0, scale)

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 12,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        _micro_evolution_step(
            self,
            seed=seed,
            candidates=3,
            eval_episodes=max(2, budget_episodes // 4),
            env_config=env_config,
        )

    @staticmethod
    def _crossover(
        parent1: "GeneticLinearModel",
        parent2: "GeneticLinearModel",
        rng: random.Random,
        crossover_prob: float = 0.5,
    ) -> "GeneticLinearModel":
        child = GeneticLinearModel(hyperparams=parent1.get_hyperparams())
        for a in range(NUM_ACTIONS):
            for i in range(GeneticLinearModel.STATE_DIM):
                child.weights[a][i] = (
                    parent1.weights[a][i] if rng.random() < crossover_prob else parent2.weights[a][i]
                )
            child.biases[a] = parent1.biases[a] if rng.random() < crossover_prob else parent2.biases[a]
        return child

    def train(
        self,
        generations: int = 16,
        population_size: Optional[int] = None,
        episodes_per_eval: int = 8,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        """Train the linear policy using a (mu, lambda) Genetic Algorithm."""
        rng = random.Random(seed)
        pop_size = int(population_size or self.hyperparams["population_size"])
        cx_prob = float(self.hyperparams["crossover_prob"])
        base_rate = float(self.hyperparams["mutation_rate"])
        base_scale = float(self.hyperparams["mutation_scale"])

        population: List[GeneticLinearModel] = [
            GeneticLinearModel(seed=seed + i * 37, hyperparams=self.get_hyperparams())
            for i in range(pop_size)
        ]
        game = SidescrollerGame()
        self.training_history = []

        best_overall_score = -float("inf")
        best_overall_model: Optional[GeneticLinearModel] = None

        for gen in range(1, generations + 1):
            scored_pop: List[Tuple[float, GeneticLinearModel]] = []
            for indiv in population:
                total_score = 0.0
                for ep in range(episodes_per_eval):
                    state = game.reset(seed=500 + ep * 13)
                    while not game.done:
                        action = indiv.select_action(state)
                        state, _, _, info = game.step(action)
                    total_score += float(info["score"])
                scored_pop.append((total_score / episodes_per_eval, indiv))

            scored_pop.sort(key=lambda x: x[0], reverse=True)
            gen_best_score, gen_best_model = scored_pop[0]
            self.training_history.append(round(gen_best_score, 2))

            if gen_best_score > best_overall_score:
                best_overall_score = gen_best_score
                best_overall_model = gen_best_model.clone()

            if verbose and (gen == 1 or gen % 4 == 0 or gen == generations):
                print(
                    f"  [GeneticLinearModel]   Gen {gen:2d}/{generations} | "
                    f"Best Train Score: {gen_best_score:7.2f}"
                )

            elites = [indiv.clone() for _, indiv in scored_pop[:4]]
            top_pool = [indiv for _, indiv in scored_pop[: max(4, pop_size // 3)]]

            next_pop: List[GeneticLinearModel] = list(elites)
            mutation_scale = max(0.12, base_scale * (0.93 ** gen))
            while len(next_pop) < pop_size:
                p1 = rng.choice(top_pool)
                p2 = rng.choice(top_pool)
                child = self._crossover(p1, p2, rng, crossover_prob=cx_prob)
                child.mutate(
                    mutation_rate=base_rate,
                    mutation_scale=mutation_scale,
                    seed=rng.randrange(1_000_000_000),
                )
                next_pop.append(child)

            population = next_pop

        if best_overall_model is not None:
            self.weights = copy.deepcopy(best_overall_model.weights)
            self.biases = copy.deepcopy(best_overall_model.biases)
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model 2: Reinforcement Learning Q-Learning Model (n-Step TD)
# ---------------------------------------------------------------------------

class QLearningModel(BaseModel):
    """
    Value-based Reinforcement Learning model trained via Multi-Step (n-step)
    Temporal-Difference Q-Learning with mutable tactical horizon & TD hyperparameters.
    """

    model_type = "QLearning"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "learning_rate": 0.15,
            "gamma": 0.96,
            "n_step": 18,
            "epsilon_decay": 0.985,
            "ttc_jump_horizon": 8.5,
            "mutation_rate": 0.25,
            "mutation_scale": 0.80,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)
        self._refresh_name()

        self.rng = random.Random(seed)
        self.q_table: Dict[str, List[float]] = {}
        self.training_history: List[float] = []

    def _refresh_name(self) -> None:
        self.name = (
            "QLearningModel"
            if self.generation == 0
            else f"QLearningModel(gen={self.generation})"
        )

    def _encode_state(self, state: List[float]) -> str:
        """
        Map continuous 16-D state into a discrete tactical state key parameterized
        by the mutable `ttc_jump_horizon` hyperparameter.
        """
        on_ground = 1 if state[3] > 0.5 else 0
        is_ducking = 1 if state[4] > 0.5 else 0
        scroll_speed = max(4.5, state[5] * 20.0)
        dist_to_edge = state[7] * 500.0
        next_plat_dx = state[8] * 500.0
        next_plat_dy = state[9] * 200.0
        obs1_dx = state[10] * 500.0
        obs1_dy = state[11] * 200.0
        obs1_overhead = 1 if state[13] > 0.5 else 0

        horizon = float(self.hyperparams.get("ttc_jump_horizon", 8.5))
        player_h = 22.0 if is_ducking else 42.0
        plat_step_dy = next_plat_dy - player_h
        has_gap = (next_plat_dx - dist_to_edge) > 6.0
        has_step_up_wall = plat_step_dy < -4.0

        ttc_edge = (dist_to_edge - 24.0) / scroll_speed
        gap_or_wall_imminent = (has_gap or has_step_up_wall) and (-1.5 <= ttc_edge <= horizon + 0.5)

        ttc_obs1 = (obs1_dx - 28.0) / scroll_speed
        overhead_imminent = (obs1_overhead == 1) and (-45.0 <= obs1_dx <= 36.0 + 4.5 * scroll_speed)
        ground_obs_imminent = (
            obs1_overhead == 0
            and abs(obs1_dy - (player_h - 30.0)) < 75.0
            and (-1.0 <= ttc_obs1 <= horizon)
        )

        if overhead_imminent:
            situation = 3
        elif gap_or_wall_imminent:
            situation = 1
        elif ground_obs_imminent:
            situation = 2
        elif not on_ground:
            situation = 4
        else:
            situation = 0

        return f"{on_ground}:{situation}"

    @staticmethod
    def _encode_discrete_state(state: List[float]) -> str:
        """Backwards-compatible static encoder with default 8.5-tick horizon."""
        tmp = QLearningModel()
        return tmp._encode_state(state)

    def _get_q_values(self, state_key: str) -> List[float]:
        if state_key not in self.q_table:
            self.q_table[state_key] = [0.0 for _ in range(NUM_ACTIONS)]
        return self.q_table[state_key]

    def select_action(self, state: List[float]) -> int:
        state_key = self._encode_state(state)
        q_vals = self._get_q_values(state_key)
        best_action = 0
        best_q = q_vals[0]
        for a in range(1, NUM_ACTIONS):
            if q_vals[a] > best_q:
                best_q = q_vals[a]
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}
        for key, low, high, log_s in [
            ("learning_rate", 0.03, 0.45, True),
            ("gamma", 0.85, 0.992, False),
            ("epsilon_decay", 0.94, 0.995, False),
            ("ttc_jump_horizon", 5.5, 12.0, False),
            ("mutation_rate", 0.05, 0.65, False),
            ("mutation_scale", 0.10, 2.20, True),
        ]:
            if rng.random() < 0.65:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)
        if rng.random() < 0.6:
            old_n = int(self.hyperparams["n_step"])
            new_n = perturb_int(old_n, rng, 6, 28, max_step=4)
            if new_n != old_n:
                self.hyperparams["n_step"] = new_n
                changes["n_step"] = (old_n, new_n)
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])

        self.generation += 1
        self._refresh_name()

        # Ensure standard tactical states exist before mutating
        for g in (0, 1):
            for sit in range(5):
                self._get_q_values(f"{g}:{sit}")

        for q_vals in self.q_table.values():
            for a in range(NUM_ACTIONS):
                if rng.random() < rate:
                    q_vals[a] += rng.gauss(0.0, scale)

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 22,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        """Run a short burst of n-step TD updates governed by current hyperparameters."""
        gen = self.generation
        self._run_td_episodes(
            num_episodes=budget_episodes,
            base_ep_seed=8100 + (seed % 400),
            seed=seed,
            initial_epsilon=0.28,
            checkpoint_validation=False,
            verbose=False,
            env_config=env_config,
        )
        self.generation = gen
        self._refresh_name()

    def _run_td_episodes(
        self,
        num_episodes: int,
        base_ep_seed: int,
        seed: int,
        initial_epsilon: float = 0.85,
        checkpoint_validation: bool = True,
        verbose: bool = False,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> List[float]:
        rng = random.Random(seed)
        game = SidescrollerGame(env_config=env_config)
        lr = float(self.hyperparams["learning_rate"])
        gamma = float(self.hyperparams["gamma"])
        n_step = int(self.hyperparams["n_step"])
        eps_decay = float(self.hyperparams["epsilon_decay"])

        history: List[float] = []
        best_eval_score = -float("inf")
        best_q_table: Optional[Dict[str, List[float]]] = None

        for ep in range(1, num_episodes + 1):
            epsilon = max(0.02, initial_epsilon * (eps_decay ** ep))
            state = game.reset(seed=base_ep_seed + (ep % 50))
            trajectory: List[Tuple[str, int, float]] = []

            while not game.done:
                s_key = self._encode_state(state)
                if rng.random() < epsilon:
                    action = rng.randrange(NUM_ACTIONS)
                else:
                    action = self.select_action(state)

                next_state, reward, done, info = game.step(action)
                shaped_r = reward
                if done and info["death_reason"] != "max_steps_reached":
                    shaped_r = -80.0
                elif s_key.endswith(":0") and action == ACTION_JUMP:
                    shaped_r -= 1.5

                trajectory.append((s_key, action, shaped_r))
                state = next_state

            T = len(trajectory)
            for t in range(T):
                s_t, a_t, _ = trajectory[t]
                G = 0.0
                discount = 1.0
                horizon = min(T, t + n_step)
                for k in range(t, horizon):
                    G += discount * trajectory[k][2]
                    discount *= gamma
                if horizon < T:
                    next_s_key = trajectory[horizon][0]
                    G += discount * max(self._get_q_values(next_s_key))

                q_vals = self._get_q_values(s_t)
                q_vals[a_t] += lr * (G - q_vals[a_t])

            if checkpoint_validation and (ep % 50 == 0 or ep == 1 or ep == num_episodes):
                val_total = 0.0
                for v_ep in range(10):
                    v_state = game.reset(seed=3000 + v_ep)
                    while not game.done:
                        v_act = self.select_action(v_state)
                        v_state, _, _, v_info = game.step(v_act)
                    val_total += float(v_info["score"])
                val_mean = val_total / 10.0
                history.append(round(val_mean, 2))

                if val_mean > best_eval_score:
                    best_eval_score = val_mean
                    best_q_table = copy.deepcopy(self.q_table)

                if verbose:
                    print(
                        f"  [QLearningModel]       Ep  {ep:3d}/{num_episodes} | "
                        f"eps={epsilon:.2f} | States={len(self.q_table):2d} | "
                        f"Val Mean Score: {val_mean:7.2f}"
                    )

        if checkpoint_validation and best_q_table is not None:
            self.q_table = best_q_table
        return history

    def train(
        self,
        num_episodes: int = 300,
        learning_rate: Optional[float] = None,
        gamma: Optional[float] = None,
        n_step: Optional[int] = None,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        if learning_rate is not None:
            self.hyperparams["learning_rate"] = learning_rate
        if gamma is not None:
            self.hyperparams["gamma"] = gamma
        if n_step is not None:
            self.hyperparams["n_step"] = n_step

        self.training_history = self._run_td_episodes(
            num_episodes=num_episodes,
            base_ep_seed=2000,
            seed=seed,
            initial_epsilon=0.85,
            checkpoint_validation=True,
            verbose=verbose,
        )
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model 3: NeuroEvolution Multi-Layer Perceptron (MLP + Cross-Entropy Method)
# ---------------------------------------------------------------------------

class NeuroEvolutionMLPModel(BaseModel):
    """
    2-Layer Nonlinear Neural Network (`10 kinematic features -> hidden_dim -> 5 actions`)
    with mutable hidden size and activation (`tanh`, `relu`, `gelu`), trained via
    the Cross-Entropy Method (CEM).
    """

    INPUT_DIM = 10
    OUTPUT_DIM = NUM_ACTIONS
    model_type = "NeuroEvolutionMLP"

    extract_kinematic_features = staticmethod(extract_kinematic_features)

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "hidden_dim": 16,
            "activation": "tanh",
            "elite_frac": 0.25,
            "population_size": 28,
            "mutation_rate": 0.30,
            "mutation_scale": 0.40,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)

        self.hidden_dim = int(self.hyperparams["hidden_dim"])
        self._refresh_name()

        rng = random.Random(seed)
        self.w1: List[List[float]] = [
            [rng.gauss(0.0, 0.4) for _ in range(self.INPUT_DIM)]
            for _ in range(self.hidden_dim)
        ]
        self.b1: List[float] = [0.0 for _ in range(self.hidden_dim)]
        self.w2: List[List[float]] = [
            [rng.gauss(0.0, 0.4) for _ in range(self.hidden_dim)]
            for _ in range(self.OUTPUT_DIM)
        ]
        self.b2: List[float] = [0.0 for _ in range(self.OUTPUT_DIM)]
        self.training_history: List[float] = []

    def _refresh_name(self) -> None:
        self.name = (
            "NeuroEvolutionMLPModel"
            if self.generation == 0
            else f"NeuroEvolutionMLPModel(gen={self.generation},h={self.hidden_dim},{self.hyperparams['activation']})"
        )

    def _resize_hidden(self, new_hidden_dim: int, rng: random.Random) -> None:
        old_h = self.hidden_dim
        if new_hidden_dim == old_h:
            return
        if new_hidden_dim < old_h:
            self.w1 = [row[:] for row in self.w1[:new_hidden_dim]]
            self.b1 = self.b1[:new_hidden_dim]
            self.w2 = [row[:new_hidden_dim] for row in self.w2]
        else:
            extra = new_hidden_dim - old_h
            for _ in range(extra):
                self.w1.append([rng.gauss(0.0, 0.25) for _ in range(self.INPUT_DIM)])
                self.b1.append(0.0)
            for a in range(self.OUTPUT_DIM):
                self.w2[a].extend(rng.gauss(0.0, 0.15) for _ in range(extra))
        self.hidden_dim = new_hidden_dim
        self.hyperparams["hidden_dim"] = new_hidden_dim

    def select_action(self, state: List[float]) -> int:
        feats = extract_kinematic_features(state)
        act_kind = str(self.hyperparams.get("activation", "tanh"))
        h_dim = len(self.b1)

        hidden: List[float] = [0.0] * h_dim
        for h in range(h_dim):
            z = self.b1[h] + sum(w * x for w, x in zip(self.w1[h], feats))
            hidden[h] = _apply_activation(z, act_kind)

        best_action = 0
        best_logit = -float("inf")
        for a in range(self.OUTPUT_DIM):
            logit = self.b2[a] + sum(w * h_val for w, h_val in zip(self.w2[a], hidden))
            if logit > best_logit:
                best_logit = logit
                best_action = a
        return best_action

    def get_flat_params(self) -> List[float]:
        params: List[float] = []
        for row in self.w1:
            params.extend(row)
        params.extend(self.b1)
        for row in self.w2:
            params.extend(row)
        params.extend(self.b2)
        return params

    def set_flat_params(self, params: List[float]) -> None:
        h_dim = self.hidden_dim
        idx = 0
        self.w1 = []
        for _ in range(h_dim):
            self.w1.append(list(params[idx : idx + self.INPUT_DIM]))
            idx += self.INPUT_DIM
        self.b1 = list(params[idx : idx + h_dim])
        idx += h_dim
        self.w2 = []
        for _ in range(self.OUTPUT_DIM):
            self.w2.append(list(params[idx : idx + h_dim]))
            idx += h_dim
        self.b2 = list(params[idx : idx + self.OUTPUT_DIM])

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}

        if rng.random() < 0.55:
            old_h = self.hidden_dim
            new_h = perturb_int(old_h, rng, 8, 32, max_step=4)
            if new_h != old_h:
                self._resize_hidden(new_h, rng)
                changes["hidden_dim"] = (old_h, new_h)

        if rng.random() < 0.35:
            old_act = str(self.hyperparams["activation"])
            choices = [a for a in ("tanh", "relu", "gelu") if a != old_act]
            new_act = rng.choice(choices)
            self.hyperparams["activation"] = new_act
            changes["activation"] = (old_act, new_act)

        for key, low, high, log_s in [
            ("elite_frac", 0.12, 0.45, False),
            ("mutation_rate", 0.08, 0.75, False),
            ("mutation_scale", 0.08, 1.30, True),
        ]:
            if rng.random() < 0.65:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)

        self._refresh_name()
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])

        self.generation += 1
        self._refresh_name()
        params = self.get_flat_params()
        for i in range(len(params)):
            if rng.random() < rate:
                params[i] += rng.gauss(0.0, scale)
        self.set_flat_params(params)

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 12,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        _micro_evolution_step(
            self,
            seed=seed,
            candidates=3,
            eval_episodes=max(2, budget_episodes // 4),
            env_config=env_config,
        )

    def train(
        self,
        generations: int = 16,
        population_size: Optional[int] = None,
        elite_frac: Optional[float] = None,
        episodes_per_eval: int = 8,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        """Train the 2-layer MLP using the Cross-Entropy Method (CEM)."""
        rng = random.Random(seed)
        pop_size = int(population_size or self.hyperparams["population_size"])
        e_frac = float(elite_frac or self.hyperparams["elite_frac"])
        num_params = len(self.get_flat_params())
        num_elites = max(2, int(pop_size * e_frac))

        mean_vec = [0.0 for _ in range(num_params)]
        std_vec = [0.85 for _ in range(num_params)]

        game = SidescrollerGame()
        self.training_history = []
        best_overall_score = -float("inf")
        best_overall_params: Optional[List[float]] = None

        for gen in range(1, generations + 1):
            candidates: List[Tuple[float, List[float]]] = []
            for i in range(pop_size):
                if i == 0 and best_overall_params is not None:
                    params = list(best_overall_params)
                else:
                    params = [mean_vec[p] + rng.gauss(0.0, std_vec[p]) for p in range(num_params)]

                self.set_flat_params(params)
                total_score = 0.0
                for ep in range(episodes_per_eval):
                    state = game.reset(seed=700 + ep * 19)
                    while not game.done:
                        action = self.select_action(state)
                        state, _, _, info = game.step(action)
                    total_score += float(info["score"])
                candidates.append((total_score / episodes_per_eval, params))

            candidates.sort(key=lambda x: x[0], reverse=True)
            gen_best_score, gen_best_params = candidates[0]
            self.training_history.append(round(gen_best_score, 2))

            if gen_best_score > best_overall_score:
                best_overall_score = gen_best_score
                best_overall_params = list(gen_best_params)

            if verbose and (gen == 1 or gen % 4 == 0 or gen == generations):
                print(
                    f"  [NeuroEvolutionMLP]    Gen {gen:2d}/{generations} | "
                    f"Best Train Score: {gen_best_score:7.2f}"
                )

            elite_params = [p for _, p in candidates[:num_elites]]
            for idx in range(num_params):
                vals = [ep_vec[idx] for ep_vec in elite_params]
                new_mean = sum(vals) / num_elites
                variance = sum((v - new_mean) ** 2 for v in vals) / num_elites
                mean_vec[idx] = 0.7 * new_mean + 0.3 * mean_vec[idx]
                std_vec[idx] = max(0.10, min(1.2, math.sqrt(variance + 1e-4)))

        if best_overall_params is not None:
            self.set_flat_params(best_overall_params)
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model 4: Evolutionary Decision Tree Policy Model
# ---------------------------------------------------------------------------

class DecisionTreePolicyModel(BaseModel):
    """
    Hierarchical Binary Decision Tree policy of depth `max_depth`.
    Internal nodes split on `feature[feat_idx] <= threshold`, routing observations
    to one of `2 ** max_depth` leaf action-logit distributions.
    """

    model_type = "DecisionTree"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "max_depth": 3,
            "feature_space": "kinematic",
            "split_mutation_prob": 0.22,
            "population_size": 28,
            "mutation_rate": 0.32,
            "mutation_scale": 0.45,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)

        self.max_depth = int(self.hyperparams["max_depth"])
        self._refresh_name()

        rng = random.Random(seed)
        self._init_tree(rng)
        self.training_history: List[float] = []

    def _feature_dim(self) -> int:
        return 10 if self.hyperparams.get("feature_space", "kinematic") == "kinematic" else 16

    def _refresh_name(self) -> None:
        self.name = (
            "DecisionTreePolicyModel"
            if self.generation == 0
            else f"DecisionTreePolicyModel(gen={self.generation},d={self.max_depth})"
        )

    def _init_tree(self, rng: random.Random) -> None:
        f_dim = self._feature_dim()
        num_internal = (1 << self.max_depth) - 1
        num_leaves = 1 << self.max_depth
        self.split_features: List[int] = [rng.randrange(f_dim) for _ in range(num_internal)]
        self.split_thresholds: List[float] = [rng.uniform(-0.1, 0.85) for _ in range(num_internal)]
        self.leaf_logits: List[List[float]] = [
            [rng.gauss(0.0, 0.6) for _ in range(NUM_ACTIONS)]
            for _ in range(num_leaves)
        ]

    def _resize_depth(self, new_depth: int, rng: random.Random) -> None:
        old_depth = self.max_depth
        if new_depth == old_depth:
            return
        f_dim = self._feature_dim()

        while self.max_depth < new_depth:
            # Grow tree by 1 level: each leaf becomes two sibling leaves inheriting parent logits
            for _ in range(1 << self.max_depth):
                self.split_features.append(rng.randrange(f_dim))
                self.split_thresholds.append(rng.uniform(0.0, 0.75))
            new_leaves: List[List[float]] = []
            for leaf in self.leaf_logits:
                left_leaf = [v + rng.gauss(0.0, 0.1) for v in leaf]
                right_leaf = [v + rng.gauss(0.0, 0.1) for v in leaf]
                new_leaves.extend([left_leaf, right_leaf])
            self.leaf_logits = new_leaves
            self.max_depth += 1

        while self.max_depth > new_depth:
            # Prune bottom level: average pairs of sibling leaves back into parent leaf
            self.max_depth -= 1
            num_internal = (1 << self.max_depth) - 1
            self.split_features = self.split_features[:num_internal]
            self.split_thresholds = self.split_thresholds[:num_internal]
            merged_leaves: List[List[float]] = []
            for i in range(0, len(self.leaf_logits), 2):
                l_vec = self.leaf_logits[i]
                r_vec = self.leaf_logits[i + 1]
                merged_leaves.append([(a + b) * 0.5 for a, b in zip(l_vec, r_vec)])
            self.leaf_logits = merged_leaves

        self.hyperparams["max_depth"] = self.max_depth

    def select_action(self, state: List[float]) -> int:
        feats = (
            extract_kinematic_features(state)
            if self.hyperparams.get("feature_space", "kinematic") == "kinematic"
            else state
        )
        node = 0
        num_internal = (1 << self.max_depth) - 1
        while node < num_internal:
            f_idx = self.split_features[node] % len(feats)
            thresh = self.split_thresholds[node]
            if feats[f_idx] <= thresh:
                node = 2 * node + 1
            else:
                node = 2 * node + 2

        leaf_idx = node - num_internal
        logits = self.leaf_logits[leaf_idx]
        best_action = 0
        best_val = logits[0]
        for a in range(1, NUM_ACTIONS):
            if logits[a] > best_val:
                best_val = logits[a]
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}

        if rng.random() < 0.55:
            old_d = self.max_depth
            new_d = perturb_int(old_d, rng, 2, 5, max_step=1)
            if new_d != old_d:
                self._resize_depth(new_d, rng)
                changes["max_depth"] = (old_d, new_d)

        if rng.random() < 0.25:
            old_fs = str(self.hyperparams["feature_space"])
            new_fs = "raw" if old_fs == "kinematic" else "kinematic"
            self.hyperparams["feature_space"] = new_fs
            f_dim = self._feature_dim()
            self.split_features = [f % f_dim for f in self.split_features]
            changes["feature_space"] = (old_fs, new_fs)

        for key, low, high, log_s in [
            ("split_mutation_prob", 0.05, 0.55, False),
            ("mutation_rate", 0.08, 0.75, False),
            ("mutation_scale", 0.08, 1.20, True),
        ]:
            if rng.random() < 0.65:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)

        self._refresh_name()
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])
        split_prob = float(self.hyperparams["split_mutation_prob"])
        f_dim = self._feature_dim()

        self.generation += 1
        self._refresh_name()

        for i in range(len(self.split_features)):
            if rng.random() < split_prob:
                self.split_features[i] = rng.randrange(f_dim)
            if rng.random() < rate:
                self.split_thresholds[i] = max(
                    -1.2, min(1.5, self.split_thresholds[i] + rng.gauss(0.0, scale * 0.5))
                )

        for leaf in self.leaf_logits:
            for a in range(NUM_ACTIONS):
                if rng.random() < rate:
                    leaf[a] += rng.gauss(0.0, scale)

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 12,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        _micro_evolution_step(
            self,
            seed=seed,
            candidates=4,
            eval_episodes=max(2, budget_episodes // 4),
            env_config=env_config,
        )

    @staticmethod
    def _crossover(
        p1: "DecisionTreePolicyModel",
        p2: "DecisionTreePolicyModel",
        rng: random.Random,
    ) -> "DecisionTreePolicyModel":
        child = p1.clone()
        if p1.max_depth == p2.max_depth:
            for i in range(len(child.split_features)):
                if rng.random() < 0.5:
                    child.split_features[i] = p2.split_features[i]
                    child.split_thresholds[i] = p2.split_thresholds[i]
            for i in range(len(child.leaf_logits)):
                if rng.random() < 0.5:
                    child.leaf_logits[i] = list(p2.leaf_logits[i])
        return child

    def train(
        self,
        generations: int = 16,
        population_size: Optional[int] = None,
        episodes_per_eval: int = 8,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        """Train the Decision Tree Policy via evolutionary tree search."""
        rng = random.Random(seed)
        pop_size = int(population_size or self.hyperparams["population_size"])
        population: List[DecisionTreePolicyModel] = [
            DecisionTreePolicyModel(seed=seed + i * 41, hyperparams=self.get_hyperparams())
            for i in range(pop_size)
        ]
        game = SidescrollerGame()
        self.training_history = []
        best_score = -float("inf")
        best_tree: Optional[DecisionTreePolicyModel] = None

        for gen in range(1, generations + 1):
            scored: List[Tuple[float, DecisionTreePolicyModel]] = []
            for indiv in population:
                total = 0.0
                for ep in range(episodes_per_eval):
                    st = game.reset(seed=4000 + ep * 17)
                    while not game.done:
                        act = indiv.select_action(st)
                        st, _, _, info = game.step(act)
                    total += float(info["score"])
                scored.append((total / episodes_per_eval, indiv))

            scored.sort(key=lambda x: x[0], reverse=True)
            gen_best_score, gen_best = scored[0]
            self.training_history.append(round(gen_best_score, 2))

            if gen_best_score > best_score:
                best_score = gen_best_score
                best_tree = gen_best.clone()

            if verbose and (gen == 1 or gen % 4 == 0 or gen == generations):
                print(
                    f"  [DecisionTreePolicy]   Gen {gen:2d}/{generations} | "
                    f"Best Train Score: {gen_best_score:7.2f}"
                )

            elites = [indiv.clone() for _, indiv in scored[:4]]
            pool = [indiv for _, indiv in scored[: max(4, pop_size // 3)]]
            next_pop: List[DecisionTreePolicyModel] = list(elites)
            while len(next_pop) < pop_size:
                c = self._crossover(rng.choice(pool), rng.choice(pool), rng)
                c.mutate(seed=rng.randrange(1_000_000_000))
                next_pop.append(c)
            population = next_pop

        if best_tree is not None:
            self.max_depth = best_tree.max_depth
            self.split_features = list(best_tree.split_features)
            self.split_thresholds = list(best_tree.split_thresholds)
            self.leaf_logits = copy.deepcopy(best_tree.leaf_logits)
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model 5: Policy Gradient REINFORCE Model (Differentiable Softmax Policy RL)
# ---------------------------------------------------------------------------

class PolicyGradientREINFORCEModel(BaseModel):
    """
    Stochastic Softmax Policy Network trained via analytical Policy Gradient
    (REINFORCE with moving-average return baseline and entropy regularization).
    """

    BASIS_DIM = 14
    model_type = "PolicyGradient"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "learning_rate": 0.045,
            "gamma": 0.95,
            "temperature": 0.80,
            "entropy_coef": 0.015,
            "return_horizon": 24,
            "mutation_rate": 0.25,
            "mutation_scale": 0.35,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)
        self._refresh_name()

        rng = random.Random(seed)
        self.weights: List[List[float]] = [
            [rng.gauss(0.0, 0.25) for _ in range(self.BASIS_DIM)]
            for _ in range(NUM_ACTIONS)
        ]
        self.biases: List[float] = [0.0 for _ in range(NUM_ACTIONS)]
        self.training_history: List[float] = []

    def _refresh_name(self) -> None:
        self.name = (
            "PolicyGradientREINFORCEModel"
            if self.generation == 0
            else f"PolicyGradientREINFORCEModel(gen={self.generation})"
        )

    def _action_probs(self, basis: List[float]) -> List[float]:
        temp = max(0.15, float(self.hyperparams.get("temperature", 0.80)))
        logits = [
            (self.biases[a] + sum(w * x for w, x in zip(self.weights[a], basis))) / temp
            for a in range(NUM_ACTIONS)
        ]
        max_l = max(logits)
        exps = [math.exp(max(-20.0, l - max_l)) for l in logits]
        total = sum(exps)
        return [e / total for e in exps]

    def select_action(self, state: List[float]) -> int:
        basis = extract_policy_basis(state)
        best_action = 0
        best_logit = -float("inf")
        for a in range(NUM_ACTIONS):
            logit = self.biases[a] + sum(w * x for w, x in zip(self.weights[a], basis))
            if logit > best_logit:
                best_logit = logit
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}
        for key, low, high, log_s in [
            ("learning_rate", 0.008, 0.18, True),
            ("gamma", 0.84, 0.99, False),
            ("temperature", 0.25, 1.80, True),
            ("entropy_coef", 0.001, 0.08, True),
            ("mutation_rate", 0.05, 0.65, False),
            ("mutation_scale", 0.05, 1.10, True),
        ]:
            if rng.random() < 0.65:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)
        if rng.random() < 0.5:
            old_h = int(self.hyperparams["return_horizon"])
            new_h = perturb_int(old_h, rng, 10, 40, max_step=6)
            if new_h != old_h:
                self.hyperparams["return_horizon"] = new_h
                changes["return_horizon"] = (old_h, new_h)
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])

        self.generation += 1
        self._refresh_name()
        for a in range(NUM_ACTIONS):
            for j in range(self.BASIS_DIM):
                if rng.random() < rate:
                    self.weights[a][j] += rng.gauss(0.0, scale)
            if rng.random() < rate:
                self.biases[a] += rng.gauss(0.0, scale)

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 20,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        gen = self.generation
        self._run_pg_episodes(
            num_episodes=budget_episodes,
            base_ep_seed=8500 + (seed % 400),
            seed=seed,
            checkpoint_validation=False,
            verbose=False,
            env_config=env_config,
        )
        self.generation = gen
        self._refresh_name()

    def _run_pg_episodes(
        self,
        num_episodes: int,
        base_ep_seed: int,
        seed: int,
        checkpoint_validation: bool = True,
        verbose: bool = False,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> List[float]:
        rng = random.Random(seed)
        game = SidescrollerGame(env_config=env_config)
        lr = float(self.hyperparams["learning_rate"])
        gamma = float(self.hyperparams["gamma"])
        ent_coef = float(self.hyperparams["entropy_coef"])
        horizon_k = int(self.hyperparams["return_horizon"])
        temp = max(0.15, float(self.hyperparams["temperature"]))

        history: List[float] = []
        best_val = -float("inf")
        best_w: Optional[List[List[float]]] = None
        best_b: Optional[List[float]] = None
        running_baseline = 0.0

        for ep in range(1, num_episodes + 1):
            state = game.reset(seed=base_ep_seed + (ep % 60))
            traj_basis: List[List[float]] = []
            traj_probs: List[List[float]] = []
            traj_actions: List[int] = []
            traj_rewards: List[float] = []

            while not game.done:
                basis = extract_policy_basis(state)
                probs = self._action_probs(basis)
                r_u = rng.random()
                cum = 0.0
                chosen = NUM_ACTIONS - 1
                for a, p in enumerate(probs):
                    cum += p
                    if r_u <= cum:
                        chosen = a
                        break

                next_state, reward, done, info = game.step(chosen)
                shaped_r = reward
                if done and info["death_reason"] != "max_steps_reached":
                    shaped_r = -65.0
                elif basis[7] > 0.5 and chosen == ACTION_JUMP:
                    shaped_r -= 1.2

                traj_basis.append(basis)
                traj_probs.append(probs)
                traj_actions.append(chosen)
                traj_rewards.append(shaped_r)
                state = next_state

            T = len(traj_rewards)
            if T == 0:
                continue

            returns: List[float] = [0.0] * T
            for t in range(T):
                G = 0.0
                disc = 1.0
                end_t = min(T, t + horizon_k)
                for k in range(t, end_t):
                    G += disc * traj_rewards[k]
                    disc *= gamma
                returns[t] = G

            mean_ret = sum(returns) / T
            running_baseline = 0.85 * running_baseline + 0.15 * mean_ret
            var_ret = sum((g - running_baseline) ** 2 for g in returns) / T
            std_ret = math.sqrt(var_ret) + 1e-5

            step_lr = lr / max(1.0, math.sqrt(T / 40.0))
            for t in range(T):
                adv = max(-3.0, min(3.0, (returns[t] - running_baseline) / std_ret))
                basis = traj_basis[t]
                probs = traj_probs[t]
                act = traj_actions[t]
                entropy_sum = sum(p * math.log(max(1e-8, p)) for p in probs)

                for a in range(NUM_ACTIONS):
                    indicator = 1.0 if a == act else 0.0
                    pg_signal = adv * (indicator - probs[a]) / temp
                    ent_grad = -ent_coef * probs[a] * (math.log(max(1e-8, probs[a])) - entropy_sum)
                    grad_scale = step_lr * (pg_signal + ent_grad)
                    w_row = self.weights[a]
                    for j in range(self.BASIS_DIM):
                        w_row[j] = max(-8.0, min(8.0, w_row[j] + grad_scale * basis[j]))
                    self.biases[a] = max(-8.0, min(8.0, self.biases[a] + grad_scale))

            if checkpoint_validation and (ep % 50 == 0 or ep == 1 or ep == num_episodes):
                val_total = 0.0
                for v_ep in range(10):
                    v_st = game.reset(seed=5500 + v_ep)
                    while not game.done:
                        v_act = self.select_action(v_st)
                        v_st, _, _, v_inf = game.step(v_act)
                    val_total += float(v_inf["score"])
                val_mean = val_total / 10.0
                history.append(round(val_mean, 2))

                if val_mean > best_val:
                    best_val = val_mean
                    best_w = copy.deepcopy(self.weights)
                    best_b = list(self.biases)

                if verbose:
                    print(
                        f"  [PolicyGradientRL]     Ep  {ep:3d}/{num_episodes} | "
                        f"temp={temp:.2f} | Val Mean Score: {val_mean:7.2f}"
                    )

        if checkpoint_validation and best_w is not None and best_b is not None:
            self.weights = best_w
            self.biases = best_b
        return history

    def train(
        self,
        num_episodes: int = 300,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        self.training_history = self._run_pg_episodes(
            num_episodes=num_episodes,
            base_ep_seed=5000,
            seed=seed,
            checkpoint_validation=True,
            verbose=verbose,
        )
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model 6: k-Nearest Neighbors Episodic Memory Model (Non-Parametric ML)
# ---------------------------------------------------------------------------

class KNNMemoryModel(BaseModel):
    """
    Non-parametric instance-based controller storing prototype centroids and
    action-value estimates `(centroid, q_values, visit_count)` in 10-D kinematic
    feature space. Uses inverse-distance-weighted k-Nearest Neighbors voting.
    """

    FEAT_DIM = 10
    model_type = "KNNMemory"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "k_neighbors": 5,
            "distance_power": 1.5,
            "max_prototypes": 64,
            "merge_radius": 0.30,
            "learning_rate": 0.20,
            "n_step": 18,
            "mutation_rate": 0.25,
            "mutation_scale": 0.50,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)
        self._refresh_name()

        rng = random.Random(seed)
        self.prototypes: List[Dict[str, Any]] = []
        # Seed initial random prototypes so an untrained KNN model can immediately act and mutate
        for _ in range(16):
            self.prototypes.append(
                {
                    "centroid": [rng.uniform(0.0, 1.0) for _ in range(self.FEAT_DIM)],
                    "q_values": [rng.gauss(0.0, 1.0) for _ in range(NUM_ACTIONS)],
                    "visits": 1,
                }
            )
        self.training_history: List[float] = []

    def _refresh_name(self) -> None:
        self.name = (
            "KNNMemoryModel"
            if self.generation == 0
            else f"KNNMemoryModel(gen={self.generation},k={self.hyperparams['k_neighbors']})"
        )

    @staticmethod
    def _sq_dist(a: List[float], b: List[float]) -> float:
        return sum((x - y) * (x - y) for x, y in zip(a, b))

    def select_action(self, state: List[float]) -> int:
        if not self.prototypes:
            return ACTION_NOOP
        feats = extract_kinematic_features(state)
        k = max(1, min(len(self.prototypes), int(self.hyperparams.get("k_neighbors", 5))))
        power = float(self.hyperparams.get("distance_power", 1.5))

        dists: List[Tuple[float, List[float]]] = [
            (self._sq_dist(feats, p["centroid"]), p["q_values"])
            for p in self.prototypes
        ]
        dists.sort(key=lambda x: x[0])
        nearest = dists[:k]

        agg_q = [0.0] * NUM_ACTIONS
        for sq_d, q_vals in nearest:
            dist = math.sqrt(sq_d)
            weight = 1.0 / ((dist + 1e-3) ** power)
            for a in range(NUM_ACTIONS):
                agg_q[a] += weight * q_vals[a]

        best_action = 0
        best_val = agg_q[0]
        for a in range(1, NUM_ACTIONS):
            if agg_q[a] > best_val:
                best_val = agg_q[a]
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}

        if rng.random() < 0.6:
            old_k = int(self.hyperparams["k_neighbors"])
            new_k = perturb_int(old_k, rng, 1, 13, max_step=2)
            if new_k != old_k:
                self.hyperparams["k_neighbors"] = new_k
                changes["k_neighbors"] = (old_k, new_k)

        if rng.random() < 0.5:
            old_mp = int(self.hyperparams["max_prototypes"])
            new_mp = perturb_int(old_mp, rng, 24, 120, max_step=16)
            if new_mp != old_mp:
                self.hyperparams["max_prototypes"] = new_mp
                if len(self.prototypes) > new_mp:
                    self.prototypes.sort(key=lambda p: p.get("visits", 1), reverse=True)
                    self.prototypes = self.prototypes[:new_mp]
                changes["max_prototypes"] = (old_mp, new_mp)

        for key, low, high, log_s in [
            ("distance_power", 0.5, 3.5, False),
            ("merge_radius", 0.12, 0.65, False),
            ("learning_rate", 0.05, 0.45, True),
            ("mutation_rate", 0.05, 0.65, False),
            ("mutation_scale", 0.08, 1.50, True),
        ]:
            if rng.random() < 0.6:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)

        self._refresh_name()
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])

        self.generation += 1
        self._refresh_name()
        for proto in self.prototypes:
            for i in range(self.FEAT_DIM):
                if rng.random() < rate * 0.4:
                    proto["centroid"][i] = max(-1.0, min(1.5, proto["centroid"][i] + rng.gauss(0.0, 0.08)))
            for a in range(NUM_ACTIONS):
                if rng.random() < rate:
                    proto["q_values"][a] += rng.gauss(0.0, scale)

    def _update_memory(self, feats: List[float], action: int, target_return: float) -> None:
        lr = float(self.hyperparams["learning_rate"])
        max_protos = int(self.hyperparams["max_prototypes"])
        merge_r_sq = float(self.hyperparams["merge_radius"]) ** 2

        best_idx = -1
        best_sq_d = float("inf")
        for idx, proto in enumerate(self.prototypes):
            sq_d = self._sq_dist(feats, proto["centroid"])
            if sq_d < best_sq_d:
                best_sq_d = sq_d
                best_idx = idx

        if best_idx >= 0 and best_sq_d <= merge_r_sq:
            proto = self.prototypes[best_idx]
            proto["visits"] = int(proto.get("visits", 1)) + 1
            c_lr = min(0.15, 1.0 / proto["visits"])
            for i in range(self.FEAT_DIM):
                proto["centroid"][i] += c_lr * (feats[i] - proto["centroid"][i])
            proto["q_values"][action] += lr * (target_return - proto["q_values"][action])
        else:
            q_init = [0.0] * NUM_ACTIONS
            q_init[action] = target_return
            if len(self.prototypes) >= max_protos:
                # Replace least-visited prototype
                min_idx = min(range(len(self.prototypes)), key=lambda i: self.prototypes[i].get("visits", 1))
                self.prototypes[min_idx] = {"centroid": list(feats), "q_values": q_init, "visits": 1}
            else:
                self.prototypes.append({"centroid": list(feats), "q_values": q_init, "visits": 1})

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 20,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        gen = self.generation
        self._run_knn_episodes(
            num_episodes=budget_episodes,
            base_ep_seed=8800 + (seed % 400),
            seed=seed,
            initial_epsilon=0.25,
            checkpoint_validation=False,
            verbose=False,
            env_config=env_config,
        )
        self.generation = gen
        self._refresh_name()

    def _run_knn_episodes(
        self,
        num_episodes: int,
        base_ep_seed: int,
        seed: int,
        initial_epsilon: float = 0.80,
        checkpoint_validation: bool = True,
        verbose: bool = False,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> List[float]:
        rng = random.Random(seed)
        game = SidescrollerGame(env_config=env_config)
        n_step = int(self.hyperparams.get("n_step", 18))
        gamma = 0.96

        history: List[float] = []
        best_val = -float("inf")
        best_protos: Optional[List[Dict[str, Any]]] = None

        for ep in range(1, num_episodes + 1):
            epsilon = max(0.03, initial_epsilon * (0.982 ** ep))
            state = game.reset(seed=base_ep_seed + (ep % 55))
            traj: List[Tuple[List[float], int, float]] = []

            while not game.done:
                feats = extract_kinematic_features(state)
                if rng.random() < epsilon:
                    action = rng.randrange(NUM_ACTIONS)
                else:
                    action = self.select_action(state)

                next_state, reward, done, info = game.step(action)
                shaped_r = reward
                if done and info["death_reason"] != "max_steps_reached":
                    shaped_r = -75.0
                elif feats[7] > 0.5 and action == ACTION_JUMP:
                    shaped_r -= 1.4

                traj.append((feats, action, shaped_r))
                state = next_state

            T = len(traj)
            # Subsample trajectory steps slightly for crisp prototype consolidation
            for t in range(0, T, 2):
                f_t, a_t, _ = traj[t]
                G = 0.0
                disc = 1.0
                end_t = min(T, t + n_step)
                for k in range(t, end_t):
                    G += disc * traj[k][2]
                    disc *= gamma
                self._update_memory(f_t, a_t, G)
            if T > 0 and (T - 1) % 2 != 0:
                f_last, a_last, r_last = traj[-1]
                self._update_memory(f_last, a_last, r_last)

            if checkpoint_validation and (ep % 50 == 0 or ep == 1 or ep == num_episodes):
                val_total = 0.0
                for v_ep in range(10):
                    v_st = game.reset(seed=6500 + v_ep)
                    while not game.done:
                        v_act = self.select_action(v_st)
                        v_st, _, _, v_inf = game.step(v_act)
                    val_total += float(v_inf["score"])
                val_mean = val_total / 10.0
                history.append(round(val_mean, 2))

                if val_mean > best_val:
                    best_val = val_mean
                    best_protos = copy.deepcopy(self.prototypes)

                if verbose:
                    print(
                        f"  [KNNMemoryModel]       Ep  {ep:3d}/{num_episodes} | "
                        f"Protos={len(self.prototypes):3d} | k={self.hyperparams['k_neighbors']} | "
                        f"Val Mean Score: {val_mean:7.2f}"
                    )

        if checkpoint_validation and best_protos is not None:
            self.prototypes = best_protos
        return history

    def train(
        self,
        num_episodes: int = 250,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        self.prototypes = []
        self.training_history = self._run_knn_episodes(
            num_episodes=num_episodes,
            base_ep_seed=6000,
            seed=seed,
            initial_epsilon=0.85,
            checkpoint_validation=True,
            verbose=verbose,
        )
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model 7: Stateful Leaky Elman Recurrent Neural Network (RNN Policy)
# ---------------------------------------------------------------------------

class RecurrentElmanModel(BaseModel):
    """
    Stateful Leaky Elman Recurrent Neural Network:
      h_tilde = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h)
      h_t     = (1 - leak) * h_{t-1} + leak * h_tilde
      a_t     = argmax(W_hy @ h_t + b_y)
    Maintains temporal context across ticks within an episode.
    """

    INPUT_DIM = 10
    OUTPUT_DIM = NUM_ACTIONS
    model_type = "RecurrentRNN"

    def __init__(
        self,
        seed: Optional[int] = None,
        generation: int = 0,
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.generation = generation
        self.hyperparams = {
            "hidden_dim": 12,
            "context_leak": 0.65,
            "population_size": 24,
            "mutation_rate": 0.30,
            "mutation_scale": 0.42,
        }
        if hyperparams:
            self.hyperparams.update(hyperparams)

        self.hidden_dim = int(self.hyperparams["hidden_dim"])
        self._refresh_name()

        rng = random.Random(seed)
        self.w_xh: List[List[float]] = [
            [rng.gauss(0.0, 0.4) for _ in range(self.INPUT_DIM)]
            for _ in range(self.hidden_dim)
        ]
        self.w_hh: List[List[float]] = [
            [rng.gauss(0.0, 0.25) for _ in range(self.hidden_dim)]
            for _ in range(self.hidden_dim)
        ]
        self.b_h: List[float] = [0.0 for _ in range(self.hidden_dim)]
        self.w_hy: List[List[float]] = [
            [rng.gauss(0.0, 0.4) for _ in range(self.hidden_dim)]
            for _ in range(self.OUTPUT_DIM)
        ]
        self.b_y: List[float] = [0.0 for _ in range(self.OUTPUT_DIM)]
        self.hidden_state: List[float] = [0.0 for _ in range(self.hidden_dim)]
        self.training_history: List[float] = []

    def _refresh_name(self) -> None:
        self.name = (
            "RecurrentElmanModel"
            if self.generation == 0
            else f"RecurrentElmanModel(gen={self.generation},h={self.hidden_dim},leak={self.hyperparams['context_leak']:.2f})"
        )

    def reset_episode(self) -> None:
        self.hidden_state = [0.0 for _ in range(self.hidden_dim)]

    def _resize_hidden(self, new_h: int, rng: random.Random) -> None:
        old_h = self.hidden_dim
        if new_h == old_h:
            return
        if new_h < old_h:
            self.w_xh = [row[:] for row in self.w_xh[:new_h]]
            self.w_hh = [row[:new_h] for row in self.w_hh[:new_h]]
            self.b_h = self.b_h[:new_h]
            self.w_hy = [row[:new_h] for row in self.w_hy]
        else:
            extra = new_h - old_h
            for h in range(old_h):
                self.w_hh[h].extend(rng.gauss(0.0, 0.12) for _ in range(extra))
            for _ in range(extra):
                self.w_xh.append([rng.gauss(0.0, 0.25) for _ in range(self.INPUT_DIM)])
                self.w_hh.append([rng.gauss(0.0, 0.12) for _ in range(new_h)])
                self.b_h.append(0.0)
            for a in range(self.OUTPUT_DIM):
                self.w_hy[a].extend(rng.gauss(0.0, 0.15) for _ in range(extra))
        self.hidden_dim = new_h
        self.hyperparams["hidden_dim"] = new_h
        self.reset_episode()

    def select_action(self, state: List[float]) -> int:
        if len(self.hidden_state) != self.hidden_dim:
            self.reset_episode()

        feats = extract_kinematic_features(state)
        leak = float(self.hyperparams.get("context_leak", 0.65))
        prev_h = self.hidden_state
        new_h: List[float] = [0.0] * self.hidden_dim

        for h in range(self.hidden_dim):
            z_in = sum(w * x for w, x in zip(self.w_xh[h], feats))
            z_rec = sum(w * hp for w, hp in zip(self.w_hh[h], prev_h))
            h_tilde = math.tanh(max(-15.0, min(15.0, self.b_h[h] + z_in + z_rec)))
            new_h[h] = (1.0 - leak) * prev_h[h] + leak * h_tilde

        self.hidden_state = new_h

        best_action = 0
        best_logit = -float("inf")
        for a in range(self.OUTPUT_DIM):
            logit = self.b_y[a] + sum(w * hv for w, hv in zip(self.w_hy[a], new_h))
            if logit > best_logit:
                best_logit = logit
                best_action = a
        return best_action

    def mutate_hyperparams(
        self,
        seed: Optional[int] = None,
        strength: float = 0.25,
    ) -> Dict[str, Tuple[Any, Any]]:
        rng = random.Random(seed)
        changes: Dict[str, Tuple[Any, Any]] = {}

        if rng.random() < 0.5:
            old_h = self.hidden_dim
            new_h = perturb_int(old_h, rng, 6, 24, max_step=3)
            if new_h != old_h:
                self._resize_hidden(new_h, rng)
                changes["hidden_dim"] = (old_h, new_h)

        for key, low, high, log_s in [
            ("context_leak", 0.15, 1.00, False),
            ("mutation_rate", 0.08, 0.75, False),
            ("mutation_scale", 0.08, 1.25, True),
        ]:
            if rng.random() < 0.65:
                old_v = float(self.hyperparams[key])
                new_v = perturb_numeric(old_v, rng, low, high, strength=strength, log_scale=log_s)
                if new_v != old_v:
                    self.hyperparams[key] = new_v
                    changes[key] = (old_v, new_v)

        self._refresh_name()
        return changes

    def mutate(
        self,
        mutation_rate: Optional[float] = None,
        mutation_scale: Optional[float] = None,
        seed: Optional[int] = None,
        mutate_hyperparams: bool = False,
    ) -> None:
        rng = random.Random(seed)
        if mutate_hyperparams:
            self.mutate_hyperparams(seed=rng.randrange(1_000_000_000))
        rate = float(mutation_rate if mutation_rate is not None else self.hyperparams["mutation_rate"])
        scale = float(mutation_scale if mutation_scale is not None else self.hyperparams["mutation_scale"])

        self.generation += 1
        self._refresh_name()
        for mat in (self.w_xh, self.w_hh, self.w_hy):
            for row in mat:
                for i in range(len(row)):
                    if rng.random() < rate:
                        row[i] += rng.gauss(0.0, scale)
        for vec in (self.b_h, self.b_y):
            for i in range(len(vec)):
                if rng.random() < rate:
                    vec[i] += rng.gauss(0.0, scale)
        self.reset_episode()

    def adapt_in_harness(
        self,
        seed: int = 42,
        budget_episodes: int = 12,
        env_config: Optional[EnvironmentConfig] = None,
    ) -> None:
        _micro_evolution_step(
            self,
            seed=seed,
            candidates=3,
            eval_episodes=max(2, budget_episodes // 4),
            env_config=env_config,
        )

    def train(
        self,
        generations: int = 16,
        population_size: Optional[int] = None,
        episodes_per_eval: int = 8,
        seed: int = 42,
        verbose: bool = True,
    ) -> List[float]:
        """Train the Recurrent Elman Network via elitist neuroevolution."""
        rng = random.Random(seed)
        pop_size = int(population_size or self.hyperparams["population_size"])
        population: List[RecurrentElmanModel] = [
            RecurrentElmanModel(seed=seed + i * 53, hyperparams=self.get_hyperparams())
            for i in range(pop_size)
        ]
        game = SidescrollerGame()
        self.training_history = []
        best_score = -float("inf")
        best_rnn: Optional[RecurrentElmanModel] = None

        for gen in range(1, generations + 1):
            scored: List[Tuple[float, RecurrentElmanModel]] = []
            for indiv in population:
                total = 0.0
                for ep in range(episodes_per_eval):
                    indiv.reset_episode()
                    st = game.reset(seed=7000 + ep * 23)
                    while not game.done:
                        act = indiv.select_action(st)
                        st, _, _, info = game.step(act)
                    total += float(info["score"])
                scored.append((total / episodes_per_eval, indiv))

            scored.sort(key=lambda x: x[0], reverse=True)
            gen_best_score, gen_best = scored[0]
            self.training_history.append(round(gen_best_score, 2))

            if gen_best_score > best_score:
                best_score = gen_best_score
                best_rnn = gen_best.clone()

            if verbose and (gen == 1 or gen % 4 == 0 or gen == generations):
                print(
                    f"  [RecurrentElmanRNN]    Gen {gen:2d}/{generations} | "
                    f"Best Train Score: {gen_best_score:7.2f}"
                )

            elites = [indiv.clone() for _, indiv in scored[:4]]
            pool = [indiv for _, indiv in scored[: max(4, pop_size // 3)]]
            next_pop: List[RecurrentElmanModel] = list(elites)
            scale = max(0.12, float(self.hyperparams["mutation_scale"]) * (0.93 ** gen))
            while len(next_pop) < pop_size:
                child = rng.choice(pool).clone()
                child.mutate(mutation_scale=scale, seed=rng.randrange(1_000_000_000))
                next_pop.append(child)
            population = next_pop

        if best_rnn is not None:
            self.hidden_dim = best_rnn.hidden_dim
            self.w_xh = copy.deepcopy(best_rnn.w_xh)
            self.w_hh = copy.deepcopy(best_rnn.w_hh)
            self.b_h = list(best_rnn.b_h)
            self.w_hy = copy.deepcopy(best_rnn.w_hy)
            self.b_y = list(best_rnn.b_y)
            self.reset_episode()
        self.generation = 0
        self._refresh_name()
        return self.training_history


# ---------------------------------------------------------------------------
# Model Type Registry & Candidate Factory (used by evoHarness & CLI)
# ---------------------------------------------------------------------------

MODEL_TYPE_REGISTRY: Dict[str, Callable[..., BaseModel]] = {
    "EvolvableLinear": EvolvableLinearModel,
    "GeneticLinear": GeneticLinearModel,
    "QLearning": QLearningModel,
    "NeuroEvolutionMLP": NeuroEvolutionMLPModel,
    "DecisionTree": DecisionTreePolicyModel,
    "PolicyGradient": PolicyGradientREINFORCEModel,
    "KNNMemory": KNNMemoryModel,
    "RecurrentRNN": RecurrentElmanModel,
}

CLI_MODEL_ALIASES: Dict[str, str] = {
    "evolinear": "EvolvableLinear",
    "linear": "GeneticLinear",
    "qlearning": "QLearning",
    "mlp": "NeuroEvolutionMLP",
    "tree": "DecisionTree",
    "reinforce": "PolicyGradient",
    "knn": "KNNMemory",
    "rnn": "RecurrentRNN",
}


def create_candidate_model(
    model_type: str,
    seed: Optional[int] = None,
    generation: int = 1,
    hyperparams: Optional[Dict[str, Any]] = None,
) -> BaseModel:
    """Instantiate any registered candidate model type by canonical name or CLI alias."""
    canonical = CLI_MODEL_ALIASES.get(model_type.lower(), model_type)
    if canonical not in MODEL_TYPE_REGISTRY:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Valid types: {list(MODEL_TYPE_REGISTRY.keys())}"
        )
    cls = MODEL_TYPE_REGISTRY[canonical]
    return cls(seed=seed, generation=generation, hyperparams=hyperparams)


# ---------------------------------------------------------------------------
# Serialization Helpers for Trained Models
# ---------------------------------------------------------------------------

def save_trained_models(
    models_or_linear: Any,
    q_model: Optional[QLearningModel] = None,
    mlp_model: Optional[NeuroEvolutionMLPModel] = None,
    path: str = "trainedModels.json",
) -> None:
    """
    Save all trained models (including hyperparameters and parameters) to JSON.
    Supports passing a dict/list of models or legacy 3-model positional arguments.
    """
    if isinstance(models_or_linear, dict):
        model_list = list(models_or_linear.values())
    elif isinstance(models_or_linear, list):
        model_list = models_or_linear
    else:
        model_list = [m for m in (models_or_linear, q_model, mlp_model) if m is not None]

    payload: Dict[str, Any] = {}
    for m in model_list:
        if isinstance(m, GeneticLinearModel):
            payload["GeneticLinearModel"] = {
                "hyperparams": m.get_hyperparams(),
                "weights": m.weights,
                "biases": m.biases,
                "training_history": m.training_history,
            }
        elif isinstance(m, QLearningModel):
            payload["QLearningModel"] = {
                "hyperparams": m.get_hyperparams(),
                "q_table": m.q_table,
                "training_history": m.training_history,
            }
        elif isinstance(m, NeuroEvolutionMLPModel):
            payload["NeuroEvolutionMLPModel"] = {
                "hyperparams": m.get_hyperparams(),
                "w1": m.w1,
                "b1": m.b1,
                "w2": m.w2,
                "b2": m.b2,
                "training_history": m.training_history,
            }
        elif isinstance(m, DecisionTreePolicyModel):
            payload["DecisionTreePolicyModel"] = {
                "hyperparams": m.get_hyperparams(),
                "max_depth": m.max_depth,
                "split_features": m.split_features,
                "split_thresholds": m.split_thresholds,
                "leaf_logits": m.leaf_logits,
                "training_history": m.training_history,
            }
        elif isinstance(m, PolicyGradientREINFORCEModel):
            payload["PolicyGradientREINFORCEModel"] = {
                "hyperparams": m.get_hyperparams(),
                "weights": m.weights,
                "biases": m.biases,
                "training_history": m.training_history,
            }
        elif isinstance(m, KNNMemoryModel):
            payload["KNNMemoryModel"] = {
                "hyperparams": m.get_hyperparams(),
                "prototypes": m.prototypes,
                "training_history": m.training_history,
            }
        elif isinstance(m, RecurrentElmanModel):
            payload["RecurrentElmanModel"] = {
                "hyperparams": m.get_hyperparams(),
                "hidden_dim": m.hidden_dim,
                "w_xh": m.w_xh,
                "w_hh": m.w_hh,
                "b_h": m.b_h,
                "w_hy": m.w_hy,
                "b_y": m.b_y,
                "training_history": m.training_history,
            }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_trained_models(
    path: str = "trainedModels.json",
) -> Optional[Dict[str, BaseModel]]:
    actual_path = path
    if not os.path.exists(actual_path) and path == "trainedModels.json":
        if os.path.exists("trained_models.json"):
            actual_path = "trained_models.json"
    if not os.path.exists(actual_path):
        return None

    with open(actual_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    loaded: Dict[str, BaseModel] = {}

    if "GeneticLinearModel" in data:
        d = data["GeneticLinearModel"]
        m = GeneticLinearModel(hyperparams=d.get("hyperparams"))
        m.weights = d["weights"]
        m.biases = d["biases"]
        m.training_history = d.get("training_history", [])
        loaded["linear"] = m

    if "QLearningModel" in data:
        d = data["QLearningModel"]
        m = QLearningModel(hyperparams=d.get("hyperparams"))
        m.q_table = d["q_table"]
        m.training_history = d.get("training_history", [])
        loaded["qlearning"] = m

    if "NeuroEvolutionMLPModel" in data:
        d = data["NeuroEvolutionMLPModel"]
        hp = d.get("hyperparams") or {"hidden_dim": len(d["b1"])}
        m = NeuroEvolutionMLPModel(hyperparams=hp)
        m.hidden_dim = len(d["b1"])
        m.w1 = d["w1"]
        m.b1 = d["b1"]
        m.w2 = d["w2"]
        m.b2 = d["b2"]
        m.training_history = d.get("training_history", [])
        loaded["mlp"] = m

    if "DecisionTreePolicyModel" in data:
        d = data["DecisionTreePolicyModel"]
        m = DecisionTreePolicyModel(hyperparams=d.get("hyperparams"))
        m.max_depth = int(d["max_depth"])
        m.split_features = d["split_features"]
        m.split_thresholds = d["split_thresholds"]
        m.leaf_logits = d["leaf_logits"]
        m.training_history = d.get("training_history", [])
        loaded["tree"] = m

    if "PolicyGradientREINFORCEModel" in data:
        d = data["PolicyGradientREINFORCEModel"]
        m = PolicyGradientREINFORCEModel(hyperparams=d.get("hyperparams"))
        m.weights = d["weights"]
        m.biases = d["biases"]
        m.training_history = d.get("training_history", [])
        loaded["reinforce"] = m

    if "KNNMemoryModel" in data:
        d = data["KNNMemoryModel"]
        m = KNNMemoryModel(hyperparams=d.get("hyperparams"))
        m.prototypes = d["prototypes"]
        m.training_history = d.get("training_history", [])
        loaded["knn"] = m

    if "RecurrentElmanModel" in data:
        d = data["RecurrentElmanModel"]
        m = RecurrentElmanModel(hyperparams=d.get("hyperparams"))
        m.hidden_dim = int(d["hidden_dim"])
        m.w_xh = d["w_xh"]
        m.w_hh = d["w_hh"]
        m.b_h = d["b_h"]
        m.w_hy = d["w_hy"]
        m.b_y = d["b_y"]
        m.reset_episode()
        m.training_history = d.get("training_history", [])
        loaded["rnn"] = m

    return loaded if loaded else None
