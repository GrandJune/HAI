"""Compare reduced, seeded worker runs without writing any simulation results."""

import copy
import sys
import time
from pathlib import Path
from threading import Semaphore
from unittest.mock import patch

import numpy as np


N = 10
K_list = [2, 4, 6, 8, 9]
learning_steps_list = [0, 100, 200, 300, 400, 500]
landscape_iteration = 2
individual_reset_num = 2
search_iteration = 100
evaluation_reset_num = 3
base_seed = 1000


def load_runner(folder):
    # Both scripts import Landscape and Individual by the same module names.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / folder))
    try:
        import Organic_experiential_learning as runner
        return runner
    finally:
        sys.path.pop(0)
        for name in ("Organic_experiential_learning", "Landscape", "Individual"):
            sys.modules.pop(name, None)


def snapshot(individual):
    return (individual.state.copy(), individual.best_state.copy(),
            individual.fitness_across_time.copy(), individual.best_fitness_across_time.copy(),
            individual.total_learning_steps, individual._next_action,
            individual.Q_table.copy(), individual._updated_pairs.copy(), np.random.get_state())


def search_path(runner):
    # Check a learner directly, including the action carried to each next checkpoint.
    np.random.seed(base_seed)
    landscape = runner.Landscape(N=N, K=4, norm="MaxMin")
    individual = runner.Individual(N=N, landscape=landscape, alpha=0.8, gamma=0.9, tau=1.0)
    path = []
    for learning_steps in learning_steps_list:
        individual.learn(steps=learning_steps - individual.total_learning_steps)
        path.append(snapshot(individual))
        training_random_state = np.random.get_state()
        np.random.seed(1234)
        evaluator = copy.copy(individual)
        evaluator.evaluate(steps=search_iteration, tau=0.1, reset_state=True)
        path.append(snapshot(evaluator))
        np.random.set_state(training_random_state)
    return landscape.IM, landscape.FC, landscape.fitness_cache, landscape.fitness_rank_cache, path


def run_workers(runner):
    # Time only the original worker interface, excluding imports and process startup.
    returns, random_states = [], []
    elapsed = 0.0
    for K in K_list:
        for loop in range(landscape_iteration):
            return_dict = {}
            sema = Semaphore(0)
            t0 = time.perf_counter()
            runner.func(N=N, K=K, individual_reset_num=individual_reset_num,
                        learning_steps_list=learning_steps_list, search_iteration=search_iteration,
                        evaluation_reset_num=evaluation_reset_num, alpha=0.8, gamma=0.9,
                        tau_learning=1.0, tau_evaluation=0.1, compute_accuracy=True,
                        base_seed=base_seed, loop=loop, return_dict=return_dict, sema=sema)
            elapsed += time.perf_counter() - t0
            returns.extend(return_dict[loop])
            random_states.append(np.random.get_state())
    outcomes = np.asarray([item[0] for item in returns])
    trajectories = np.asarray([item[1] for item in returns])
    return outcomes, trajectories, random_states, elapsed


def check_draws(original, hybrid):
    """Compare the actual sequence of action uniforms outside the timed runs."""
    from Native import lib
    shadow = np.random.RandomState(0)
    choice = np.random.choice
    search_steps = lib.search_steps
    expected, observed = [], []

    def record_choice(*args, **kwargs):
        # Copy the RNG state just before each scalar weighted action choice.
        # The original function still draws the action from its own stream.
        if len(args) == 1 and "p" in kwargs:
            shadow.set_state(np.random.get_state())
            expected.append(shadow.random_sample())
        return choice(*args, **kwargs)

    def record_search(*args):
        observed.extend(args[9].tolist())  # Draws passed to C++, including replays.
        return search_steps(*args)

    with patch.object(np.random, "choice", record_choice):
        run_workers(original)
    with patch.object(lib, "search_steps", record_search):
        run_workers(hybrid)
    np.testing.assert_array_equal(observed, expected)
    print("Matched {0} action draws in search order.".format(len(expected)))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    original = load_runner("HAI_Baseline")
    hybrid = load_runner("HAI_Baseline_C")
    np.testing.assert_equal(search_path(hybrid), search_path(original))
    print("Matched landscape, training and evaluation paths, Q-tables, updates and RNG states.")

    reference, paths, states, python_time = run_workers(original)
    result, hybrid_paths, hybrid_states, hybrid_time = run_workers(hybrid)
    np.testing.assert_equal(hybrid_states, states)
    np.testing.assert_array_equal(hybrid_paths, paths)
    np.testing.assert_array_equal(result[:, :, :9], reference[:, :, :9])
    np.testing.assert_allclose(result[:, :, 9:], reference[:, :, 9:],
                               rtol=0, atol=1e-12, equal_nan=True)
    errors = np.nanmax(np.abs(result - reference), axis=(0, 1))
    print("Matched {0} individual checkpoints and {1} trajectory values.".format(
        result.shape[0] * result.shape[1], paths.size))
    print("Maximum absolute errors for the 11 measures in worker order:", errors)
    print("Serial worker time: Python {0:.4f} s, hybrid {1:.4f} s, speedup {2:.2f}x".format(
        python_time, hybrid_time, python_time / hybrid_time))
    check_draws(original, hybrid)
