"""Local paired preview. All baseline outcomes come from the original hybrid worker."""
import argparse
import ctypes
import json
import pickle
import sys
import time
from multiprocessing import Pool
from threading import Semaphore

import numpy as np
import settings as cfg

sys.path.insert(0, str(cfg.reference / "HAI_Baseline_C"))
import Organic_experiential_learning as runner
from Individual import Individual, _doubles, _updates, _indices, _choice, _numpy_choice
from Native import lib

lib.advised_steps.argtypes = [
    ctypes.c_int, ctypes.c_ssize_t, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _doubles, _doubles, _updates, _doubles, _updates, _indices, _indices,
    _doubles, _doubles, _choice]
lib.advised_steps.restype = None


class Learner(Individual):
    """Change only the training action rule. Do not enter the advice path on control trials."""
    def __init__(self, follow, **params):
        super().__init__(**params)
        self.follow = follow
        if follow is not None and not hasattr(self.landscape, 'advice'):
            # The greedy local adviser knows one-step rewards, including downhill moves.
            rewards = self.landscape.fitness[self.landscape.next_indices]
            self.landscape.advice = np.ascontiguousarray(rewards.argmax(axis=1), dtype=np.intp)

    def learn(self, steps=100, reset_state=False):
        if self.follow is None:
            return super().learn(steps=steps, reset_state=reset_state)
        if reset_state:
            self.reset_state()
        if steps <= 0:
            return
        previous = self._next_action
        start = self.total_learning_steps + int(previous is not None)
        count = steps + int(previous is None)
        draws = np.random.random_sample(count)
        flags = self.follow[start:start+count]
        assert flags.size == count
        pos = np.array([self._state_index(self.state), self._state_index(self.best_state),
                        -1 if previous is None else previous], dtype=np.intp)
        current, best = np.empty(steps), np.empty(steps)
        lib.advised_steps(self.N, steps, self.alpha, self.gamma, self.tau,
                          self.landscape.fitness, self.Q_table, self._updated_pairs,
                          draws, flags, self.landscape.advice, pos, current, best, _numpy_choice)
        self.state = list(format(pos[0], f"0{self.N}b"))
        self.best_state = list(format(pos[1], f"0{self.N}b"))
        self.fitness, self.best_fitness = float(current[-1]), float(best[-1])
        self.fitness_across_time.extend(current.tolist())
        self.best_fitness_across_time.extend(best.tolist())
        self.steps += steps
        self.total_learning_steps += steps
        self._next_action = int(pos[2])
        self._next_action_tau = self.tau
        self._next_action_learning = True


def advice_draws(seed, K, loop, learners):
    # Separate from np.random's legacy training/evaluation stream. The same
    # uniforms are thresholded at each p, including SARSA's final carry action.
    rng = np.random.default_rng(np.random.SeedSequence([seed, K, loop, 816]))
    return rng.random((learners, 1 + cfg.learning_steps_list[-1]))


def experiment(task):
    seed, K, loop, rate, n_learners, accuracy = task
    flags = advice_draws(seed, K, loop, n_learners) < rate
    n_checkpoints = len(cfg.learning_steps_list)
    train = np.empty((n_learners, 2, 1 + cfg.learning_steps_list[-1]))
    test_current = np.zeros((n_checkpoints, 1 + cfg.search_iteration))
    discovery = np.zeros((n_checkpoints, 3))
    learner_number = 0

    class Observed(Learner):
        # Read-only records. The reference worker calls learn at every checkpoint
        # and evaluates shallow copies with fresh state and no further updates.
        def __init__(self, **params):
            nonlocal learner_number
            self.idx = learner_number
            learner_number += 1
            super().__init__(follow=(flags[self.idx] if rate > 0 else None), **params)
            if self.idx == 0:
                # With distinct fitnesses the count of visited fitnesses equals
                # the count of distinct states visited on each evaluation path.
                assert np.unique(self.landscape.fitness).size == 2 ** cfg.N

        def learn(self, *args, **kwargs):
            super().learn(*args, **kwargs)
            if self.total_learning_steps == cfg.learning_steps_list[-1]:
                train[self.idx] = [self.best_fitness_across_time, self.fitness_across_time]

        def evaluate(self, *args, **kwargs):
            value = super().evaluate(*args, **kwargs)
            j = cfg.learning_steps_list.index(self.total_learning_steps)
            test_current[j] += self.fitness_across_time
            discovery[j, 0] += len(set(self.fitness_across_time))
            discovery[j, 1] += value == 1.0
            discovery[j, 2] += value > self.best_fitness_across_time[cfg.short_test]
            return value

    # Use the hybrid runner's unmodified func, including its randomization,
    # evaluation, knowledge definitions, data order and aggregation per learner.
    original = runner.Individual
    out = {}
    try:
        runner.Individual = Observed
        runner.func(N=cfg.N, K=K, individual_reset_num=n_learners,
                    learning_steps_list=cfg.learning_steps_list,
                    search_iteration=cfg.search_iteration,
                    evaluation_reset_num=cfg.evaluation_reset_num,
                    alpha=cfg.alpha, gamma=cfg.gamma, tau_learning=cfg.tau_learning,
                    tau_evaluation=cfg.tau_evaluation, compute_accuracy=accuracy,
                    base_seed=seed, loop=loop, return_dict=out, sema=Semaphore(0))
    finally:
        runner.Individual = original
    assert learner_number == n_learners
    scalar = np.array([r[0] for r in out[loop]])
    paths = np.array([r[1] for r in out[loop]])
    np.testing.assert_array_equal(scalar[:, :, 0], paths[:, :, -1])
    np.testing.assert_array_equal(scalar[:, :, 4], train[:, 0, cfg.learning_steps_list])
    np.testing.assert_array_equal(scalar[:, :, 5], train[:, 1, cfg.learning_steps_list])
    assert np.all(np.diff(paths, axis=-1) >= 0)
    np.testing.assert_array_equal(paths[:, :, 0], np.broadcast_to(paths[:, :1, 0], paths[:, :, 0].shape))
    runs = n_learners * cfg.evaluation_reset_num
    return (scalar, paths, train.mean(axis=0), test_current / runs, discovery / runs,
            flags[:, :-1].mean())


def save_run(folder, rate, seed, outputs, retain_raw=False):
    folder.mkdir(parents=True, exist_ok=True)
    K, L = len(cfg.K_list), cfg.landscape_iteration
    data = {}
    keys = ['scalar', 'trajectories', 'train', 'test_current', 'discovery', 'uptake']
    for key, values in zip(keys, zip(*outputs)):
        a = np.stack(values)
        data[key] = a.reshape(K, L, *a.shape[1:])
    if retain_raw:
        np.savez_compressed(folder / 'learner_check.npz', scalar=data['scalar'],
                            trajectories=data['trajectories'])
    # Keep the exact pooled-over-person reduction order of the original worker.
    params = cfg.baseline_settings(seed)
    path = folder / 'Organic_experiential_learning_results'
    path.mkdir(exist_ok=True)
    (path/'organic_learning_settings').write_bytes(pickle.dumps(params))
    for j, steps in enumerate(cfg.learning_steps_list):
        for m, name in enumerate(cfg.measures):
            values = data['scalar'][:, :, :, j, m].reshape(K, -1)
            if name.endswith('q_accuracy'):
                summary = [np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in values]
            else:
                summary = values.mean(axis=1).tolist()
            key = f'organic_learning_steps_{steps}_{name}_across_K'
            (path / key).write_bytes(pickle.dumps(summary))
        series = data['trajectories'][:, :, :, j, :].reshape(K, -1, cfg.search_iteration+1)
        key = f'organic_learning_steps_{steps}_{cfg.trajectory_key}_across_K'
        (path / key).write_bytes(pickle.dumps(series.mean(axis=1).tolist()))
    for key in ('scalar', 'trajectories'):
        data[key] = data[key].mean(axis=2)
    np.savez_compressed(folder / 'landscapes.npz', **data)
    params.update(advice_probability=rate, advice_realized=float(data['uptake'].mean()),
                  advice_rule="Highest immediate fitness among all mandatory single-bit moves. "
                              "First maximizing action for ties. Training only.",
                  measures=cfg.measures, train=['best', 'current'],
                  discovery=['distinct_states', 'found_global_best', f'improved_after_{cfg.short_test}'])
    (folder / 'settings.json').write_text(json.dumps(params, indent=2) + '\n')
    print('p', rate, 'Pooled rows: training best, test best, training current, test final, state coverage',
          np.round(data['scalar'].mean(axis=(0, 1))[:, [4,0,5,2,7]].T, 6), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=9)
    parser.add_argument('--seed', type=int, default=cfg.base_seed)
    parser.add_argument('--rates', type=float, nargs='+', default=cfg.advice_rates)
    parser.add_argument('--grid', action='store_true', help="All 21 uptake rates at 5-point intervals.")
    parser.add_argument('--retain-control', action='store_true')
    args = parser.parse_args()
    root = cfg.RESULTS / f'seed_{args.seed}'
    t = time.perf_counter()
    with Pool(args.workers) as pool:
        for rate in (cfg.uptake_grid if args.grid else args.rates):
            if not 0 <= rate <= 1 or abs(100*rate - round(100*rate)) > 1e-8:
                raise ValueError("Choose an integer percentage of uptake in [0, 100].")
            tasks = [(args.seed, k, i, rate, cfg.individual_reset_num, cfg.compute_accuracy)
                     for k in cfg.K_list for i in range(cfg.landscape_iteration)]
            outputs = pool.map(experiment, tasks, 1)
            save_run(root / cfg.rate_name(rate), rate, args.seed, outputs,
                     retain_raw=(args.retain_control and rate == 0))
            print(f'Elapsed {time.perf_counter()-t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
