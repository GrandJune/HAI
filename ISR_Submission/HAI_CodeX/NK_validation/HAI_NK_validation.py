#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Does the original Q-table learner reproduce familiar NK patterns?

Each worker owns one landscape. Compare the baseline with strict improvement,
an untrained random walk, two changes to the test rule, and two advice rates.
K, seeds and loop indices determine independent landscapes. All methods within
a landscape use the same test starts and random numbers.
"""
import argparse
import copy
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np
from Landscape import Landscape
from Individual import AdvisedIndividual, advice_draws
from Benchmark import Benchmark, landscape_measures, search_measures

N = 10
K_list = list(range(N))
original_K = [2, 4, 6, 8, 9]
base_seeds = [1000, 2026]
landscape_iteration = 40
replication_seed, replication_landscapes = 314159, 400
individual_reset_num = 100
learning_steps_list = [0, 100, 200, 300, 400, 500]
search_iteration = 100
evaluation_reset_num = 3
deadlines = [0, 1, 5, 10, 20, 25, 50, 75, 100]
alpha, gamma = 0.8, 0.9
tau_learning, tau_evaluation = 1.0, 0.1
advice_probabilities = [0., .25, .75]
training_measures = ['best', 'current', 'states', 'pairs']
# No-advice checkpoints use the original unbroken training path. The last
# checkpoint is also the basis for the two counterfactual evaluation rules.
conditions = ['uniform', 'hill'] + [f'q_{b}' for b in learning_steps_list[1:]] + [
    'stop_at_peak', 'accept_better', 'advice_25', 'advice_75']


def func(task):
    seed, K, loop, learners = task
    np.random.seed(int(np.random.SeedSequence([seed, K, loop]).generate_state(1)[0]))
    land = Landscape(N=N, K=K, norm='MaxMin')
    checker = Benchmark(land)
    structure = checker.landscape_outcomes()
    post_landscape = np.random.get_state()
    flags = advice_draws(seed, K, loop, learners, learning_steps_list[-1])
    training = np.empty((len(advice_probabilities), learners,
                         len(learning_steps_list), len(training_measures)))
    tests = {}
    starts = np.empty((learners, evaluation_reset_num), dtype=np.intp)
    draws = np.empty((learners, evaluation_reset_num, search_iteration + 1))
    tables = np.empty((learners, 2**N, N))

    for a, p in enumerate(advice_probabilities):
        # Every arm starts with the same landscape, private starts and training draws.
        np.random.set_state(post_landscape)
        for i in range(learners):
            learner = AdvisedIndividual(follow=flags[i] < p if p else None, N=N,
                landscape=land, alpha=alpha, gamma=gamma, tau=tau_learning)
            initial = [np.random.choice(['0', '1'], N).tolist() for _ in range(evaluation_reset_num)]
            seeds = np.random.randint(0, 2**32-1, size=evaluation_reset_num, dtype=np.uint32)
            indices = [int(''.join(s), 2) for s in initial]
            if p == 0:
                starts[i] = indices
                for j, s in enumerate(seeds):
                    draws[i,j] = np.random.RandomState(int(s)).random_sample(search_iteration+1)
            else:
                assert np.array_equal(starts[i], indices)
            for b, steps in enumerate(learning_steps_list):
                learner.learn(steps - learner.total_learning_steps)
                mask = learner._updated_pairs
                training[a,i,b] = [learner.best_fitness, learner.fitness,
                                   mask.any(axis=1).sum(), mask.sum()]
                if p and steps != learning_steps_list[-1]:
                    continue  # AI is a secondary comparison after the full training budget.
                name = f'advice_{round(p*100)}' if p else (f'q_{steps}' if steps else 'uniform')
                if name not in tests:
                    tests[name] = np.empty_like(draws)
                for j, state in enumerate(initial):
                    evaluator = copy.copy(learner)
                    evaluator.reset_state(state)
                    evaluator.evaluate(search_iteration, tau_evaluation, reset_state=False,
                                       draws=draws[i,j])
                    tests[name][i,j] = evaluator.fitness_across_time
            if not p:
                tables[i] = learner.Q_table

    full = 'q_' + str(learning_steps_list[-1])
    paths = {name: checker.states(y.reshape(-1, search_iteration+1)) for name,y in tests.items()}
    paths['hill'] = checker.improving_search(starts, draws)
    paths['stop_at_peak'] = checker.stop_at_first_peak(paths[full])
    paths['accept_better'] = checker.improving_search(starts, draws, tables, tau_evaluation)
    assert set(paths) == set(conditions)
    outcomes, curves = [], []
    for name in conditions:
        visited = paths[name]
        assert np.array_equal(visited[:,0], starts.ravel())
        if name in ['hill','accept_better']:
            assert (np.diff(land.fitness[visited], axis=1) >= 0).all()
        values, curve = checker.summarize(visited, deadlines)
        outcomes.append(values)
        curves.append(curve)
    assert np.all(np.array(curves)[conditions.index('stop_at_peak')] <=
                  np.array(curves)[conditions.index(full)] + 1e-14)
    return structure, training.mean(axis=1), outcomes, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--replication', action='store_true',
                        help='Run the independent 400-landscape-per-K check with seed 314159.')
    args = parser.parse_args()
    folder = args.output / 'smoke' if args.smoke_test else args.output
    folder.mkdir(parents=True, exist_ok=True)
    seeds = [replication_seed] if args.replication else base_seeds
    loops = replication_landscapes if args.replication else landscape_iteration
    n = individual_reset_num
    if args.smoke_test:
        loops, n = 2, 3
    with Pool(args.workers) as pool:
        for seed in seeds:
            t0 = time.perf_counter()
            tasks = [(seed, k, loop, n) for k in K_list for loop in range(loops)]
            results = []
            for record in pool.imap(func, tasks, chunksize=1):
                results.append(record)
                if len(results) % loops == 0:
                    print('Seed',seed,'K',K_list[len(results)//loops-1],
                          'elapsed',round(time.perf_counter()-t0,1),'s', flush=True)
            dataset = {}
            for name, block in zip(['structure','training','outcomes','curves'], zip(*results)):
                x = np.stack(block)
                assert np.isfinite(x).all()
                dataset[name] = x.reshape(len(K_list), loops, *x.shape[1:])
            dest = folder / f'NK_validation_{seed}.npz'
            np.savez_compressed(dest, seed=seed, N=N, K=K_list, original_K=original_K,
                landscapes=loops, learners=n, resets=evaluation_reset_num,
                rates=advice_probabilities, budgets=learning_steps_list, search_iteration=search_iteration,
                deadlines=deadlines, alpha=alpha, gamma=gamma, tau_learning=tau_learning,
                tau_evaluation=tau_evaluation, conditions=conditions, training_measures=training_measures,
                landscape_measures=landscape_measures, search_measures=search_measures, **dataset)
            print('Saved', dest.name, flush=True)


if __name__ == '__main__':
    main()
