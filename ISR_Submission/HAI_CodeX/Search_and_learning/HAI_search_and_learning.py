#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare current and best search fitness with what the learner retains.

Every task compares a single uptake rate on one landscape. The same seed,
landscape, starting states, human draws and test starts are used at all rates.
Local model files and build.sh travel with the experiment.
"""
import argparse
import copy
from multiprocessing import Pool
from pathlib import Path
import time
import numpy as np

from Landscape import Landscape
from Individual import AdvisedIndividual, advice_draws


N = 10
K_list = [2, 4, 6, 8, 9]
landscape_iteration = 40
individual_reset_num = 100
learning_steps_list = [0, 100, 200, 300, 400, 500]
search_iteration = 100
evaluation_reset_num = 3
advice_probabilities = np.arange(0, 101, 5) / 100
alpha, gamma = 0.8, 0.9
tau_learning, tau_evaluation = 1.0, 0.1
base_seeds = [1000, 2026]
measures = ['evaluation_best_fitness', 'evaluation_best_rank', 'evaluation_final_fitness',
            'evaluation_fitness_gain', 'training_best_fitness', 'training_final_fitness',
            'informed_percentage', 'state_coverage', 'action_coverage', 'q_accuracy',
            'experienced_q_accuracy']


def func(task):
    seed, K, loop, rate, learners = task
    np.random.seed(int(np.random.SeedSequence([seed, K, loop]).generate_state(1)[0]))
    landscape = Landscape(N=N, K=K, norm='MaxMin')
    decisions = advice_draws(seed, K, loop, learners, learning_steps_list[-1]) < rate
    summary = np.empty((learners, len(learning_steps_list), len(measures)))
    training = np.empty((learners, 2, learning_steps_list[-1] + 1))
    for i in range(learners):
        person = AdvisedIndividual(follow=decisions[i] if rate else None, N=N,
                                   landscape=landscape, alpha=alpha, gamma=gamma, tau=tau_learning)
        starts = [np.random.choice(['0', '1'], N).tolist() for _ in range(evaluation_reset_num)]
        seeds = np.random.randint(0, 2**32 - 1, size=evaluation_reset_num, dtype=np.uint32)
        draws = [np.random.RandomState(int(s)).random_sample(search_iteration + 1) for s in seeds]
        for j, steps in enumerate(learning_steps_list):
            # Continuous SARSA learning. The sampled successor action carries across checkpoints.
            person.learn(steps - person.total_learning_steps)
            knowledge = person.learning_outcomes(compute_accuracy=True, tau=tau_learning)
            tests = []
            for start, uniforms in zip(starts, draws):
                evaluator = copy.copy(person)
                evaluator.reset_state(start)
                initial_fitness = evaluator.fitness
                evaluator.evaluate(search_iteration, tau_evaluation, reset_state=False, draws=uniforms)
                tests.append([evaluator.best_fitness,
                              landscape.query_fitness_rank(evaluator.best_state),
                              evaluator.fitness, evaluator.best_fitness - initial_fitness])
            summary[i, j] = [*np.mean(tests, axis=0), person.best_fitness, person.fitness,
                             *[knowledge[name] for name in measures[6:]]]
        training[i] = [person.best_fitness_across_time, person.fitness_across_time]
    # The experienced accuracy score stays undefined until the first update.
    return dict(scalar=summary.mean(axis=0), train=training.mean(axis=0))


def save_results(folder, seed, rates, learners, inputs):
    # First dimensions are K, landscape, and advice probability. See the evaluator for axes.
    path = folder / f'search_and_learning_{seed}.npz'
    np.savez_compressed(path, seed=seed, N=N, K=K_list, rates=rates, budgets=learning_steps_list,
                        search_iteration=search_iteration, learners=learners, resets=evaluation_reset_num,
                        alpha=alpha, gamma=gamma, tau_learning=tau_learning, tau_evaluation=tau_evaluation,
                        measures=measures, **inputs)
    print('Saved', path.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=base_seeds)
    args = parser.parse_args()
    folder = args.output / 'smoke' if args.smoke_test else args.output
    learners = 2 if args.smoke_test else individual_reset_num
    loops = 2 if args.smoke_test else landscape_iteration
    rates = np.array([0, .25, .75, 1]) if args.smoke_test else advice_probabilities
    folder.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for seed in args.seeds:
            t0 = time.perf_counter()
            by_rate = []
            for p in rates:
                tasks = [(seed, K, loop, p, learners) for K in K_list for loop in range(loops)]
                records = pool.map(func, tasks, chunksize=1)
                by_rate.append({key: np.stack([r[key] for r in records]).reshape(
                    len(K_list), loops, *v.shape) for key, v in records[0].items()})
                print('Seed', seed, 'advice', p, 'elapsed', round(time.perf_counter()-t0, 1), 's', flush=True)
            data = {key: np.stack([part[key] for part in by_rate], axis=2) for key in by_rate[0]}
            save_results(folder, seed, rates, learners, data)


if __name__ == '__main__':
    main()
