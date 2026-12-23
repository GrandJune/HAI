#!/usr/bin/env python3
"""Matched training, frozen unaided tests and alternative outcomes across NK complexity."""
import argparse
import copy
from functools import partial
from multiprocessing import Pool
from pathlib import Path
import time
import numpy as np
from Landscape import Landscape
from Individual import AdvisedIndividual, advice_draws
from Measures import Measures, search_measures, training_measures

N = 10
K_list = list(range(N))
original_K = [2, 4, 6, 8, 9]
base_seeds = [1000, 2026]
landscape_iteration = 40
replication_seed, replication_landscapes = 314159, 400
individual_reset_num = 100
learning_steps_list = [0, 100, 200, 300, 400, 500]
search_iteration, evaluation_reset_num = 100, 3
alpha, gamma = .8, .9
tau_learning, tau_evaluation = 1., .1
advice_probabilities = [0., .25, .75]
# The zero-step condition is identical under every advice probability.
conditions = [(0.,0)] + [(p,b) for p in advice_probabilities for b in learning_steps_list[1:]]


# Keep the 101-point mean trajectories for every condition plotted in the book.
# These also let the reader change time weights without rerunning the simulation.
profile_conditions = [(p,b) for p,b in conditions if b in (0,100,500)]


def func(task, profiles_only=False):
    seed, K, loop, learners = task
    np.random.seed(int(np.random.SeedSequence([seed,K,loop]).generate_state(1)[0]))
    landscape = Landscape(N=N, K=K, norm='MaxMin')
    score = Measures(landscape, gamma, search_iteration)
    private_rng = np.random.get_state()
    uniforms = advice_draws(seed, K, loop, learners, learning_steps_list[-1])
    starts = []
    draws = np.empty((learners, evaluation_reset_num, search_iteration+1))
    results, profiles = [], []
    for p in advice_probabilities:
        # Same training starts, human policy draws and test draws in each arm.
        # Additional advice flags are nested across rates and do not consume those draws.
        np.random.set_state(private_rng)
        budgets = learning_steps_list if p == 0 else learning_steps_list[1:]
        paths = np.empty((len(budgets), *draws.shape))
        coverage = np.empty((len(budgets), learners, 2**N), dtype=bool)
        training = np.empty((len(budgets), learners, len(training_measures)))
        for i in range(learners):
            learner = AdvisedIndividual(follow=uniforms[i] < p if p else None, N=N,
                       landscape=landscape, alpha=alpha, gamma=gamma, tau=tau_learning)
            initial = [np.random.choice(['0','1'],N).tolist() for _ in range(evaluation_reset_num)]
            seeds = np.random.randint(0, 2**32-1, size=evaluation_reset_num, dtype=np.uint32)
            if p == 0:
                starts.append((initial,seeds))
                for r, draw_seed in enumerate(seeds):
                    draws[i,r] = np.random.RandomState(int(draw_seed)).random_sample(search_iteration+1)
            else:
                assert initial == starts[i][0] and np.array_equal(seeds, starts[i][1])
            for j, budget in enumerate(budgets):
                learner.learn(budget - learner.total_learning_steps)
                if profiles_only and (p,budget) not in profile_conditions:
                    continue
                if not profiles_only:
                    coverage[j,i] = learner._updated_pairs.any(axis=1)
                    knowledge = learner.learning_outcomes(compute_accuracy=True, tau=tau_learning)
                    training[j,i] = [learner.best_fitness, learner.fitness,
                        *[knowledge[m] for m in training_measures[2:]]]
                evaluator = copy.copy(learner)
                for r, start in enumerate(initial):
                    evaluator.reset_state(start)
                    evaluator.evaluate(search_iteration, tau=tau_evaluation, reset_state=False,
                                       draws=draws[i,r])
                    paths[j,i,r] = evaluator.fitness_across_time
        for j, budget in enumerate(budgets):
            if (p,budget) in profile_conditions:
                profiles.append(paths[j].mean(axis=(0,1)))
            if profiles_only:
                continue
            assert conditions[len(results)] == (p,budget)
            results.append(np.r_[score.score(paths[j],coverage[j]),training[j].mean(axis=0)])
    if profiles_only:
        return np.stack(profiles)
    return np.stack(results), np.array([score.raw_min,score.raw_max,score.top10]), np.stack(profiles)


def run(seed, loops, learners, folder, pool, profiles_only):
    t0 = time.perf_counter()
    tasks = [(seed,k,i,learners) for k in K_list for i in range(loops)]
    batch = []
    worker = partial(func,profiles_only=profiles_only)
    for record in pool.imap(worker,tasks,chunksize=1):
        batch.append(record)
        if len(batch) % loops == 0:
            print('Seed',seed,'K',K_list[len(batch)//loops-1],'elapsed',
                  round(time.perf_counter()-t0,1),'s',flush=True)
    def stack(block):
        return np.stack(block).reshape(len(K_list),loops,*block[0].shape)
    if profiles_only:
        profiles = stack(batch)
    else:
        data, landscape, profiles = map(stack,zip(*batch))
    assert np.isfinite(profiles).all()
    np.testing.assert_allclose(np.ptp(profiles[...,0],axis=2),0,atol=1e-13)
    np.savez_compressed(folder/f'Test_profiles_{seed}.npz',seed=seed,K=K_list,
        conditions=profile_conditions,profiles=profiles,learners=learners,resets=evaluation_reset_num)
    if profiles_only:
        return
    measures = search_measures + training_measures
    missing = np.zeros_like(data, dtype=bool)
    missing[:,:,0,measures.index('experienced_q_accuracy')] = True
    assert np.array_equal(np.isnan(data),missing)
    assert np.isfinite(data[~missing]).all()
    np.testing.assert_allclose(np.ptp(data[...,measures.index('start')],axis=2),0,atol=1e-13)
    dest = folder / f'DV_across_K_{seed}.npz'
    np.savez_compressed(dest, seed=seed, N=N, K=K_list, original_K=original_K,
        landscapes_per_K=loops, learners=learners, resets=evaluation_reset_num,
        conditions=conditions, measures=measures, data=data, landscape=landscape,
        landscape_measures=['raw_min','raw_max','top10_cutoff'], search_iteration=search_iteration,
        alpha=alpha, gamma=gamma, tau_learning=tau_learning, tau_evaluation=tau_evaluation)
    print('Saved',dest.name,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--replication',action='store_true',help='Only the 400-landscape replication.')
    parser.add_argument('--all', action='store_true',help='Both original seeds and the replication.')
    parser.add_argument('--smoke-test',action='store_true',help='Two landscapes and two people per K.')
    parser.add_argument('--profiles-only',action='store_true',
                        help='Recover mean trajectories without recomputing the 30 scores.')
    args = parser.parse_args()
    folder = args.output / 'smoke' if args.smoke_test else args.output
    folder.mkdir(parents=True,exist_ok=True)
    seeds = base_seeds + [replication_seed] if args.all else ([replication_seed] if args.replication else base_seeds)
    with Pool(args.workers) as pool:
        for seed in seeds:
            count = replication_landscapes if seed == replication_seed else landscape_iteration
            run(seed, 2 if args.smoke_test else count, 2 if args.smoke_test else individual_reset_num,
                folder, pool, args.profiles_only)


if __name__ == '__main__':
    main()
