"""Independent, scalar checks on small matched cases. Run locally after bash build.sh."""
import itertools
import numpy as np
from HAI_NK_validation import (N, K_list, base_seeds, replication_seed, Landscape, func,
    conditions, learning_steps_list, deadlines, search_iteration, evaluation_reset_num,
    tau_evaluation, tau_learning, alpha, gamma, advice_probabilities)


def choose(rng, row, tau):
    weights = np.exp((row - max(row)) / tau)
    return rng.choice(N, p=weights / weights.sum())


def check_one(seed, k):
    # The local Python calculate_fitness method evaluates all N contributions from scratch.
    np.random.seed(int(np.random.SeedSequence([seed, k, 0]).generate_state(1)[0]))
    land = Landscape(N=N, K=k, norm='MaxMin')
    raw = np.array([land.calculate_fitness(bits) for bits in itertools.product('01', repeat=N)])
    value = (raw - raw.min()) / np.ptp(raw)
    np.testing.assert_array_equal(value, land.fitness)
    peaks = land.count_local_optima()
    is_peak = set(int(m, 2) for m in land.local_optima)
    bit = [2**i for i in reversed(range(N))]
    highest = [max(range(N), key=lambda a: value[s ^ bit[a]]) for s in range(len(value))]
    # Resolve the terminal state independently in decreasing fitness order.
    end, length = {}, {}
    for state in np.argsort(-value):
        nxt = state ^ bit[highest[state]]
        if value[nxt] > value[state]:
            end[state], length[state] = end[nxt], 1 + length[nxt]
        else:
            end[state], length[state] = state, 0
    assert set(end.values()) == is_peak
    endpoints = list(end.values())
    adjacent = value[np.arange(len(value))[:, None] ^ np.array(bit)]
    rho = np.corrcoef(np.repeat(value, N), adjacent.ravel())[0,1]
    reference = [peaks, rho, np.mean(value[endpoints] == 1), np.mean(list(length.values())),
                 value[endpoints].mean(), raw.min(), raw.mean(), raw.max()]

    start = int(''.join(np.random.choice(['0','1'],N)), 2)
    starts = [int(''.join(np.random.choice(['0','1'],N)),2) for _ in range(evaluation_reset_num)]
    reset_seeds = np.random.randint(0, 2**32-1, size=evaluation_reset_num, dtype=np.uint32)
    train_rng = np.random.get_state()
    follow = np.random.default_rng(np.random.SeedSequence([seed,k,0,816])).random(501)

    def evaluate(table, mode):
        paths = []
        for position, reset_seed in zip(starts,reset_seeds):
            rng = np.random.RandomState(int(reset_seed))
            path = [position]
            for _ in range(search_iteration):
                a = choose(rng, table[position], tau_evaluation)
                nxt = position ^ bit[a]
                if mode == 'stop_at_peak' and position in is_peak:
                    nxt = position
                elif mode in ['hill', 'accept_better'] and value[nxt] <= value[position]:
                    nxt = position
                position = nxt
                path.append(position)
            paths.append(path)
        return paths

    trials, learning = {}, []
    for rate in advice_probabilities:
        np.random.set_state(train_rng)
        table = np.zeros((len(value), N))
        position = start
        best = value[start]
        seen, pairs, measurements = set(), set(), []
        for t in range(learning_steps_list[-1]+1):
            if t in learning_steps_list:
                measurements.append([best,value[position],len(seen),len(pairs)])
                if rate == 0:
                    key = 'uniform' if t == 0 else f'q_{t}'
                    trials[key] = evaluate(table,key)
                    if t == 0:
                        trials['hill'] = evaluate(table,'hill')
                    if t == 500:
                        for mode in ['stop_at_peak','accept_better']:
                            trials[mode] = evaluate(table,mode)
                elif t == 500:
                    trials[f'advice_{round(rate*100)}'] = evaluate(table,'original')
            if t == 500:
                break
            if t == 0:
                a = choose(np.random,table[position],tau_learning)
                if follow[t] < rate:
                    a = highest[position]
            nxt = position ^ bit[a]
            a_next = choose(np.random,table[nxt],tau_learning)
            if follow[t+1] < rate:
                a_next = highest[nxt]
            table[position,a] = (1-alpha)*table[position,a]+alpha*(value[nxt]+gamma*table[nxt,a_next])
            seen.add(position)
            pairs.add((position,a))
            position,a = nxt,a_next
            best = max(best,value[nxt])
        learning.append(measurements)

    scores, curves = [], []
    for name in conditions:
        scores_by_start, paths = [], []
        for path in trials[name]:
            fitness = value[path]
            champion = path[int(np.argmax(fitness))]
            hit = next((j for j,s in enumerate(path) if s in is_peak),None)
            improved = hit is not None and fitness.max() > max(fitness[:hit+1])
            scores_by_start.append([fitness.max(), fitness[-1], fitness.max()==1,
                1+sum(value>fitness.max()), max(fitness[:11]), fitness[0],
                raw[champion], raw[path[-1]], raw.max()-raw[champion], len(set(path)),
                sum(u!=v for u,v in zip(path,path[1:])), hit is not None,
                path[-1] in is_peak, improved])
            paths.append([max(fitness[:j+1]) for j in deadlines])
        scores.append(np.mean(scores_by_start,axis=0))
        curves.append(np.mean(paths,axis=0))
    fast = func((seed,k,0,1))
    errors = []
    for v,w in zip(fast,[reference,learning,scores,curves]):
        np.testing.assert_allclose(v,w,atol=2e-13,rtol=0)
        errors.append(np.max(np.abs(np.asarray(v)-w)))
    return max(errors)


if __name__ == '__main__':
    errors = [check_one(seed,k) for seed in base_seeds+[replication_seed] for k in K_list]
    print('Verified scalar Python calculations for all K and all three seeds.')
    print('First landscape, one learner per K and seed. Compared all states, peak counts,')
    print('ascent, training measures, all 11 test conditions and the saved path checkpoints.')
    print('Maximum absolute difference',max(errors))
