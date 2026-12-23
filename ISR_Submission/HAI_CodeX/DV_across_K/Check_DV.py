"""Scalar checks on matched paths. An optional archive check reads prior results only."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from HAI_DV_across_K import (N,K_list,base_seeds,replication_seed,Landscape,Measures,func,
    conditions,learning_steps_list,advice_probabilities,gamma,alpha,tau_learning,
    tau_evaluation,search_iteration,evaluation_reset_num,search_measures,training_measures)

names = search_measures + training_measures
seeds = base_seeds + [replication_seed]


def compare(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2e-12,equal_nan=True)
    return np.nanmax(np.abs(np.asarray(x)-np.asarray(y)))


def scalar_accuracy(q,updated,neighbors,fitness):
    if not updated.any():
        return 0.,np.nan
    weights = np.exp((q - q.max(axis=1,keepdims=True))/tau_learning)
    policy = weights / weights.sum(axis=1,keepdims=True)
    v = np.zeros(len(fitness))
    for _ in range(10000):
        old = v
        v = np.sum(policy*(fitness[neighbors]+gamma*old[neighbors]),axis=1)
        if np.max(np.abs(v-old)) < 1e-8:
            break
    else:
        raise RuntimeError('Scalar reference did not converge.')
    ref = fitness[neighbors]+gamma*v[neighbors]
    def accuracy(x,y):
        return 1-np.linalg.norm(x-y)/np.linalg.norm(y)
    return accuracy(q,ref),accuracy(q[updated],ref[updated])


def one_learner(seed,k):
    # Generate all fitness values with the Python contribution function.
    np.random.seed(int(np.random.SeedSequence([seed,k,0]).generate_state(1)[0]))
    land = Landscape(N=N,K=k,norm='MaxMin')
    raw = np.array([land.calculate_fitness(s) for s in product('01',repeat=N)])
    f = (raw-raw.min())/np.ptp(raw)
    np.testing.assert_array_equal(f,land.fitness)
    bits = [1 << j for j in reversed(range(N))]
    next_states = np.arange(len(f))[:,None] ^ bits
    rank = np.argsort(np.argsort(-raw))+1
    initial = int(''.join(np.random.choice(['0','1'],N)),2)
    starts = [int(''.join(np.random.choice(['0','1'],N)),2) for _ in range(evaluation_reset_num)]
    resets = np.random.randint(0,2**32-1,size=evaluation_reset_num,dtype=np.uint32)
    private = np.random.get_state()
    flags = np.random.default_rng(np.random.SeedSequence([seed,k,0,816])).random(501)

    def choose(row,rng,tau):
        w = np.exp((row-row.max())/tau)
        return rng.choice(N,p=w/w.sum())

    def test(table,seen,start,reset):
        rng = np.random.RandomState(int(reset))
        path = [start]
        for _ in range(search_iteration):
            s = path[-1]
            path.append(s ^ bits[choose(table[s],rng,tau_evaluation)])
        z = f[path]
        record = [max(z[:i+1]) for i in range(1,len(z))]
        weights = [gamma**i for i in range(len(z)-1)]
        def target(success):
            first = next((j for j,t in enumerate(success) if t),None)
            return int(first is not None),search_iteration if first is None else first
        rows = dict(mean=sum(z[1:])/search_iteration,
                    discounted=sum(a*b for a,b in zip(weights,z[1:]))/sum(weights),
                    final=z[-1],last_10=np.mean(z[-10:]),best_10=max(z[:11]),best_100=max(z),
                    mean_best=np.mean(record),gain=max(z)-z[0],
                    mean_percentile=np.mean((len(f)-rank[path[1:]])/(len(f)-1)),
                    best_rank=min(rank[path]),raw_mean=np.mean(raw[path[1:]]),
                    raw_final=raw[path[-1]],raw_best=max(raw[path]),
                    raw_shortfall=raw.max()-max(raw[path]),distinct=len(set(path)),
                    known_share=np.mean([s in seen for s in path[:-1]]),
                    best_neighbor=np.mean([f[t]==max(f[next_states[s]]) for s,t in zip(path,path[1:])]),
                    start=z[0])
        rows['hit_10'],rows['time_10'] = target(rank[path]<=10)
        rows['hit_global'],rows['time_global'] = target(rank[path]==1)
        rows['hit_90'],rows['time_90'] = target(z>=.90)
        return [rows[m] for m in search_measures]

    metrics = {}
    for p in advice_probabilities:
        np.random.set_state(private)
        q = np.zeros((len(f),N))
        updated = np.zeros_like(q,dtype=bool)
        seen = set()
        state = initial
        def train_action(s,j):
            a = choose(q[s],np.random,tau_learning)
            return int(np.argmax(f[next_states[s]])) if flags[j]<p else a
        best = f[state]
        for t in range(learning_steps_list[-1]+1):
            if (p,t) in conditions:
                trials = [test(q,seen,s,r) for s,r in zip(starts,resets)]
                metrics[p,t] = [*np.mean(trials,axis=0),best,f[state],len(seen)/len(f),
                                updated.mean(),*scalar_accuracy(q,updated,next_states,f)]
            if t==learning_steps_list[-1]:
                break
            if t==0:
                a = train_action(state,0)
            nxt = state ^ bits[a]
            following = train_action(nxt,t+1)
            q[state,a] = (1-alpha)*q[state,a] + alpha*(f[nxt]+gamma*q[nxt,following])
            seen.add(state)
            updated[state,a] = True
            state,a = nxt,following
            best = max(best,f[state])
    actual,bounds,_ = func((seed,k,0,1))
    return max(compare(actual,[metrics[c] for c in conditions]),
               compare(bounds,[raw.min(),raw.max(),sorted(f)[-10]]))


def boundary_checks():
    # Immediate success, one step, success exactly at deadline and never.
    best = np.array([[1,1,1,1],[0,1,1,1],[0,0,0,1],[0,0,0,0]],dtype=float)
    np.testing.assert_allclose(Measures.first_hit(best,1.),[.75,1.75])


def compare_archives(root,results,seed):
    """All common cells in the supplied archives, keeping K and condition paired."""
    with np.load(results/f'DV_across_K_{seed}.npz') as z:
        x = z['data']
        assert list(z['measures']) == names and list(z['K']) == K_list
        np.testing.assert_array_equal(z['conditions'],conditions)
    def now(c,m):
        return x[:,:,conditions.index(c),names.index(m)]
    errors = []
    with np.load(root/'NK_validation/results'/f'NK_validation_{seed}.npz') as z:
        nk = z['outcomes']
        nk_measures = list(z['search_measures'])
        nk_conditions = list(z['conditions'])
        matched = ['best_100','final','hit_global','best_rank','best_10','start',
                   'raw_best','raw_final','raw_shortfall','distinct']
        for c in conditions:
            p,t = c
            if p and t!=500:
                continue
            label = ('uniform' if not t else f'q_{t}') if not p else f'advice_{round(p*100)}'
            for m in matched:
                refname = {'best_100':'best','distinct':'distinct_states'}.get(m,m)
                ref = nk[:,:,nk_conditions.index(label),nk_measures.index(refname)]
                errors.append(compare(now(c,m),ref))
        train = z['training']
        for c in conditions:
            a = list(z['rates']).index(c[0])
            b = list(z['budgets']).index(c[1])
            for i,m in enumerate(['train_best','train_final','state_coverage','action_coverage']):
                divisor = [1,1,2**N,2**N*N][i]
                errors.append(compare(now(c,m),train[:,:,a,b,i]/divisor))
    print('Seed',seed,'all common NK_validation cells, max abs. difference',max(errors))
    if seed not in base_seeds:
        return
    errors = []
    with np.load(root/'Search_and_learning/results'/f'search_and_learning_{seed}.npz') as a, \
         np.load(root/'Training_and_search_budgets/results'/f'training_and_search_budgets_{seed}.npz') as b:
        scalar, best, hits = a['scalar'], b['trajectories'], b['global_hits']
        for c in conditions:
            i = list(a['rates']).index(c[0])
            j = list(a['budgets']).index(c[1])
            ks = list(a['K'])
            reference = scalar[:,:,i,j]
            trajectories = best[:,:,i,j]
            probabilities = hits[:,:,i,j] / (int(b['resets'])*int(b['learners']))
            for h,m in enumerate(['best_100','best_rank','final','gain','train_best','train_final',
                                  None,'state_coverage','action_coverage','q_accuracy','experienced_q_accuracy']):
                if m is None or (c[1]==0 and m=='experienced_q_accuracy'):
                    continue
                errors.append(compare(now(c,m)[ks],reference[...,h]))
            for m,v in [('mean_best',trajectories[...,1:].mean(-1)),('best_10',trajectories[...,10]),
                        ('hit_global',probabilities[...,-1]),('time_global',(1-probabilities[...,:-1]).sum(-1))]:
                errors.append(compare(now(c,m)[ks],v))
            with np.load(root/'Search_and_learning/Original_run/results'/f'seed_{seed}'/
                         f'advice_{int(100*c[0]):03}'/'landscapes.npz') as original:
                current = original['test_current'][:,:,j,1:]
                for m,v in [('mean',current.mean(-1)),('last_10',current[...,-10:].mean(-1)),
                            ('discounted',np.average(current,axis=-1,weights=gamma**np.arange(search_iteration)))]:
                    errors.append(compare(now(c,m)[ks],v))
    print('Seed',seed,'original five K, matched performance and Q outcomes, max abs. difference',max(errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root',type=Path,help='Optional HAI_CodeX path for archive checks.')
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--archive-only',action='store_true')
    parser.add_argument('--seeds',nargs='+',type=int,default=seeds)
    args = parser.parse_args()
    boundary_checks()
    print('Passed immediate, first-move, deadline and missed-target checks.',flush=True)
    if not args.archive_only:
        for seed in args.seeds:
            errors = [one_learner(seed,k) for k in K_list]
            print('Seed',seed,'scalar Python vs accelerated implementation, K 0–9, first landscape,',
                  'one learner, 3 starts, 16 conditions, 30 measures. Max abs. difference',max(errors),flush=True)
    if args.reference_root:
        for seed in args.seeds:
            compare_archives(args.reference_root,args.results,seed)
