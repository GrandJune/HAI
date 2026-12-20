"""Independent pure-Python audit of the added diagnostics on matched landscapes."""
from multiprocessing import Pool
import copy
from collections import defaultdict
import numpy as np
from validate_advice import plain, AdvisedPython, original
from preview import advice_draws
import settings as cfg
from mechanism_tables import read_replay


def reference(task):
    seed,k,loop=task
    n=cfg.N
    count=cfg.individual_reset_num
    rng_seed=int(np.random.SeedSequence([seed,k,loop]).generate_state(1)[0])
    np.random.seed(rng_seed)
    landscape=plain.Landscape(N=n,K=k,norm="MaxMin")
    fitness=landscape.fitness_cache
    state_for={v:key for key,v in fitness.items()}
    top={s:max(landscape.get_neighbor_list(s),key=fitness.get) for s in fitness}
    flags=advice_draws(seed,k,loop,count)<.75
    shuffle=np.random.default_rng([seed,k,loop,13758])
    sample=np.random.default_rng([seed,k,loop,3801])
    vals=defaultdict(list)
    common=defaultdict(list)
    kwargs=dict(N=n,landscape=landscape,alpha=cfg.alpha,gamma=cfg.gamma,tau=cfg.tau_learning)

    def path(q,start,test_seed,discard=0):
        evaluator = copy.copy(prior)
        evaluator.Q_table=q.copy()
        evaluator.reset_state(start)
        np.random.seed(int(test_seed))
        np.random.random_sample(discard)
        evaluator.evaluate(steps=100-discard,tau=.1,reset_state=False)
        assert np.array_equal(evaluator.Q_table,q)
        return evaluator.fitness_across_time

    def best_prob(q,idx):
        conf=0
        for s in idx:
            key=format(s,'010b')
            move=landscape.get_neighbor_list(key).index(top[key])
            w=np.exp((q[s]-np.max(q[s]))/.1)
            conf+=w[move]/sum(w)
        return conf

    for i in range(count):
        before=np.random.get_state()
        prior=original(**kwargs)
        starts=[np.random.choice(['0','1'],n).tolist() for _ in range(3)]
        tests=np.random.randint(0,2**32-1,size=3,dtype=np.uint32)
        training=np.random.get_state()
        perm=shuffle.permuted(np.broadcast_to(np.arange(n),(2**n,n)),axis=1)
        order=sample.permutation(2**n)
        subset={}
        for ix in [0,3]:
            np.random.set_state(before)
            person=AdvisedPython(follow=flags[i],**kwargs) if ix else original(**kwargs)
            assert person.state==prior.state
            np.random.set_state(training)
            for b in [100,500]:
                person.learn(b-person.total_learning_steps)
                after=np.random.get_state()
                q=person.Q_table
                informed=set(np.where(np.count_nonzero(q,axis=1))[0])
                v=person.fitness_across_time
                vals[ix,b,'backtrack_train'].append(sum(a==z for a,z in zip(v,v[2:]))/(b-1))
                vals[ix,b,'single_action_rows'].append(sum(sum(row)==1 for row in person._updated_pairs))
                if ix==0:
                    subset[b]=q.copy(),informed
                else:
                    hq,hs=subset[b]
                    shared=hs & informed
                    assert len(hs)>=len(informed)
                    common[b,'common_states'].append(len(shared))
                    common[b,'sum_best_chance_h'].append(best_prob(hq,shared))
                    common[b,'sum_best_chance_a'].append(best_prob(q,shared))
                    chosen=[s for s in order if s in hs][:len(informed)]
                    partial=np.zeros_like(hq)
                    partial[chosen]=hq[chosen]
                randomized=q[np.arange(2**n)[:,None],perm]
                for start,test_seed in zip(starts,tests):
                    v=path(q,start,test_seed)
                    first=next((t for t,w in enumerate(v[:-1]) if int(state_for[w],2) in informed),100)
                    vals[ix,b,'ever_hit'].append(first<100)
                    vals[ix,b,'hit10'].append(first<10)
                    vals[ix,b,'first_best_joint'].append(first<100 and state_for[v[first+1]]==top[state_for[v[first]]])
                    vals[ix,b,'eval_best'].append(np.maximum.accumulate(v))
                    v2=path(randomized,start,test_seed)
                    vals[ix,b,'eval_shuffled'].append(np.maximum.accumulate(v2))
                    v3=path(prior.Q_table,list(state_for[v[10]]),test_seed,discard=10)
                    vals[ix,b,'eval_switched'].append(np.maximum.accumulate(v[:10]+v3))
                    if ix==3:
                        v4=path(partial,start,test_seed)
                        common[b,'trimmed_h100'].append(max(v4))
                        common[b,'trimmed_a100'].append(max(v))
                np.random.set_state(after)
    d=read_replay(seed)
    index=cfg.K_list.index(k)
    errors=[]
    for (ix,b,name),items in vals.items():
        match=d[name][index,loop,ix,[100,500].index(b)]
        errors.append(np.max(abs(np.mean(items,axis=0)-match)))
    for (b,name),items in common.items():
        match=d[name][index,loop,[100,500].index(b)]
        errors.append(abs(np.mean(items)-match))
    assert max(errors)<2e-13,(task,max(errors))
    return max(errors)


if __name__=='__main__':
    tasks=[(s,k,0) for s in [1000,2026] for k in cfg.K_list]
    with Pool(5) as pool:
        errors=pool.map(reference,tasks,1)
    print('Original Python and independent advice rule, first landscape of each K per seed.')
    print('All 100 paired learners, three resets, human-only and 75% uptake, after 100 and 500 training moves.')
    print('Verified first encounters, immediate returns, one-action rows, same-state probabilities,')
    print('all 101 best-fitness points for intact, switched and shuffled tests, and equal-count endpoints.')
    print('Maximum absolute difference',max(errors))
