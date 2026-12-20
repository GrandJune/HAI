"""Replay the paired preview, tracing when learned Q values actually change search.

The original simulation files are inputs only. Reuse the same accelerated learner,
test starts and draws. Diagnostics compare the unchanged paths to matched tests
with no training, with permuted action labels, with Q switched off after 10, and with access
to matched numbers of nonzero rows. Also compare both policies at states
where both have a nonzero row.
"""
import argparse
import copy
import time
from multiprocessing import Pool
import numpy as np
from preview import Learner, advice_draws, runner
import settings as cfg

RATES = (0., .25, .5, .75, 1.)
BUDGETS = (100,500)
OUT = cfg.RESULTS / 'diagnostics'
T = cfg.search_iteration
CUT = cfg.short_test
N = cfg.N
M = 2**N
R = cfg.evaluation_reset_num
I = cfg.individual_reset_num
Y = I*R


def test_path(subject, starts, uniforms, q=None):
    """Use the original hybrid evaluator. Preserve the training subject."""
    v = []
    for state,draws in zip(starts, uniforms):
        evaluator = copy.copy(subject)
        if q is not None:
            evaluator.Q_table = q
        evaluator.reset_state(state)
        evaluator.evaluate(steps=len(draws)-1, tau=cfg.tau_evaluation,
                           reset_state=False, draws=draws)
        v.append(evaluator.fitness_across_time)
    return np.asarray(v)


def trace(task):
    seed,k,loop = task
    np.random.seed(int(np.random.SeedSequence([seed,k,loop]).generate_state(1)[0]))
    land = runner.Landscape(N=N,K=k,norm="MaxMin")
    f = land.fitness
    near = f[land.next_indices]
    land.advice = np.ascontiguousarray(near.argmax(axis=1),dtype=np.intp)
    nbr_best, nbr_mean = near.max(axis=1), near.mean(axis=1)
    order = f.argsort()
    ordered = f[order]
    assert np.all(np.diff(ordered)>0)
    def decode(rewards):
        # Distinct landscape fitnesses uniquely index the visited states.
        return order[np.searchsorted(ordered,rewards)]
    draws = advice_draws(seed,k,loop,I)
    # Independent permutation per state and person, held fixed across resets,
    # checkpoints and arms. Neither affects the baseline RNG.
    rng = np.random.default_rng([seed,k,loop,13758])
    subset_rng = np.random.default_rng([seed,k,loop,3801])
    shape = (len(RATES),len(BUDGETS))
    # These paired diagnostics have axes budget x learner only.
    pairs = {key:np.empty((len(BUDGETS),I)) for key in (
        'common_states','sum_best_chance_h','sum_best_chance_a','kept_rows',
        'trimmed_h100','trimmed_a100','trimmed_h10','trimmed_a10')}
    def chance_of_best(q, ix):
        logits = q[ix]
        weights = np.exp((logits-logits.max(axis=1,keepdims=True))/cfg.tau_evaluation)
        probs = weights/weights.sum(axis=1,keepdims=True)
        return probs[np.arange(len(ix)),land.advice[ix]].sum()
    arrays = {key:np.empty((*shape,Y,T+1)) for key in ('path','shuffled')}
    active = np.empty((*shape,Y,T),dtype=bool)
    plain = np.empty((Y,T+1))
    train = {key:np.empty((*shape,I)) for key in (
        'train_best','train_current','states','informed','pairs','single_action_rows',
        'backtrack_train','best_action_train','first_try_best','first_try_count')}
    for i in range(I):
        blank = Learner(follow=None,N=N,landscape=land,alpha=cfg.alpha,
                        gamma=cfg.gamma,tau=cfg.tau_learning)
        starts = [np.random.choice(['0','1'],N).tolist() for _ in range(R)]
        seeds = np.random.randint(0,2**32-1,size=R,dtype=np.uint32)
        uniforms = [np.random.RandomState(int(s)).random_sample(T+1) for s in seeds]
        block = slice(i*R,(i+1)*R)
        plain[block] = test_path(blank,starts,uniforms)
        perm = rng.permuted(np.broadcast_to(np.arange(N),(M,N)),axis=1)
        ordering = subset_rng.permutation(M)
        control = {}
        before = np.random.get_state()
        for a,p in enumerate(RATES):
            np.random.set_state(before)
            person = copy.copy(blank)
            person.Q_table = blank.Q_table.copy()
            person._updated_pairs = blank._updated_pairs.copy()
            person.reset_state(blank.state)
            person.follow = None if p==0 else draws[i]<p
            for budget in cfg.learning_steps_list:
                person.learn(steps=budget-person.total_learning_steps,reset_state=False)
                if budget not in BUDGETS:
                    continue
                j = BUDGETS.index(budget)
                tr = np.asarray(person.fitness_across_time)
                at = decode(tr[:-1])
                good = tr[1:]==nbr_best[at]
                first = np.unique(at,return_index=True)[1]
                count = person._updated_pairs.sum(axis=1)
                learned = (person.Q_table!=0).any(axis=1)
                assert count.astype(bool).sum()==len(first)
                values = [tr.max(),tr[-1],len(first),learned.sum(),count.sum(),
                          (count==1).sum(),np.mean(tr[2:]==tr[:-2]),good.mean(),
                          good[first].sum(),len(first)]
                for v,value in zip(train.values(),values):
                    v[a,j,i] = value
                actual = test_path(person,starts,uniforms)
                q_shuffled = np.ascontiguousarray(np.take_along_axis(person.Q_table,perm,axis=1))
                perm_path = test_path(person,starts,uniforms,q_shuffled)
                arrays['path'][a,j,block] = actual
                arrays['shuffled'][a,j,block] = perm_path
                if p==0:
                    control[budget] = (person.Q_table.copy(),learned.copy(),actual)
                if p==.75:
                    hq, hmask, hpath = control[budget]
                    rows = np.flatnonzero(hmask & learned)
                    keep = min(hmask.sum(),learned.sum())
                    pairs['common_states'][j,i] = len(rows)
                    pairs['sum_best_chance_h'][j,i] = chance_of_best(hq,rows)
                    pairs['sum_best_chance_a'][j,i] = chance_of_best(person.Q_table,rows)
                    pairs['kept_rows'][j,i] = keep
                    # Match only the number of usable Q rows within the same
                    # learner. Subsample without replacement, independent of Q.
                    for who,table,mask,base_path in [('h',hq,hmask,hpath),
                                                     ('a',person.Q_table,learned,actual)]:
                        if keep==mask.sum():
                            trimmed = base_path
                        else:
                            chosen_rows = ordering[mask[ordering]][:keep]
                            subset = np.zeros_like(table)
                            subset[chosen_rows] = table[chosen_rows]
                            assert np.sum(np.any(subset!=0,axis=1))==keep
                            trimmed = test_path(person,starts,uniforms,subset)
                        pairs['trimmed_'+who+'100'][j,i] = trimmed.max(axis=1).mean()
                        pairs['trimmed_'+who+'10'][j,i] = trimmed[:,:CUT+1].max(axis=1).mean()
                ids = decode(actual)
                active[a,j,block] = learned[ids[:,:-1]]
                # Verify accelerated continuation construction below using
                # explicit reevaluation on one learner in every landscape.
                if i==0:
                    start10 = [list(format(t,f'0{N}b')) for t in ids[:,CUT]]
                    suffix = test_path(blank,start10,[u[CUT:] for u in uniforms])
                    common = decode(plain[block])
                    switched = ids[:,CUT,None] ^ common[:,CUT,None] ^ common[:,CUT:]
                    np.testing.assert_array_equal(suffix,f[switched])
                    np.testing.assert_array_equal(np.sort(person.Q_table,axis=1),
                                                  np.sort(q_shuffled,axis=1))
            if not a:
                after = np.random.get_state()
            else:
                state = np.random.get_state()
                assert after[2:]==state[2:] and np.array_equal(after[1],state[1])
    plain_ix = decode(plain)
    cur = arrays['path']
    shuffled = arrays['shuffled']
    ids = decode(cur)
    assert np.array_equal(f[ids],cur)
    best = np.maximum.accumulate(cur,axis=-1)
    zero = np.maximum.accumulate(plain,axis=-1)
    perm_best = np.maximum.accumulate(shuffled,axis=-1)
    # If every Q row is zero, each draw selects the same bit irrespective of
    # location. Replay the exact bit flips from the actual state at move 10.
    # This keeps both that state and the best result through move 10.
    alt = cur.copy()
    alt[...,CUT:] = f[ids[...,CUT,None] ^ plain_ix[:,CUT,None] ^ plain_ix[:,CUT:]]
    switched_best = np.maximum.accumulate(alt,axis=-1)
    touched = np.zeros_like(cur,dtype=bool)
    touched[...,1:] = np.maximum.accumulate(active,axis=-1)
    assert np.all((cur==plain)|touched) and np.all((shuffled==plain)|touched)
    assert np.all((cur[...,:CUT+1]==alt[...,:CUT+1]))
    hit = touched[...,-1]
    first_t = np.argmax(active,axis=-1)
    def gather(arr, offset=0):
        return np.take_along_axis(arr,(first_t+offset)[...,None],axis=-1)[...,0]
    origin = gather(ids)
    chosen = gather(cur,1)
    def unique_count(path):
        return 1+np.count_nonzero(np.diff(np.sort(path,axis=-1),axis=-1),axis=-1)
    # A terminal alternating pair makes every one of the last ten flips
    # return immediately to the state two visits earlier.
    back = cur[...,2:]==cur[...,:-2]
    cycle = back[...,-10:].all(axis=-1)
    # All conditional quantities have both numerator and denominator saved.
    # Ratios are computed after pooling, never as means of per-landscape ratios.
    details = {
        'first_best_joint':hit*(chosen==nbr_best[origin]),
        'first_lift_joint':hit*(chosen-nbr_mean[origin]),
        'first_source_fitness_joint':hit*f[origin],
        'first_destination_fitness_joint':hit*chosen,
        'first_hit_joint':hit*(first_t+1),
        'backtrack_test':back.mean(axis=-1),
        'last10_alternating':cycle,
        'alternating_best_joint':cycle*best[...,-1],
        'alternating_level_joint':cycle*(cur[...,-1]+cur[...,-2])/2,
        'ever_hit':hit,'hit10':touched[...,CUT],
        'active_share':active.mean(axis=-1),
        'distinct10':unique_count(cur[...,:CUT+1]),
        'distinct100':unique_count(cur),
        'distinct_shuffled':unique_count(shuffled),
        'distinct_switched':unique_count(alt),
        'global_peak':best[...,-1]==1.,'improved_after_10':best[...,-1]>best[...,CUT],
        'best10':best[...,CUT],'best100':best[...,-1],
        'shuffled10':perm_best[...,CUT],'shuffled100':perm_best[...,-1],
        'switched100':switched_best[...,-1],
        'zero10':np.broadcast_to(zero[:,CUT],hit.shape),
        'zero100':np.broadcast_to(zero[:,-1],hit.shape),
        'zero_distinct':np.broadcast_to(unique_count(plain),hit.shape),
        'zero_global':np.broadcast_to(zero[:,-1]==1.,hit.shape),
        'shared_until_end':(cur==plain).all(axis=-1),
        'win_vs_zero':best[...,-1]>zero[:,-1],'loss_vs_zero':best[...,-1]<zero[:,-1],
        'first_hit_effect_joint':hit*(best[...,-1]-zero[:,-1]),
        'first_hit_effect10_joint':touched[...,CUT]*(best[...,CUT]-zero[:,CUT])
    }
    output = {name:v.mean(axis=-1) for name,v in {**details,**train}.items()}
    for key,x in [('eval_best',best),('eval_current',cur),('touched',touched),
                  ('eval_shuffled',perm_best),('eval_switched',switched_best)]:
        output[key] = x.mean(axis=-2)
    output['eval_zero'] = zero.mean(axis=0)
    output.update({name:v.mean(axis=-1) for name,v in pairs.items()})
    return output


def validate(s, data):
    """All matching arms, budgets, landscapes and testing moves, not a sample."""
    err = 0.
    def match(x,y):
        nonlocal err
        err = max(err,float(np.max(np.abs(x-y))))
        np.testing.assert_allclose(x,y,rtol=0,atol=2e-13)
    for a,p in enumerate(RATES):
        path = cfg.RESULTS/f'seed_{s}'/cfg.rate_name(p)/'landscapes.npz'
        with np.load(path) as orig:
            match(data['eval_zero'],orig['trajectories'][:,:,0])
            for j,b in enumerate(BUDGETS):
                m = cfg.learning_steps_list.index(b)
                def take(key):
                    return data[key][:,:,a,j]
                match(take('eval_best'),orig['trajectories'][:,:,m])
                match(take('eval_current'),orig['test_current'][:,:,m])
                for name,idx,scale in [('train_best',4,1),('train_current',5,1),
                                        ('states',7,M),('informed',6,M),('pairs',8,M*N)]:
                    match(take(name)/scale,orig['scalar'][:,:,m,idx])
                for name,idx in [('distinct100',0),('global_peak',1),('improved_after_10',2)]:
                    match(take(name),orig['discovery'][:,:,m,idx])
                match(take('first_hit_effect_joint'),take('best100')-take('zero100'))
                match(take('first_hit_effect10_joint'),take('best10')-take('zero10'))
                match(take('eval_switched')[:,:,:CUT+1],take('eval_best')[:,:,:CUT+1])
    return err


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1000,2026])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with Pool(args.workers) as pool:
        for s in args.seeds:
            tasks = [(s,k,l) for k in cfg.K_list for l in range(cfg.landscape_iteration)]
            start = time.perf_counter()
            records = pool.map(trace,tasks,1)
            data = {name:np.stack([v[name] for v in records]).reshape(
                len(cfg.K_list),cfg.landscape_iteration,*value.shape)
                for name,value in records[0].items()}
            err = validate(s,data)
            print(f'Seed {s}. Matched {len(tasks)} landscapes, {len(RATES)} rates, '
                  f'{BUDGETS} training steps, {len(tasks)*Y:,} trials per condition, '
                  f'all {T+1} evaluation points. Maximum absolute error {err:.3g}. '
                  f'Elapsed {time.perf_counter()-start:.1f}s.',flush=True)
            np.savez_compressed(OUT/f'replay_{s}.npz',rates=RATES,budgets=BUDGETS,**data)


if __name__=='__main__':
    main()
