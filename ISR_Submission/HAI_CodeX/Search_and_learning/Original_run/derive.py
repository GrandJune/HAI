"""Summarize the uptake grid and check the pattern on the separate replication."""
from pathlib import Path
import json
import numpy as np
import settings as cfg
from analysis import metrics, summaries, compare, outcomes, write_table, ks, rates


def additional(d):
    return {
        'unaided_step_10_after_100':d['trajectories'][:,:,1,cfg.short_test],
        'change_in_early_test_fitness':d['trajectories'][:,:,-1,cfg.short_test]-d['trajectories'][:,:,1,cfg.short_test],
        'training_coverage_100':d['scalar'][:,:,1,7],
        'training_states_updated_500':d['scalar'][:,:,-1,7]*(2**cfg.N),
        'unaided_current_step_10_after_500':d['test_current'][:,:,-1,cfg.short_test],
        'unaided_current_step_10_after_100':d['test_current'][:,:,1,cfg.short_test],
        'test_improvement_after_10':d['discovery'][:,:,-1,2],
        'action_coverage_500':d['scalar'][:,:,-1,8]
    }


def load(seed,rate):
    path = cfg.RESULTS / f'seed_{seed}' / cfg.rate_name(rate) / 'landscapes.npz'
    with np.load(path) as f:
        return dict(f)


def reversal_steps(x):
    # Discrete, descriptive first step of a sustained lead or lag through the end.
    last = np.sign(x[-1])
    indices = np.flatnonzero(np.sign(x)!=last)
    return (indices[-1]+1 if len(indices) else 0, int(last))


def collect(seed,probs):
    ref = load(seed,0)
    rows,points = [],[]
    controls = {**outcomes(ref),**additional(ref)}
    for p in probs:
        trial = load(seed,p)
        m = {**outcomes(trial),**additional(trial)}
        for name, v in m.items():
            result = compare(v,controls[name])
            for j,k in enumerate(ks):
                rows.append([seed,k,p,name,*result[j]])
        for name, key in [('training','train'),('test_after_500','trajectories')]:
            index = 0 if name=='training' else -1
            v = trial[key][:,:,index]-ref[key][:,:,index]
            mu,h = summaries(v)
            for j,k in enumerate(ks):
                when,sign = reversal_steps(mu[j])
                points.append([seed,k,p,name,when,sign,mu[j,-1],h[j,-1]])
    return rows,points


def grid():
    primary = cfg.uptake_grid
    r0,c0=collect(cfg.base_seed,primary)
    r1,c1=collect(2026,primary)
    write_table(cfg.RESULTS/'uptake_comparisons.csv',
                ['seed','K','advice_probability','measure','no_advice','advice',
                 'difference','ci95_low','ci95_high'],r0+r1)
    write_table(cfg.RESULTS/'sustained_sign.csv',
                ['seed','K','advice_probability','phase','first_step_with_persistent_end_sign',
                 'end_sign','end_difference','end_ci_half_width'],c0+c1)
    return r0,r1


if __name__=='__main__':
    grid()
