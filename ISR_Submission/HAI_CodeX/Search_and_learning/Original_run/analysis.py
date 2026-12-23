"""Paired contrasts within independent landscapes, with equal weight per K."""
from pathlib import Path
import csv
import pickle
import json
import numpy as np
from scipy.stats import t
import settings as cfg

rates = sorted(cfg.advice_rates)
budgets = np.asarray(cfg.learning_steps_list)
ks = ['pooled', *cfg.K_list]
diagnostics = ['evaluation_distinct_states', 'evaluation_global_hit',
               f'evaluation_improved_after_{cfg.short_test}']


def read(seed=cfg.base_seed):
    data = {}
    for rate in rates:
        folder = cfg.RESULTS / f'seed_{seed}' / cfg.rate_name(rate)
        with np.load(folder/'landscapes.npz') as f:
            data[rate] = dict(f)
    return data


def summaries(values):
    """Input K x landscape x [...]. Output pooled, then one row per K.

    Normalized equal-K estimator. The pooled t critical value uses the
    Welch-Satterthwaite df for the sum of independent stratum means.
    """
    k, n = values.shape[:2]
    mu = values.mean(axis=1)
    v = values.var(axis=1, ddof=1) / n
    total = v.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        df = np.where(total > 0, (n-1) * total**2 / (v**2).sum(axis=0), k*(n-1))
    radius = t.ppf(.975,n-1) * np.sqrt(v)
    whole = t.ppf(.975,df) * np.sqrt(total) / k
    means = np.concatenate([mu.mean(axis=0,keepdims=True),mu])
    widths = np.concatenate([np.expand_dims(whole,axis=0),radius])
    return means,widths


def metrics(d):
    return np.concatenate([d['scalar'], d['discovery']],axis=-1)


def outcomes(d):
    return {
        'training_best_10':d['train'][:,:,0,10],
        'training_best_100':d['scalar'][:,:,1,4],
        'training_best_500':d['scalar'][:,:,-1,4],
        'training_current_100':d['scalar'][:,:,1,5],
        'training_current_500':d['scalar'][:,:,-1,5],
        'unaided_best_after_100':d['scalar'][:,:,1,0],
        'unaided_best_after_500':d['scalar'][:,:,-1,0],
        'unaided_current_after_100':d['scalar'][:,:,1,2],
        'unaided_current_after_500':d['scalar'][:,:,-1,2],
        'unaided_rank_after_500':d['scalar'][:,:,-1,1],
        'unaided_step_10_after_500':d['trajectories'][:,:,-1,cfg.short_test],
        'unaided_step_100_after_500':d['trajectories'][:,:,-1,-1],
        'coverage_after_500':d['scalar'][:,:,-1,7],
        'distinct_test_states_after_500':d['discovery'][:,:,-1,0],
        'global_hit_after_500':d['discovery'][:,:,-1,1],
        'training_best_change_100_to_500':d['scalar'][:,:,-1,4]-d['scalar'][:,:,1,4],
        'unaided_best_change_100_to_500':d['scalar'][:,:,-1,0]-d['scalar'][:,:,1,0],
        'unaided_gain_10_to_100_after_500':d['trajectories'][:,:,-1,-1]-d['trajectories'][:,:,-1,cfg.short_test]
    }


def write_table(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow(['' if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                        for v in row])


def compare(arm, control):
    m, h = summaries(arm-control)
    ref = control.mean(axis=1)
    ref = np.concatenate([ref.mean(axis=0,keepdims=True),ref])
    return np.stack([ref, ref+m, m, m-h, m+h], axis=-1)


def export(seed):
    root = cfg.RESULTS / f'seed_{seed}'
    group = [p for p in cfg.uptake_grid if (root/cfg.rate_name(p)/"landscapes.npz").is_file()]
    data = {}
    for p in group:
        with np.load(root/cfg.rate_name(p)/"landscapes.npz") as f:
            data[p] = dict(f)
    columns = ['control_mean','condition_mean','difference','ci95_low','ci95_high']
    end_rows, metric_rows, test_rows, train_rows = [], [], [], []
    for rate in group:
        arm, control = data[rate],data[0]
        for key, values in outcomes(arm).items():
            results = compare(values, outcomes(control)[key])
            for k,label in enumerate(ks):
                end_rows.append([rate,label,key,*results[k]])
        agg = compare(metrics(arm),metrics(control))
        train = compare(arm['train'],control['train'])
        tests = compare(np.stack((arm['trajectories'],arm['test_current']),-1),
                        np.stack((control['trajectories'],control['test_current']),-1))
        for k,label in enumerate(ks):
            for j,b in enumerate(budgets):
                for m,measure in enumerate(cfg.measures+diagnostics):
                    metric_rows.append([rate,label,b,measure,*agg[k,j,m]])
                for step in range(1 + cfg.search_iteration):
                    test_rows.append([rate,label,b,step,*tests[k,j,step].ravel()])
            for step in range(1 + cfg.learning_steps_list[-1]):
                train_rows.append([rate,label,step,*train[k,:,step].ravel()])
    write_table(root/'comparisons.csv',['advice_probability','K','comparison',*columns],end_rows)
    write_table(root/'measures.csv',['advice_probability','K','learning_steps','outcome',*columns],metric_rows)
    cols = [f'{name}_{col}' for name in ['best','current'] for col in columns]
    write_table(root/'training_paths.csv',['advice_probability','K','learning_steps',*cols],train_rows)
    write_table(root/'evaluation_paths.csv',['advice_probability','K','learning_steps','evaluation_step',*cols],test_rows)


def archive_comparison():
    """This comparison refers to the user's earlier, independently seeded run."""
    settings = pickle.loads((cfg.archive/'organic_learning_settings').read_bytes())
    assert settings == cfg.baseline_settings(None)
    rows = []
    src = cfg.RESULTS/f'seed_{cfg.base_seed}'/cfg.rate_name(0)/'Organic_experiential_learning_results'
    for steps in budgets:
        for m in cfg.measures + [cfg.trajectory_key]:
            key = f'organic_learning_steps_{steps}_{m}_across_K'
            old = np.asarray(pickle.loads((cfg.archive/key).read_bytes()))
            new = np.asarray(pickle.loads((src/key).read_bytes()))
            assert old.shape == new.shape
            if old.ndim == 1:
                old,new = old[:,None],new[:,None]
            for k, label in enumerate(ks):
                a = old.mean(0) if not k else old[k-1]
                b = new.mean(0) if not k else new[k-1]
                for j,(v,w) in enumerate(zip(a,b)):
                    rows.append([label,steps,m,j if m==cfg.trajectory_key else '',v,w,w-v])
    write_table(cfg.RESULTS/'archive_comparison.csv',
                ['K','learning_steps','outcome','evaluation_step','original_unseeded','paired_control','control_minus_original'], rows)


if __name__ == '__main__':
    import sys
    for seed in list(map(int,sys.argv[1:])) or [cfg.base_seed]:
        export(seed)
    if cfg.archive.is_dir():
        archive_comparison()
