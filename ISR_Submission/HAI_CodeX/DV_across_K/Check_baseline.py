"""Optional audit against Junyi's *unmodified* HAI_Baseline using the smoke-test starts."""
from pathlib import Path
import sys
import argparse
from threading import Semaphore
import numpy as np


def run(baseline, folder):
    sys.path.insert(0,str(baseline.resolve()))
    from Organic_experiential_learning import func
    import Individual, Landscape
    assert Path(Individual.__file__).resolve().parent == baseline.resolve()
    assert Path(Landscape.__file__).resolve().parent == baseline.resolve()
    for seed in [1000,2026,314159]:
        with np.load(folder / f'DV_across_K_{seed}.npz') as z:
            names = list(z['measures'])
            data = z['data']
            ks = z['K']
            budgets = z['conditions'][z['conditions'][:,0]==0,1].astype(int).tolist()
            n = int(z['learners'])
            assert n==2 and z['resets']==3
        errors = []
        for i,k in enumerate(ks):
            out = {}
            func(N=10,K=int(k),individual_reset_num=n,learning_steps_list=budgets,
                 search_iteration=100,evaluation_reset_num=3,alpha=.8,gamma=.9,
                 tau_learning=1.,tau_evaluation=.1,compute_accuracy=True,base_seed=seed,
                 loop=0,return_dict=out,sema=Semaphore(0))
            scalar = np.mean([row[0] for row in out[0]],axis=0)
            record = np.mean([row[1] for row in out[0]],axis=0)
            labels = ['best_100','best_rank','final','gain','train_best','train_final',None,
                      'state_coverage','action_coverage','q_accuracy','experienced_q_accuracy']
            check = {key:scalar[:,j] for j,key in enumerate(labels) if key}
            check.update(start=record[:,0],best_10=record[:,10],mean_best=record[:,1:].mean(axis=1))
            for key,values in check.items():
                reference = data[i,0,:len(budgets),names.index(key)]
                np.testing.assert_allclose(reference,values,rtol=0,atol=2e-12,equal_nan=True)
                errors.append(np.nanmax(np.abs(reference-values)))
        print('Seed',seed,'matched HAI_Baseline, all K, first landscape, two learners, three restarts,',
              'six budgets, 13 shared outcomes. Max abs. difference',max(errors),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path(__file__).resolve().parents[2]/'HAI_Baseline')
    parser.add_argument('--smoke-folder',type=Path,default=Path(__file__).resolve().parent/'results/smoke')
    args = parser.parse_args()
    run(args.baseline,args.smoke_folder)
