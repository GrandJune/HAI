"""Audit every learner's no-advice outcome, and all generated landscape summaries."""
import json
import pickle
from pathlib import Path
import numpy as np
import settings as cfg


def full_reference():
    root = cfg.RESULTS / 'seed_1000' / cfg.rate_name(0)
    with np.load(cfg.RESULTS / 'original_seeded.npz') as original, np.load(root / 'learner_check.npz') as hybrid:
        for k in ('scalar','trajectories'):
            obs = hybrid[k]
            ref = original[k].reshape(obs.shape)
            np.testing.assert_array_equal(ref,obs)
            print('Original Python vs preview control',k,'exact match',
                  ref.size,'entries, missing values',np.isnan(ref).sum())
        # After checking the individuals, verify the original worker aggregation.
        data = original['scalar'].reshape(5,4000,6,11)
        paths = original['trajectories'].reshape(5,4000,6,101)
        folder = root / 'Organic_experiential_learning_results'
        for j,b in enumerate(cfg.learning_steps_list):
            for i,m in enumerate(cfg.measures + [cfg.trajectory_key]):
                values = pickle.loads((folder/f'organic_learning_steps_{b}_{m}_across_K').read_bytes())
                if m==cfg.trajectory_key:
                    reference = paths[:,:,j,:].mean(axis=1)
                elif i >= 9:
                    reference = [np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan
                                 for v in data[:,:,j,i]]
                else:
                    reference = data[:,:,j,i].mean(axis=1)
                np.testing.assert_array_equal(values,reference)
        print('All 72 control outcome files checked against Python.')


def audit(folder,ref,seed):
    raw = json.loads((folder / 'settings.json').read_text())
    assert all(raw[k] == v for k,v in cfg.baseline_settings(seed).items())
    p = raw['advice_probability']
    assert cfg.rate_name(p)==folder.name
    with np.load(folder/'landscapes.npz') as results:
        v = dict(results)
    for key in ['train','test_current','trajectories','discovery','uptake']:
        assert np.isfinite(v[key]).all()
    assert v['scalar'].shape == (5,40,6,11)
    assert np.isnan(v['scalar'][:,:,0,10]).all()
    assert np.isnan(v['scalar']).sum() == 200
    assert abs(v['uptake'].mean()-p)<.001
    np.testing.assert_array_equal(v['scalar'][:,:,0],ref['scalar'][:,:,0])
    np.testing.assert_array_equal(v['trajectories'][:,:,0],ref['trajectories'][:,:,0])
    np.testing.assert_array_equal(v['trajectories'][:,:,:,0],ref['trajectories'][:,:,:,0])
    np.testing.assert_array_equal(v['train'][:,:,:,0],ref['train'][:,:,:,0])
    np.testing.assert_allclose(v['scalar'][:,:,:,0],v['trajectories'][:,:,:,-1],atol=1e-14,rtol=0)
    np.testing.assert_allclose(v['scalar'][:,:,:,2],v['test_current'][:,:,:,-1],atol=1e-14,rtol=0)
    for i in (0,1):
        np.testing.assert_allclose(v['scalar'][:,:,:,4+i],v['train'][:,:,i,cfg.learning_steps_list],
                                   atol=1e-14,rtol=0)
    assert (np.diff(v['trajectories'],axis=-1)>=0).all()
    assert (np.diff(v['train'][:,:,0],axis=-1)>=0).all()
    for i in [6,7,8]:
        assert (np.diff(v['scalar'][:,:,:,i],axis=-1)>=0).all()
    f = folder/'Organic_experiential_learning_results'
    assert pickle.loads((f/'organic_learning_settings').read_bytes()) == cfg.baseline_settings(seed)
    assert len(list(f.glob('organic_learning_steps*'))) == 72
    for j,b in enumerate(cfg.learning_steps_list):
        for i,m in enumerate(cfg.measures + [cfg.trajectory_key]):
            values = pickle.loads((f/f'organic_learning_steps_{b}_{m}_across_K').read_bytes())
            target = (v['trajectories'][:,:,j,:] if m == cfg.trajectory_key
                      else v['scalar'][:,:,j,i])
            np.testing.assert_allclose(target.mean(1), values, rtol=0, atol=1e-12, equal_nan=True)


if __name__ == '__main__':
    full_reference()
    for seed in [1000,2026]:
        root = cfg.RESULTS / f'seed_{seed}'
        with np.load(root / cfg.rate_name(0) / 'landscapes.npz') as control:
            ref = dict(control)
        names = sorted(f.parent for f in root.glob('advice_*/settings.json'))
        for folder in names:
            audit(folder, ref, seed)
        print('Valid settings, zero-training pairing, paths, coverage and all saved summaries.',
              'Seed',seed,'arms',len(names))
