"""Check all individual pilot outputs against the Python worker with the same seed."""
from multiprocessing import Pool
from threading import Semaphore
from time import perf_counter
import sys
import numpy as np
import settings as cfg

sys.path.insert(0, str(cfg.reference / "HAI_Baseline"))
from Organic_experiential_learning import func


def baseline(task):
    k, loop = task
    settings = cfg.baseline_settings()
    for name in ("K_list", "landscape_iteration"):
        settings.pop(name)
    results = {}
    func(**settings, K=k, loop=loop, return_dict=results, sema=Semaphore(0))
    items = results[loop]
    return np.asarray([i[0] for i in items]), np.asarray([i[1] for i in items])


if __name__ == "__main__":
    t = perf_counter()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        results = []
        for k in cfg.K_list:
            results.extend(pool.map(baseline, [(k, i) for i in range(cfg.landscape_iteration)], 1))
            print(f"Python K={k} finished in {perf_counter()-t:.1f}s cumulative", flush=True)
    scalar, trajectories = (np.stack(seq) for seq in zip(*results))
    path = cfg.RESULTS / 'original_seeded.npz'
    np.savez_compressed(path, scalar=scalar, trajectories=trajectories)
    print("Original output shapes", scalar.shape, trajectories.shape, flush=True)
