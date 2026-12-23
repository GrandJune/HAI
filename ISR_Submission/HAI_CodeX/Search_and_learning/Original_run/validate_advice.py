"""Check the new rule independently using the original Python Individual.search."""
import copy
import sys
from threading import Semaphore
from unittest.mock import patch
import numpy as np
import settings as cfg
from preview import Learner, advice_draws, experiment, runner as fast
from validate import load_runner

# Resolve same-named modules in the reference folder independently.
names = ('Organic_experiential_learning','Landscape','Individual')
loaded = {name:sys.modules.pop(name) for name in names}
plain = load_runner("HAI_Baseline")
sys.modules.update(loaded)
original = plain.Individual


class AdvisedPython(original):
    def __init__(self, follow, **kwargs):
        super().__init__(**kwargs)
        self.follow = follow
        self.used = 0
        self.training = True

    def _select_action(self, state, tau):
        action = super()._select_action(state, tau)
        if self.training:
            use = self.follow[self.used]
            self.used += 1
            if use:
                neighbors = self.landscape.get_neighbor_list("".join(state))
                rewards = [self.landscape.query_fitness(list(s)) for s in neighbors]
                return int(np.argmax(rewards))
        return action

    def evaluate(self, *args, **kwargs):
        self.training = False
        return super().evaluate(*args, **kwargs)


def run_worker(k, loop, p, learners=2):
    flags = advice_draws(cfg.base_seed, k, loop, learners) < p
    masks = iter(flags)
    def factory(**kwargs):
        return AdvisedPython(next(masks), **kwargs)

    params = cfg.baseline_settings()
    for name in ('K_list','landscape_iteration'):
        params.pop(name)
    params['individual_reset_num'] = learners
    returns = {}
    with patch.object(plain, 'Individual', factory if p > 0 else original):
        plain.func(**params, K=k, loop=loop, return_dict=returns, sema=Semaphore(0))
    end = np.random.get_state()
    stats = np.array([r[0] for r in returns[loop]])
    test = np.array([r[1] for r in returns[loop]])
    fast_stats, fast_test, *_ = experiment((cfg.base_seed,k,loop,p,learners,True))
    np.testing.assert_equal(end, np.random.get_state())
    np.testing.assert_array_equal(fast_stats, stats)
    np.testing.assert_array_equal(fast_test, test)
    return stats.shape[0]*stats.shape[1], test.size


def path_details(module, cls, p, k):
    seed = np.random.SeedSequence([cfg.base_seed,k,0]).generate_state(1)[0]
    np.random.seed(int(seed))
    l = module.Landscape(N=cfg.N, K=k, norm="MaxMin")
    flags = advice_draws(cfg.base_seed,k,0,1)[0] < p
    agent = cls(follow=flags, N=cfg.N, landscape=l, alpha=cfg.alpha, gamma=cfg.gamma,
                tau=cfg.tau_learning)
    snapshots = []
    for b in cfg.learning_steps_list:
        agent.learn(steps=b-agent.total_learning_steps,reset_state=False)
        history = (agent.state.copy(), agent.best_state.copy(),
                   agent.fitness_across_time.copy(),agent.best_fitness_across_time.copy(),
                   agent._next_action,agent.Q_table.copy(),agent._updated_pairs.copy(),
                   np.random.get_state())
        state = np.random.get_state()
        np.random.seed(789)
        evaluator = copy.copy(agent)
        evaluator.evaluate(steps=cfg.search_iteration, tau=cfg.tau_evaluation)
        snapshots.append((history,evaluator.fitness_across_time,evaluator.best_fitness_across_time,
                          evaluator.state,evaluator._next_action,np.random.get_state()))
        np.random.set_state(state)
        np.testing.assert_array_equal(history[5], agent.Q_table)
        np.testing.assert_array_equal(history[6], agent._updated_pairs)
    return snapshots


if __name__ == '__main__':
    for p in cfg.uptake_grid:
        comparisons = []
        for k in cfg.K_list:
            np.testing.assert_equal(path_details(fast,Learner,p,k),
                                    path_details(plain,AdvisedPython,p,k))
            for loop in range(2):
                comparisons.append(run_worker(k,loop,p))
        checkpoints, values = np.sum(comparisons, axis=0)
        print(f"p={p:.2f} matched original Python plus independent advice rule: "
              f"{checkpoints} learner checkpoints, 11 outcomes, {values} test trajectory values. "
              f"Matched Q, update masks, carried actions, paths and RNG snapshots across all K.")
