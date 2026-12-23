"""Score the same independent search several ways. No RNG or changes to the learner."""
import numpy as np

# Score each of the three restarts before averaging over people in one landscape.
# Labels, units and interpretation for tables and figures are in the evaluator.
search_measures = [
    'mean', 'discounted', 'final', 'last_10',
    'best_10', 'best_100', 'mean_best', 'gain',
    'hit_10', 'time_10', 'hit_global', 'time_global',
    'hit_90', 'time_90', 'mean_percentile', 'best_rank',
    'raw_mean', 'raw_final', 'raw_best', 'raw_shortfall',
    'distinct', 'known_share', 'best_neighbor', 'start',
]
training_measures = ['train_best', 'train_final', 'state_coverage', 'action_coverage',
                     'q_accuracy', 'experienced_q_accuracy']


class Measures:
    def __init__(self, landscape, gamma=.9, horizon=100):
        self.landscape = landscape
        self.fitness = landscape.fitness
        self.order = np.argsort(self.fitness)
        self.sorted_fitness = self.fitness[self.order]
        if np.any(np.diff(self.sorted_fitness) <= 0):
            raise ValueError('State recovery needs unique, unrounded landscape values.')
        self.weights = gamma ** np.arange(horizon)
        self.weights /= self.weights.sum()
        self.raw_min, self.raw_max = landscape.min_normalizer, landscape.max_normalizer
        self.raw_range = self.raw_max - self.raw_min
        self.top10 = self.sorted_fitness[-10]  # Exactly 10 of the 1,024 configurations.
        self.highest = self.fitness[landscape.next_indices].max(axis=1)

    @staticmethod
    def first_hit(best, threshold):
        """Probability of reaching threshold by T and E[min(first hit,T)].

        A hit at the start takes zero moves. Summing the survival indicator
        at times 0..T-1 gives the restricted time. Failures contribute T.
        """
        reached = (best[:, -1] >= threshold).mean()
        capped = (best[:, :-1] < threshold).sum(axis=1).mean()
        return reached, capped

    def score(self, paths, learned):
        """paths[learner, reset, time], learned[learner, state] before testing."""
        n, resets, length = paths.shape
        assert length == len(self.weights) + 1
        path = paths.reshape(n * resets, length)
        # MaxMin rewards are returned by the model exactly. This gives states
        # and ordinal percentiles without assuming the same distribution over K.
        idx = np.searchsorted(self.sorted_fitness, path)
        states = self.order[idx]
        assert np.array_equal(self.fitness[states], path)
        current = path[:, 1:]
        best = np.maximum.accumulate(path, axis=1)
        mean = current.mean()
        final = current[:, -1].mean()
        maximum = best[:, -1].mean()
        best_rank = (len(self.order) - idx.max(axis=1)).mean()
        distinct = 1 + np.count_nonzero(np.diff(np.sort(idx,axis=1),axis=1),axis=1).mean()
        origin = states[:, :-1]
        person = np.repeat(np.arange(n), resets)
        known = learned[person[:,None], origin].mean()
        highest = (current == self.highest[origin]).mean()
        return np.array([
            mean, current.mean(axis=0) @ self.weights, final, current[:, -10:].mean(),
            best[:, 10].mean(), maximum, best[:, 1:].mean(), (best[:, -1] - path[:, 0]).mean(),
            *self.first_hit(best, self.top10), *self.first_hit(best, 1.0),
            *self.first_hit(best, .90), idx[:, 1:].mean() / (len(self.order)-1), best_rank,
            self.raw_min + self.raw_range*mean, self.raw_min + self.raw_range*final,
            self.raw_min + self.raw_range*maximum, self.raw_range*(1-maximum),
            distinct, known, highest, path[:, 0].mean()
        ])
