# -*- coding: utf-8 -*-
"""NK diagnostics and matched one-bit search rules. No draws are made here."""
import numpy as np

landscape_measures = ['peaks', 'neighbor_correlation', 'global_basin', 'ascent_length',
                      'greedy_best', 'raw_min', 'raw_mean', 'raw_max']
search_measures = ['best', 'final', 'hit_global', 'best_rank', 'best_10', 'start',
                   'raw_best', 'raw_final', 'raw_shortfall', 'distinct_states',
                   'moves', 'ever_at_peak', 'end_at_peak', 'improved_after_peak']


class Benchmark:
    def __init__(self, landscape):
        self.landscape = landscape
        self.fitness = landscape.fitness
        self.neighbors = landscape.next_indices
        self.N = landscape.N
        self.order = np.argsort(self.fitness)
        self.sorted_fitness = self.fitness[self.order]
        # Evaluation returns exact fitness values. Unique values identify the visited states.
        if not np.all(np.diff(self.sorted_fitness) > 0):
            raise ValueError('Tied state values preclude exact trajectory reconstruction.')
        self.peak = (self.fitness[:, None] > self.fitness[self.neighbors]).all(axis=1)
        self.raw_min = landscape.min_normalizer
        self.raw_max = landscape.max_normalizer

    def raw(self, x):
        """Undo MaxMin scoring after search. Learning always uses the original scale."""
        return self.raw_min + (self.raw_max - self.raw_min) * x

    def steepest_ascent(self):
        """Follow the best improving move until a peak, starting at all 2**N states."""
        current = np.arange(len(self.fitness))
        steps = np.zeros_like(current)
        neighbor = np.argmax(self.fitness[self.neighbors], axis=1)
        choice = self.neighbors[current, neighbor]
        choice[self.peak] = current[self.peak]
        while True:
            nxt = choice[current]
            changing = nxt != current
            if not changing.any():
                break
            assert (self.fitness[nxt[changing]] > self.fitness[current[changing]]).all()
            steps += changing
            current = nxt
        assert self.peak[current].all()
        return current, steps

    def landscape_outcomes(self):
        ends, steps = self.steepest_ascent()
        # Pearson correlation across all directed one-bit edges on this landscape.
        centered = self.fitness - self.fitness.mean()
        rho = (centered[:, None] * centered[self.neighbors]).mean() / (centered**2).mean()
        if self.landscape.K == 0:
            assert self.peak.sum() == 1 and (ends == self.order[-1]).all()
            assert np.isclose(rho, 1 - 2 / self.N) and steps.mean() == self.N / 2
        return [self.peak.sum(), rho, np.mean(ends == self.order[-1]), steps.mean(),
                self.fitness[ends].mean(), self.raw_min, self.raw(self.fitness.mean()), self.raw_max]

    def states(self, paths):
        """Recover state indices from the unrounded path returned by Individual.evaluate."""
        s = self.order[np.searchsorted(self.sorted_fitness, paths)]
        assert np.array_equal(self.fitness[s], paths)
        return s

    def stop_at_first_peak(self, states):
        """Truncate the original trajectory at the first true peak, including the start.

        A trajectory with no peak keeps all its moves. A stopped trajectory holds
        its last state through the deadline. The agent needs a peak detector here.
        """
        reached = self.peak[states]
        stop = np.where(reached.any(axis=1), reached.argmax(axis=1), states.shape[1] - 1)
        time = np.minimum(stop[:, None], np.arange(states.shape[1]))
        return np.take_along_axis(states, time, axis=1)

    def improving_search(self, starts, draws, tables=None, tau=0.1):
        """One proposed one-bit flip per opportunity. Accept strict improvements only.

        Without Q, propose uniformly over all bits. With Q, use the frozen softmax
        at the current state. Rejections consume time and leave the state unchanged.
        Each row of starts belongs to one learner and each column to one reset.
        """
        people, resets = starts.shape
        rows = np.repeat(np.arange(people), resets)
        current = starts.ravel()
        u = draws.reshape(len(rows), -1)
        # SARSA also samples a successor action after the last move. It is not executed.
        visits = np.empty(u.shape, dtype=np.intp)
        visits[:, 0] = current
        if tables is None:
            cdf = np.cumsum(np.full(self.N, 1.0 / self.N))
            uniform_actions = np.searchsorted(cdf / cdf[-1], u[:, :-1], side='right')
        for t in range(u.shape[1] - 1):
            if tables is None:
                action = uniform_actions[:, t]
            else:
                q = tables[rows, current]
                weights = np.exp((q - q.max(axis=1, keepdims=True)) / tau)
                cdf = np.cumsum(weights / weights.sum(axis=1, keepdims=True), axis=1)
                action = ((cdf / cdf[:, -1:]) <= u[:, t:t+1]).sum(axis=1)
            candidate = self.neighbors[current, action]
            current = np.where(self.fitness[candidate] > self.fitness[current], candidate, current)
            visits[:, t+1] = current
        return visits

    def summarize(self, visits, deadlines):
        """Compute outcomes for each path first, then average within the landscape."""
        paths = self.fitness[visits]
        best = np.maximum.accumulate(paths, axis=1)
        endpoint = paths[:, -1]
        maximum = best[:, -1]
        rank = len(self.fitness) - np.searchsorted(self.sorted_fitness, maximum)
        hits = self.peak[visits]
        first = hits.argmax(axis=1)
        seen = hits.any(axis=1)
        at_peak = paths[np.arange(len(first)), first]
        n_unique = 1 + (np.diff(np.sort(visits, axis=1), axis=1) != 0).sum(axis=1)
        moves = (np.diff(visits, axis=1) != 0).sum(axis=1)
        # Test whether a new record was set AFTER visiting the first peak.
        beyond = seen & (maximum > best[np.arange(len(first)), first])
        assert np.all(maximum >= at_peak)
        row = [maximum, endpoint, maximum == 1, rank, best[:, 10], paths[:, 0],
               self.raw(maximum), self.raw(endpoint), self.raw_max - self.raw(maximum),
               n_unique, moves, seen, hits[:, -1], beyond]
        return np.mean(row, axis=1), best[:, deadlines].mean(axis=0)
