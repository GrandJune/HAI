# -*- coding: utf-8 -*-
# @FileName: Individual.py
# Observing PEP 8 coding style

import ctypes
import numpy as np
from Landscape import Landscape
from Native import lib


_doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_indices = np.ctypeslib.ndpointer(dtype=np.intp, flags="C_CONTIGUOUS")
_updates = np.ctypeslib.ndpointer(dtype=np.bool_, flags="C_CONTIGUOUS")
_choice = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                           ctypes.c_int, ctypes.c_double, ctypes.c_double)
lib.search_steps.argtypes = [
    ctypes.c_int, ctypes.c_ssize_t, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _doubles, _doubles, _updates, _doubles, _indices, _doubles, _doubles, _choice,
]
lib.search_steps.restype = None
lib.policy_evaluation.argtypes = [
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    _doubles, _doubles, _doubles, _doubles,
]
lib.policy_evaluation.restype = ctypes.c_int


@_choice
def _numpy_choice(row, N, tau, draw):
    """Resolve draws at a softmax boundary with NumPy's own arithmetic."""
    q_row = np.ctypeslib.as_array(row, shape=(N,))
    exp_values = np.exp((q_row - np.max(q_row)) / tau)
    cdf = np.cumsum(exp_values / np.sum(exp_values))
    return int(np.searchsorted(cdf / cdf[-1], draw, side="right"))


class Individual:
    def __init__(self, N=None, landscape=None, alpha=0.8,
                 gamma=0.9, tau=20.0):
        """
        :param N: number of binary decisions
        :param landscape: assigned conventional NK fitness landscape
        :param alpha: learning rate for SARSA updates (0 to 1)
        :param gamma: discount factor for future rewards (0 to 1)
        :param tau: softmax temperature; higher means more exploration

        Internal knowledge is the subjective state-action value Q(s, a).
        Only NK fitness feedback is used; no AI assistance is modeled.
        """
        if landscape is None:
            raise ValueError("An NK landscape must be provided.")
        if N is None:
            N = landscape.N
        if N != landscape.N or N < 1:
            raise ValueError("N must match the landscape dimension.")
        if not 0 <= alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("alpha and gamma must lie between 0 and 1.")
        if tau <= 0:
            raise ValueError("tau must be positive.")

        self.landscape = landscape
        self.N = N
        self.alpha = alpha       # Weight placed on newly observed feedback.
        self.gamma = gamma       # Importance of subsequent state-action values.
        self.tau = tau           # Learning-phase softmax exploration level.

        # 2^N states x N single-bit-flip actions; initially no learned values.
        self.Q_table = np.zeros((2 ** self.N, self.N))

        # Measurement only: which state-action pairs received SARSA updates.
        # Unlike nonzero Q-values, this also counts updates that remain zero.
        self._updated_pairs = np.zeros(self.Q_table.shape, dtype=bool)
        self.total_learning_steps = 0  # Cumulative learning; never reset by episodes.

        self.reset_state()

    def reset_state(self, state=None) -> None:
        """Restart search without resetting accumulated internal knowledge."""
        if state is None:
            self.state = np.random.choice(["0", "1"], self.N).tolist()
        else:
            self.state = [str(bit) for bit in state]
            if (len(self.state) != self.N or
                    any(bit not in ("0", "1") for bit in self.state)):
                raise ValueError("state must contain exactly N binary digits.")

        self.fitness = self.landscape.query_fitness(state=self.state)
        self.best_state = self.state.copy()
        self.best_fitness = self.fitness

        # Trajectory-level performance measures (reset for each new search).
        self.fitness_across_time = [self.fitness]  # Current objective NK fitness.
        self.best_fitness_across_time = [self.best_fitness]  # Best found so far.
        self.steps = 0

        # Textbook SARSA carries the sampled next action into the next step.
        self._next_action = None
        self._next_action_tau = None
        self._next_action_learning = None

    def _state_index(self, state: list) -> int:
        return int("".join(state), 2)

    def _search_steps(self, steps, learning, tau, draws=None) -> None:
        """Run a block of moves, carrying the last sampled action across checkpoints."""
        if steps <= 0:
            return
        if tau is None:
            tau = self.tau
        if tau <= 0:
            raise ValueError("tau must be positive.")

        action = self._next_action
        if self._next_action_tau != tau or self._next_action_learning != learning:
            action = None

        # Each weighted np.random.choice uses one uniform, including the
        # next action sampled on the final step. Zero steps consume none.
        draw_count = steps + int(action is None)
        if draws is None:
            draws = np.random.random_sample(draw_count)
        elif draws.shape != (draw_count,):
            raise ValueError("Incorrect number of search draws.")

        position = np.array([self._state_index(self.state), self._state_index(self.best_state),
                             -1 if action is None else action], dtype=np.intp)
        fitness = np.empty(steps)
        best_fitness = np.empty(steps)
        lib.search_steps(self.N, steps, learning, self.alpha, self.gamma, tau,
                         self.landscape.fitness, self.Q_table, self._updated_pairs,
                         draws, position, fitness, best_fitness, _numpy_choice)

        self.state = list(format(position[0], f"0{self.N}b"))
        self.best_state = list(format(position[1], f"0{self.N}b"))
        self.fitness = float(fitness[-1])
        self.best_fitness = float(best_fitness[-1])
        self.fitness_across_time.extend(fitness.tolist())
        self.best_fitness_across_time.extend(best_fitness.tolist())
        self.steps += steps
        if learning:
            self.total_learning_steps += steps
        self._next_action = int(position[2])
        self._next_action_tau = tau
        self._next_action_learning = learning

    def search(self, learning=True, tau=None) -> float:
        """Move once, observe immediate NK fitness, and optionally update Q."""
        self._search_steps(steps=1, learning=learning, tau=tau)
        return self.fitness

    def learn(self, steps=100, reset_state=False) -> None:
        """Accumulate SARSA knowledge for a fixed number of search steps."""
        if reset_state:
            self.reset_state()
        self._search_steps(steps=steps, learning=True, tau=self.tau)

    def evaluate(self, steps=100, tau=0.1, reset_state=True, draws=None) -> float:
        """Assess best-discovered NK fitness without changing internal knowledge."""
        if reset_state:
            self.reset_state()
        self._search_steps(steps=steps, learning=False, tau=tau, draws=draws)
        return self.best_fitness

    @property
    def informed_percentage(self) -> float:
        """Share of states with at least one nonzero learned Q-value."""
        return float(np.mean(np.any(self.Q_table != 0, axis=1)))

    def learning_outcomes(self, compute_accuracy=False, tau=None,
                          tolerance=1e-8, max_iterations=10000) -> dict:
        """Return learning mechanisms, independently of search performance.

        informed_percentage: states with >=1 nonzero Q(s,a), / 2^N.
        state_coverage: states with >=1 experienced SARSA update, / 2^N.
        action_coverage: updated state-action pairs, / (2^N * N).

        When compute_accuracy=True, compare learned Q against the exact
        expected discounted return Q^pi on this NK landscape. The policy pi
        is the CURRENT softmax policy induced by Q and the chosen tau.
        Accuracy = 1 - normalized RMSE (1 at perfect prediction, 0 for the
        all-zero prior; negative values mean worse than the zero prior).
        The conditional score only uses state-action pairs actually updated.

        Exact accuracy requires enumerating all 2^N states; use occasionally,
        rather than after every step of a large-N/many-individual simulation.
        """
        experienced_states = np.any(self._updated_pairs, axis=1)

        results = {
            "total_learning_steps": self.total_learning_steps,
            "informed_percentage": self.informed_percentage,
            "state_coverage": float(np.mean(experienced_states)),
            "action_coverage": float(np.mean(self._updated_pairs)),
        }

        if compute_accuracy:
            results.update(self._q_accuracy(tau=tau,
                                            tolerance=tolerance,
                                            max_iterations=max_iterations))
        return results

    def _q_accuracy(self, tau=None, tolerance=1e-8,
                    max_iterations=10000) -> dict:
        """Compare Q(s,a) with exact on-policy Q^pi (measurement only)."""
        if tau is None:
            tau = self.tau  # Same softmax policy used during learning.
        if tau <= 0:
            raise ValueError("tau must be positive.")
        if self.gamma >= 1:
            raise ValueError("Q^pi requires gamma < 1 for ongoing NK rewards.")
        if not 0 < tolerance < 1 or max_iterations < 1:
            raise ValueError("Invalid tolerance or max_iterations.")

        # Only the untrained, all-zero policy is shared by all learners
        # on this landscape. Trained policies are evaluated independently.
        initial = (self.total_learning_steps == 0 and not np.any(self.Q_table)
                   and not np.any(self._updated_pairs))
        key = (self.gamma, tau, tolerance, max_iterations)
        if initial and key in self.landscape.initial_accuracy:
            return self.landscape.initial_accuracy[key].copy()

        scaled = (self.Q_table - self.Q_table.max(axis=1, keepdims=True)) / tau
        exp_values = np.exp(scaled)
        policy = exp_values / exp_values.sum(axis=1, keepdims=True)

        # Synchronous Bellman updates from V=0. Each incoming transition
        # to s' has the same true Q, F(s') + gamma * V(s').
        next_indices = self.landscape.next_indices
        state_values = np.zeros(2 ** self.N)
        returns = np.empty_like(state_values)
        converged = lib.policy_evaluation(
            self.N, self.gamma, tolerance, max_iterations, self.landscape.fitness,
            policy, state_values, returns)
        if not converged:
            raise RuntimeError("Policy evaluation did not converge.")

        true_q = returns[next_indices]
        squared_error = (self.Q_table - true_q) ** 2

        # Normalization: the all-zero Q-table has accuracy 0 by definition.
        reference_scale = float(np.sqrt(np.mean(true_q ** 2)))
        if reference_scale == 0:
            full_accuracy = 1.0 if not np.any(squared_error) else float("nan")
        else:
            full_accuracy = 1 - float(np.sqrt(np.mean(squared_error))) / reference_scale

        if np.any(self._updated_pairs):
            conditional_error = squared_error[self._updated_pairs]
            conditional_true_q = true_q[self._updated_pairs]
            conditional_scale = float(np.sqrt(np.mean(conditional_true_q ** 2)))
            experienced_accuracy = (
                1 - float(np.sqrt(np.mean(conditional_error))) / conditional_scale
                if conditional_scale > 0 else float("nan")
            )
        else:
            experienced_accuracy = float("nan")  # No experience yet.

        accuracy = {
            "q_accuracy": full_accuracy,  # All state-action pairs, incl. unknown.
            "experienced_q_accuracy": experienced_accuracy,  # Updated pairs only.
        }

        if initial:
            self.landscape.initial_accuracy[key] = accuracy.copy()
        return accuracy

    def describe(self) -> None:
        print("State: {0}, Fitness: {1}".format(self.state, self.fitness))
        print("Best State: {0}, Best Fitness: {1}".format(
            self.best_state, self.best_fitness))
        print("SARSA Q-table shape: ", self.Q_table.shape)
        print("Learning Outcomes: ", self.learning_outcomes())


lib.advised_steps.argtypes = [
    ctypes.c_int, ctypes.c_ssize_t, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _doubles, _doubles, _updates, _doubles, _updates, _indices, _indices,
    _doubles, _doubles, _choice]
lib.advised_steps.restype = None


class AdvisedIndividual(Individual):
    """Change only the training action rule. Do not enter the advice path on control trials."""
    def __init__(self, follow, **params):
        super().__init__(**params)
        self.follow = follow
        if follow is not None and not hasattr(self.landscape, 'advice'):
            # The greedy local adviser knows one-step rewards, including downhill moves.
            rewards = self.landscape.fitness[self.landscape.next_indices]
            self.landscape.advice = np.ascontiguousarray(rewards.argmax(axis=1), dtype=np.intp)

    def learn(self, steps=100, reset_state=False):
        if self.follow is None:
            return super().learn(steps=steps, reset_state=reset_state)
        if reset_state:
            self.reset_state()
        if steps <= 0:
            return
        previous = self._next_action
        start = self.total_learning_steps + int(previous is not None)
        count = steps + int(previous is None)
        draws = np.random.random_sample(count)
        flags = self.follow[start:start+count]
        assert flags.size == count
        pos = np.array([self._state_index(self.state), self._state_index(self.best_state),
                        -1 if previous is None else previous], dtype=np.intp)
        current, best = np.empty(steps), np.empty(steps)
        lib.advised_steps(self.N, steps, self.alpha, self.gamma, self.tau,
                          self.landscape.fitness, self.Q_table, self._updated_pairs,
                          draws, flags, self.landscape.advice, pos, current, best, _numpy_choice)
        self.state = list(format(pos[0], f"0{self.N}b"))
        self.best_state = list(format(pos[1], f"0{self.N}b"))
        self.fitness, self.best_fitness = float(current[-1]), float(best[-1])
        self.fitness_across_time.extend(current.tolist())
        self.best_fitness_across_time.extend(best.tolist())
        self.steps += steps
        self.total_learning_steps += steps
        self._next_action = int(pos[2])
        self._next_action_tau = self.tau
        self._next_action_learning = True


def advice_draws(seed, K, loop, learners, steps=500):
    # Separate from np.random's legacy training/evaluation stream. The same
    # uniforms are thresholded at each p, including SARSA's final carry action.
    rng = np.random.default_rng(np.random.SeedSequence([seed, K, loop, 816]))
    return rng.random((learners, 1 + steps))
