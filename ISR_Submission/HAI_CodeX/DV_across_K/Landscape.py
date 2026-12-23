# -*- coding: utf-8 -*-
# @Time     : 12/14/2021 19:59
# @Author   : Junyi
# @FileName: Landscape.py
# @Software  : PyCharm
# Observing PEP 8 coding style

from collections import defaultdict
import ctypes
from itertools import product
import numpy as np
import sys
from Native import lib


_integers = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_indices = np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS")
lib.store_cache.argtypes = [ctypes.c_int, ctypes.c_int, _integers, _doubles,
                            ctypes.c_int, ctypes.c_int, _doubles, _doubles]
lib.store_cache.restype = None
lib.store_rank_cache.argtypes = [ctypes.c_size_t, _doubles, _indices, _indices]
lib.store_rank_cache.restype = None


class Landscape:
    def __init__(self, N: int, K: int, norm="MaxMin"):
        """
        :param N:
        :param K:
        :param norm: normalization methods
        """
        self.N = N
        self.K = K
        self.IM, self.dependency_map = np.eye(self.N), [[]] * self.N
        self.FC = None

        self.local_optima = {}
        self.fitness_cache = {}
        self.fitness_rank_cache = {}

        self.max_normalizer, self.min_normalizer = 1, 0
        self.norm = norm
        self.initialize()  # Initialization and Normalization

        # Share single-bit transitions among learners on this landscape.
        states = np.arange(2 ** self.N, dtype=np.intp)
        flip_masks = 1 << np.arange(self.N - 1, -1, -1, dtype=np.intp)
        self.next_indices = states[:, None] ^ flip_masks[None, :]

    def create_IM(self):
        if self.K == 0:
            self.IM = np.eye(self.N)

        elif self.K >= (self.N - 1):
            self.K = self.N - 1
            self.IM = np.ones((self.N, self.N))

        else:
            # each row has a fixed number of dependency (i.e., K)
            for i in range(self.N):
                probs = [1 / (self.N - 1)] * i + [0] + [1 / (self.N - 1)] * (self.N - 1 - i)
                ids = np.random.choice(self.N, self.K, p=probs, replace=False)

                for index in ids:
                    self.IM[i][index] = 1

        for i in range(self.N):
            temp = []

            for j in range(self.N):
                if (i != j) & (self.IM[i][j] == 1):
                    temp.append(j)

            self.dependency_map[i] = temp

    def create_fitness_configuration(self):
        # The same uniform draws, in the original row and column order.
        configuration = []
        self.FC = defaultdict(dict)
        for row in range(self.N):
            k = int(sum(self.IM[row]))
            values = np.random.uniform(0, 1, size=2 ** k)
            self.FC[row] = dict(enumerate(values.tolist()))
            configuration.append(values)
        return configuration

    def calculate_fitness(self, state: list) -> float:
        result = []
        state = "".join(state)

        for i in range(self.N):
            dependency = self.dependency_map[i]
            bin_index = "".join([state[j] for j in dependency])
            bin_index = state[i] + bin_index
            index = int(bin_index, 2)
            result.append(self.FC[i][index])

        return sum(result) / len(result)

    def store_cache(self, configuration=None, normalize=False):
        if configuration is None:
            configuration = [list(self.FC[i].values()) for i in range(self.N)]
        # Normally every row has K dependencies. Pad shorter rows if the
        # influence matrix was updated by calling initialize() again.
        width = max(map(len, self.dependency_map))
        dependencies = np.full((self.N, width), -1, dtype=np.int32)
        contributions = np.empty((self.N, 2 ** (width + 1)))
        for i in range(self.N):
            row = self.dependency_map[i]
            dependencies[i, :len(row)] = row
            contributions[i, :2 ** (len(row) + 1)] = configuration[i]

        self.fitness = np.empty(2 ** self.N)
        bounds = np.empty(2)
        # Python 3.12 introduced compensated summation for a list of floats.
        lib.store_cache(self.N, width, dependencies, contributions,
                        sys.version_info >= (3, 12), normalize, self.fitness, bounds)
        self.min_normalizer, self.max_normalizer = bounds.tolist()
        if normalize and self.max_normalizer == self.min_normalizer:
            raise ZeroDivisionError("float division by zero")

        # Search uses the dense array. Keep the original binary-string interface.
        states = product(["0", "1"], repeat=self.N)
        self.fitness_cache = dict(zip(map("".join, states), self.fitness.tolist()))
        self.initial_accuracy = {}  # Valid only for the current landscape.

    def store_rank_cache(self):
        """
        Store the rank of each solution on the binary NK landscape.

        Rank 1 corresponds to the highest-fitness solution.
        Ties receive the same competition rank, e.g., 1, 2, 2, 4.
        """
        states = list(self.fitness_cache)
        fitness = np.fromiter(self.fitness_cache.values(), dtype=float)
        order = np.empty(len(states), dtype=np.uintp)
        ranks = np.empty_like(order)
        lib.store_rank_cache(len(states), fitness, order, ranks)
        self.fitness_rank_cache = {states[i]: rank
                                   for i, rank in zip(order.tolist(), ranks.tolist())}

    def initialize(self):
        self.create_IM()
        configuration = self.create_fitness_configuration()
        self.store_cache(configuration, normalize=self.norm == "MaxMin")
        self.store_rank_cache()

    def query_fitness(self, state: list) -> float:
        return self.fitness_cache["".join(state)]

    def query_fitness_rank(self, state: list) -> int:
        return self.fitness_rank_cache["".join(state)]

    def query_scoped_fitness(self, state: list, knowledge_domain: list) -> float:
        """
        Remove the fitness contribution of the unknown domains.

        Unknown domains still indirectly shape the known domains' fitness
        contributions through the NK interdependency structure.
        """
        scoped_fitness = []
        state = "".join(state)

        for row in knowledge_domain:
            dependency = self.dependency_map[row]
            bin_index = "".join([state[j] for j in dependency])
            bin_index = state[row] + bin_index
            index = int(bin_index, 2)
            scoped_fitness.append(self.FC[row][index])

        return sum(scoped_fitness) / len(scoped_fitness)

    def count_local_optima(self):
        counter = 0

        for key, value in self.fitness_cache.items():
            neighbor_list = self.get_neighbor_list(key=key)
            is_local_optima = True

            for neighbor in neighbor_list:
                if self.query_fitness(state=list(neighbor)) > value:
                    is_local_optima = False
                    break

            if is_local_optima:
                counter += 1
                self.local_optima[key] = value

        return counter

    def get_neighbor_list(self, key: str) -> list:
        """
        :param key: string from the binary landscape cache, e.g., "0011"
        :return: list of neighboring states with one bit flipped
        """
        neighbor_states = []

        for i, char in enumerate(key):
            if char == "0":
                new_state = key[:i] + "1" + key[i + 1:]
            else:
                new_state = key[:i] + "0" + key[i + 1:]

            neighbor_states.append(new_state)

        return neighbor_states

    @staticmethod
    def get_hamming_distance(state_1: list, state_2: list) -> int:
        distance = 0

        for a, b in zip(state_1, state_2):
            if a != b:
                distance += 1

        return distance

    def describe(self):
        print("LandScape shape of N={0}, K={1}".format(self.N, self.K))
        print("Influential Matrix: \n", self.IM)
        print("Influential Dependency Map: ", self.dependency_map)
        print("Cache Samples:")

        for key, value in self.fitness_cache.items():
            print(key, value, "Rank:", self.fitness_rank_cache[key])
            break


if __name__ == '__main__':
    # Test Example
    import time

    t0 = time.time()

    N = 6
    K = 2

    np.random.seed(1000)
    landscape = Landscape(N=N, K=K, norm="MaxMin")
    landscape.describe()

    max_state = max(landscape.fitness_cache, key=landscape.fitness_cache.get)
    min_state = min(landscape.fitness_cache, key=landscape.fitness_cache.get)

    print("Highest-fitness state:", max_state,
          "Fitness:", landscape.query_fitness(list(max_state)),
          "Rank:", landscape.query_fitness_rank(list(max_state)))

    print("Lowest-fitness state:", min_state,
          "Fitness:", landscape.query_fitness(list(min_state)),
          "Rank:", landscape.query_fitness_rank(list(min_state)))

    t1 = time.time()
    print(time.strftime("%H:%M:%S", time.gmtime(t1 - t0)))
