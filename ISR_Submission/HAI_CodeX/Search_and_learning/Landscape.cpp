#include <algorithm>
#include <cstddef>
#include <numeric>

using std::size_t;

// Evaluate every state in binary order. In each row the focal bit comes
// first, followed by the dependent bits in increasing decision order.
extern "C" void store_cache(int N, int K, const int* dependencies, const double* FC,
                            int compensated, int normalize, double* fitness, double* bounds) {
    const size_t states = size_t{1} << N;
    const size_t columns = size_t{1} << (K + 1);
    for (size_t state = 0; state < states; ++state) {
        double total = 0.0;
        double correction = 0.0;
        for (int row = 0; row < N; ++row) {
            size_t column = (state >> (N - 1 - row)) & 1;
            for (int j = 0; j < K; ++j) {
                const int dependency = dependencies[row * K + j];
                if (dependency < 0) break;
                column = (column << 1) | ((state >> (N - 1 - dependency)) & 1);
            }
            const double value = FC[row * columns + column];
            const double next = total + value;
            if (compensated) {
                // Match Python sum() for the nonnegative NK contributions.
                correction += total >= value ? (total - next) + value : (value - next) + total;
            }
            total = next;
        }
        fitness[state] = (total + correction) / N;
    }

    const auto extrema = std::minmax_element(fitness, fitness + states);
    bounds[0] = *extrema.first;
    bounds[1] = *extrema.second;
    if (normalize && bounds[0] != bounds[1]) {
        const double range = bounds[1] - bounds[0];
        for (size_t state = 0; state < states; ++state) {
            fitness[state] = (fitness[state] - bounds[0]) / range;
        }
    }
}

extern "C" void store_rank_cache(size_t states, const double* fitness,
                                 size_t* order, size_t* ranks) {
    std::iota(order, order + states, size_t{0});
    std::sort(order, order + states, [fitness](size_t a, size_t b) {
        return fitness[a] == fitness[b] ? a < b : fitness[a] > fitness[b];
    });
    for (size_t i = 0; i < states; ++i) {
        ranks[i] = (i == 0 || fitness[order[i]] != fitness[order[i - 1]]) ? i + 1 : ranks[i - 1];
    }
}
