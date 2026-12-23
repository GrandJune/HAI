#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

using std::intptr_t;
using std::size_t;

// Each binary state fits in a NumPy index, with one action per bit.
constexpr int max_actions = std::numeric_limits<size_t>::digits;

// Match NumPy's contiguous float64 row reduction. A row is shorter than
// NumPy's 128-element block, so at most eight partial sums are needed.
static inline double row_sum(const double* values, int N) {
    int i = 0;
    double total = 0.0;
    if (N >= 8) {
        double parts[8];
        std::copy_n(values, 8, parts);
        for (i = 8; i + 8 <= N; i += 8) {
            for (int j = 0; j < 8; ++j) {
                parts[j] += values[i + j];
            }
        }
        total = ((parts[0] + parts[1]) + (parts[2] + parts[3]))
              + ((parts[4] + parts[5]) + (parts[6] + parts[7]));
    }
    for (; i < N; ++i) {
        total += values[i];
    }
    return total;
}

using NumpyChoice = int (*)(const double*, int, double, double);

static int select_action(const double* row, int N, double tau, double draw,
                         NumpyChoice numpy_choice) {
    const double maximum = *std::max_element(row, row + N);
    double weights[max_actions];
    for (int i = 0; i < N; ++i) {
        weights[i] = row[i] == maximum ? 1.0 : std::exp((row[i] - maximum) / tau);
    }

    // RandomState.choice(p=...) normalizes both the weights and their CDF.
    const double total = row_sum(weights, N);
    double cumulative = 0.0;
    for (int i = 0; i < N; ++i) {
        cumulative += weights[i] / total;
        weights[i] = cumulative;
    }
    for (int i = 0; i < N - 1; ++i) {
        const double boundary = weights[i] / cumulative;
        // libm and NumPy exp can differ in the last bits. Resolve close
        // comparisons with the original NumPy operations and the same draw.
        if (std::abs(draw - boundary) <= 64 * std::numeric_limits<double>::epsilon()) {
            return numpy_choice(row, N, tau, draw);
        }
        if (draw < boundary) {
            return i;
        }
    }
    return N - 1;
}

extern "C" void search_steps(int N, intptr_t steps, int learning, double alpha,
                             double gamma, double tau, const double* fitness,
                             double* Q_table, unsigned char* updated_pairs,
                             const double* draws, intptr_t* position,
                             double* trajectory, double* best_trajectory,
                             NumpyChoice numpy_choice) {
    size_t state = position[0];
    size_t best_state = position[1];
    int action = static_cast<int>(position[2]);
    if (action < 0) {
        action = select_action(Q_table + state * N, N, tau, *draws++, numpy_choice);
    }

    for (intptr_t step = 0; step < steps; ++step) {
        const size_t next_state = state ^ (size_t{1} << (N - 1 - action));
        const double reward = fitness[next_state];
        const int next_action = select_action(Q_table + next_state * N, N, tau,
                                              *draws++, numpy_choice);
        if (learning) {
            const size_t index = state * N + action;
            const double next_value = Q_table[next_state * N + next_action];
            Q_table[index] = (1 - alpha) * Q_table[index]
                           + alpha * (reward + gamma * next_value);
            updated_pairs[index] = 1;
        }

        // Always move, including to lower-fitness states. Keep the first best.
        state = next_state;
        action = next_action;
        if (reward > fitness[best_state]) {
            best_state = state;
        }
        trajectory[step] = reward;
        best_trajectory[step] = fitness[best_state];
    }
    position[0] = state;
    position[1] = best_state;
    position[2] = action;
}

// F(s') + gamma V(s') is the same for every move into s'. Compute it
// once per destination, retaining synchronous updates and zero initial V.
static inline double expected_value(const double* policy, size_t state,
                                    const double* returns, int N) {
    double terms[max_actions];
    for (int action = 0; action < N; ++action) {
        const size_t next_state = state ^ (size_t{1} << (N - 1 - action));
        terms[action] = policy[action] * returns[next_state];
    }
    return row_sum(terms, N);
}

extern "C" int policy_evaluation(int N, double gamma, double tolerance, int max_iterations,
                                 const double* fitness, const double* policy,
                                 double* values, double* returns) {
    const size_t states = size_t{1} << N;
    std::copy_n(fitness, states, returns);
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        bool converged = true;
        for (size_t state = 0; state < states; ++state) {
            const size_t start = state * N;
            // Let the compiler unroll the baseline's ten-action row.
            const double next = N == 10
                ? expected_value(policy + start, state, returns, 10)
                : expected_value(policy + start, state, returns, N);
            if (std::abs(next - values[state]) >= tolerance) {
                converged = false;
            }
            values[state] = next;
        }
        for (size_t state = 0; state < states; ++state) {
            returns[state] = fitness[state] + gamma * values[state];
        }
        if (converged) {
            return 1;
        }
    }
    return 0;
}


// Every advice decision has an independent Python-drawn flag. Consume the
// same human draw even if the learner follows the recommended action.
extern "C" void advised_steps(int n, intptr_t steps, double alpha, double gamma,
                              double tau, const double* fitness, double* q,
                              unsigned char* updated, const double* draws,
                              const unsigned char* follow, const intptr_t* advice,
                              intptr_t* position, double* trajectory,
                              double* best_trajectory, NumpyChoice numpy_choice) {
    size_t state = position[0];
    size_t best_state = position[1];
    int action = static_cast<int>(position[2]);
    auto choose = [&](size_t s) {
        const double u = *draws++;
        return *follow++ ? static_cast<int>(advice[s])
                         : select_action(q + s * n, n, tau, u, numpy_choice);
    };
    if (action < 0) action = choose(state);
    for (intptr_t t = 0; t < steps; ++t) {
        const size_t next = state ^ (size_t{1} << (n - 1 - action));
        const double reward = fitness[next];
        const int next_action = choose(next);
        const size_t index = state * n + action;
        const double next_value = q[next * n + next_action];
        q[index] = (1 - alpha) * q[index] + alpha * (reward + gamma * next_value);
        updated[index] = 1;
        state = next;
        action = next_action;
        if (reward > fitness[best_state]) best_state = state;
        trajectory[t] = reward;
        best_trajectory[t] = fitness[best_state];
    }
    position[0] = state;
    position[1] = best_state;
    position[2] = action;
}
