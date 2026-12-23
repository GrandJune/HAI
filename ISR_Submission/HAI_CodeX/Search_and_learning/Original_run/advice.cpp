// Reuse the hybrid's original softmax sampling, including its NumPy fallback.
#include "reference/HAI_Baseline_C/Individual.cpp"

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
