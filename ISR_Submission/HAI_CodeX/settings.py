"""The original baseline's experimental settings, plus the paired preview arms."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
reference = ROOT / "reference"
landscape_iteration = 40
individual_reset_num = 100
search_iteration = 100
evaluation_reset_num = 3
N = 10
K_list = [2, 4, 6, 8, 9]
learning_steps_list = [0, 100, 200, 300, 400, 500]
alpha = 0.8
gamma = 0.9
tau_learning = 1.0
tau_evaluation = 0.1
compute_accuracy = True
base_seed = 1000     # production uses None. Fix for reproducibility and pairing.
advice_rates = [0.0, 0.50, 0.25, 0.75, 1.0]
uptake_grid = [p / 100 for p in range(0,101,5)]
main_rate = 0.50
short_test = 10
measures = ["evaluation_best_fitness", "evaluation_best_rank", "evaluation_final_fitness",
            "evaluation_fitness_gain", "training_best_fitness", "training_final_fitness",
            "informed_percentage", "state_coverage", "action_coverage", "q_accuracy",
            "experienced_q_accuracy"]
trajectory_key = "evaluation_best_fitness_across_time"
archive = Path("/Volumes/T7/data/hai-1118-26/HAI_Baseline/Organic_experiential_learning_results")


def baseline_settings(seed=base_seed):
    params = ["N", "K_list", "learning_steps_list", "landscape_iteration",
              "individual_reset_num", "search_iteration", "evaluation_reset_num",
              "alpha", "gamma", "tau_learning", "tau_evaluation", "compute_accuracy"]
    return {**{name: globals()[name] for name in params}, "base_seed": seed}


def rate_name(p):
    return f"advice_{int(round(100 * p)):03d}"
