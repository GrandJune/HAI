# Learning with AI advice

Each question has an independent folder. Open its findings for an interpretation or the executed evaluator for the figures, data and calculations. The local runners and model classes can be copied or modified one experiment at a time.

| Experiment | What varies? | Where to start |
|---|---|---|
| 0. [NK validation](NK_validation/) | Does search performance decline as K rises? Compare conventional hill climbing, Q search, and the same Q path stopped at its first local peak. | [Findings](NK_validation/INSIGHTS.md) · [Evaluator](NK_validation/Evaluator_NK_Validation.ipynb) · [Runner](NK_validation/HAI_NK_validation.py) |
| 1. [Search and learning](Search_and_learning/) | How often a learner takes advice. Compare current fitness, best discovery, Q-table coverage and two accuracy measures. | [Findings](Search_and_learning/INSIGHTS.md) · [Evaluator](Search_and_learning/Evaluator_Search_And_Learning.ipynb) · [Runner](Search_and_learning/HAI_search_and_learning.py) |
| 2. [Prior knowledge](Prior_knowledge/) | Unaided practice before the learner starts using AI. Keep the next 100 training moves and the test fixed. | [Findings](Prior_knowledge/INSIGHTS.md) · [Evaluator](Prior_knowledge/Evaluator_Prior_Knowledge.ipynb) · [Runner](Prior_knowledge/HAI_prior_knowledge.py) |
| 3. [Training and search budgets](Training_and_search_budgets/) | Time available for training and the deadline for subsequent unaided search. Compare mean best fitness and the probability of finding the global optimum. | [Findings](Training_and_search_budgets/INSIGHTS.md) · [Evaluator](Training_and_search_budgets/Evaluator_Training_And_Search_Budgets.ipynb) · [Runner](Training_and_search_budgets/HAI_training_and_search_budgets.py) |

## Which comparison answers which question?

- **Does the model recover familiar NK results?** Start with [NK validation](NK_validation/INSIGHTS.md). Local peaks multiply as K rises. Best fitness declines less for the Q learner because it can continue after reaching a peak.
- **What does the learner retain?** The first experiment separates a good current solution from a broad or accurate Q-table.
- **Should a more experienced learner take less advice?** The second experiment keeps the original comparison of 100 versus 500 total training moves and adds a controlled comparison of 0 to 500 earlier unaided moves. This separates experience at entry from the duration of AI use.
- **What can the learner deliver by a deadline?** The third experiment reads an identical search path at different stopping times. Training and delivery time are separate constraints. A firm's actual survival threshold would require a further assumption.

## When does the early lead reverse?

At each tested uptake rate from **65% through 85%**, the advantage over human-only training at 100 moves becomes a disadvantage at 500 moves for both best discovery in training and best discovery by move 10 of a new unaided search. Allowing 100 unaided moves changes the conclusion. The trained group leads at both training budgets. The evaluators show the paired estimates for both seeds.

## Working in one folder

Use the local Python 3.12 environment and that folder’s `requirements.txt`. The saved notebooks read their local `results/` directly. Figures are under `figures/`. To rerun a model, open its folder, run `bash build.sh` with a C++17 compiler, then invoke its `HAI_*.py` runner. Each folder also has its own optional Slurm launcher. No code imports another experiment.

| Command option | Effect |
|---|---|
| `--smoke-test` | Runs a small check under `results/smoke/`, separate from the full data. |
| `--output runs/new_batch` | Saves the simulation to a separate location. Set `input_dir` in the evaluator to read that batch. |
| No arguments | Regenerates both seeds in `results/` using the full design. Re-execute the notebook to refresh its tables and figures. |
| `--replication` in NK_validation | Runs a separate check with seed 314159 and 400 landscapes per K. Run this as well as the default batch when rebuilding the full validation notebook. |
| `--historical` in Prior_knowledge | Repeats the original continuous-training comparison. The default tests prior unaided practice. |

The studies share the original ten-bit landscapes, SARSA parameters, and paired seeds 1000 and 2026. Each original seed uses 40 landscapes per K, 100 learners per landscape and three tests per learner. The first and third studies use the **same** underlying training design. They address different questions using the same draws.

## Original study

[Original annotated report](Search_and_learning/Original_run/HAI_explained.pdf) · [Original figures](Search_and_learning/Original_run/HAI_figures.pdf) · [Original code and results](Search_and_learning/Original_run/README.md)

The original integrated project is preserved under `Search_and_learning/Original_run/` for reproducibility. It contains the earlier Python and C++ implementations, the 42 condition folders, the original evaluator-format pickles, diagnostic replays and unmodified combined reports. Its reports predate the controlled prior-practice test. For the latest findings, use the experiment folders above.
