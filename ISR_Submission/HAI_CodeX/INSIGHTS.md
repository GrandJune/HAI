# Learning with AI advice

[Annotated figures](HAI_explained.pdf) · [Code walkthrough](mechanism.md) · [Full results and design](README.md) · [Original figures](HAI_figures.pdf)

**Advice can give learners an early lead during training and leave them behind later. The length of the unaided test changes the conclusion.** In the 75% uptake condition, a learner follows the one-bit move with the highest immediate fitness with probability 0.75 during training. Otherwise the learner chooses a move using its own policy. Learners update Q after every training move. Both groups complete each test without advice or further learning.

## Three comparisons

| Mean best fitness | Human-only | 75% advice uptake | Gap | Gap in repeat |
|---|---:|---:|---:|---:|
| During training, step 100 | 0.8923 | 0.9160 | +0.0237 | +0.0259 |
| During training, step 500 | 0.9620 | 0.9216 | −0.0403 | −0.0401 |
| Test move 10 after 100 training steps | 0.7405 | 0.7440 | +0.0035 | +0.0033 |
| Test move 10 after 500 training steps | 0.7536 | 0.7446 | −0.0090 | −0.0086 |
| Test move 100 after 100 training steps | 0.8864 | 0.8989 | +0.0125 | +0.0134 |
| Test move 100 after 500 training steps | 0.8845 | 0.8990 | +0.0145 | +0.0147 |

The first run uses seed 1000 and the repeat uses seed 2026. Each gap subtracts the matched human-only mean before rounding. The original evaluation lasts 100 moves. Move 10 is an exploratory reading of the recorded trajectory.

- **During training**, the 75% group falls behind in best discovery near step 166 in the first run and step 170 in the repeat. Its current fitness remains high because learners often return to good states.
- **As training increases**, human-only learners make larger gains in the first ten moves of the unaided test. Their mean improves by 0.0131, compared with 0.0005 for the group trained with advice.
- **Within a single test after 500 training steps**, the advised group's mean pulls ahead at move 24 in both runs. The advised group finishes ahead after 100 moves. The experiment has no time delay, forgetting or task change, so these results do not establish a decline in long-term retention.

## Why can 12 states outperform 350?

![When learned preferences become available and how useful they are](figures/06_encounters_preview.png)

One update counts a state as covered. At 72.7% of the states covered by human-only learners, they had tried just one of the ten moves. The reward equals the destination's fitness, so even a downhill move can receive positive feedback and become strongly preferred at the low test temperature.

Heavy advice concentrates training on a few states. The advised learners still explore freely at an unfamiliar state because all ten actions have equal probability there. The share of advised tests that encounter a nonzero Q row rises from 8.1% by move 10 to 49.4% by move 100. At the first encounter, advised learners choose the best immediate neighbor 85.0% of the time, versus 13.2% for human-only learners. At states where both learners have nonzero Q rows, the probabilities remain far apart at 82.5% versus 13.6%.

Untrained search reaches 0.8919. The advised group finishes 0.0071 above that benchmark, while the human-only group finishes 0.0074 below it. When a separate replay keeps the first ten moves and uses uniform choices thereafter, the final group gap shrinks from 0.0145 to 0.0003. See the [matched tests](figures/07_replay_tests.pdf) and [paired estimates](results/diagnostics/paired_effects.csv).

**Less coverage does not always help.** The highest mean full-test score after 500 training steps occurs at 20% uptake in both runs, closely followed by 25%. The 75% case illustrates a reversal in the short test. It is not an estimate of the optimal amount of advice.

## Using the saved project

Open [HAI_explained.pdf](HAI_explained.pdf) for findings beside all seven plots. The [pooled and K-specific comparisons](results/uptake_comparisons.csv) and [diagnostic data](results/diagnostics/) are ready to use. Each seed folder also contains the original evaluator's 73 files for each advice rate. The two grids use 40 landscapes for each of five K values, 100 learners per landscape and three matched evaluation starts per learner.

Run the following commands from this folder. They write only within the project results and figures directories and refresh the associated reports and local build. Keep a copy before trying different parameters.

| Goal | Command |
|---|---|
| Verify the saved grid against the saved Python control | `python verify.py` |
| Regenerate all plots, tables and both reports from saved data | `bash reproduce.sh --figures-only && bash explain.sh --figures-only` |
| Build the C++ library and check against Python on a small sample | `bash build.sh && python reference/HAI_Baseline_C/validate.py` |
| Recompute just the 0% and 75% conditions for seed 1000 | `bash build.sh && python preview.py --seed 1000 --rates 0 0.75 --retain-control` |
| Rerun both full grids, the Python check, diagnostics and reports | `bash reproduce.sh && bash explain.sh` |

The [Python driver](preview.py) controls the random draws and aggregation. The [C++ extension](advice.cpp) and [hybrid source](reference/HAI_Baseline_C/) accelerate the inner loops. The [original Python source](reference/HAI_Baseline/) is bundled for validation. [Settings](settings.py) define the design. The annotated report describes this saved experiment, with numerical checks for these seeds. If you change parameters, revisit the written interpretations.

Use Python 3.12 with the [tested packages](requirements.txt) and a C++17 compiler for simulations. Rebuild the local library with `bash build.sh` on another machine. A separate PDF interpreter can be selected with `PDF_PYTHON`. The T7 drive is optional. Only the historical [unseeded comparison](results/archive_comparison.csv) reads that archive when mounted. All current simulation results and figures can be reproduced without it.
