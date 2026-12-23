# Learning with AI advice

[Eight pages of figures and explanations](HAI_explained.pdf) · [Mechanism and code walkthrough](mechanism.md) · [Five original figures](HAI_figures.pdf) · [Results by uptake and K](results/uptake_comparisons.csv)

## Why can 12 updated states outperform 350?

**The test rewards the best solution found over 100 moves.** One update counts a state as covered. At 72.7% of the states covered by human-only learners, they tried only one of ten moves. The learner can strongly prefer that move even if it led downhill. At unfamiliar states all ten moves are equally likely, so the learner can still search.

![How often a learned preference is available and what it adds](figures/06_encounters_preview.png)

At 75% uptake, advised learners rarely reach a nonzero Q row early. The chance rises from 8.1% by move 10 to 49.4% by move 100. On the first such decision, 85.0% choose the best neighbor, compared with 13.2% for human-only training. Best fitness through move 100 is **0.8990 with advice in training, 0.8919 with no training and 0.8845 with human-only training**. The comparison uses 500 training moves in both trained groups.

In a [matched replay](figures/07_replay_tests.pdf) that keeps the first ten moves and uses uniform choices afterward, the final advised lead shrinks from 0.0145 to 0.0003. The [code walkthrough](mechanism.md) explains the SARSA update, shows why the group with 12 states can still explore, and tests the contributions of the learned moves and the number of informed states. The [annotated report](HAI_explained.pdf) places findings alongside all five original figures.

## What changes over time?

The answer depends on how much unaided search a learner can do. At 75% uptake, learners initially discover better solutions during training. By 500 steps the group without advice has overtaken them. In a later unaided search the advised learners lag early, then take the lead. The baseline's primary outcome, the best solution found over all 100 evaluation moves, remains higher with advice.

The table reports mean best normalized NK fitness from the first run. The difference subtracts the matching no-advice control. The final column repeats the comparison with independently generated landscapes and learners.

| Phase | Training steps | No advice | 75% uptake | Difference, seed 1000 | Difference, seed 2026 |
|---|---:|---:|---:|---:|---:|
| During training | 100 | 0.8923 | 0.9160 | +0.0237 | +0.0259 |
| During training | 500 | 0.9620 | 0.9216 | −0.0403 | −0.0401 |
| Unaided test through move 10 | 100 | 0.7405 | 0.7440 | +0.0035 | +0.0033 |
| Unaided test through move 10 | 500 | 0.7536 | 0.7446 | −0.0090 | −0.0086 |
| Unaided test through move 100 | 100 | 0.8864 | 0.8989 | +0.0125 | +0.0134 |
| Unaided test through move 100 | 500 | 0.8845 | 0.8990 | +0.0145 | +0.0147 |

### Three comparisons

1. **Assisted training and subsequent unaided search.** After 100 steps of training, 75% advice uptake gives a 0.0237 lead in best fitness. After 500 steps of training, the same group is still ahead by 0.0145 on the full unaided test. During training itself, the best-fitness lead disappears near step 166 in the first run and 170 in the repeat. At step 500 the advised group is behind in best discovery, even as its current position has higher fitness (0.8719 versus 0.5075). Reward is the fitness of each move, so doing well on current fitness and discovering the best solution are different goals.
2. **Unaided performance after 100 versus 500 training steps.** At test move 10, the difference shifts by −0.0126 (paired 95% interval −0.0135 to −0.0117). The advised group gains only 0.0005 while controls gain 0.0131. The comparison reverses because controls improve faster. At the full 100-move endpoint the difference remains positive. Move 10 is an exploratory reading of a recorded trajectory. The same reversal appears from moves 5 through 21 in both runs, with pointwise 95% intervals excluding zero at both training budgets. Every evaluation ran to 100.
3. **Early versus late in the same unaided test.** Following 500 training steps, learners with 75% uptake initially trail. They pull ahead at move 24 in both runs. At 100 moves, 13.9% of their test searches found the global optimum, compared with 8.2% of control searches. Crossing times are descriptive first changes of sign in the mean curves.

### How general is the pattern?

At all 20 positive uptake rates and all five positive training budgets, the pooled mean best fitness over the full 100-move test exceeded the matched control in both runs. At 50% uptake the group also led on best training fitness at steps 100 and 500. At 75% the move-10 reversal holds separately at K = 2, 4, 6, 8 and 9 in both runs. For each tested uptake from 65% through 85%, both the training comparison and the move-10 comparison go from positive to negative, with pointwise intervals excluding zero in each run. These are tested values on a five-percentage-point grid. Neighboring values do not establish precise thresholds.

A useful diagnostic is the breadth of experience. With 75% uptake the average learner updates 11.1 distinct states after 100 training steps and 12.2 after 500. Controls reach 83.3 and 350.1 respectively. Learning from every move can still mean revisiting the same few states. In the subsequent 100-move test, advised learners visit 63.5 distinct states on average and controls visit 56.2. These measures describe search behavior. They do not identify a causal pathway from coverage to performance.

## What the simulation represents

- The supplied [baseline](reference/HAI_Baseline/Organic_experiential_learning.py) has no AI. The added adviser knows the true immediate fitness of all ten one-bit neighbors. With probability *p* the learner follows the best one, otherwise the original human softmax chooses. The first maximizing action breaks any tie. The learner always moves, including downhill, and receives only the chosen move's feedback. Each executed move costs one step. Adviser computation has no additional time cost.
- The learner updates Q on **every** training move, including recommended moves. SARSA uses the actual selected successor action before updating and carries it across checkpoints. Recommendations never directly rewrite Q. Evaluation uses the human policy alone with frozen Q and resets the state on the same landscape. This tests search after training. There is no time delay, forgetting, change of task or empirical measurement of human behavior.
- Both seeds use N = 10, K = 2, 4, 6, 8, 9, 40 landscapes per K and 100 learners per landscape. Each learner trains continuously for 0, 100, 200, 300, 400 and 500 cumulative steps with three matched 100-move tests per checkpoint. The original learning rate is 0.8, discount 0.9, training temperature 1.0 and test temperature 0.1. Exact Q accuracy stays enabled. As in the baseline, Q accuracy evaluates the learner's own softmax at the learning temperature. For advised learners this is an unaided reference policy. Experienced Q accuracy is undefined before any updates.
- I replaced the original unseeded setting with seeds 1000 and 2026. Each seed uses paired landscapes, learner starts, training draws, test starts and test draws across rates. A separate random stream controls advice uptake. A human action draw is consumed even when the recommendation is used. This keeps later trials aligned. The worker pool is sized for local execution. No source or result under the original repository or archive was edited.
- Each point averages learners and repeated tests within a landscape, then landscapes within K, and finally the five K means equally. The intervals use paired landscape differences. Each K uses a t interval over 40 landscapes. The pooled standard error combines the five independent stratum variances, using Welch–Satterthwaite degrees of freedom. These are pointwise Monte Carlo intervals, with no adjustment for scanning multiple rates or times. The two runs are reported separately.
- The initial sensitivity checks used 25%, 75% and 100% alongside 50% and 0%. I filled in the other 5% increments to assess how the pattern changes. The 75% case illustrates a reversal found in these comparisons. The results do not establish that actual AI tools diminish long-run human skills.

## Files and reproduction

- [Mechanism results](results/diagnostics/) include first encounters, identical-state comparisons and separate tests of the learned policies. Run `bash explain.sh --figures-only` for the two new figures and annotated PDF, or `bash explain.sh` to replay and validate the diagnostics against the saved grid. See [requirements](mechanism.md#evidence-and-reproduction).

- [Figures 1–5](figures/) are available as 300 dpi PNGs and vector PDFs. Figures 1–4 use seed 1000. Figure 5 overlays seed 2026. The [uptake comparisons](results/uptake_comparisons.csv) include both seeds, pooled and by K. The [crossing table](results/sustained_sign.csv) reports the first step of a sustained terminal sign, with zero denoting no difference for the control.
- The [first run](results/seed_1000/) and [repeat](results/seed_2026/) contain summary CSVs, training and evaluation paths, per-landscape arrays and the original evaluator's 73 pickle files per rate. In each rate folder, settings.json identifies the advice rule and observed uptake. For example, advice_075 means 75% uptake. Point the original evaluator at that folder's Organic_experiential_learning_results directory to view one condition.
- [Original Python comparison](results/archive_comparison.csv) uses the earlier unseeded results in the notebook's T7 location. That independent run yields best test fitness of 0.8863 at zero learning and 0.8793 at 500 steps. The two new controls show the same direction. All AI comparisons use the matching control from the same seed.
- [Full control check](results/full_validation.txt) compares all 20,000 learners with the unmodified Python worker for seed 1000. [Advice checks](results/advice_grid_validation.txt) compare a smaller sample at each rate with an independent Python action rule. The [C++ extension](advice.cpp) reuses the hybrid softmax. Python controls all random draws, sampling, aggregation and output.
- From this directory, run `bash reproduce.sh --figures-only` to regenerate the figures and summary tables from the saved data. Run `bash reproduce.sh` for both full grids and verification. To run only the five initial conditions, use `bash build.sh && python preview.py`. These commands refresh files in this preview directory. They need Python with NumPy, SciPy and Matplotlib. A fresh simulation also needs a C++17 compiler. The archive comparison refreshes only when the original T7 folder is mounted.
