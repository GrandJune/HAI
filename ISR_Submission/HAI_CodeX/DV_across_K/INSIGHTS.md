# What should count as better independent search?

[14-page comparison](figures/DV_across_K.pdf) · [All 20 outcomes on one page](figures/DV_comparison.png) · [Editable evaluator](Evaluator_DV_across_K.ipynb) · [Definitions](results/Measure_definitions.csv) · [Data at every K](results/DV_by_K.csv)

**Use mean fitness during the 100 unaided test moves if the question is how well a learner performs when working independently.** Each move produces the reward the learner encounters in the model. Every extra 100 moves of unaided practice raised that mean at every K. The value of 500 moves of practice fell from +0.1127 at K = 0 to +0.0577 at K = 9.

**Use average percentile as the companion measure for comparing complexity.** It asks how well the learner does relative to the solutions available on that landscape. An untrained learner has an expected percentile of 50 at every K. Both samples show progressively lower percentiles with higher K at every positive unaided training duration.

For a one-off innovation that the organization can save and implement, **best fitness by the delivery deadline** remains the appropriate outcome. It answers a different research question. A learner can earn more on a typical move while reducing the chance of finding an exceptional solution over a long search.

## 1. What changes with practice?

![Four measures across K at six unaided practice durations](figures/Practice_by_duration.png)

The curves use the same learning rule and matched test starts. The numbers in each row are means after 500 moves of unaided training. The last column counts how often performance improved when practice increased by 100 moves. There are five increases at each of ten values of K, giving 50 comparisons. They share data.

| Score during the independent test | K = 0 | K = 2 | K = 9 | Improvements out of 50 |
|---|---:|---:|---:|---:|
| Mean fitness | 0.6132 | 0.5910 | 0.5573 | 50 |
| Mean percentile | 66.82 | 65.04 | 60.16 | 50 |
| Best fitness by move 10 | 0.7365 | 0.7358 | 0.7563 | 50 |
| Best fitness by move 100 | 0.9073 | 0.8901 | 0.8759 | 21 |

[Practice increments](results/Incremental_practice.csv) · [Changes across K](results/Changes_across_K.csv) · [Paired effects](figures/Paired_effects.png)

**Two separate tests matter.** Compare training durations *at the same K* to assess learning. Compare K values *at the same duration* to assess complexity. A falling curve by itself establishes little about the benefit of training.

- **Mean fitness.** After 500 moves it fell by 0.0337 from K = 2 to K = 9, with a 95% interval of [−0.0390, −0.0284]. The point estimates decline at all nine transitions, though four adjacent intervals include zero. At K = 9, the trained learner still earned 0.0577 more per move than an untrained learner [0.0570, 0.0584].
- **Average percentile.** For each destination, count what fraction of the other 1,023 configurations it beats. Average this fraction over all 100 moves and multiply by 100. In the larger sample, the 45 adjacent K differences for five trained groups were all negative, with all 45 pointwise intervals below zero. In the two original seeds pooled, all 45 estimates were negative and 42 intervals excluded zero. This gives a stable comparison across K, at the cost of ignoring the size of payoff gaps.
- **Early discovery.** Best fitness by move 10 increased from K = 2 to K = 9. Even the untrained walk rose from 0.7122 to 0.7465. The advantage of 500 practice moves over no practice actually shrank from +0.0235 to +0.0098. The untrained comparison changes how we interpret the upward curve.
- **Eventual discovery.** For best fitness by move 100, the practice advantage was positive at K = 0 and 1, close to zero at K = 2, and negative at K = 3 through 9 in the larger sample. At K = 9, the untrained walk visited 84.8 distinct states and found 0.8882. The 500-move learner visited 57.6 and found 0.8759. The difference was −0.0123 [−0.0130, −0.0117].

**Why the scores can diverge.** The learner must flip one bit on every test move, including at a local peak. With an untouched Q row, all ten moves are equally likely. On learned rows the low test temperature favors actions with higher estimated return. Reusing productive routes can raise the average reward while reducing the number of distinct solutions sampled. The best solution is tracked separately. Its quality depends on the whole set of discoveries. The visit counts support this explanation but do not isolate the causal contribution of revisiting.

## 2. Does frequent advice help once AI is removed?

![Advice versus no advice after short and long training](figures/AI_and_reward_timing.png)

Keep two clocks separate. **Training duration** determines how much experience the learner has. **The independent test** always lasts 100 moves. A score can emphasize the beginning, end or whole of that test. Advice probabilities refer only to training. These are comparisons across separately evaluated checkpoints, with no forgetting or time delay.

At K = 2 the table reports the previously advised group minus the unaided training group. Both groups receive equal training time and face the same independent test.

| Outcome | 75% advice after 100 training moves | 75% advice after 500 training moves |
|---|---:|---:|
| Mean reward on test moves 1–10 | +0.0035 | −0.0293 |
| Mean reward on moves 11–100 | +0.0878 | +0.0264 |
| Discounted mean with a factor of 0.90 | +0.0108 | −0.0270 |
| Equal-weight mean over all 100 moves | +0.0794 | +0.0208 |
| Best solution by test move 10 | +0.0028 | −0.0159 |
| Best solution by test move 100 | +0.0276 | +0.0235 |

The same direction holds at **every K** for all six comparisons in the larger sample. The two parts of the test explain the apparent contradiction. At K = 2 after 500 training moves, weighting the early gap by 10% and the later gap by 90% gives +0.0208. Discounting the individual rewards by 0.90 gives the first ten moves 65.13% of the weight, and the score becomes negative.

**The reversal is relative.** At K = 2 the advised group's discounted score rose slightly from 0.5222 to 0.5227 as training increased from 100 to 500 moves. The unaided group rose from 0.5114 to 0.5498. The change in the advice advantage was −0.0378 [−0.0385, −0.0372]. Unaided learners caught up and passed the frequent-advice group on early performance. The simulation gives no evidence of absolute deterioration on this score.

**Uptake matters.** At both 100 and 500 training moves, 25% uptake outperformed 75% on mean fitness, discounted mean and both discovery deadlines at every K. At K = 2 after 500 moves, mean fitness was 0.5910 without advice, 0.8080 at 25%, and 0.6118 at 75%. These three rates do not locate an optimum.

**What the Q-table adds.** At K = 2 after 500 training moves, the 75% group had updated 10.8 of 1,024 states on average, compared with 349.7 without advice. Even so, the 75% group made 26.8% of test decisions from those familiar states, much more than their 1.06% share of the landscape. Repeated visits count. The advised group chose the best immediate neighbor on 33.4% of test moves, compared with 14.1% without advice. Training with 25% uptake produced 229.1 updated states and 88.0% of decisions from familiar states. A count of updated rows alone misses how often they are used and which actions they favor.

[Time sensitivity](figures/Time_sensitivity.png) · [Time differences](results/Time_weight_differences.csv) · [Knowledge and search behavior](figures/07_Search_and_coverage.png)

The training discount factor stays at 0.90. Test weighting is a separate modeling choice. At 500 training moves, the 75% advice effect is negative at every K with factors of 0.80, 0.90 and 0.95. With 0.97 it changes sign across K. With equal weights it is positive throughout. A short deadline or real cost of waiting would justify emphasizing early results. The training discount factor alone does not establish that cost.

## 3. Which measure fits the research question?

| Question | Candidate dependent variables | Assumption or limitation |
|---|---|---|
| [What does the learner earn while working?](figures/01_Independent_performance.png) | Mean fitness, final fitness, mean over the last ten moves, discounted mean | A final-position measure counts one forced flip. The mean values the full sequence. |
| [What solution can be delivered?](figures/02_Best_discovery.png) | Best by 10, best by 100, average running best, best minus start | Learners can recover a previous solution. Average running best corresponds to a deadline drawn uniformly from moves 1–100. Matched starts give the same treatment differences for gain and best by 100. |
| [How often does search succeed?](figures/03_Reaching_targets.png) | Reach the optimum, reach the top ten states, reach normalized fitness 0.90 | Top ten fixes the number of acceptable solutions. A 0.90 threshold admits a varying number. The threshold is illustrative. |
| [How long does success take?](figures/04_Time_to_target.png) | Capped time to each of those three targets | A successful start takes zero moves. Failures and first successes at move 100 both count as 100. Report success rates alongside these times. |
| [Does payoff scaling matter?](figures/05_Raw_payoffs.png) | Raw mean, raw final, raw best, gap from raw best to the attainable maximum | The same paths are rescored. Rewards during training remain MaxMin normalized. |
| [How good are solutions relative to alternatives?](figures/06_Rank_and_choices.png) | Average percentile, rank of the best discovery | Ranking removes payoff distances. Lower best rank is better. |

**The reporting scale can even change the sign of an advice effect.** At K = 2 after 500 training moves, 75% uptake earned 0.0208 more normalized fitness per move than unaided training, yet its average position was 2.41 percentile points lower. At K = 9 both differences were positive. Converting each move to a percentile changes the value assigned to unusually high or low payoffs. It is a useful robustness check when relative standing is the construct.

The seven diagnostics are the share of best-neighbor choices, distinct states tested, decisions at learned states, training state coverage, state–action coverage, full-table Q accuracy and accuracy on updated pairs. Best and current fitness during training capture immediate performance. [Training and Q accuracy](figures/08_Training_and_accuracy.png) compares those scores. Accuracy uses the value of each learner's own unaided policy at training temperature 1. Conditional accuracy uses a different support for each group and is undefined for an untrained learner. It cannot establish that one group has better knowledge of all states.

**Reporting recommendation.** State whether the organization values ongoing production, early independence or a recoverable breakthrough. For ongoing performance report mean test fitness and its paired gain over untrained search, with average percentile as a scale check. For delivery report best fitness at a prespecified deadline. Keep best by 10 and by 100 together when time pressure is a theoretical condition. This exercise compared many outcomes on existing draws. Treat the patterns as exploratory and fix the main outcome and horizon before a fresh confirmatory run.

## 4. Design, data and checks

- Ten binary decisions, K from 0 to 9, one-bit moves, MaxMin rewards, SARSA learning rate 0.8 and discount 0.9. Softmax temperatures are 1 during training and 0.1 during evaluation. Advice selects the neighbor with the highest immediate fitness. Every training move updates Q, including advised moves.
- There is one untrained condition and fifteen trained conditions. Practice runs for 100, 200, 300, 400 or 500 moves with zero, 25% or 75% uptake. Each evaluation resets the starting position on the **same landscape** and freezes the Q-table. This tests reuse at new starting positions. Transfer to a new landscape and delayed retention remain open questions.
- Main figures use 400 landscapes per K from seed 314159. [Original draws](figures/Original_seeds_overview.png) pool seeds 1000 and 2026 with 40 each per K. These reproduce the corresponding draws of the existing NK study. The two samples stay separate. Each landscape contains 100 learners and three matched test starts per learner. The total is 4,800 landscapes and 23,040,000 condition-specific tests. The learners and restarts on a landscape are averaged before estimating uncertainty.
- Intervals are pointwise 95% Monte Carlo intervals. [Within-K comparisons](results/Paired_differences.csv) use paired landscape differences. [Across-K contrasts](results/Changes_across_K.csv) compare independent landscapes. [Changes in treatment differences](results/Change_in_differences_across_K.csv) first pair within K. The comparisons share data and have no multiple-testing adjustment.
- [One-page data](results/DV_comparison.csv) use percent and percentile units, including percentage points for rate differences. The full estimates in [DV_by_K.csv](results/DV_by_K.csv) use fractions. [Direction counts](results/Direction_counts.csv) and [time weights](results/Time_weights_by_K.csv) are supplementary. The compressed files preserve landscape-level scores and mean fitness at every test move for the seven main conditions. Individual paths are scored before averaging.
- [Verification](results/Validation_checks.txt) covers scalar Python scores, the original unaided implementation and common cells of the previous archives. The untrained policy also has an analytic first-hit check. Its expected chance of reaching the optimum by move 100 is 8.285% including the starting position, at every K. Its expected number of distinct states is 84.84.

## 5. Reproduce or change a figure

Open the [executed notebook](Evaluator_DV_across_K.ipynb) to work with the saved data. Run it from this folder. Choose the outcome and conditions in the last cell to draw one figure. The evaluator writes the PDF, individual PNGs and CSVs.

For a fresh simulation use Python 3.12, [these packages](requirements.txt) and a C++17 compiler. [The runner](HAI_DV_across_K.py) imports the local model classes. [Measures.py](Measures.py) scores search paths. Run the following commands in this folder.

```bash
bash build.sh
python -B HAI_DV_across_K.py --all --smoke-test
python -B Check_DV.py
python -B HAI_DV_across_K.py --all --output runs/new_batch
```

Set `input_dir = Path('runs/new_batch')` in the notebook to read that run. Point `output_dir` and `figure_dir` to new folders to keep the initial tables and figures. Without `--all`, the runner defaults to the two earlier seeds. The optional `--replication` flag runs only the larger sample.

The optional audit commands `python -B Check_baseline.py` and `python -B Check_DV.py --reference-root .. --archive-only` expect the existing sibling projects. The simulation and the notebook can run independently of those archives.
