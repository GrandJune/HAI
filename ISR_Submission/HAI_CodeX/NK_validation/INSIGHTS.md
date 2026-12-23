# Does performance decline as NK complexity rises?

[Executed evaluator](Evaluator_NK_Validation.ipynb) · [Simulation](HAI_NK_validation.py) · [Search rules](Benchmark.py) · [Estimates by K](results/Performance_by_K.csv) · [Changes across K](results/K_contrasts.csv)

**Yes, on average, for the original 100-move test after 500 unaided training moves. The decline is much smaller than under hill climbing.** The NK landscape develops more local peaks as K increases. A learner that can leave a peak and remember its best discovery benefits particularly from that freedom on rugged landscapes.

I would keep best fitness as the primary measure if the organization can retain and implement a previous discovery. I would also report how often it reaches the global optimum and how well an untrained search does. The model supports a claim about discovery under a deadline. Claims about human learning need the additional benchmark.

## 1. Hold the outcome fixed and change the search rule

![Best performance and value of continuing after a local peak](figures/Performance_across_K.png)

All entries below use the same normalized best fitness, including the evaluation start. Hill climbing proposes one uniformly random flip per opportunity, staying put if the proposal fails to improve fitness. Both hill climbing and the original Q search receive 100 test opportunities. The Q learner also has 500 prior training moves. The pairs of columns show the two original seeds pooled and a larger independent check. Each row uses matched test starts and random draws within a landscape.

| Search rule | Original K = 2 | Original K = 9 | Repeat K = 2 | Repeat K = 9 | Change in repeat |
|---|---:|---:|---:|---:|---:|
| **Original Q learner** | **0.8908** | **0.8809** | **0.8901** | **0.8759** | **−0.0143** |
| Random one-bit hill climbing | 0.9163 | 0.7896 | 0.9175 | 0.7835 | −0.1340 |
| Same Q path, stop at first peak | 0.8777 | 0.7757 | 0.8763 | 0.7697 | −0.1067 |
| Same Q policy, accept only improvements | 0.8608 | 0.7757 | 0.8627 | 0.7699 | −0.0929 |
| Untrained one-bit random walk | 0.8914 | 0.8942 | 0.8895 | 0.8882 | −0.0013 |

The original Q learner's K = 9 minus K = 2 difference is −0.0100 with a pointwise 95% Monte Carlo interval of [−0.0180, −0.0019]. The independent check gives −0.0143 [−0.0182, −0.0103]. Differences use unrounded means.

**How strong is the evidence for a downward trend?** Across the original K values of 2, 4, 6, 8 and 9, the independent means are 0.8901, 0.8805, 0.8767, 0.8761 and 0.8759. The estimated slope is −0.00189 per unit of K [−0.00238, −0.00140]. Most of the decrease comes early. The means for the two original seeds fluctuate, and the independent intervals for each adjacent change above K = 4 include zero. The evidence supports an overall decline. It leaves the direction of small differences between neighboring K values uncertain.

### Why stopping matters

The [learner](Individual.py) samples a one-bit action from the current Q row and executes it even when fitness falls. It stores the best solution separately. In the first-peak replay, the learner keeps everything found up to the first state with no better neighbor, or up to move 100 if it never reaches a peak. This replay requires an external check of all ten neighbors. It measures what the original paths gain by continuing.

- At **K = 2**, 46.1% of tests reached a local peak and 15.0% of all tests set a new record after that encounter. Continuing raised mean best fitness by **0.0138**.
- At **K = 9**, 98.6% reached a local peak and 78.1% of all tests set a new record afterward. Continuing raised mean best fitness by **0.1062**.

The additional gain at high K is 0.0924 [0.0908, 0.0940] in the repeat. This accounts for the difference between the first-peak and full-path declines. It does not by itself explain every difference between Q search and conventional hill climbing, which also changes the proposal and acceptance rules.

## 2. Check the landscape independently of the learner

![Local peak counts, neighbor correlation and the basin of the global optimum](figures/Landscape_checks.png)

The conventional predictions concern the landscape and the type of search. [Csaszar (2018)](https://www-felipe.csaszar.info/research/2018-jod-note-nk-landscapes/nk-note.pdf#page=8) explains the relationship between K, neighboring fitness and local peaks. [Nowak and Krug (2015)](https://arxiv.org/abs/1503.07796) study how the rule for an uphill walk affects its length and endpoint.

We enumerated all 1,024 states and all one-bit links on each landscape. We also ran steepest ascent from every state, choosing the best improving neighbor until reaching a peak. This exhaustive diagnostic is separate from the 100-proposal hill climber above.

| Conventional check, independent run | K = 0 | K = 2 | K = 9 |
|---|---:|---:|---:|
| Mean number of local peaks | 1.00 | 7.54 | 92.82 |
| Within-landscape correlation between neighbors | 0.800 | 0.655 | −0.0005 |
| Starts reaching the global peak by steepest ascent | 100% | 36.39% | 2.43% |
| Mean improving moves to a peak by steepest ascent | 5.00 | 3.60 | 1.47 |

At K = 9, symmetry gives an expected 1,024 / 11 = 93.09 local peaks. The observed 95% interval is [92.21, 93.43]. At K = 0 all starts under steepest ascent reached the one optimum. Both limiting cases support the landscape implementation. [Landscape data](results/Landscape_by_K.csv)

**The K = 0 case also exposes a behavioral limitation.** In the 100-opportunity test, random-proposal hill climbing found the sole optimum in 99.99% of cases. The human-only Q learner found it in 10.20%. Its SARSA update applies to one state and one action. Learning that a bit flip helps in one state leaves the corresponding action in another row untouched. Hill climbing observes the candidate fitness and can stay put. If the proposed workers can recognize and reuse independent components, tabular learning may understate their ability. This is a useful boundary on the theory.

## 3. Check what performance means

![Four outcomes for the same Q search](figures/Measures_of_performance.png)

| Original Q learner, independent run | K = 2 | K = 9 |
|---|---:|---:|
| Best fitness by test move 10 | 0.7358 | 0.7563 |
| Best fitness by test move 100 | 0.8901 | 0.8759 |
| Current fitness at move 100 | 0.6097 | 0.5691 |
| Global optimum found by move 100 | 9.54% | 7.35% |
| Mean best rank, 1 is best | 20.20 | 16.81 |
| Raw fitness of best discovery | 0.6912 | 0.7133 |
| Raw shortfall from the global maximum | 0.0544 | 0.0712 |

A short deadline reverses the K comparison. Even an untrained walker benefits early on rugged landscapes. Nearby solutions have less similar payoffs, which could make early samples more varied. The tests do not isolate that explanation.

The mean of the landscape maxima on the raw scale rises from 0.7456 to 0.7845. Raw discoveries improve, yet they fall farther behind the attainable maximum. Rescoring the same paths helps explain why normalized performance and raw output can move differently. Training still uses the original MaxMin rewards. [Deadlines](results/Deadlines_by_K.csv) · [Training outcomes](results/Training_by_K.csv)

## 4. Separate the contribution of learning from continued exploration

![Learned versus untrained search and the effect of advice](figures/Learning_and_advice.png)

At K = 9, an untrained one-bit walk found **0.8882** on average, ahead of the trained human-only learner at **0.8759**. It visited about 85 distinct states versus 58. The trained learner led at move 10, but the untrained walk overtook it before move 100. The Q learner’s large lead over hill climbing at high K is therefore insufficient evidence that the Q-table itself improved discovery.

This also matters for interpreting AI. After 500 moves, the advantage of 25% training uptake over human-only learning fell from +0.0626 at K = 2 to +0.0077 at K = 9. At K = 9 both 25% and 75% uptake beat human-only training, while both fell below the untrained walk on the full-test score. These two rates illustrate prior conditions. They do not establish the best rate at each K. [Paired estimates](results/Paired_comparisons.csv)

**Recommended reporting.** Retain the original Q model for the main learning question. Show a strict hill climber to establish the conventional benchmark, and an untrained walk to establish the added value of learning. If an organization must use its final position, report current fitness. If it can retrieve earlier discoveries, report best fitness. Choose the outcome from that assumption before evaluating hypotheses.

## Reproduce the analysis

The executed notebook reads local files. Run the following commands from this folder using Python 3.12 and [these packages](requirements.txt). The simulation requires a C++17 compiler.

```bash
bash build.sh
python Check_NK.py
python HAI_NK_validation.py --smoke-test
python HAI_NK_validation.py
python HAI_NK_validation.py --replication
```

The default rerun uses seeds 1000 and 2026 with 40 landscapes each per K. The independent run uses seed 314159 with 400 per K. Every seed includes K = 0 through 9, 100 learners per landscape, three matched restarts per learner, and frozen unaided tests. The original five K values are preserved in each data file. The total is 4,800 landscapes. Within a landscape the tests share starts and underlying random draws. Different K values use independent landscapes. The evaluator averages within landscapes first and uses pointwise intervals across landscapes. The two batches remain separate.

To protect the saved batch, append `--output runs/new_batch` to both full commands and set `input_dir` in the evaluator. If a separate Slurm job produces the independent run, set `replication_dir` to that output. Smoke tests use a separate directory. Re-execute the evaluator to regenerate the figures and CSV files.

The compressed arrays store landscape summaries indexed by K and landscape, with method and measure axes named inside the files. In the CSVs, `pooled_80` combines the two original seeds and `repeat_400` is the independent sample. The first-peak row records best fitness over the truncated path. The hill-climbing and strict-acceptance rows count each rejected proposal toward the deadline. [Verification record](results/Validation_checks.txt)
