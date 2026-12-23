# Search performance and learning

[Open the executed evaluator](Evaluator_Search_And_Learning.ipynb) · [Simulation](HAI_search_and_learning.py) · [All comparisons](results/Search_learning_summary.csv)

## Question

When AI helps a learner solve the current problem, what does the learner retain for future decisions? This experiment measures the quality of the current solution, the best solution encountered, and the breadth and accuracy of learned state-action values separately.

Each training move updates one state-action pair. The advice probability ranges from 0% to 100% in five-point increments. When advice is taken the learner flips the bit giving the highest immediate fitness among ten neighbors. Otherwise the learner uses its own softmax policy. Three unaided evaluations start from new positions on the same landscape at each checkpoint. They keep Q fixed.

## Current performance and best discovery diverge

![Current and best fitness during 500 training steps](figures/Search_performance.png)

At 75% uptake the best-solution advantage over human-only learning is **+0.0237 after 100 training moves** and **−0.0403 after 500**. The mean curves cross at training move 166 in seed 1000 and 170 in the repeat. The group receiving frequent advice still occupies a much better position on average at move 500.

| After 500 training moves, seed 1000 | Human-only | 25% uptake | 75% uptake |
|---|---:|---:|---:|
| Current training fitness | 0.5075 | 0.6938 | 0.8719 |
| Best training fitness | 0.9620 | 0.9931 | 0.9216 |
| States with an update, out of 1,024 | 350.1 | 273.5 | 12.2 |
| Updated state-action pairs, out of 10,240 | 471.3 | 386.7 | 16.0 |
| Whole-table Q accuracy | 0.00376 | 0.00420 | 0.00058 |
| Q accuracy on experienced pairs | 0.0850 | 0.1080 | 0.2664 |
| Best in a fresh unaided 100-move test | 0.8845 | 0.9157 | 0.8990 |

## The reversal depends on how often learners follow advice

Compare each uptake rate with human-only training at moves 100 and 500. At **50%** uptake the group is ahead at both checkpoints. At every tested rate from **60% to 85%**, the group leads at move 100 and trails at move 500, with both pointwise 95% intervals excluding zero in both seeds. At **100%** uptake the group is already behind at move 100. See the [original uptake and coverage figure](figures/original/03_uptake_and_coverage.pdf).

Why does a reversal require an intermediate range? Occasional guidance can improve the first move on many different states. Frequent guidance quickly produces a good solution but leaves little exploration. Following every recommendation can trap the learner so early that an initial advantage has already disappeared by the first checkpoint. These observations concern the tested probabilities and checkpoints. They do not identify a precise cutoff.

## Breadth and accuracy can move in opposite directions

![Coverage and two measures of Q accuracy](figures/Knowledge_coverage_and_accuracy.png)

Repeated advice concentrates learning. At 75% uptake, 97.3% of eligible training moves returned to the state from two moves earlier. Human-only learners did so 10.7% of the time. The algorithm must move even from a local peak, so a good pair of neighbors can keep reinforcing each other.

The [individual model](Individual.py) counts a state after any update. Accuracy is one minus the ratio of prediction RMSE to the root mean square of expected discounted returns under the learner’s own unaided policy at training temperature. The experienced score evaluates a different set of pairs for each learner. It is undefined before any update. Neither score is a percentage of correct decisions.

**Interpretation.** Heavy advice improves prediction on a narrow set of familiar actions while leaving most of the table unlearned. At 25% uptake, the learner still tries hundreds of states and achieves higher whole-table accuracy and best training fitness than the human-only learner. The tension depends on uptake.

## Why the learner with fewer updated states can still perform well

Coverage says how many states received at least one update. The evaluation score depends on **which choices the learner makes when it returns to those states**, and on what happens elsewhere.

1. **The first move learned at a state is often decisive.** At 72.7% of the states covered by human-only learners, only one action received an update. The reward is the fitness of the next state, even after a downhill move. A single positive update can make an ordinary action much more attractive than the nine untried actions, especially when the softmax temperature falls from 1.0 in training to 0.1 in the test.
2. **Advice changes the quality of that choice.** On a fresh row all actions start equal. With 75% uptake the probability of trying the best flip first is 0.75 + 0.25 × 0.10 = 77.5%, compared with 10% for human-only search. The simulation recorded 77.6% and 10.0%.
3. **Unfamiliar states still allow exploration.** In the unaided test a zero row gives each bit probability 0.1. Despite having fewer updated rows, learners trained at 75% uptake visited an average of 63.5 distinct states in the test, versus 56.2 for human-only learners. Only 8.1% used a nonzero row by move 10, rising to 49.4% by move 100. At the first such decision they took the best neighbor 85.0% of the time versus 13.2% for human-only learners. At identical states where both had nonzero rows the corresponding choice probabilities were 82.5% and 13.6%.

**A direct check.** An original replay kept the first ten test moves, then gave all actions equal probability for moves 11–100. The final group gap shrank from +0.01448 to +0.00026. Continuing to consult the two learned policies after move ten explains most of the final gap in this comparison. The 25% condition above shows that broad coverage and useful choices can coexist.

See the [encounter figure](figures/original/06_encounters.pdf), [matched replay figure](figures/original/07_replay_tests.pdf), [replay measures](results/mechanisms.csv), [shared-state comparison](results/paired_checks.csv), [policy checks](results/paired_effects.csv) and [full code walkthrough](Original_run/mechanism.md).

These measurements concern an immediate restart on the same task. The model has no forgetting, delayed retention test or transfer to a new landscape.

## Reproduce

Run commands inside this folder. For a fresh Python 3.12 environment, install the packages in [requirements.txt](requirements.txt). Open the notebook to use the saved results without compiling anything.

- `bash build.sh && python HAI_search_and_learning.py --smoke-test` checks a small batch under `results/smoke/`.
- `bash build.sh && python HAI_search_and_learning.py` refreshes both full data files. Run the evaluator afterward to refresh its table and charts.
- `sbatch slurm` uses a dedicated cluster run folder. Set `input_dir` in the notebook to the output you want to evaluate.

The local arrays hold the original landscape means in the order K, landscape, uptake, checkpoint, measure. Training curves retain all 501 positions. Each seed uses 200 landscapes, 20,000 learners per rate and three matched starts per learner. Intervals are pointwise across paired landscape differences with equal K weights. [Original_run](Original_run/README.md) preserves the initial integrated study, both historical reports, the baseline validations, evaluator-format pickles and the optional mechanism replays. Those replays are separate from the main runner.
