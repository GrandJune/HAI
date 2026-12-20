# How can 12 updated states outperform 350?

[Annotated figures](HAI_explained.pdf) · [All results](README.md) · [Replay estimates](results/diagnostics/mechanisms.csv) · [Paired contrasts](results/diagnostics/paired_effects.csv)

**A state counts as covered after a single update. A learner can still move freely through all 1,024 states.** The test rewards the best solution found anywhere in 100 moves. Advised learners usually explore unfamiliar states at first. On the occasions when they use a learned preference, they are much more likely to choose a high-fitness neighbor.

At 75% uptake, a learner follows the best immediate one-bit move with probability 0.75 during training. Otherwise the learner chooses from its own softmax policy. Both groups update after every move. Advice ends before evaluation. Unless stated otherwise, the numbers below use seed 1000, 500 training moves and 60,000 paired tests per group across the five levels of K.

![Encounter frequency, quality of the move, and performance relative to an untrained search](figures/06_encounters_preview.png)

## What the code does

### 1. Coverage counts experience

[Individual.py, lines 39-44 and 148-177](reference/HAI_Baseline/Individual.py#L148-L177) creates one row per state and one column for each of ten possible bit flips. A separate Boolean array records which pairs received at least one update. The count in the original figure is the mean number of rows where any entry in that mask is true. Even an update that leaves Q at zero qualifies. For tracing test decisions I use the stricter criterion of at least one nonzero Q-value.

| After 500 training moves | Human-only | 75% uptake |
|---|---:|---:|
| States with an update | 350.06 | 12.19 |
| States with a nonzero Q-value | 349.82 | 12.19 |
| Distinct state-action pairs updated | 471.26 | 16.04 |
| Distinct actions tried per covered state | 1.35 | 1.32 |
| Covered states with a single tried action | 72.7% | 77.9% |
| Best neighbor chosen on first departure from each training state | 10.0% | 77.6% |
| Moves returning to the state two moves earlier | 10.7% | 97.3% |

The two groups try very few alternatives **within** a covered state. They differ sharply in which action they first try. On a new row the learner assigns each action probability 0.1. The [added adviser](preview.py#L26-L35) knows the immediate fitness of all ten neighbors. The [training rule](advice.cpp#L15-L35) therefore gives a fresh row probability 0.75 + 0.25 × 0.10 = 0.775 of taking the best flip. That prediction closely matches the observed 77.6%.

There is no stay option. At a local peak the best legal move is downhill. From that neighbor the best move may go straight back. Repeated trips can reinforce both directions, even on later moves when the learner acts alone. In the 75% condition, 98.8% of all executed training moves went to the best immediate neighbor. That includes moves the learner chose itself. The 97.3% return rate counts eligible moves from the second onward. It does not imply that every learner spent all 500 moves on one pair.

### 2. The same update guides behavior much more strongly at test

[Individual.search](reference/HAI_Baseline/Individual.py#L84-L131) uses the destination fitness as the reward. The SARSA target is F(next state) + 0.9 × Q(next state, next chosen move). The learner moves even if fitness declines. Only the executed state-action pair gets an update.

For an illustrative first move, suppose fitness falls from 0.70 to 0.50 and both relevant Q-values were zero. The new value is 0.8 × 0.50 = 0.40. Nine untried options still have value zero. Under the [softmax rule](reference/HAI_Baseline/Individual.py#L76-L82), the probability of choosing that one action again, given the unchanged row, is exp(0.40 / T) / [exp(0.40 / T) + 9]. The [two temperatures](reference/HAI_Baseline/Organic_experiential_learning.py#L148-L151) make this **14.2% during unaided training and 85.8% at test**. An action can become strongly preferred even if the learner has never compared it with the other nine. This calculation illustrates the rule. The 85.0% observed below is a separate measurement.

### 3. More time gives rare preferences a chance to matter

The [evaluation loop](reference/HAI_Baseline/Organic_experiential_learning.py#L49-L118) copies the learner, resets its current and best state, and calls [evaluate](reference/HAI_Baseline/Individual.py#L140-L146) with learning off. It uses the same landscape and no advice. Training best fitness never carries over. The outcome includes the test start and all 100 subsequent positions. The code separately records fitness at the final position.

| Unaided test measure | Human-only | 75% uptake |
|---|---:|---:|
| Starts with a nonzero row | 34.0% | 1.2% |
| Encounters a nonzero row before one of the first 10 moves | 93.9% | 8.1% |
| Encounters one before any of the 100 moves | 100.0% | 49.4% |
| Chooses the best neighbor on the first such move, given an encounter | 13.2% | 85.0% |
| Best-action probability at identical states with nonzero rows in both groups | 13.6% | 82.5% |
| Mean number of distinct states visited, including the start | 56.2 | 63.5 |
| Mean best fitness by move 10 | 0.7536 | 0.7446 |
| Mean best fitness by move 100 | 0.8845 | 0.8990 |
| Mean fitness at the final position | 0.5916 | 0.6686 |
| Reached the global maximum during the test | 8.2% | 13.9% |

Only the current row is consulted. An all-zero row gives every bit probability 0.1. The learner can search widely even with a sparse table. By move 10 the human-only group has used its table far more often and leads by 0.0090. Between moves 10 and 100 best fitness grows by 0.1545 for the advised group and 0.1309 for the human-only group. The mean curves cross at move 24 in both runs. Neither group updates Q during this improvement.

The first-encounter percentages count one choice per test that reached an informed decision. They compare different sets of states. As a check, the two members of each matched pair share 5.19 states with nonzero rows on average. Evaluating both softmax policies at exactly those same states yields the 13.6% and 82.5% probabilities. This comparison weights each shared learner-state pair once, independently of how often it was visited.

The [Q-accuracy calculation](reference/HAI_Baseline/Individual.py#L181-L253) asks another question. It measures how well the values predict discounted returns under the current unaided training-temperature policy. Across all state-action pairs, the advised group scores 0.00058 and the human-only group 0.00376. On experienced pairs the order reverses, 0.2664 versus 0.0850. These scores use normalized prediction error. They are distinct from both the probability of choosing the best neighbor and the best fitness reached during evaluation.

## What explains the 0.0145 final gap?

**A strong untrained benchmark and a real gain from selected moves both matter.** With all Q-values at zero the original zero-training checkpoint achieves 0.8919. It visits 84.9 distinct states on average. This is a random walk over neighboring states, so successive draws are dependent.

| Actual policy minus the paired zero-training policy | By move 10 | By move 100 |
|---|---:|---:|
| Human-only training | +0.01569 | −0.00740 |
| 75% uptake | +0.00664 | +0.00708 |
| Advised minus human-only | −0.00905 | +0.01448 |

The advised group beats the untrained benchmark by 0.00708 and the human-only group falls short by 0.00740. Their sum accounts for the 0.01448 gap arithmetically. Every best-so-far trajectory is nondecreasing. The human-only group's **relative** advantage shrinks as untrained search finds better solutions.

There is also an exact check on the role of rare encounters. In 30,360 of 60,000 advised tests there was no informed decision. The state sequence and score in each of those tests matched its paired untrained search exactly. Among the remaining 29,640 searches, the average paired gain was 0.01433. Multiplying by 0.494 gives the overall gain of 0.00708. This identity describes the observed paths. The subset is selected by reaching an informed state.

![Matched replays of the original 100-move test](figures/07_replay_tests_preview.png)

### Three changes confined to separate diagnostic replays

These tests use identical trained tables, starts and action draws as inputs. They leave the original results intact. Here the gap is the difference in best fitness through move 100, advised minus human-only. The intervals use paired landscape means.

| Test rule | Human-only | 75% uptake | Gap and 95% interval | Repeat gap |
|---|---:|---:|---:|---:|
| Original frozen Q | 0.88453 | 0.89901 | +0.01448 [0.01339, 0.01558] | +0.01466 |
| Keep each group's first 10 moves, then choose uniformly | 0.89350 | 0.89376 | +0.00026 [−0.00048, 0.00099] | +0.00031 |
| Match the count of nonzero rows | 0.89245 | 0.89901 | +0.00656 [0.00563, 0.00749] | +0.00761 |
| Permute action labels within each row | 0.88547 | 0.89145 | +0.00598 [0.00519, 0.00676] | +0.00536 |

- **Stop consulting Q after 10 moves.** Each path retains its own state and best score at move 10. With the same remaining random draws, turning off Q for moves 11-100 raises the human-only score by 0.00897 and lowers the advised score by 0.00526. The gap shrinks by 0.01423, with paired 95% interval [0.01314, 0.01531]. This isolates the net contribution of continuing to use the two learned policies after move 10.
- **Match how many rows can affect choices.** For each learner pair, randomly retain the smaller of the two nonzero row counts in both tables. This leaves the advised table intact and reduces the human-only table to about 12 active rows. The gap narrows even though the human-only learner has access to fewer past experiences. The test controls the count while allowing row locations, values and preferred actions to differ.
- **Break the link between each value and its bit.** Randomly permute the ten action labels independently within each state, once per learner. Hold the permutation fixed across that learner's three resets, checkpoints and conditions. Coverage and the set of probabilities within each row stay fixed. The advised score falls by 0.00756. A residual group difference remains because the tables also differ in where and how strongly they constrain search.

These separate interventions overlap. Their effects should not be added as independent shares of a mechanism.

### What can be concluded about long-term learning?

More training shifts the **short** unaided test toward the human-only group. From 100 to 500 training moves, that group increases the chance of encountering an informed decision by test move 10 from 44.0% to 93.9%. With 75% uptake, this rises only from 7.4% to 8.1%. The advised group improves by 0.0005 in best fitness at move 10 while the human-only group improves by 0.0131. The reversal comes primarily from differences in improvement.

For the original **100-move endpoint**, the 75% group leads. At K = 9 it still trails untrained search by 0.0052 while human-only learners trail by 0.0141. Good local actions can limit the search for other peaks. At 25% uptake learners cover 273.5 states and score 0.9157 despite visiting only 26.1 distinct test states. The results rule out a simple recommendation to minimize coverage or maximize exploration.

This is an immediate test on the training landscape, with no elapsed time, forgetting, new task or AI during evaluation. The model supports a trade-off between early access to useful experience and discovery over a longer search. It cannot establish a delayed decline in human ability.

## Evidence and reproduction

- [Replay driver](mechanism.py) and [summary code](mechanism_tables.py) reuse the accelerated learner, the original 40 landscapes per K, 100 individuals and three resets. The new diagnostics cover 0%, 25%, 50%, 75% and 100% uptake after 100 and 500 training moves for seeds 1000 and 2026. The original grid remains available for all 21 rates and all six checkpoints.
- [Full replay check](results/diagnostics/checks.txt) verifies all matching conditions and test moves against the saved results. The largest absolute discrepancy is below 4 × 10⁻¹⁵. [Independent Python check](results/diagnostics/python_check.txt) reruns 100 pairs on one landscape per K per seed, including the changes to the evaluation rule. The largest discrepancy is below 10⁻¹⁵. The [original control validation](results/full_validation.txt) covers the full first run.
- [Matched states and counts](results/diagnostics/paired_checks.csv), [test curves](results/diagnostics/test_paths.csv), [estimated effects](results/diagnostics/paired_effects.csv) and [mechanism measures](results/diagnostics/mechanisms.csv) report both seeds pooled and by K. Conditional rates divide pooled numerators by pooled counts. The paired intervals follow the equal-K calculation in [analysis.py](analysis.py#L23-L39). They are pointwise Monte Carlo intervals.
- From this folder, run `bash explain.sh --figures-only` to regenerate the diagnostic tables, plots and annotated PDF from the saved replays. Use `bash explain.sh` to regenerate and validate the replays as well. The diagnostic scripts require the original saved grids, NumPy, SciPy and Matplotlib. The report uses ReportLab and pypdf, optionally in a separate interpreter selected by `PDF_PYTHON`.
