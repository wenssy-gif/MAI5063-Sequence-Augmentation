# Part B · Evidence from the saved experiment

[Enhanced notebook](../Sequence_Augmentation_Enhanced.ipynb) · [Original predictions](../results/predictions/) · [Run manifest](manifest.json)

The audit covers 12 classifier evaluations, 18 fits and six synthetic pools for run `008ade36ac`. All 18 CSVs, both figures and the manifest come directly from the saved Part B export. The comparisons use the same official test sets across three seeds. Changes are augmented minus real-only, in percentage points (pp).

## Which classes changed?

![Recall change within each seed for four news topics and two engine classes](figures/recall_by_seed.png)

The small mean gain on AG News hides a fall in Sci/Tech recall in every seed (mean −2.51 pp). On FordA, recall for class −1 also fell in all three seeds (mean −3.33 pp). The [error transitions](results/error_transitions.csv) show how often augmentation corrected one prediction while introducing another error elsewhere.

## How sensitive are the conclusions?

| Check | Finding | Interpretation |
|---|---|---|
| AG News overlap | Three test articles match training text after normalisation. Four test rows match after encoding. Removing the four changes the mean accuracy difference from +0.09649 to +0.09654 pp. | Direct matches have little effect on this comparison. Rescoring cannot undo any effect of training and validation overlap on checkpoint selection. |
| Training hardware | The seed 22 news baseline ran on CPU and its augmented pair on a T4. The two matched pairs average −0.05 pp, compared with +0.10 pp across all three. | Removing one seed changes the sign. The smaller comparison cannot isolate a device effect. |
| Generator fidelity | The absolute difference between mean lag statistics for the two FordA classes is 0.01002 in training and below 0.0007 in every generated pool. | The generated signals preserve less class separation on this statistic. This alone cannot explain the accuracy decline. |

![Absolute difference in the mean lag statistic between the two FordA classes](figures/forda_class_gap.png)

## Evidence by report section

| Report item | Part B files |
|---|---|
| Section 2 · Partitions and overlap | [Class counts](checks/class_counts.csv) · [Shared inputs](checks/input_overlap.csv) |
| Section 3 · Training and selection | [Fit log](checks/training_log.csv) · [Selected and last rounds](checks/checkpoints.csv) · [Device pairs](checks/device_pairs.csv) |
| Section 4 · Synthetic data | [Accepted pools](generation/accepted_pools.csv) · [News by topic](generation/news_by_topic.csv) · [News summary](generation/news_summary.csv) · [Signals by class](generation/signal_by_class.csv) · [Lag gaps](generation/signal_class_gap.csv) |
| Section 5 · Official tests | [Four-row summary](results/official_summary.csv) · [Recomputed scores](results/recomputed_scores.csv) · [Paired changes](results/paired_changes.csv) |
| Section 5 · Class effects and errors | [Per-seed recall](results/recall_by_seed.csv) · [Recall changes](results/recall_changes.csv) · [Error transitions](results/error_transitions.csv) |
| Section 5 · Sensitivity | [Each seed](checks/sensitivity_by_seed.csv) · [Summary](checks/sensitivity_summary.csv) |

## Reproduce the checks

From the extracted repository root, run both commands with Python 3.9 or later. They use only the standard library.

```sh
python3 verify_results.py
python3 verify_audit.py
```

The first checks the reported scores and paired changes from the predictions. The second checks the Part B scores, class recall and error transitions against those predictions, compares split counts and fit logs, recomputes matched-device accuracy changes and derives lag gaps from the published class means.

Reconstructing the input overlaps, synthetic pools and checkpoint selections requires the full Part A archive and cached dataset. The [enhanced notebook](../Sequence_Augmentation_Enhanced.ipynb) explains how to create both. The manifest records the original input checksums. A different cache or split can stop the historical audit, and new predictions may differ even under the same protocol.

The news topic check measures vocabulary agreement. No human ratings were collected. The optional 60-item worksheet and key are excluded from this public summary. Part B creates them when run with the required inputs.
