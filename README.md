# Generative augmentation for news and engine noise

**MAI5063 Assignment 2 · Appendix A**  
Does adding one synthetic example per ten real examples improve recurrent classification? In three paired runs, mean accuracy rose by 0.10 percentage points on AG News and fell by 1.21 points on FordA. The direction changed across seeds on both tasks.

[Open the enhanced notebook in Colab](https://colab.research.google.com/github/wenssy-gif/MAI5063-Sequence-Augmentation/blob/main/Sequence_Augmentation_Enhanced.ipynb) · [View Parts A and B](Sequence_Augmentation_Enhanced.ipynb) · [Audit tables and figures](audit/) · [Original results](results/) · [Original figures](figures/)

The [snapshot cited in the report](https://github.com/wenssy-gif/MAI5063-Sequence-Augmentation/tree/23d471f511af44cb48f9fe6e59f604d2491ddcf7) remains available. This edition adds Part B and its saved evidence for the same experiment. The [original Part A notebook](Sequence_Augmentation.ipynb) is still available separately.

## A1 · Official test results

| Dataset | Classifier | Training | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---:|---:|
| AG News | BiGRU | Real | 86.01 ± 0.59 | 86.00 ± 0.59 |
| AG News | BiGRU | Real + synthetic | 86.11 ± 0.35 | 86.09 ± 0.35 |
| FordA | GRU | Real | 91.94 ± 0.95 | 91.94 ± 0.95 |
| FordA | GRU | Real + synthetic | 90.73 ± 1.46 | 90.73 ± 1.46 |

Values are means and sample standard deviations over seeds 11, 22 and 33 on the same test sets. Differences are computed within each seed before averaging. The three evaluations reuse the same articles and recordings.

![Change in accuracy for all six paired comparisons](figures/Fig2_accuracy_change.png)

## A2 · Guide to the report evidence

| In the report | Supporting files | What to check |
|---|---|---|
| Section 2 · Table 1 | [Class counts](results/split_counts.csv) · [Duplicate audit](results/duplicate_audit.csv) · [Input distributions](figures/training_inputs.png) | Split seed 42. AG News uses 21,600 training, 2,400 validation and 7,600 test articles. FordA uses 3,061, 540 and 1,320 recordings. |
| Section 3 · Figure 1 | [Report figure](figures/Fig1_AG_loss.png) · [Training logs](results/curves/) · [Selected checkpoints](results/fit_summary.csv) | At seed 11 the real-only news model reached its best validation macro-F1 at round 5 while training loss continued falling. |
| Section 4 · Generation | [Quality and diagnostics](results/generation/) · [FordA traces and spectra](figures/FordA_11_waveforms_spectra.png) · [VAE losses](figures/FordA_11_vae_terms.png) | Compare lengths and repetition for news, then lag-one correlation and dominant frequency for sensor traces. Passing a filter does not guarantee the intended label. |
| Section 5 · Table 2 and Figure 2 | [Summary](results/consolidated_results.csv) · [Each run](results/scores_by_seed.csv) · [Paired changes](results/paired_changes.csv) · [Both metrics](figures/paired_effects.png) | Each condition uses the same official test set. Positive changes favour augmentation. |
| Section 5 · Table 3 | [Per-class metrics](results/per_class_metrics.csv) · [Confusion tables](results/confusion/) · [AG News](figures/AG_confusion.png) · [FordA](figures/FordA_confusion.png) | Rows are true classes. The diagonal gives mean recall in percent. Business recall rose while Sci/Tech recall fell. |
| Section 5 · Error analysis | [Error counts](results/changed_errors.csv) · [FordA examples](figures/FordA_changed_cases.png) · [Predictions](results/predictions/) | For each seed, subtract newly introduced errors from corrected errors to obtain the net change in correct decisions. |

## Part B · What the averages hide

Sci/Tech recall fell in all three seeds (mean −2.51 pp), even though average AG News accuracy rose slightly. FordA class −1 recall also fell in every seed (mean −3.33 pp). The [audit guide](audit/README.md) links these results to the report and explains the overlap, hardware and generator checks.

![Change in recall by class and seed](audit/figures/recall_by_seed.png)

## A3 · Verify the scores without training

Download the repository using **Code → Download ZIP** and extract it. From the extracted directory, run the following commands with Python 3.9 or later. Both scripts use only the standard library.

```sh
python3 verify_results.py
python3 verify_audit.py
```

[The first script](verify_results.py) recomputes accuracy and macro-F1 from all 12 prediction files. It checks all six paired changes and the four rows in Table 2. Each row ID refers to a position in the official test split. AG News labels 0–3 are World, Sports, Business and Sci/Tech. FordA indices 0 and 1 correspond to source labels −1 and +1.

[The second script](verify_audit.py) checks the additional audit results, including per-class recall, error transitions and the matched-device comparison. See the [audit guide](audit/) for its scope.

## A4 · Repeat the experiment

1. Open the enhanced notebook in Colab. A T4 GPU is recommended. The public copy has cleared outputs, neutral folder names and temporary storage by default. The recorded results are stored separately in this repository.
2. For a short validation check, set `QUICK = True` and stop at the end of Part A. For the reported protocol, use `QUICK = False` and run all cells. The notebook downloads [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) and [FordA](https://www.timeseriesclassification.com/description.php?Dataset=FordA) from public sources.
3. To keep intermediate work across Colab sessions, set `SAVE_DRIVE = True` before execution. Change `VERSION` if modifying the method so that earlier fitted weights are not reused.
4. The full protocol trains six generators and twelve classifiers. It uses a topic-conditioned GRU for text and a conditional VAE for engine signals. Each augmented fit adds 2,160 generated articles or 306 generated traces. Part A section 13 checks the outputs and writes the evidence archive.
5. Continue in the same runtime with `LOCAL_FOLDER` empty. Part B reads `MAI5063_full_evidence.zip` and `source_data/official_v1.npz` from Part A. The public audit summaries cannot replace these files. The protocol check may stop if a mirror, cache checksum or split differs. Interpret new predictions separately from the saved results.

The final session recorded Python 3.13.18, PyTorch 2.14.1+cu130, NumPy 2.4.6, pandas 2.2.3 and scikit-learn 1.6.1. Seven fits ran on CPU and eleven on a Tesla T4. The AG News seed 22 baseline and augmented classifier ran on different devices. Exact numerical reproduction may vary. Three normalised AG News texts occurred in both fitting and test data. Four test rows matched at the encoded input level. No exact FordA overlap was found.

This public appendix excludes the personal report, individual assessment notes, cloud session metadata, raw datasets, original article excerpts and trained weights.

