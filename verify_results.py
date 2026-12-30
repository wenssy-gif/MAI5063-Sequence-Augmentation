"""Recompute test metrics and paired differences using only the Python standard library."""
from pathlib import Path
import csv
import math
import statistics as stats

ROOT = Path(__file__).resolve().parent / "results"

def rows(filename):
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def check(condition, detail):
    if not condition:
        raise ValueError(detail)

def metrics(y, pred, k):
    accuracy = sum(a == b for a, b in zip(y, pred)) / len(y)
    f1 = []
    for c in range(k):
        tp = sum(a == b == c for a, b in zip(y, pred))
        f1.append(2 * tp / (y.count(c) + pred.count(c)))
    return accuracy, stats.mean(f1)

def main():
    scores = rows("scores_by_seed.csv")
    paired = rows("paired_changes.csv")
    summary = rows("consolidated_results.csv")
    check((len(scores), len(paired), len(summary)) == (12, 6, 4), "Incomplete results")
    for dataset, n, k in [("AG", 7600, 4), ("FordA", 1320, 2)]:
        reference = None
        tests = {}
        for seed in (11, 22, 33):
            for condition in ("real", "aug"):
                tag = f"{dataset}_{seed}_{condition}"
                rows_i = rows(f"predictions/{tag}_official_test_predictions.csv")
                check([int(r["row_id"]) for r in rows_i] == list(range(n)), tag)
                y = [int(r["actual"]) for r in rows_i]
                pred = [int(r["predicted"]) for r in rows_i]
                check(set(y) == set(range(k)) and set(pred) <= set(y), tag)
                if reference is None:
                    reference = y
                check(reference == y, f"Inconsistent labels in {tag}")
                tests[seed, condition] = metrics(y, pred, k)
                record, = [r for r in scores if r["dataset"] == dataset
                           and int(r["seed"]) == seed and r["condition"] == condition]
                for value, key in zip(tests[seed, condition], ("accuracy", "macro_f1")):
                    check(math.isclose(value, float(record[key]), abs_tol=1e-12, rel_tol=0), tag)
        for j, name in enumerate(("Accuracy", "Macro-F1")):
            for condition, label in (("real", "Real"), ("aug", "Real + synthetic")):
                item, = [r for r in summary if r["Dataset"] == dataset and r["Training"] == label]
                sample = [100 * tests[s, condition][j] for s in (11, 22, 33)]
                reported = f"{stats.mean(sample):.2f} ± {stats.stdev(sample):.2f}"
                check(item[name+" (%)"] == reported, (dataset, name, label))
            differences = []
            for s in (11, 22, 33):
                difference = 100 * (tests[s, "aug"][j] - tests[s, "real"][j])
                pair, = [r for r in paired if r["dataset"] == dataset and int(r["seed"]) == s]
                check(abs(difference - float(pair[("accuracy_pp", "macro_f1_pp")[j]])) < 1e-10, pair)
                differences.append(difference)
            delta = f"{stats.mean(differences):.2f} ± {stats.stdev(differences):.2f}"
            check(item["Δ " + name + " (pp)"] == delta, (dataset, name, delta))
            print(f"{dataset}  {name}  paired change {delta} pp")
    print("Verified all 12 prediction files, six paired comparisons and four summary rows.")

if __name__ == "__main__":
    main()
