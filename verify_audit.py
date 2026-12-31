"""Check selected Part B tables from public predictions and logs. Python 3.9+."""
from pathlib import Path
from statistics import mean
import csv

from verify_results import check, metrics, rows

AUDIT = Path(__file__).resolve().parent / "audit"
SEEDS = ("11", "22", "33")
LABELS = {"AG": ["World", "Sports", "Business", "Sci/Tech"], "FordA": ["−1", "+1"]}


def table(name):
    with (AUDIT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def one(records, **key):
    matches = [r for r in records if all(r[k] == v for k, v in key.items())]
    check(len(matches) == 1, f"Expected one record for {key}")
    return matches[0]


def close(record, **values):
    for key, value in values.items():
        check(abs(float(record[key]) - value) < 1e-9, (key, value, record))


def main():
    scores = table("results/recomputed_scores")
    recall = table("results/recall_by_seed")
    changes = table("results/recall_changes")
    errors = table("results/error_transitions")
    log = table("checks/training_log")
    fits = rows("fit_summary.csv")
    check(len(log) == len(fits) == 18, "Fit log coverage")
    for observed, original in zip(log, fits):
        # CSV exports can round fractional seconds differently.
        close(observed, fit_seconds=float(original["fit_seconds"]))
        check({**observed, "fit_seconds": original["fit_seconds"]} == original, original)
    check(table("checks/class_counts") == rows("split_counts.csv"), "Split counts mismatch")
    check([len(t) for t in (scores, recall, changes, errors)] == [12, 18, 6, 6], "Coverage")
    for dataset, labels in LABELS.items():
        same_device = []
        for seed in SEEDS:
            key = dict(dataset=dataset, seed=seed)
            pair = {}
            for condition in ("real", "aug"):
                data = rows(f"predictions/{dataset}_{seed}_{condition}_official_test_predictions.csv")
                check([int(r["row_id"]) for r in data] == list(range(len(data))), key)
                actual = [int(r["actual"]) for r in data]
                if condition == "real":
                    truth = actual
                check(truth == actual, key)
                pred = pair[condition] = [int(r["predicted"]) for r in data]
                acc, f1 = metrics(truth, pred, len(labels))
                close(one(scores, **key, condition=condition), n=len(truth),
                      accuracy_pct=100 * acc, macro_f1_pct=100 * f1)

            before, after = pair["real"], pair["aug"]
            fixed = sum(a != t == b for t, a, b in zip(truth, before, after))
            new = sum(a == t != b for t, a, b in zip(truth, before, after))
            right = sum(a == t == b for t, a, b in zip(truth, before, after))
            close(one(errors, **key), fixed=fixed, new_errors=new, net_correct=fixed-new,
                  both_right=right, both_wrong=len(truth)-right-fixed-new)
            if one(log, **key, condition="real")["device"] == one(log, **key, condition="aug")["device"]:
                same_device.append(100 * (fixed-new) / len(truth))

            for idx, label in enumerate(labels):
                by_class = {**key, "class": label}
                def recall_pct(predictions):
                    hits = sum(a == b == idx for a, b in zip(truth, predictions))
                    return 100 * hits / truth.count(idx)
                real, aug = recall_pct(before), recall_pct(after)
                close(one(recall, **by_class), real_pct=real, aug_pct=aug, change_pp=aug-real)
                close(one(changes, dataset=dataset, **{"class": label}), **{seed: aug-real})

        summary = one(table("checks/sensitivity_summary"), dataset=dataset, analysis="Same hardware")
        close(summary, seed_count=len(same_device), accuracy_pp=mean(same_device))
    for row in changes:
        values = [float(row[s]) for s in SEEDS]
        close(row, mean_pp=mean(values), seeds_lower=sum(v < 0 for v in values))
    signal = table("generation/signal_by_class")
    gaps = table("generation/signal_class_gap")
    check(len(gaps) == 4 and len(signal) == 8, "Signal coverage")
    for source in ["Real"] + ["Seed " + s for s in SEEDS]:
        a, b = [float(one(signal, source=source, **{"class": k})["lag_mean"]) for k in LABELS["FordA"]]
        close(one(gaps, source=source), absolute_gap=abs(a-b))
    print("Verified scores, recall changes, error transitions, split counts, fit logs,")
    print("matched-device accuracy changes and FordA lag gaps from the published tables.")


if __name__ == "__main__":
    main()
