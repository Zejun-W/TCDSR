"""Recheck validation from saved rankings, then score the selected test rankings."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from protocol import ARMS, EPOCHS, REFERENCE, SEEDS, metrics, read_matrix, read_top, select, write_json


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    results = {}
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        results[arm] = {"epoch": selected[0]["epoch"]}
        for key in ("R10", "N10", "R20", "N20", "R40", "N40"):
            values = [r[key] for r in selected]
            results[arm][key] = statistics.mean(values)
            if len(values) > 1:
                results[arm][key + "_sd"] = statistics.stdev(values)

    # Pair the same training seeds. Enumerate all 32 assignments for the study runs.
    scores = {arm: {r["seed"]: r["N20"] for r in rows if r["arm"] == arm} for arm in ARMS}
    contrasts = {}
    for arm in ("G0", "G1", "G5", "Profile56"):
        diffs = [value - scores[arm][s] for s, value in scores["G7"].items()]
        permutations = itertools.product((-1, 1), repeat=len(diffs))
        extreme = sum(abs(sum(a*b for a, b in zip(diffs, signs))) + 1e-14 >= abs(sum(diffs))
                      for signs in permutations)
        base = results[arm]["N20"]
        contrasts["G7-" + arm] = {
            "absolute": statistics.mean(diffs),
            "relative_pct": 100 * (results["G7"]["N20"] / base - 1) if base else None,
            "wins": sum(d > 0 for d in diffs),
            "p_two_sided": extreme / (2 ** len(diffs)),
        }
    return {"scores": results, "paired_N20": contrasts}


def evaluate(work, dataset, *, synthetic=False):
    data = work / "data" / dataset
    run = work / "runs" / dataset
    reference = None if synthetic else REFERENCE[dataset]
    seeds = (2024,) if synthetic else SEEDS
    lock = json.loads((run / "locked.json").read_text(encoding="utf-8"))
    if lock["dataset"] != dataset or tuple(lock["seeds"]) != seeds or set(lock["choices"]) != set(ARMS):
        raise ValueError("Unexpected dataset, seeds or configurations")
    train = read_matrix(data, "train", reference)
    val = read_matrix(data, "val", reference)
    if train.shape != val.shape or train.multiply(val).nnz:
        raise ValueError("Invalid training and validation sets")
    validation = []
    for arm in ARMS:
        traces = []
        for seed in seeds:
            directory = run / "scores" / arm / str(seed)
            recorded = json.loads((directory / "dev.json").read_text(encoding="utf-8"))
            trace = {}
            for epoch in EPOCHS:
                top = read_top(directory / f"ep{epoch}.npz", train)
                value = metrics(val, top)["N20"]
                if not np.isclose(recorded[str(epoch)], value, atol=1e-10, rtol=0):
                    raise ValueError(f"Invalid validation score for {arm}, {seed}, epoch {epoch}")
                trace[epoch] = value
                validation.append(dict(arm=arm, seed=seed, epoch=epoch, val_N20=value))
            traces.append(trace)
        chosen = select(traces)
        saved = lock["choices"][arm]
        if chosen["epoch"] != saved["epoch"]:
            raise ValueError(f"Invalid epoch for {arm}")
        for e, v in chosen["validation_N20"].items():
            if not np.isclose(v, saved["validation_N20"][str(e)], atol=1e-10, rtol=0):
                raise ValueError(f"Invalid validation mean for {arm} at epoch {e}")

    # Only the selected epochs below are evaluated on test labels.
    test = read_matrix(data, "test", reference)
    if train.shape != test.shape or train.multiply(test).nnz or val.multiply(test).nnz:
        raise ValueError("Invalid test partition")
    rows = []
    for arm in ARMS:
        epoch = lock["choices"][arm]["epoch"]
        for seed in seeds:
            path = run / "scores" / arm / str(seed) / f"ep{epoch}.npz"
            scores = metrics(test, read_top(path, train))
            rows.append(dict(arm=arm, seed=seed, epoch=epoch, **scores))
    summary = summarize(rows)
    destination = run / "evaluation"
    destination.mkdir()
    save_csv(destination / "validation.csv", validation)
    save_csv(destination / "test_scores.csv", rows)
    write_json(destination / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Parent directory of data/ and runs/")
    parser.add_argument("--dataset", required=True, choices=REFERENCE)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.work.resolve(), args.dataset), indent=2))
