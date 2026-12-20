#!/usr/bin/env python3

import csv
import json
import math
import statistics
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "consolidated"

registry = json.loads(
    (OUT / "model_registry.json").read_text()
)

records = {}
sources = {}

for entry in registry:
    model = entry["model"]
    path = ROOT / entry["source"]

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    records[model] = {
        r["id"]: r for r in rows
    }

    sources[model] = entry["source"]

assert len(records) == 20

models = sorted(records)
reference = records[models[0]]
task_ids = sorted(reference)

matched_ids = [
    tid for tid in task_ids
    if reference[tid]["question_type"] in ("choice", "noul")
]

assert len(task_ids) == 231
assert len(matched_ids) == 213


def save_csv(name, rows):
    path = OUT / name

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def save_json(name, data):
    path = OUT / name

    path.write_text(
        json.dumps(data, indent=2) + "\n"
    )

    print("Saved:", path)


def calibration(rows):
    valid = [
        r for r in rows
        if r["status"] == "ok"
        and all(
            r.get(k) is not None
            for k in ("brier", "nll", "ece_confidence")
        )
    ]

    if not valid:
        return {
            "probability_valid_n": 0,
            "brier": None,
            "nll": None,
            "ece10": None,
        }

    bins = [[] for _ in range(10)]

    for r in valid:
        confidence = float(r["ece_confidence"])

        assert math.isfinite(confidence)
        assert 0 <= confidence <= 1

        index = min(int(confidence * 10), 9)
        bins[index].append(r)

    ece = 0.0

    for group in bins:
        if not group:
            continue

        confidence = statistics.mean(
            float(r["ece_confidence"])
            for r in group
        )

        accuracy = statistics.mean(
            int(bool(r["correct"]))
            for r in group
        )

        ece += (
            len(group) / len(valid)
            * abs(confidence - accuracy)
        )

    return {
        "probability_valid_n": len(valid),
        "brier": statistics.mean(
            float(r["brier"]) for r in valid
        ),
        "nll": statistics.mean(
            float(r["nll"]) for r in valid
        ),
        "ece10": ece,
    }


def summarize(model, ids):
    rows = [records[model][tid] for tid in ids]

    valid = [
        r for r in rows if r["status"] == "ok"
    ]

    correct = sum(
        r["status"] == "ok" and bool(r["correct"])
        for r in rows
    )

    return {
        "model": model,
        "tasks": len(rows),
        "successful": len(valid),
        "correct": correct,
        "coverage": len(valid) / len(rows),
        "strict_accuracy": correct / len(rows),
        "conditional_accuracy": (
            correct / len(valid) if valid else None
        ),
        **calibration(rows),
    }


calibration_results = {}

for population, ids in [
    ("primary", task_ids),
    ("matched_choice_noul", matched_ids),
]:
    rows = [
        summarize(model, ids)
        for model in models
    ]

    rows.sort(
        key=lambda r: (
            r["brier"] is None,
            r["brier"] or 0
        )
    )

    calibration_results[population] = rows

    save_csv(
        f"calibration_{population}.csv",
        rows
    )

    print("\n=== CALIBRATION:", population, "===")

    for r in rows:
        print(
            f"{r['model']:38s} "
            f"n={r['probability_valid_n']:3d} "
            f"Brier={r['brier']:.4f} "
            f"ECE={r['ece10']:.4f} "
            f"NLL={r['nll']:.4f}"
        )

save_json(
    "calibration_overview.json",
    calibration_results
)


# Load archived latency summaries.
# Do not reconstruct warm latency from sorted task IDs.

summaries = {}

for directory in [
    "results",
    "results_mlx",
    "results_cuda_extension",
    "results_cuda_recovery",
    "results_mlx_final",
]:
    path = (
        ROOT / directory
        / "summary/e3_model_summary.json"
    )

    if not path.exists():
        continue

    for row in json.loads(path.read_text()):
        model = row["model"]

        if model not in records:
            continue

        if row.get("recorded") != 231:
            continue

        expected_source = sources[model]

        if not expected_source.startswith(
            directory + "/"
        ):
            continue

        summaries[model] = row

assert set(summaries) == set(models)


def hardware_group(model):
    source = sources[model]

    if source.startswith(
        ("results_mlx/", "results_mlx_final/")
    ):
        return "MacBook_Air_M5_MLX"

    if source.startswith(
        ("results_cuda_extension/",
         "results_cuda_recovery/")
    ):
        return "Japan_RTX_A6000_CUDA"

    return "Original_E3"


efficiency = []

for model in models:
    s = summaries[model]

    efficiency.append({
        "model": model,
        "hardware_group": hardware_group(model),
        "accuracy": s["accuracy"],
        "coverage": s["successful"] / 231,
        "warm_p50_ms": s["warm_p50_s"] * 1000,
        "warm_p95_ms": s["warm_p95_s"] * 1000,
        "first_success_ms": (
            s["first_success_latency_s"] * 1000
        ),
        "mean_input_tokens": (
            s["mean_input_tokens_per_success"]
        ),
        "mean_output_tokens": (
            s["mean_output_tokens_per_success"]
        ),
    })


def dominates(a, b, latency_key):
    no_worse = (
        a["accuracy"] >= b["accuracy"]
        and a[latency_key] <= b[latency_key]
    )

    strictly_better = (
        a["accuracy"] > b["accuracy"]
        or a[latency_key] < b[latency_key]
    )

    return no_worse and strictly_better


frontiers = {}

for group in sorted({
    r["hardware_group"] for r in efficiency
}):
    candidates = [
        r for r in efficiency
        if r["hardware_group"] == group
    ]

    frontiers[group] = {}

    for latency_key in [
        "warm_p50_ms",
        "warm_p95_ms",
    ]:
        frontier = [
            r for r in candidates
            if not any(
                dominates(other, r, latency_key)
                for other in candidates
                if other["model"] != r["model"]
            )
        ]

        frontier.sort(
            key=lambda r: r[latency_key]
        )

        frontiers[group][latency_key] = frontier

        print(
            "\n=== PARETO:",
            group, latency_key, "==="
        )

        for r in frontier:
            print(
                f"{r['model']:38s} "
                f"accuracy={r['accuracy']*100:.2f}% "
                f"latency={r[latency_key]:.2f} ms"
            )

save_csv("hardware_efficiency.csv", efficiency)

save_json(
    "hardware_pareto_frontiers.json",
    frontiers
)

print(
    "\nALL CALIBRATION AND EFFICIENCY "
    "ANALYSES FINISHED"
)
