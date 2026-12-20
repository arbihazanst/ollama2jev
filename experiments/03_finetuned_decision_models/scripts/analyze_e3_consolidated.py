#!/usr/bin/env python3

import csv
import json
import math
import itertools
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import binomtest, chi2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "consolidated"
OUT.mkdir(exist_ok=True)

ALPHA = 0.05

registry = json.loads(
    (OUT / "model_registry.json").read_text()
)

assert len(registry) == 20

records = {}

for entry in registry:
    model = entry["model"]
    path = ROOT / entry["source"]

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    latest = {r["id"]: r for r in rows}

    assert len(latest) == 231, model
    assert all(
        r["model"] == model for r in latest.values()
    )

    records[model] = latest

models = sorted(records)
reference = records[models[0]]
task_ids = sorted(reference)

for model in models:
    assert set(records[model]) == set(task_ids)

    for tid in task_ids:
        r = records[model][tid]
        ref = reference[tid]

        assert r["question_type"] == ref["question_type"]
        assert r["expected"] == ref["expected"]
        assert r["family"] == ref["family"]

matched_ids = [
    tid for tid in task_ids
    if reference[tid]["question_type"] in ("choice", "noul")
]

assert len(task_ids) == 231
assert len(matched_ids) == 213

assert Counter(
    r["status"]
    for model in models
    for r in records[model].values()
) == {"ok": 4602, "error": 18}

assert all(
    records[model][tid]["status"] == "ok"
    for model in models
    for tid in matched_ids
)


def save_json(name, data):
    path = OUT / name
    path.write_text(json.dumps(data, indent=2) + "\n")
    print("Saved:", path)


def save_csv(name, rows):
    path = OUT / name

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def is_correct(row):
    return int(
        row["status"] == "ok"
        and bool(row["correct"])
    )


def vector(model, ids):
    return np.array([
        is_correct(records[model][tid])
        for tid in ids
    ], dtype=int)


def wilson(k, n):
    if not n:
        return None, None

    z = 1.959963984540054
    p = k / n
    d = 1 + z*z/n

    center = (p + z*z/(2*n)) / d

    half = (
        z * math.sqrt(
            p*(1-p)/n + z*z/(4*n*n)
        ) / d
    )

    return center-half, center+half


def holm(rows):
    order = sorted(
        range(len(rows)),
        key=lambda i: rows[i]["p_raw"]
    )

    previous = 0.0
    m = len(rows)

    for rank, i in enumerate(order):
        adjusted = min(
            1.0,
            max(previous, (m-rank)*rows[i]["p_raw"])
        )

        rows[i]["p_holm"] = adjusted
        rows[i]["significant_holm"] = adjusted < ALPHA
        previous = adjusted

    return rows


def mcnemar(a, b, ids):
    x = vector(a, ids)
    y = vector(b, ids)

    a_only = int(np.sum((x == 1) & (y == 0)))
    b_only = int(np.sum((x == 0) & (y == 1)))

    discordant = a_only + b_only

    p = (
        float(binomtest(
            a_only, discordant, 0.5,
            alternative="two-sided"
        ).pvalue)
        if discordant else 1.0
    )

    return {
        "model_a": a,
        "model_b": b,
        "tasks": len(ids),
        "a_correct": int(x.sum()),
        "b_correct": int(y.sum()),
        "both_correct": int(np.sum((x == 1) & (y == 1))),
        "both_wrong": int(np.sum((x == 0) & (y == 0))),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "difference_b_minus_a_pp": float(
            (y.mean()-x.mean())*100
        ),
        "p_raw": p,
    }


def cochran_q(ids):
    matrix = np.column_stack([
        vector(model, ids)
        for model in models
    ])

    n, k = matrix.shape

    column_totals = matrix.sum(axis=0)
    row_totals = matrix.sum(axis=1)
    total = matrix.sum()

    numerator = (k-1) * (
        k*np.sum(column_totals**2) - total**2
    )

    denominator = (
        k*total - np.sum(row_totals**2)
    )

    q = float(numerator / denominator) if denominator else 0.0

    return {
        "models": k,
        "tasks": n,
        "statistic": q,
        "df": k-1,
        "p_value": float(chi2.sf(q, k-1)),
    }


def summarize(model, ids):
    rows = [records[model][tid] for tid in ids]

    valid = [
        r for r in rows
        if r["status"] == "ok"
    ]

    correct = sum(is_correct(r) for r in rows)

    low, high = wilson(correct, len(rows))

    return {
        "model": model,
        "tasks": len(rows),
        "successful": len(valid),
        "errors": sum(r["status"] == "error" for r in rows),
        "invalid": sum(r["status"] == "invalid" for r in rows),
        "correct": correct,
        "coverage": len(valid)/len(rows),
        "strict_accuracy": correct/len(rows),
        "conditional_accuracy": (
            correct/len(valid) if valid else None
        ),
        "wilson_low": low,
        "wilson_high": high,
    }


# Primary and matched-subset analyses

overview = {}

for population, ids in [
    ("primary", task_ids),
    ("matched_choice_noul", matched_ids),
]:
    leaderboard = sorted(
        [summarize(model, ids) for model in models],
        key=lambda r: (-r["strict_accuracy"], r["model"])
    )

    save_csv(f"leaderboard_{population}.csv", leaderboard)
    save_json(f"leaderboard_{population}.json", leaderboard)

    q = cochran_q(ids)
    save_json(f"cochran_q_{population}.json", q)

    pairs = holm([
        mcnemar(a, b, ids)
        for a, b in itertools.combinations(models, 2)
    ])

    assert len(pairs) == 190

    save_csv(f"pairwise_mcnemar_{population}.csv", pairs)

    significant = sum(
        r["significant_holm"] for r in pairs
    )

    overview[population] = {
        "cochran_q": q,
        "total_pairs": len(pairs),
        "significant_pairs": significant,
        "nonsignificant_pairs": len(pairs)-significant,
        "leaderboard": leaderboard,
    }

    print("\nPOPULATION:", population)
    print("Cochran Q:", q)
    print("Holm-significant pairs:", significant, "/", len(pairs))

    for rank, r in enumerate(leaderboard, 1):
        print(
            f"{rank:2d}. {r['model']:38s} "
            f"{r['correct']:3d}/{r['tasks']} "
            f"{r['strict_accuracy']*100:6.2f}%"
        )


# Primitive-specific results

primitive_results = []

for model in models:
    for primitive in ("choice", "noul", "score"):
        ids = [
            tid for tid in task_ids
            if reference[tid]["question_type"] == primitive
        ]

        primitive_results.append({
            "primitive": primitive,
            **summarize(model, ids),
        })

save_csv("primitive_results.csv", primitive_results)


# Exploratory within-family comparisons

families = {
    "D3": ["d3:2b", "d3:4b", "d3:9b"],
    "D1": ["d1:2b", "d1:3b"],
    "D1_Omni": ["d1-omni:latest", "d1-omni:2b"],
    "TEV1": ["tev1:0.8b", "tev1:4b"],
}

family_results = {}

for family, checkpoints in families.items():
    family_results[family] = holm([
        mcnemar(a, b, task_ids)
        for a, b in itertools.combinations(checkpoints, 2)
    ])

save_json("family_comparisons.json", family_results)

overview["family_comparisons"] = family_results

print("\n=== WITHIN-FAMILY COMPARISONS ===")
print(json.dumps(family_results, indent=2))


# Task-level evidence

task_level = []

for model in models:
    for tid in task_ids:
        r = records[model][tid]

        task_level.append({
            "model": model,
            "task_id": tid,
            "primitive": r["question_type"],
            "family": r["family"],
            "status": r["status"],
            "correct": is_correct(r),
            "request_sha256": r.get("request_sha256"),
            "input_tokens": r.get("input_tokens"),
            "output_tokens": r.get("output_tokens"),
            "latency_s": r.get("latency_s"),
            "brier": r.get("brier"),
            "nll": r.get("nll"),
            "ece_confidence": r.get("ece_confidence"),
        })

assert len(task_level) == 4620

save_csv("task_level_results.csv", task_level)
save_json("statistical_overview.json", overview)

print("\nALL CONSOLIDATED STATISTICAL ANALYSES FINISHED")
