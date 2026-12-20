#!/usr/bin/env python3
"""E1B: analyze matched Z0/Z1/Z5 JevBench records without inference.

Uses Python standard library only. Raw artifacts are read-only. Strict
accuracy counts incomplete/invalid/error records as incorrect. Calibration
and selective prediction also use a matched Z1/Z5 complete-case subset.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
METHODS = ("Z0", "Z1", "Z5")
N = 231
TYPES = {"choice": 139, "noul": 74, "score": 18}
EPS = 1e-15

def require(condition, message):
    if not condition:
        raise ValueError(message)

def mean(values):
    return statistics.mean(values) if values else None

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")

def csv_write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k, v in r.items()
                                if not isinstance(v, (list, dict))))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def load(path):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = {r["id"]: r for r in rows}
    require(len(rows) == len(result) == N, f"{path}: expected 231 unique rows")
    return result

def valid_probs(r):
    p = r.get("probabilities")
    return (r["status"] == "ok" and isinstance(p, dict)
            and str(r["expected"]) in p and str(r.get("prediction")) in p
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and 0 <= v <= 1 for v in p.values())
            and abs(sum(p.values()) - 1) < 1e-5)

def calibration(rows):
    rows = [r for r in rows if valid_probs(r)]
    bins = [[] for _ in range(10)]
    brier = []
    nll = []
    for r in rows:
        probs = r["probabilities"]
        gold, pred = str(r["expected"]), str(r["prediction"])
        brier.append(sum((v - (k == gold)) ** 2 for k, v in probs.items()))
        nll.append(-math.log(max(probs[gold], EPS)))
        confidence = probs[pred]
        bins[min(9, int(confidence * 10))].append((confidence, int(r["correct"])))
    ece = (sum(len(b) * abs(mean([x[0] for x in b]) -
                            mean([x[1] for x in b])) for b in bins if b)
           / len(rows) if rows else None)
    return {"n_probability": len(rows), "brier": mean(brier),
            "nll": mean(nll), "ece10": ece}

def risk_coverage(rows):
    valid = sorted((r for r in rows if valid_probs(r)),
                   key=lambda r: r["probabilities"][str(r["prediction"])],
                   reverse=True)
    points = []
    i = errors = 0
    area = 0.0
    while i < len(valid):
        threshold = valid[i]["probabilities"][str(valid[i]["prediction"])]
        j = i
        while j < len(valid):
            r = valid[j]
            if r["probabilities"][str(r["prediction"])] != threshold:
                break
            errors += int(not r["correct"])
            j += 1
        risk = errors / j
        area += risk * (j - i) / len(valid)
        points.append({"threshold": threshold, "coverage_valid": j / len(valid),
                       "coverage_all": j / len(rows), "risk": risk})
        i = j
    return {"n_valid": len(valid), "max_coverage": len(valid) / len(rows) if rows else None,
            "aurc": area if valid else None, "curve": points}

def mcnemar(a, b):
    wins = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    losses = sum(not x["correct"] and y["correct"] for x, y in zip(a, b))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1))
            / 2**n) if n else 1.
    return {"n": len(a), "a_wins": wins, "b_wins": losses,
            "accuracy_difference": (wins-losses)/len(a), "p_raw": p}

def holm(rows):
    running = 0.
    for i, r in enumerate(sorted(rows, key=lambda x: x["p_raw"])):
        running = max(running, min(1., (len(rows)-i)*r["p_raw"]))
        r.update(p_holm=running, significant_05=running < .05)

def bootstrap(a, b, reps):
    groups = defaultdict(list)
    for x, y in zip(a, b):
        require(bool(x.get("family")), f"Missing family: {x['id']}")
        groups[x["family"]].append(int(x["correct"])-int(y["correct"]))
    clusters = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(2026)
    estimates = []
    for _ in range(reps):
        chosen = rng.choices(clusters, k=len(clusters))
        estimates.append(sum(x[0] for x in chosen)/sum(x[1] for x in chosen))
    estimates.sort()
    return {"n": len(a), "clusters": len(clusters), "replicates": reps,
            "difference": sum(x[0] for x in clusters)/sum(x[1] for x in clusters),
            "ci95_lower": estimates[int(.025*reps)],
            "ci95_upper": estimates[min(reps-1, int(.975*reps))]}

def missing_audit(rows):
    counts = Counter()
    examples = []
    for r in rows:
        if r["status"] != "incomplete":
            continue
        counts["incomplete_tasks"] += 1
        top = [x for x in r.get("top_logprobs", [])
               if isinstance(x.get("token"), str)
               and isinstance(x.get("logprob"), (int, float))
               and math.isfinite(x["logprob"])]
        tokens = [x["token"] for x in top]
        fully_rescuable = True
        for label in r.get("missing_labels", []):
            counts["missing_label_instances"] += 1
            if label in tokens:
                category = "exact_token_present"
            elif any(t.strip() == label for t in tokens):
                category = "whitespace_variant"
            elif any(t.strip().casefold() == label.casefold() for t in tokens):
                category = "case_or_whitespace_variant"
            else:
                category = "no_observed_matching_token"
                fully_rescuable = False
            counts[category] += 1
            examples.append({"id": r["id"], "label": label, "category": category,
                             "generated_text": r.get("generated_text")})
        if r.get("missing_labels") and fully_rescuable:
            counts["all_missing_labels_have_observed_variants"] += 1
    return dict(counts), examples

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=BASE / "results/overnight")
    parser.add_argument("--out", type=Path, default=BASE / "results/analysis")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    raw, out = args.raw, args.out
    require(args.bootstrap >= 100, "Use at least 100 bootstrap replicates")
    manifest = json.loads((raw / "environment.json").read_text())
    old_summary = json.loads((raw / "summary.json").read_text())
    models = manifest["models"]
    require(len(models) == len(set(models)) == 11 and manifest["task_count"] == N,
            "Unexpected model or task count")
    data = {}
    hashes = {}
    print("===== INTEGRITY AUDIT =====", flush=True)
    for model in models:
        safe = model.replace(":", "-").replace("/", "-")
        for method in METHODS:
            path = raw / f"{method}_{safe}.jsonl"
            records = load(path)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            data[method, model] = records
            for r in records.values():
                require(r["model"] == model and r["method"] == method,
                        f"Wrong model/method in {path}: {r['id']}")
                require(math.isfinite(r["latency_s"]) and r["latency_s"] >= 0,
                        f"Invalid latency: {path}: {r['id']}")
                correct = (r["status"] == "ok" and
                           str(r.get("prediction")) == str(r["expected"]))
                require(r["correct"] == correct, f"Incorrect correctness flag: {path}: {r['id']}")
                if method != "Z0" and r["status"] == "ok":
                    require(valid_probs(r), f"Invalid probabilities: {path}: {r['id']}")
            require(sum(r["correct"] for r in records.values()) ==
                    old_summary[f"{method}/{model}"]["correct"],
                    f"Summary mismatch: {path}")
            print(method, model, len(records), "records OK", flush=True)

    reference = data["Z0", models[0]]
    require(Counter(r["question_type"] for r in reference.values()) == TYPES,
            "Unexpected question-type totals")
    for (method, model), records in data.items():
        require(set(records) == set(reference), f"Task ID mismatch: {method}/{model}")
        for task_id, r in records.items():
            gold = reference[task_id]
            require(all(str(r[k]) == str(gold[k]) for k in ("expected", "question_type", "family")),
                    f"Task metadata mismatch: {task_id}")
            if valid_probs(r):
                require(set(r["probabilities"]) == set(map(str, gold["allowed_labels"])),
                        f"Label mismatch: {method}/{model}/{task_id}")

    out.mkdir(parents=True, exist_ok=True)
    print("PASS: 7,623 matched records", flush=True)
    metrics, common, pairwise, boot = [], [], [], []
    risk, missing, missing_examples, diagnostics = {}, {}, {}, {}
    pooled_a, pooled_b, pooled_ca, pooled_cb = [], [], [], []

    for model in models:
        aligned = {m: [data[m, model][i] for i in reference] for m in METHODS}
        for method, rows in aligned.items():
            valid = [r for r in rows if r["status"] == "ok"]
            result = {"model": model, "method": method, "n": len(rows),
                      "complete": len(valid), "coverage": len(valid)/N,
                      "strict_accuracy": mean([int(r["correct"]) for r in rows]),
                      "conditional_accuracy": mean([int(r["correct"]) for r in valid]),
                      "median_latency_s": statistics.median(r["latency_s"] for r in rows),
                      "status_counts": dict(Counter(r["status"] for r in rows)),
                      "by_type": {}}
            for kind in TYPES:
                subset = [r for r in rows if r["question_type"] == kind]
                result["by_type"][kind] = {"n": len(subset),
                    "accuracy": mean([int(r["correct"]) for r in subset]),
                    "coverage": mean([int(r["status"] == "ok") for r in subset])}
            if method != "Z0":
                result.update(calibration(rows))
                risk[f"{method}/{model}"] = risk_coverage(rows)
                result["aurc"] = risk[f"{method}/{model}"]["aurc"]
            metrics.append(result)

        a, b = aligned["Z1"], aligned["Z5"]
        matched = [(x, y) for x, y in zip(a, b) if valid_probs(x) and valid_probs(y)]
        ca, cb = [x for x, _ in matched], [y for _, y in matched]
        pooled_a.extend(a); pooled_b.extend(b)
        pooled_ca.extend(ca); pooled_cb.extend(cb)
        for method, rows in (("Z1", ca), ("Z5", cb)):
            common.append({"model": model, "method": method, "n_common": len(rows),
                           "accuracy": mean([int(r["correct"]) for r in rows]),
                           **calibration(rows), "aurc": risk_coverage(rows)["aurc"],
                           "median_latency_s": statistics.median(r["latency_s"] for r in rows)
                           if rows else None})
            risk[f"{method}/{model}/common"] = risk_coverage(rows)
        for m1, m2 in combinations(METHODS, 2):
            pairwise.append({"model": model, "contrast": f"{m1}-{m2}",
                             **mcnemar(aligned[m1], aligned[m2])})
        boot.append({"model": model, "contrast": "Z1-Z5-all",
                     **bootstrap(a, b, args.bootstrap)})
        if matched:
            pairwise.append({"model": model, "contrast": "Z1-Z5-common",
                             **mcnemar(ca, cb)})
            boot.append({"model": model, "contrast": "Z1-Z5-common",
                         **bootstrap(ca, cb, args.bootstrap)})
        missing[model], missing_examples[model] = missing_audit(b)
        summaries = [r.get("diagnostic_summary") or {} for r in a]
        coverage = [s["coverage_rate"] for s in summaries
                    if isinstance(s.get("coverage_rate"), (int, float))
                    and math.isfinite(s["coverage_rate"])]
        diagnostics[model] = {"diagnostic_summary_fields": dict(Counter(
            k for s in summaries for k in s)),
            "n_coverage_rates": len(coverage), "mean_binary_coverage_rate": mean(coverage),
            "records_below_full_binary_coverage": sum(x < 1 for x in coverage),
            "example_summary": next((s for s in summaries if s), {})}
        print("Analyzed", model, flush=True)

    groups = defaultdict(list)
    for row in pairwise:
        groups[row["contrast"]].append(row)
    for rows in groups.values():
        holm(rows)
    overall_bootstrap = {"all": bootstrap(pooled_a, pooled_b, args.bootstrap),
                         "common": bootstrap(pooled_ca, pooled_cb, args.bootstrap)
                         if pooled_ca else None}
    overall_common = {
        m: {**calibration(rows), "accuracy": mean([int(r["correct"]) for r in rows]),
            "aurc": risk_coverage(rows)["aurc"]}
        for m, rows in (("Z1", pooled_ca), ("Z5", pooled_cb))}
    overall = {}
    for m in METHODS:
        rows = [r for model in models for r in data[m, model].values()]
        overall[m] = {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                      "coverage": mean([int(r["status"] == "ok") for r in rows]),
                      "strict_accuracy": mean([int(r["correct"]) for r in rows])}
        if m != "Z0":
            overall[m].update(calibration(rows))

    artifacts = {"metrics": metrics, "common_case_metrics": common,
                 "overall_metrics": overall, "overall_common": overall_common,
                 "mcnemar_holm": pairwise, "family_bootstrap": boot,
                 "overall_family_bootstrap": overall_bootstrap,
                 "risk_coverage": risk, "missing_label_audit": missing,
                 "missing_label_examples": missing_examples,
                 "z1_diagnostics_audit": diagnostics,
                 "analysis_manifest": {"raw_sha256": hashes,
                    "bootstrap_replicates": args.bootstrap, "seed": 2026,
                    "cluster_field": "family", "brier": "sum over classes",
                    "ece": "10 fixed-width bins", "aurc": "tie-grouped, conditional on valid",
                    "holm": "separate family per contrast"}}
    for name, value in artifacts.items():
        dump(out / f"{name}.json", value)
    for name in ("metrics", "common_case_metrics", "mcnemar_holm", "family_bootstrap"):
        csv_write(out / f"{name}.csv", artifacts[name])
    for title, value in (("OVERALL METRICS", overall),
                         ("POOLED COMMON-CASE CALIBRATION", overall_common),
                         ("PAIRED FAMILY BOOTSTRAP", overall_bootstrap),
                         ("MISSING-LABEL AUDIT", missing),
                         ("Z1 BINARY COVERAGE DIAGNOSTICS", diagnostics),
                         ("HOLM-SIGNIFICANT COMPARISONS",
                          [r for r in pairwise if r["significant_05"]])):
        print(f"\n===== {title} =====")
        print(json.dumps(value, indent=2, ensure_ascii=False))
    print("\nANALYSIS COMPLETED:", out, flush=True)

if __name__ == "__main__":
    main()

