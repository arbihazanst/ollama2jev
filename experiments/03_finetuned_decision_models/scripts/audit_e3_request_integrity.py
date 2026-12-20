#!/usr/bin/env python3

import csv
import json
import hashlib
import importlib.util
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "consolidated"
DATA = Path.home() / "Research/jevbench/datasets/public"

KEEP_ALIVE = "10m"

runner_path = ROOT / "scripts/run_e3_native.py"

spec = importlib.util.spec_from_file_location(
    "e3_runner", runner_path
)

runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

tasks = runner.load_tasks(DATA, smoke=False)
task_map = {t["id"]: t for t in tasks}

assert len(task_map) == 231

registry = json.loads(
    (OUT / "model_registry.json").read_text()
)

assert len(registry) == 20
assert len({r["model"] for r in registry}) == 20

audit = []
details = []
failures = []

print("\n=== PER-TASK REQUEST INTEGRITY ===")

for entry in registry:

    model = entry["model"]
    path = ROOT / entry["source"]

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    # Retain the latest record for each task.
    latest = {r["id"]: r for r in rows}

    assert set(latest) == set(task_map), model

    passed = 0
    status_counts = Counter()

    for tid, task in task_map.items():

        record = latest[tid]

        body = runner.request_body(
            task, model, KEEP_ALIVE
        )

        expected_hash = runner.sha_json(body)

        checks = {
            "model": record["model"] == model,
            "task_id": record["id"] == tid,
            "request_hash": (
                record["request_sha256"]
                == expected_hash
            ),
            "expected": (
                record["expected"] == task["expected"]
            ),
            "primitive": (
                record["question_type"]
                == task["question"]["type"]
            ),
            "family": (
                record["family"] == task["family"]
            ),
            "split": (
                record["split"] == task["split"]
            ),
        }

        ok = all(checks.values())

        status_counts[record["status"]] += 1

        detail = {
            "model": model,
            "task_id": tid,
            "status": record["status"],
            "expected_sha256": expected_hash,
            "recorded_sha256": record["request_sha256"],
            "passed": ok,
            "failed_checks": ";".join(
                k for k, v in checks.items() if not v
            ),
        }

        details.append(detail)

        if ok:
            passed += 1
        else:
            failures.append(detail)

    result = {
        "model": model,
        "source": entry["source"],
        "raw_rows": len(rows),
        "unique_tasks": len(latest),
        "superseded_rows": len(rows) - len(latest),
        "passed": passed,
        "failed": len(latest) - passed,
        "status_counts": dict(status_counts),
        "raw_file_sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
    }

    audit.append(result)

    print(
        f"{model:38s} "
        f"{passed:3d}/231 "
        f"{'PASS' if passed == 231 else 'FAIL'}"
    )


# Dataset and runner fingerprints

fingerprints = {}

for path in [
    DATA / "easy.jsonl",
    DATA / "original.jsonl",
    DATA / "hard.jsonl",
    runner_path,
]:
    fingerprints[path.name] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


summary = {
    "checkpoints": len(audit),
    "expected_records": 4620,
    "audited_records": len(details),
    "passed_records": sum(r["passed"] for r in audit),
    "failed_records": len(failures),
    "keep_alive": KEEP_ALIVE,
    "fingerprints": fingerprints,
    "models": audit,
    "failures": failures,
}

json_path = OUT / "request_integrity_audit.json"

json_path.write_text(
    json.dumps(summary, indent=2) + "\n"
)

csv_path = OUT / "request_integrity_details.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(details[0])
    )
    writer.writeheader()
    writer.writerows(details)

print("\nSaved:", json_path)
print("Saved:", csv_path)

print("\n=== DATASET AND RUNNER FINGERPRINTS ===")

for name, digest in fingerprints.items():
    print(name, digest)

print("\n=== FINAL INTEGRITY SUMMARY ===")
print("Checkpoints:", len(audit))
print("Audited records:", len(details))
print("Passed records:", summary["passed_records"])
print("Failed records:", len(failures))

if failures:
    print(json.dumps(failures[:10], indent=2))

assert len(details) == 4620
assert not failures

print("\nALL PER-TASK REQUEST INTEGRITY CHECKS PASSED")
