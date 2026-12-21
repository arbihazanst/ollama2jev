#!/usr/bin/env python3
"""E6 reduced 600-task OpenDecisions: plan by default; --launch starts four private workers."""
import argparse
import shutil
import signal
import socket
import errno
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from collections import Counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--dataset-dir", type=Path, default=Path.home() / "opendecisions_external")
parser.add_argument("--models-dir", type=Path, default=Path("/usr/share/ollama/.ollama/models"))
parser.add_argument("--host", default="http://127.0.0.1:11434")
parser.add_argument("--run", action="store_true")
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--launch", action="store_true", help="Start four private Ollama daemons and workers")
parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--gpu-uuid", default="", help=argparse.SUPPRESS)
parser.add_argument("--gpus", default="0,1,2,3")
parser.add_argument("--base-port", type=int, default=11650)
parser.add_argument("--min-free-mib", type=int, default=28000)

args = parser.parse_args()
if args.smoke:
    parser.error("Reduced E6 uses its frozen subset; --smoke is not supported.")
ROOT = args.repo.resolve()
DATASET = args.dataset_dir.resolve()
HOST = args.host.rstrip("/")
if not HOST.startswith(("http://", "https://")):
    HOST = "http://" + HOST
BASE = ROOT / "experiments/06_single_request_baseline"
OUT = (args.output_dir or DATASET / "results" / "parallel4_reduced600").resolve()
SMOKE = args.smoke
# Controller: stdlib only; the original E1B-derived methods run in private workers.
EXPECTED_MODELS = ["qwen3.5:0.8b","qwen3.5:2b","qwen3.5:4b","qwen3.5:9b",
                   "qwen3.8:latest","llama3.2:1b","llama3.2:3b","granite4.2:3b",
                   "granite4.2:8b","gemma4:e2b","gemma4:e4b"]
EXPECTED_METHODS = ["Z5","Z0","Z1"]

def utc():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)

# Prespecified external validation sample. No prediction, model score, answer
# value or observed correctness enters selection; only metadata and IDs.
SAMPLE_PROTOCOL = "e6-reduced600-group-stratified-v1"
SAMPLE_SEED = "ollama2jev-e6-r1-20261221"
TYPE_TARGET = {"choice":300,"noul":150,"score":150}
TARGET_N = sum(TYPE_TARGET.values())

def sample_group(t):
    group=t.get("group")
    if group is None or group=="" or group==[]:
        return ("singleton",str(t["id"]))
    return ("group",json.dumps(group,ensure_ascii=False,sort_keys=True))

def sample_kind(t):
    return t["question"]["type"]

def sample_cell(t):
    return (sample_kind(t), str(t.get("tier","unknown")), str(t.get("label_source","unknown")))

def sample_rank(key):
    return hashlib.sha256((SAMPLE_SEED+"|"+json.dumps(key,ensure_ascii=False)).encode()).hexdigest()

def select_reduced(rows):
    if len(rows)!=2352 or len({t["id"] for t in rows})!=2352:
        raise RuntimeError("Expected the pinned 2352-task external benchmark")
    full_types=Counter(map(sample_kind,rows))
    if full_types!={"choice":1178,"noul":586,"score":588}:
        raise RuntimeError(f"Unexpected task types: {full_types}")
    if sum(bool(t.get("target_probs")) for t in rows)!=129:
        raise RuntimeError("Expected 129 exact-probability items")
    groups={}
    for t in rows:
        groups.setdefault(sample_group(t),[]).append(t)
    # Largest-remainder proportional allocation within each type over
    # difficulty × label-source cells, with deterministic tie-breaking.
    full_cells=Counter(map(sample_cell,rows))
    cell_target={}
    for kind,n in TYPE_TARGET.items():
        cells=[c for c in full_cells if c[0]==kind]
        for c in cells:
            cell_target[c]=n*full_cells[c]//full_types[kind]
        remaining=n-sum(cell_target[c] for c in cells)
        for c in sorted(cells,key=lambda c:(-(n*full_cells[c]%full_types[kind]),sample_rank(c)))[:remaining]:
            cell_target[c]+=1
    # Include every exact-probability item (and its entire related group)
    # so TVD can be measured against all 129 known distributions.
    chosen={key for key,items in groups.items() if any(t.get("target_probs") for t in items)}
    forced=set(chosen)
    type_counts=Counter();cell_counts=Counter();total=0
    descriptors={}
    for key,items in groups.items():
        tc=Counter(map(sample_kind,items));cc=Counter(map(sample_cell,items))
        descriptors[key]=(len(items),tc,cc,sample_rank(key))
        if key in chosen:
            type_counts.update(tc);cell_counts.update(cc);total+=len(items)
    if total>TARGET_N:
        raise RuntimeError(f"Exact-probability group closure alone is {total} tasks; review design.")
    remaining={k:v for k,v in descriptors.items() if k not in chosen}
    # Greedy group allocation: first minimize task-type quota violation,
    # then difficulty/source quota error. Equal scores use seeded ID hash.
    # Incremental weighted-square error improvements avoid reading answers.
    def gain(counts,targets,delta):
        return sum((2*(targets[k]-counts[k])*d-d*d)/(targets[k]+1) for k,d in delta.items())
    while total<TARGET_N:
        fits=[]; relaxed=[]
        for key,(size,tc,cc,rank) in remaining.items():
            if total+size>TARGET_N:
                continue
            score=(4*gain(type_counts,TYPE_TARGET,tc)+gain(cell_counts,cell_target,cc))/size
            entry=(-score,rank,key)
            relaxed.append(entry)
            if all(type_counts[k]+d<=TYPE_TARGET[k] for k,d in tc.items()):
                fits.append(entry)
        if not (fits or relaxed):
            break
        _,_,key=min(fits or relaxed)
        size,tc,cc,_=remaining.pop(key)
        chosen.add(key);total+=size;type_counts.update(tc);cell_counts.update(cc)
    # Preserve group integrity over exact equality to nominal target.
    if not 590<=total<=600:
        raise RuntimeError(f"Group-preserving sample size {total} outside 590–600; review design.")
    selected=[t for t in rows if sample_group(t) in chosen]
    ids=[t["id"] for t in selected]
    if len(ids)!=total or sum(bool(t.get("target_probs")) for t in selected)!=129:
        raise RuntimeError("Subset integrity failure")
    if any(sum(sample_group(t)==key for t in selected)!=len(groups[key]) for key in chosen):
        raise RuntimeError("Related group was split")
    def counts_by(name,items):
        return dict(sorted(Counter(str(t.get(name,"unknown")) for t in items).items()))
    def cell_list(counts):
        return [{"type":c[0],"tier":c[1],"label_source":c[2],"count":n} for c,n in sorted(counts.items())]
    meta={
        "protocol":SAMPLE_PROTOCOL,"seed":SAMPLE_SEED,"nominal_task_count":TARGET_N,
        "actual_task_count":len(selected),"full_task_count":len(rows),
        "type_targets":TYPE_TARGET,"actual_type_counts":dict(sorted(type_counts.items())),
        "tier_counts":counts_by("tier",selected),"label_source_counts":counts_by("label_source",selected),
        "language_counts":counts_by("language",selected),
        "full_strata":cell_list(full_cells),"target_strata":cell_list(cell_target),
        "actual_strata":cell_list(cell_counts),"group_units_selected":len(chosen),
        "forced_exact_probability_group_units":len(forced),
        "tasks_in_forced_groups":sum(len(groups[k]) for k in forced),
        "exact_probability_items":129,
        "task_ids":ids,
        "task_ids_sha256":hashlib.sha256(json.dumps(ids,ensure_ascii=False).encode()).hexdigest(),
        "inclusion_note":"All exact-probability task groups included before quota allocation; enriched stratified subset, not a proportional random sample of the full benchmark. No gold answer or model prediction used for selection.",
        "strata_note":"Targets proportional within type across difficulty × label source; whole-group selection can yield deviations. Groups retained irrespective of GPU shard.",
    }
    return selected,meta

def record_sample(meta):
    OUT.mkdir(parents=True,exist_ok=True)
    meta=dict(meta, dataset_revision=(DATASET/"dataset_revision.txt").read_text().strip(),
        dataset_sha256=hashlib.sha256((DATASET/"opendecisions.jsonl").read_bytes()).hexdigest())
    path=OUT/"sample_manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=meta:
            raise RuntimeError("Existing subset differs; refusing to overwrite sample manifest.")
    else:
        atomic_json(path,meta)
    print("SAMPLE:",meta["actual_task_count"],"tasks; type:",meta["actual_type_counts"],flush=True)
    print("TIERS:",meta["tier_counts"],"LABEL SOURCES:",meta["label_source_counts"],flush=True)
    print("EXACT PROBABILITY ITEMS:",meta["exact_probability_items"],"GROUP UNITS:",meta["group_units_selected"],flush=True)
    print("SUBSET SHA256:",meta["task_ids_sha256"],"SAVED:",path,flush=True)
    return meta

def read_dataset():
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=DATASET,check=True)
    with (DATASET/"opendecisions.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return select_reduced(rows)

def checked_manifests():
    archive=json.loads((BASE/"results/overnight/environment.json").read_text())
    digests=archive["model_digests"]
    if set(digests)!=set(EXPECTED_MODELS):
        raise RuntimeError("E1B model archive does not match expected 11 tags")
    root=args.models_dir.resolve()
    manifests={}
    for tag in EXPECTED_MODELS:
        name,version=tag.split(":")
        relative=Path("manifests/registry.ollama.ai/library")/name/version
        expected=digests[tag].removeprefix("sha256:")
        if len(expected)!=64 or any(c not in "0123456789abcdef" for c in expected):
            raise RuntimeError("Invalid archived digest")
        for path in (root/relative,root/"blobs"/("sha256-"+expected)):
            if path.is_file() and path.stat().st_size<16*1024*1024:
                raw=path.read_bytes()
                if hashlib.sha256(raw).hexdigest()==expected: break
        else:
            raise RuntimeError(f"No exact archived manifest for {tag}")
        doc=json.loads(raw)
        refs=[doc["config"]]+doc["layers"]
        blobs={}
        for ref in refs:
            digest=ref["digest"]
            if not digest.startswith("sha256:") or len(digest)!=71 or any(c not in "0123456789abcdef" for c in digest[7:]):
                raise RuntimeError(f"Invalid blob reference in {tag}")
            leaf=digest.replace(":","-",1)
            source=(root/"blobs"/leaf).resolve()
            if not source.is_file() or source.stat().st_size!=ref["size"]:
                raise RuntimeError(f"Missing/wrong-size blob: {tag} {leaf}")
            blobs[leaf]=source
        manifests[tag]=(relative,raw,blobs)
    return digests,manifests

def make_store(dest, manifests):
    (dest/"blobs").mkdir(parents=True,exist_ok=True)
    for relative,raw,blobs in manifests.values():
        target=dest/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=raw:
            raise RuntimeError(f"Private manifest changed: {target}")
        if not target.exists():
            target.write_bytes(raw)
        for name,source in blobs.items():
            target=dest/"blobs"/name
            if target.is_symlink():
                if target.resolve()!=source:
                    raise RuntimeError(f"Private blob link changed: {target}")
            elif target.exists():
                raise RuntimeError(f"Unexpected file in private store: {target}")
            else:
                target.symlink_to(source)

def e5_active():
    # Read only our server's process arguments, without matching grep or shell text.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit(): continue
        try:
            argv=(proc/"cmdline").read_bytes().split(b"\0")
        except (OSError,PermissionError):
            continue
        if any(v.rsplit(b"/",1)[-1] in (b"run_e5_mixed_shared.py",b"run_e5_mixed.py") for v in argv):
            return int(proc.name)
    return None

def gpu_inventory():
    data=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.total,memory.free","--format=csv,noheader,nounits"],text=True)
    out={}
    for line in data.splitlines():
        idx,uuid,name,total,free=[v.strip() for v in line.split(",")]
        out[int(idx)]={"index":int(idx),"uuid":uuid,"name":name,"total_mib":int(total),"free_mib":int(free)}
    return out

def verify_ports(ports):
    sockets=[]
    try:
        for port in ports:
            s=socket.socket()
            sockets.append(s)
            s.bind(("127.0.0.1",port))
    finally:
        for s in sockets: s.close()

def endpoint(port,path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}",timeout=5) as r:
        return json.load(r)

def wait_daemon(proc,port,digests):
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Private Ollama exited, port {port}, rc {proc.returncode}")
        try:
            version=endpoint(port,"/api/version")
            tags={m["name"]:m["digest"] for m in endpoint(port,"/api/tags")["models"]}
        except (OSError,ValueError):
            time.sleep(1)
            continue
        if tags!=digests:
            raise RuntimeError(f"Private daemon {port} model digests differ from archive: {tags}")
        return version
    raise TimeoutError(f"Private daemon port {port} did not become ready")

def terminate_owned(procs):
    # Only child process groups spawned by this controller. Never stop host Ollama or containers.
    for p in procs:
        if p.poll() is None:
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
    deadline=time.monotonic()+20
    for p in procs:
        try: p.wait(timeout=max(0.1,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()

def model_filename(method,model):
    return method+"_"+model.replace(":","-").replace("/","-")+".jsonl"

def merged_results(rows, devices):
    dest=OUT/"merged"
    dest.mkdir(exist_ok=True)
    counts={}
    for method in EXPECTED_METHODS:
        for model in EXPECTED_MODELS:
            name=model_filename(method,model)
            records={}
            for index,device in enumerate(devices):
                shard_rows=rows[index::4]
                expected={r["id"]:r for r in shard_rows}
                seen=set()
                source=OUT/f"shard{index}"/name
                with source.open(encoding="utf-8") as f:
                    for line in f:
                        r=json.loads(line)
                        tid=r["id"]
                        if (tid in records or tid not in expected or r.get("method")!=method or r.get("model")!=model
                            or r.get("shard")!=index or r.get("gpu_uuid")!=device["uuid"]
                            or str(r.get("expected"))!=str(expected[tid]["expected"])):
                            raise RuntimeError(f"Invalid or duplicate record {source}: {tid}")
                        records[tid]=r
                        seen.add(tid)
                if seen!=set(expected):
                    raise RuntimeError(f"Missing rows in {source}: {len(set(expected)-seen)}")
            tmp=dest/(name+".tmp")
            with tmp.open("w",encoding="utf-8") as f:
                for item in rows:
                    f.write(json.dumps(records[item["id"]],ensure_ascii=False,allow_nan=False)+"\n")
            tmp.replace(dest/name)
            states=Counter(r["status"] for r in records.values())
            counts[f"{method}/{model}"]={"scheduled":len(rows),"recorded":len(records),
                "complete":states["ok"],"coverage":states["ok"]/len(rows),
                "correct":sum(bool(r["correct"]) for r in records.values()),
                "strict_accuracy":sum(bool(r["correct"]) for r in records.values())/len(rows),
                "status_counts":dict(states)}
    total=sum(v["recorded"] for v in counts.values())
    if total!=len(rows)*33:
        raise RuntimeError("Unexpected merged result count")
    atomic_json(dest/"summary.json",counts)
    atomic_json(dest/"complete.json",{"records":total,"files":33,"finished_utc":utc(),
      "note":"All scheduled outcomes recorded; incomplete/error outcomes are not successful decisions."})
    print(f"MERGE PASS: {total} records; {dest}",flush=True)

def controller():
    indices=[int(x) for x in args.gpus.split(",")]
    if len(indices)!=4 or len(set(indices))!=4:
        raise ValueError("Select exactly four distinct GPU indices")
    ports=list(range(args.base_port,args.base_port+4))
    if ports[0]<1024 or ports[-1]>65535:
        raise ValueError("Invalid private port range")
    if args.min_free_mib<0:
        raise ValueError("Invalid free memory threshold")
    rows, sample=read_dataset()
    digests,manifests=checked_manifests()
    sample=record_sample(sample)
    print("PLAN:",len(rows),"tasks × 11 models × 3 methods =",len(rows)*33,"decisions",flush=True)
    for i,(gpu,port) in enumerate(zip(indices,ports)):
        print(f"Shard {i}: GPU {gpu}, port {port}, {len(rows[i::4])} tasks, {33*len(rows[i::4])} decisions")
    if not args.launch:
        print("PLAN PASS. Archived manifests and referenced blob sizes checked; no daemon started, no GPU inference.")
        return 0
    if (pid:=e5_active()) is not None:
        raise RuntimeError(f"E5 is active (PID {pid}); refusing to start E6")
    inventory=gpu_inventory()
    devices=[inventory[i] for i in indices]
    for gpu in devices:
        if gpu["free_mib"]<args.min_free_mib:
            raise RuntimeError(f"GPU {gpu['index']} free memory {gpu['free_mib']} MiB below threshold; no jobs stopped")
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/".controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify_ports(ports)
    # Verify existing schedule is identical before launching/resuming; keep prior results unchanged.
    identity={"protocol":"e6-reduced600-parallel4-v1","sample_ids_sha256":sample["task_ids_sha256"],"sample_protocol":SAMPLE_PROTOCOL,"dataset_revision":(DATASET/"dataset_revision.txt").read_text().strip(),
      "dataset_sha256":hashlib.sha256((DATASET/"opendecisions.jsonl").read_bytes()).hexdigest(),
      "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
      "model_digests":digests,"gpu_uuids":[d["uuid"] for d in devices],"ports":ports,
      "task_ids":[t["id"] for t in rows],"methods":EXPECTED_METHODS,"smoke":args.smoke,
      "assignment":"dataset_order_stride4","num_parallel":1,"max_loaded_models":1}
    manifest=OUT/"parallel_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())!=identity: raise RuntimeError("Parallel schedule changed; choose new output directory")
    else:
        atomic_json(manifest,identity)
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + str(os.getpid())
    logs=OUT/"logs"/run_id
    logs.mkdir(parents=True)
    print("Logs:",logs,flush=True)
    atomic_json(logs/"startup.json",{"utc":utc(),"gpu_inventory":devices,
        "compute_processes":subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory","--format=csv,noheader"],text=True),
        "shared_gpu_warning":"Concurrent host resources and existing GPU clients may affect latency; not isolated."})
    owned=[]; workers=[]; daemons=[]; handles=[]
    def on_signal(sig,frame):
        raise KeyboardInterrupt(f"Received signal {sig}")
    signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal)
    try:
        for index,(dev,port) in enumerate(zip(devices,ports)):
            store=OUT/"private_model_stores"/f"shard{index}"
            make_store(store,manifests)
            daemon_env=os.environ.copy()
            daemon_env.update({"CUDA_VISIBLE_DEVICES":dev["uuid"],"OLLAMA_HOST":f"127.0.0.1:{port}",
                "OLLAMA_MODELS":str(store),"OLLAMA_NOPRUNE":"true","OLLAMA_NUM_PARALLEL":"1",
                "OLLAMA_MAX_LOADED_MODELS":"1","OLLAMA_KEEP_ALIVE":"10m"})
            atomic_json(logs/f"daemon{index}_config.json", {k:daemon_env.get(k) for k in
                ("CUDA_VISIBLE_DEVICES","OLLAMA_HOST","OLLAMA_MODELS","OLLAMA_NOPRUNE",
                 "OLLAMA_NUM_PARALLEL","OLLAMA_MAX_LOADED_MODELS","OLLAMA_KEEP_ALIVE",
                 "OLLAMA_CONTEXT_LENGTH","OLLAMA_FLASH_ATTENTION","OLLAMA_KV_CACHE_TYPE",
                 "OLLAMA_SCHED_SPREAD","OLLAMA_GPU_OVERHEAD","OLLAMA_LLM_LIBRARY")})
            fp=(logs/f"daemon{index}.log").open("w");handles.append(fp)
            p=subprocess.Popen(["ollama","serve"],env=daemon_env,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            owned.append(p); daemons.append(p)
            version=wait_daemon(p,port,digests)
            print(f"Private GPU {dev['index']} ready, PID {p.pid}, port {port}, {version}",flush=True)
        # Launch only after all four independent daemons verified exact archive digests.
        for index,(dev,port) in enumerate(zip(devices,ports)):
            cmd=[sys.executable,"-u",str(Path(__file__).resolve()),"--worker","--run","--repo",str(ROOT),
                 "--dataset-dir",str(DATASET),"--models-dir",str(OUT/"private_model_stores"/f"shard{index}"),
                 "--output-dir",str(OUT/f"shard{index}"),"--host",f"http://127.0.0.1:{port}",
                 "--shard",str(index),"--gpu-uuid",dev["uuid"]]
            if args.smoke: cmd.append("--smoke")
            fp=(logs/f"worker{index}.log").open("w");handles.append(fp)
            p=subprocess.Popen(cmd,stdout=fp,stderr=subprocess.STDOUT,start_new_session=True)
            workers.append(p);owned.append(p)
        start=time.monotonic()
        ticks=0
        while True:
            codes=[p.poll() for p in workers]
            if any(c is not None and c!=0 for c in codes):
                raise RuntimeError(f"Worker failure {codes}; see {logs}; saved records retained")
            if all(c==0 for c in codes):
                break
            if any(p.poll() is not None for p in daemons):
                raise RuntimeError(f"Ollama private daemon exited; see {logs}")
            if ticks%12==0:
                print(f"RUNNING {time.monotonic()-start:.0f}s: worker exit codes {codes}",flush=True)
                snapshot={"utc":utc(),"worker_exit_codes":codes,"gpu_inventory":list(gpu_inventory().values()),"ollama_residency":[]}
                for port in ports:
                    try:
                        snapshot["ollama_residency"].append({"port":port,"response":endpoint(port,"/api/ps")})
                    except (OSError,ValueError) as e:
                        snapshot["ollama_residency"].append({"port":port,"error":str(e)})
                with (logs/"telemetry.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(snapshot,ensure_ascii=False)+"\n")
            ticks+=1
            time.sleep(5)
        merged_results(rows,devices)
        return 0
    finally:
        terminate_owned(workers)
        terminate_owned(daemons)
        for h in handles: h.close()
        print("Stopped only E6-owned child processes; other services untouched.",flush=True)

if not args.worker:
    if args.run:
        parser.error("Use --launch, not --run, for the four-GPU controller")
    raise SystemExit(controller())
if not args.run or not 0 <= args.shard < 4 or not args.gpu_uuid:
    parser.error("Invalid private worker invocation")

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"),
                str(ROOT / "experiments/02_zero_shot_ablation/scripts"),
                str(BASE / "scripts")]
import run_z0_zero_shot as z0
import run_ollama2jev_jevbench as z1
import audit_e1b_tokenizers as audit
from ollama import Client
from llm2jev import OllamaBackend, LLM2Jev, JevRequest

MODELS = z0.MODELS
METHODS = ["Z5", "Z0", "Z1"]
CLIENT = Client(host=HOST, timeout=300)
TASKS = []
ALL_TASKS = []

def load_tasks():
    subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=DATASET, check=True)
    revision = (DATASET / "dataset_revision.txt").read_text().strip()
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Invalid pinned dataset revision")
    tasks = [json.loads(line) for line in (DATASET / "opendecisions.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    counts = Counter(t["question"]["type"] for t in tasks)
    if len(tasks) != 2352 or counts != {"choice":1178,"noul":586,"score":588}:
        raise ValueError(f"Unexpected dataset: {len(tasks)}, {counts}")
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate IDs")
    max_labels = 0
    probability_items = 0
    for t in tasks:
        labels = z0.label_set(t)
        expected = str(t["expected"])
        if len(labels) != len(set(labels)) or set(labels) != set(map(str,t["labels"])) or expected not in labels:
            raise ValueError(f"Label mismatch: {t['id']}")
        if not 2 <= len(labels) <= 7:
            raise ValueError(f"Unsupported option count: {t['id']}")
        max_labels = max(max_labels, len(labels))
        p = t.get("target_probs")
        if p:
            probability_items += 1
        # Validate every request using the real adapter schema without calling Ollama.
        try:
            q = z1.make_question(t["question"])
            JevRequest(model=MODELS[0], state=t["state"], questions={"decision":q})
            z0.make_messages(t)
        except Exception as e:
            raise ValueError(f"Adapter schema mismatch at {t['id']}: {e}") from e
    if probability_items != 129:
        raise ValueError(f"Expected 129 exact-probability items; got {probability_items}")
    print("DATASET:", len(tasks), dict(counts), "max labels:", max_labels,
          "target-probability items:", probability_items, "revision:", revision, flush=True)
    print("LABEL SOURCES:", dict(Counter(t["label_source"] for t in tasks)), flush=True)
    return tasks

def model_vocab(root, tag, expected):
    # Content-addressed archived manifest fallback for installations whose tag
    # manifest differs from the Ollama API digest (previously seen in E1B).
    tag_path = audit.manifest_for(root, tag)
    expected = expected.removeprefix("sha256:")
    candidates = [tag_path, root / "blobs" / ("sha256-" + expected)]
    for path in candidates:
        if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            break
    else:
        raise ValueError(f"No content-verified manifest for {tag}")
    manifest = json.loads(data)
    layers = [x for x in manifest["layers"] if x["mediaType"] == "application/vnd.ollama.image.model"]
    if len(layers) != 1:
        raise ValueError(f"Unexpected model layers: {tag}")
    layer = layers[0]
    digest = layer["digest"]
    if not digest.startswith("sha256:") or len(digest) != 71 or any(c not in "0123456789abcdef" for c in digest[7:]):
        raise ValueError("Malformed model layer digest")
    blob = root / "blobs" / digest.replace(":","-",1)
    if blob.stat().st_size != layer["size"]:
        raise ValueError(f"Model layer size mismatch: {tag}")
    vocab = audit.read_meta(blob)["tokenizer.ggml.tokens"]
    result = {letter:[i for i, token in enumerate(vocab) if token == letter] for letter in "ABCDEFG"}
    if not all(len(v) == 1 for v in result.values()) or len({v[0] for v in result.values()}) != 7:
        raise ValueError(f"Exact A-G vocabulary eligibility failed: {tag}: {result}")
    return {"manifest_sha256":expected, "model_layer":digest, "manifest_source":str(path),
            "exact_raw_vocab_ids":{k:v[0] for k,v in result.items()},
            "runtime_token_id_verified":False, "tensor_payload_rehashed":False}

def eligibility(env):
    archived = json.loads((BASE / "results/overnight/environment.json").read_text())
    if env["model_digests"] != archived["model_digests"]:
        raise ValueError("Current Ollama model digests differ from original E1B; do not mix versions")
    out = {}
    for model in MODELS:
        out[model] = model_vocab(args.models_dir, model, env["model_digests"][model])
        print(model, "PASS A-G", out[model]["exact_raw_vocab_ids"], flush=True)
    return out

def api_get(path):
    with urllib.request.urlopen(HOST + path, timeout=30) as r:
        return json.load(r)

def sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()

def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)

def command(*args):
    return subprocess.check_output(
        args, text=True, cwd=ROOT
    ).strip()

def environment():
    tags = {
        m["name"]: m["digest"]
        for m in api_get("/api/tags")["models"]
    }
    missing = [m for m in MODELS if m not in tags]
    if missing:
        raise RuntimeError(f"Missing model tags: {missing}")

    return {
        "git_commit": command("git", "rev-parse", "HEAD"),
        "ollama_version": api_get("/api/version"),
        "model_digests": {m: tags[m] for m in MODELS},
        "dataset_revision": (DATASET / "dataset_revision.txt").read_text().strip(),
        "dataset_sha256": {p:hashlib.sha256((DATASET/p).read_bytes()).hexdigest() for p in ("opendecisions.jsonl","score.py","predict_letters.py","README.md")},
        "protocol": "e6-opendecisions-reduced600-e1b-v1",
        "task_ids_sha256": sha256(dump([t["id"] for t in TASKS])),
        "shard": args.shard, "gpu_uuid": args.gpu_uuid, "execution": "parallel4_private_single_gpu",
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "models": MODELS,
        "task_count": len(TASKS),
        "dependency_versions": {p: __import__("importlib.metadata", fromlist=["version"]).version(p) for p in ("ollama","pydantic","jinja2")},
        "methods": METHODS,
        "host": HOST,
        "temperature": 0,
        "seed_z0_z5": 0,
        "top_logprobs": 20,
        "smoke": SMOKE
    }

def make_record(task, model, method):
    return {
        "id": task["id"],
        "family": task.get("family"),
        "question_type": task["question"]["type"],
        "model": model,
        "method": method,
        "expected": str(task["expected"]),
        "correct": False,
        "status": "error"
    }

def run_z5(task, model):
    record = make_record(task, model, "Z5")
    labels = z0.label_set(task)

    if len(labels) > 26:
        raise ValueError("More than 26 options")

    mapping = {
        chr(65 + i): str(label)
        for i, label in enumerate(labels)
    }

    spec = task["question"]
    criteria = spec.get("criteria")
    kind = spec["type"]

    descriptions = []
    for code, label in mapping.items():
        if kind == "choice":
            desc = criteria[label]
        elif kind == "score":
            desc = criteria[int(label)]
        else:
            key = "true" if label == "yes" else "false"
            desc = (criteria or {}).get(
                key, "The proposition is " + key
            )
        descriptions.append(
            f"{code}: {label} — {z0.as_text(desc)}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Solve the structured decision task. "
                "Output exactly one allowed capital letter. "
                "Do not explain your answer."
            )
        },
        {
            "role": "user",
            "content": (
                f"Question type: {kind}\n\n"
                f"Instructions:\n"
                f"{z0.as_text(spec.get('instructions'))}\n\n"
                f"State / evidence:\n"
                f"{z0.as_text(task['state'])}\n\n"
                "Allowed options:\n"
                + "\n".join(descriptions)
                + "\n\nRespond with exactly one option letter."
            )
        }
    ]

    record.update({
        "mapping": mapping,
        "messages": messages,
        "prompt_sha256": sha256(dump(messages)),
        "prompt_version": "z5-option-label-v1"
    })

    start = time.perf_counter()

    try:
        response = CLIENT.chat(
            model=model,
            messages=messages,
            stream=False,
            think=False,
            logprobs=True,
            top_logprobs=20,
            keep_alive="10m",
            options={
                "temperature": 0,
                "seed": 0,
                "num_predict": 1
            }
        )
        record["latency_s"] = time.perf_counter() - start

        raw = response.model_dump(mode="json")
        record["raw_response"] = raw

        positions = raw.get("logprobs") or []
        top = (
            positions[0].get("top_logprobs") or []
            if positions else []
        )

        record["top_logprobs"] = top
        record["generated_text"] = (
            raw.get("message", {}).get("content")
        )

        # Strict primary verbalizer: exact capital letter.
        # Do not silently merge case or whitespace variants.
        scores = {}

        for item in top:
            token = item.get("token")
            lp = item.get("logprob")
            if token in mapping and isinstance(lp, (int, float)):
                if math.isfinite(lp):
                    scores[token] = float(lp)

        missing = [code for code in mapping if code not in scores]
        record["missing_labels"] = missing
        record["label_logprobs"] = scores

        if missing:
            record["status"] = "incomplete"
            return record

        peak = max(scores.values())
        weights = {
            code: math.exp(lp - peak)
            for code, lp in scores.items()
        }
        total = sum(weights.values())

        probs = {
            mapping[code]: weights[code] / total
            for code in mapping
        }

        prediction = max(probs, key=probs.get)

        record.update({
            "status": "ok",
            "probabilities": probs,
            "prediction": prediction,
            "correct": prediction == record["expected"],
            "confidence": probs[prediction],
            "input_tokens": raw.get("prompt_eval_count"),
            "output_tokens": raw.get("eval_count")
        })

    except Exception as exc:
        record.update({
            "latency_s": time.perf_counter() - start,
            "error": f"{type(exc).__name__}: {exc}"
        })

    return record

def run_z1(task, model, backend):
    record = make_record(task, model, "Z1")
    start = time.perf_counter()

    try:
        kind = task["question"]["type"]
        question = z1.make_question(task["question"])

        request = JevRequest(
            model=model,
            state=task["state"],
            questions={"decision": question}
        )

        response = LLM2Jev(
            backend=backend
        ).evaluate(request)

        answer = response.answers["decision"]
        prediction = str(z1.extract_prediction(answer, kind))

        if kind == "noul":
            p = float(answer.noul)
            probs = {"yes": p, "no": 1 - p}
        else:
            probs = {
                str(k): float(v)
                for k, v in answer.probabilities.items()
            }

        expected_labels = set(map(str, z0.label_set(task)))
        valid = (
            set(probs) == expected_labels
            and all(math.isfinite(p) and p >= 0
                    for p in probs.values())
            and abs(sum(probs.values()) - 1) < 1e-5
        )

        record.update({
            "status": "ok" if valid else "incomplete",
            "prediction": prediction,
            "probabilities": probs,
            "correct": valid and prediction == record["expected"],
            "diagnostics": backend.get_diagnostics(),
            "diagnostic_summary": backend.diagnostic_summary(),
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens
        })

    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["latency_s"] = time.perf_counter() - start
    return record

def existing(path):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError(f"Duplicate record in {path}: {row['id']}")
        rows[row["id"]] = row
    return rows

def summary(rows):
    n = len(TASKS)
    complete = [r for r in rows if r["status"] == "ok"]
    latencies = [
        r["latency_s"] for r in rows
        if isinstance(r.get("latency_s"), (int, float))
    ]
    return {
        "scheduled": n,
        "recorded": len(rows),
        "complete": len(complete),
        "coverage": len(complete) / n,
        "correct": sum(bool(r["correct"]) for r in rows),
        "strict_accuracy": sum(
            bool(r["correct"]) for r in rows
        ) / n,
        "status_counts": dict(Counter(
            r["status"] for r in rows
        )),
        "median_latency_s": (
            statistics.median(latencies)
            if latencies else None
        )
    }

def main():
    global TASKS, ALL_TASKS
    if command("git", "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files changed in the E6 worktree; use a clean checkout")
    ALL_TASKS = load_tasks()
    TASKS, sample = select_reduced(ALL_TASKS)
    recorded = json.loads((OUT.parent/"sample_manifest.json").read_text(encoding="utf-8"))
    if sample["task_ids"] != recorded["task_ids"] or sample["task_ids_sha256"] != recorded["task_ids_sha256"]:
        raise RuntimeError("Worker sample differs from frozen controller selection")
    TASKS = TASKS[args.shard::4]
    env = environment()
    env["tokenizer_audit"] = eligibility(env)
    print(f"PREFLIGHT PASS: {len(MODELS)} models, {len(TASKS)} selected tasks, {len(TASKS)*len(MODELS)*len(METHODS)} decisions.", flush=True)
    if not args.run:
        print("No inference performed. Use --run only after E5B finishes.", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".runner.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("An E6 runner is already using this output directory")

    manifest = OUT / "environment.json"

    if manifest.exists():
        if json.loads(manifest.read_text()) != env:
            raise RuntimeError(
                "Environment changed. Use a new result directory."
            )
    else:
        manifest.write_text(dump(env) + "\n")

    summaries = {}

    print(
        f"START: {len(MODELS)} models, "
        f"{len(TASKS)} tasks, methods={METHODS}",
        flush=True
    )

    for method in METHODS:
        for model in MODELS:
            name = z0.safe_model_name(model)
            path = OUT / f"{method}_{name}.jsonl"
            previous = existing(path)
            known = {t["id"]:t for t in TASKS}
            for task_id, row in previous.items():
                if (task_id not in known or row["model"] != model or row["method"] != method
                    or str(row["expected"]) != str(known[task_id]["expected"])):
                    raise RuntimeError(f"Existing results do not match schedule: {path}: {task_id}")

            print(
                f"\n=== {method} | {model} | "
                f"resume={len(previous)} ===",
                flush=True
            )

            current_digest = {
                m["name"]: m["digest"]
                for m in api_get("/api/tags")["models"]
            }.get(model)

            if current_digest != env["model_digests"][model]:
                raise RuntimeError(f"Digest changed: {model}")

            backend = (
                OllamaBackend(
                    host=HOST,
                    top_logprobs=20,
                    temperature=0.0,
                    think=False,
                    keep_alive="10m"
                )
                if method == "Z1" else None
            )

            consecutive_errors = 0
            with path.open("a", buffering=1) as f:
                for i, task in enumerate(TASKS, 1):
                    if task["id"] in previous:
                        continue

                    if method == "Z5":
                        row = run_z5(task, model)
                    elif method == "Z0":
                        row = z0.infer_one(
                            CLIENT, task, model,
                            {
                                "temperature": 0.0,
                                "seed": 0,
                                "num_predict": 64
                            },
                            "10m"
                        )
                        row["method"] = "Z0"
                    else:
                        row = run_z1(task, model, backend)

                    row.update(shard=args.shard, gpu_uuid=args.gpu_uuid)
                    row.update({k:task.get(k) for k in ("tier","language","label_source","group","topic","use_case")})
                    f.write(dump(row) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    previous[task["id"]] = row
                    consecutive_errors = consecutive_errors + 1 if row["status"] == "error" else 0
                    if consecutive_errors >= 10:
                        raise RuntimeError(f"Ten consecutive inference errors; inspect {path} before resuming")

                    print(
                        f"[{method}] [{model}] "
                        f"{i}/{len(TASKS)} "
                        f"{task['id']} "
                        f"{row['status']} "
                        f"correct={row['correct']} "
                        f"{row.get('latency_s', 0):.2f}s",
                        flush=True
                    )

            result = summary(list(previous.values()))
            summaries[f"{method}/{model}"] = result

            tmp = OUT / "summary.tmp"
            tmp.write_text(dump(summaries) + "\n")
            tmp.replace(OUT / "summary.json")

            print("SUMMARY:", dump(result), flush=True)

    print("ALL EXPERIMENTS COMPLETED", flush=True)

if __name__ == "__main__":
    main()

