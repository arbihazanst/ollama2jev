#!/usr/bin/env python3
"""Read-only GGUF vocabulary + archived first-position audit for E1B.
Python 3.10+, standard library only; no Ollama requests, no tensor/model loading.
Reports raw GGUF vocabulary IDs and empirical output-token evidence separately.
A vocabulary match is not proof of a context-specific tokenizer encoding.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

PROTOCOL = "e1b-gguf-label-audit-v1"
# GGUF metadata scalar types.
FORMATS = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
MAX_STR = 128 * 1024 * 1024
MAX_ARRAY = 20_000_000
TOKEN_TYPES = {0:"undefined",1:"normal",2:"unknown",3:"control",4:"user_defined",5:"unused",6:"byte"}

class Reader:
    def __init__(self, file):
        self.f = file
        self.end = os.fstat(file.fileno()).st_size
        self.order = "<"
    def take(self, n):
        if n < 0 or self.f.tell()+n > self.end:
            raise ValueError("Invalid GGUF field length")
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError("Truncated GGUF")
        return data
    def skip(self,n):
        if n < 0 or self.f.tell()+n > self.end:
            raise ValueError("Invalid GGUF field length")
        self.f.seek(n,1)
    def scalar(self,fmt):
        return struct.unpack(self.order+fmt,self.take(struct.calcsize(fmt)))[0]
    def string(self, keep=True):
        n = self.scalar("Q")
        if n>MAX_STR:
            raise ValueError(f"Unreasonable GGUF string length {n}")
        if keep:
            return self.take(n).decode("utf-8",errors="surrogateescape")
        self.skip(n)
    def value(self, typ, keep):
        if typ in FORMATS:
            fmt=FORMATS[typ]
            if keep:
                return self.scalar(fmt)
            self.skip(struct.calcsize(fmt))
            return None
        if typ==8:
            return self.string(keep)
        if typ==9:
            elem=self.scalar("I"); n=self.scalar("Q")
            if n>MAX_ARRAY:
                raise ValueError(f"Unreasonable GGUF array length {n}")
            if elem==9:
                raise ValueError("Nested metadata arrays not supported")
            if not keep and elem in FORMATS:
                self.skip(n*struct.calcsize(FORMATS[elem]))
                return None
            if keep:
                return [self.value(elem,True) for _ in range(n)]
            for _ in range(n):
                self.value(elem,False)
            return None
        raise ValueError(f"Unsupported GGUF metadata type {typ}")

def read_meta(path):
    wanted={"general.architecture","general.name","tokenizer.ggml.model",
            "tokenizer.ggml.pre","tokenizer.ggml.tokens","tokenizer.ggml.token_type",
            "tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.add_bos_token","tokenizer.ggml.add_eos_token"}
    with path.open("rb") as f:
        r=Reader(f)
        if r.take(4)!=b"GGUF":
            raise ValueError("Not a GGUF model layer")
        version_bytes=r.take(4)
        version=struct.unpack("<I",version_bytes)[0]
        if version not in (2,3):
            version=struct.unpack(">I",version_bytes)[0]
            if version not in (2,3):
                raise ValueError(f"Unsupported GGUF version {version}")
            r.order=">"
        tensors=r.scalar("Q")
        n=r.scalar("Q")
        if n>100_000:
            raise ValueError("Unreasonable metadata key count")
        meta={}
        for _ in range(n):
            key=r.string()
            typ=r.scalar("I")
            v=r.value(typ,key in wanted)
            if key in wanted:
                if key in meta:
                    raise ValueError(f"Duplicate metadata key: {key}")
                meta[key]=v
        meta["gguf_version"]=version
        meta["tensor_count_not_read"]=tensors
        meta["metadata_end_offset"]=f.tell()
    tokens=meta.get("tokenizer.ggml.tokens")
    if not isinstance(tokens,list) or not tokens or not all(isinstance(t,str) for t in tokens):
        raise ValueError("GGUF does not contain a valid tokenizer.ggml.tokens array")
    types=meta.get("tokenizer.ggml.token_type")
    if types is not None and (not isinstance(types,list) or len(types)!=len(tokens)):
        raise ValueError("GGUF vocabulary/token-type length mismatch")
    return meta

def manifest_for(root, tag):
    # All E1B tags are Ollama library tags, not external registries.
    model,sep,variant=tag.rpartition(":")
    if not sep:
        model,variant=tag,"latest"
    if "/" in model or "/" in variant or model in ("",".","..") or variant in ("",".",".."):
        raise ValueError(f"Unsupported library tag {tag!r}")
    return root/"manifests"/"registry.ollama.ai"/"library"/model/variant

def read_model(root,tag,expected_digest):
    path=manifest_for(root,tag)
    data=path.read_bytes()
    digest=hashlib.sha256(data).hexdigest()
    expected=expected_digest.removeprefix("sha256:")
    if digest!=expected:
        data=(root/"blobs"/("sha256-"+expected)).read_bytes()
        digest=hashlib.sha256(data).hexdigest()
    if digest!=expected:
        raise ValueError(f"Manifest digest mismatch: expected {expected}, actual {digest}")
    manifest=json.loads(data)
    layers=[x for x in manifest.get("layers",[]) if x.get("mediaType")=="application/vnd.ollama.image.model"]
    if len(layers)!=1:
        raise ValueError(f"Expected one model layer; found {len(layers)}")
    layer=layers[0]; blob_digest=layer["digest"]
    if not blob_digest.startswith("sha256:") or len(blob_digest)!=71 or any(c not in "0123456789abcdef" for c in blob_digest[7:]):
        raise ValueError("Invalid model blob digest")
    blob=root/"blobs"/blob_digest.replace(":","-",1)
    size=blob.stat().st_size
    if layer.get("size") is not None and size!=layer["size"]:
        raise ValueError("Model layer size differs from manifest")
    meta=read_meta(blob)
    # Do not hash the model tensor payload during concurrent inference.
    return digest,blob_digest,size,meta

def first_position_audit(path,model,expected_n):
    result=collections.defaultdict(lambda:{"required_tasks":0,"observed_exact_topk":0,
                                           "observed_generated_token":0,"missing_tasks":0,
                                           "missing_with_case_or_space_variant":0})
    ids=set()
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row=json.loads(line)
        if row["id"] in ids or row.get("model")!=model or row.get("method")!="Z5":
            raise ValueError("Duplicate row or unexpected model/method")
        ids.add(row["id"])
        mapping=row["mapping"]
        if list(mapping)!=[chr(65+i) for i in range(len(mapping))]:
            raise ValueError("Unexpected option-label mapping order")
        if len(set(mapping.values()))!=len(mapping):
            raise ValueError("Duplicate semantic option labels")
        raw=row["raw_response"]
        positions=raw.get("logprobs") or []
        top=(positions[0].get("top_logprobs") or []) if positions else []
        if top!=row["top_logprobs"]:
            raise ValueError("Saved top-k does not match raw response")
        seen={v["token"] for v in top if isinstance(v.get("token"),str) and
              isinstance(v.get("logprob"),(int,float)) and math.isfinite(v["logprob"])}
        missing=[k for k in mapping if k not in seen]
        if missing!=row["missing_labels"]:
            raise ValueError("Saved missing-label list does not match response")
        first=positions[0].get("token") if positions else None
        for k in mapping:
            d=result[k];d["required_tasks"]+=1
            d["observed_exact_topk"]+=int(k in seen)
            d["observed_generated_token"]+=int(k==first)
            d["missing_tasks"]+=int(k not in seen)
            d["missing_with_case_or_space_variant"]+=int(k not in seen and any(t.strip().upper()==k for t in seen))
    if len(ids)!=expected_n:
        raise ValueError(f"Expected {expected_n} distinct tasks, found {len(ids)}")
    return dict(result)

def label_audit(meta,empirical):
    vocab=meta["tokenizer.ggml.tokens"]
    types=meta.get("tokenizer.ggml.token_type")
    def entries(indices):
        return [{"id":i,"raw_piece":vocab[i],"type":TOKEN_TYPES.get(types[i],str(types[i])) if types is not None else None} for i in indices]
    rows=[]
    for label,count in sorted(empirical.items()):
        ids=[i for i,s in enumerate(vocab) if s==label]
        # Alternate raw pieces are deliberately not treated as exact labels.
        alternatives={label.lower()," "+label,"▁"+label,"Ġ"+label,"<0x%02X>"%ord(label)}
        other=[i for i,s in enumerate(vocab) if s in alternatives]
        rows.append({"label":label,"exact_vocab_entries":entries(ids),
                     "alternative_raw_pieces":entries(other),
                     "unique_exact_vocab_id":ids[0] if len(ids)==1 else None,
                     "empirical_first_position_evidence":count,
                     "exact_piece_and_observed":bool(ids and count["observed_exact_topk"]),
                     "runtime_token_id_verified":False})
    # The ordered vocabulary has distinct indices for distinct exact raw pieces.
    distinct=all(r["unique_exact_vocab_id"] is not None for r in rows) and len({r["unique_exact_vocab_id"] for r in rows})==len(rows)
    return rows,distinct

def audit(args):
    env=json.loads((args.raw_dir/"environment.json").read_text())
    if env.get("task_count")!=231 or env.get("smoke") is not False or len(env.get("models",[]))!=11 or len(set(env["models"]))!=11:
        raise ValueError("Expected full 11-model E1B environment manifest")
    out={"protocol":PROTOCOL,"environment_sha256":hashlib.sha256((args.raw_dir/"environment.json").read_bytes()).hexdigest(),
         "archived_ollama_version":env.get("ollama_version"),
         "limitations":["Manifest digest and layer size checked against archived model identity; tensor payload bytes not independently rehashed.",
                        "Raw GGUF vocabulary pieces/indices are extracted directly; no context-specific tokenizer encoder or decoder executed.",
                        "Archived first-position logprobs expose strings, not token IDs. Exact string occurrences establish observed one-position representation, not ID identity at every prompt.",
                        "Space/case/byte-fallback pieces listed separately; never merged into primary labels.",
                        "No inference requests, weight loading or GPU operations performed."],
         "models":[]}
    flat=[]
    for model in env["models"]:
        row={"model":model,"expected_manifest_digest":env["model_digests"][model]}
        path=args.raw_dir/("Z5_"+model.replace(":","-").replace("/","-")+".jsonl")
        try:
            empirical=first_position_audit(path,model,env["task_count"])
            digest,blob,size,meta=read_model(args.models_dir,model,row["expected_manifest_digest"])
            labels,distinct=label_audit(meta,empirical)
            row.update(status="ok",manifest_digest=digest,model_blob_digest=blob,model_blob_size=size,
                       raw_vocab_size=len(meta["tokenizer.ggml.tokens"]),
                       tokenizer={k:v for k,v in meta.items() if k not in ("tokenizer.ggml.tokens","tokenizer.ggml.token_type")},
                       labels=labels,all_required_unique_distinct_exact_vocab_ids=distinct,
                       all_required_exact_vocab_piece_and_observed=all(x["exact_piece_and_observed"] for x in labels))
            for item in labels:
                flat.append({"model":model,"label":item["label"],
                             "vocab_ids":";".join(str(x["id"]) for x in item["exact_vocab_entries"]),
                             "unique_exact_vocab_id":item["unique_exact_vocab_id"],
                             **item["empirical_first_position_evidence"],
                             "exact_piece_and_observed":item["exact_piece_and_observed"]})
            print(f"{model}: {'PASS' if row['all_required_exact_vocab_piece_and_observed'] else 'CHECK'} | distinct unique IDs={distinct}",flush=True)
        except (OSError,ValueError,KeyError,TypeError,EOFError,struct.error) as e:
            row.update(status="unverified",error=f"{type(e).__name__}: {e}")
            print(f"{model}: UNVERIFIED | {row['error']}",flush=True)
        out["models"].append(row)
    out["summary"]={"models_processed":len(out["models"]),
                    "models_with_verified_manifest_and_vocab":sum(m["status"]=="ok" for m in out["models"]),
                    "models_with_all_labels_unique_distinct_exact_ids":sum(bool(m.get("all_required_unique_distinct_exact_vocab_ids")) for m in out["models"]),
                    "models_with_all_labels_exact_vocab_piece_and_observed":sum(bool(m.get("all_required_exact_vocab_piece_and_observed")) for m in out["models"]),
                    "labels_with_exact_piece_and_observed":sum(r["exact_piece_and_observed"] for r in flat),
                    "label_rows":len(flat)}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/"tokenizer_audit.json").write_text(json.dumps(out,ensure_ascii=True,indent=2)+"\n")
    if flat:
        with (args.out_dir/"tokenizer_audit.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]))
            writer.writeheader();writer.writerows(flat)
    print(json.dumps(out["summary"],indent=2))
    print("Saved",args.out_dir)
    return 0 if out["summary"]["models_with_all_labels_exact_vocab_piece_and_observed"]==11 else 2

def self_test():
    def q(x):return struct.pack("<Q",x)
    def i(x):return struct.pack("<I",x)
    def s(x):
        x=x.encode();return q(len(x))+x
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/"test.gguf"
        f.write_bytes(b"GGUF"+i(3)+q(1)+q(3)
                      +s("tokenizer.ggml.tokens")+i(9)+i(8)+q(5)+b"".join(s(x) for x in ["A","B","▁A","<0x41>","a"])
                      +s("tokenizer.ggml.token_type")+i(9)+i(5)+q(5)+b"".join(i(x) for x in [1,1,1,6,1])
                      +s("general.architecture")+i(8)+s("test")+b"NOT READ")
        m=read_meta(f)
        rows,distinct=label_audit(m,{"A":{"observed_exact_topk":1},"B":{"observed_exact_topk":1}})
        assert distinct and rows[0]["unique_exact_vocab_id"]==0 and len(rows[0]["alternative_raw_pieces"])==3
        assert m["metadata_end_offset"]==f.stat().st_size-len(b"NOT READ")
    print("Self-test passed (synthetic GGUF metadata, exact IDs and alternatives; no model inference).")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir",type=Path,default=Path("/usr/share/ollama/.ollama/models"))
    p.add_argument("--raw-dir",type=Path,default=Path("experiments/06_single_request_baseline/results/overnight"))
    p.add_argument("--out-dir",type=Path,default=Path("experiments/06_single_request_baseline/results/validation/tokenizer"))
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test();return 0
    return audit(args)
if __name__=="__main__":
    raise SystemExit(main())
