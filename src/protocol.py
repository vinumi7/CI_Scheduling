"""Reproducible experiment plans, integrity checking and atomic checkpoints."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import os
import platform
import sys
from importlib.metadata import version

SCHEMA_VERSION=2
CORE_FILES=(
    "src/benchmark.py","src/data.py","src/scheduler.py","src/objectives.py",
    "src/fitness.py","src/metrics.py","src/chromosome.py","src/nsga2.py",
    "src/hybrid.py","src/rf_surrogate.py","src/experiments.py","src/protocol.py",
    "scripts/prepare_dataset.py","scripts/generate_scenarios.py","run_validation.py"
)


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    encoded=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def atomic_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def environment():
    return dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),
                processor=platform.processor(),
                packages={name:version(name) for name in ("numpy","scipy","scikit-learn","openpyxl")})


def core_hashes(project_root):
    return {name:file_hash(Path(project_root)/name) for name in CORE_FILES}


def split_ids(data_dir):
    manifest=Path(data_dir)/"processed"/"manifest.csv"
    groups={k:[] for k in ("development","validation","evaluation")}
    seen=set()
    with manifest.open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["num_jobs"])!=10:
                continue
            ident=row["instance_id"]
            if not ident or ident in seen or Path(ident).name!=ident or int(row["num_machines"])!=3:
                raise ValueError("Invalid or duplicate ten-job instance in manifest")
            if row["split"] not in groups:
                raise ValueError("Unexpected split")
            groups[row["split"]].append(ident)
            seen.add(ident)
    if {k:len(v) for k,v in groups.items()}!={"development":22,"validation":7,"evaluation":7}:
        raise ValueError("Expected original split of 22 development, 7 validation, 7 evaluation cases")
    return {k:sorted(v) for k,v in groups.items()}


def input_hashes(data_dir, ids, partition="search"):
    data_dir=Path(data_dir)
    result={}
    for ident in ids:
        for relative in (f"processed/instances/{ident}.json", f"scenarios/{partition}/{ident}.json"):
            result[relative]=file_hash(data_dir/relative)
    return result
