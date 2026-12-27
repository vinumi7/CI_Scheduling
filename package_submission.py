"""Verify and package the completed V2 run without rerunning optimisation."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import zipfile

from src.protocol import read_json, file_hash, object_hash, input_hashes, core_hashes
from src.final_protocol import (
    DEFAULT_VALIDATION, DEFAULT_FINAL, FINAL_FILES,
    verify_validation, verify_search_freeze, checkpoint_name, task_id, tasks,
)
from src.final_summary import aggregate, paired
from src.objectives import OBJECTIVE_NAMES
from src.metrics import hypervolume, normalise, insert_nondominated
from run_validation import make_tasks, stage_a_configs, stage_b_configs, verify_result

ROOT = Path(__file__).resolve().parent
TOP = "CI_Scheduling_V2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(a, b):
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return isinstance(b, (int, float)) and isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a,b))
    return a == b


def check_csv(path, rows):
    with path.open(newline="", encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    require(len(saved) == len(rows), f"Wrong CSV row count: {path}")
    for i, (a,b) in enumerate(zip(rows,saved),1):
        for k,v in a.items():
            raw = b.get(k)
            if v is None:
                ok = raw == ""
            elif isinstance(v, (int,float)) and not isinstance(v,bool):
                try:
                    ok = equal(v,float(raw))
                except (ValueError,TypeError):
                    ok = False
            else:
                ok = raw == str(v)
            require(ok, f"CSV differs at {path.name}, row {i}, field {k}")


def verify_evidence(root):
    data = root/"data"
    val = root/DEFAULT_VALIDATION
    final = root/DEFAULT_FINAL
    c = verify_validation(data,val,root)
    vp = read_json(val/"plan.json")
    plan = read_json(final/"final_plan.json")
    summary = read_json(final/"final_summary.json")
    require(c["schema_version"] == 2 and c["status"] == "frozen", "Not a frozen V2 configuration")
    require(plan["config"] == c == summary["settings"], "Inconsistent frozen settings")
    require(core_hashes(root) == c["core_sha256"], "Frozen source changed")
    require(plan["frozen_config_file_sha256"] == file_hash(val/"frozen_config.json"), "Frozen configuration changed")
    require(plan["final_runner_sha256"] == {p:file_hash(root/p) for p in FINAL_FILES}, "Final runner changed")
    require(plan["evaluation_search_input_sha256"] == input_hashes(data,c["evaluation_instances"]), "Final search inputs changed")
    freeze = verify_search_freeze(final,plan)
    unseen_plan = read_json(final/"unseen_plan.json")
    require(unseen_plan["search_frozen_sha256"] == file_hash(final/"search_frozen.json"), "Unseen plan is not tied to the search freeze")
    require(unseen_plan["unseen_input_sha256"] == input_hashes(data,c["evaluation_instances"],"stress"), "Unseen data changed")
    print("PASS: validation freeze, source, input and search checkpoint hashes", flush=True)

    # Validate every original validation run and its CSV record.
    va=list(make_tasks(vp,stage_a_configs(vp),"stage_a"))
    vb=list(make_tasks(vp,stage_b_configs(vp,c),"stage_b"))
    validation_rows=[]
    validation_files=[]
    for task in va+vb:
        rel=Path("runs")/task["stage"]/(object_hash(task)+".json")
        saved=read_json(val/rel)
        validation_rows.append(verify_result(saved,task,vp))
        validation_files.append(val/rel)
    require(len(validation_files)==210,"Incomplete validation checkpoint set")
    check_csv(val/"validation_runs.csv",validation_rows)

    # Check that every unseen record belongs to the same frozen policy set.
    search_rows=[]; unseen_rows=[]; evidence_files=[]
    for t in tasks(c):
        folder=final/checkpoint_name(t)
        sp=folder/"checkpoint.json"
        s=read_json(sp)
        up=final/"unseen_runs"/(task_id(t)+".json")
        u=read_json(up)
        require(u["task"]==t and u["plan_hash"]==object_hash(unseen_plan)
                and u["search_checkpoint_sha256"]==file_hash(sp),"Unseen checkpoint mismatch")
        old={p["evaluation"]:p for p in s["pareto"]}
        new={p["evaluation"]:p for p in u["policies"]}
        require(set(old)==set(new) and len(old)==len(u["policies"])==len(s["pareto"]),"Different frozen policy set")
        front=[]
        for i,p in new.items():
            original=old[i]
            require(p["order"]==original["order"] and p["assignment"]==original["assignment"],"Policy altered")
            require(all(equal(p["search_"+k],original[k]) for k in OBJECTIVE_NAMES),"Search scores altered")
            point=tuple(p[k] for k in OBJECTIVE_NAMES)
            require(all(isfinite(x) and x>=0 for x in point),"Invalid unseen objectives")
            require(len(p["tail_scenarios"])==len(set(p["tail_scenarios"]))==9,"Invalid unseen tail")
            front=insert_nondominated(front,normalise(point,u["unseen_bounds"]))
        row=u["summary"]; sr=s["summary"]
        require(row["unseen_policy_evaluations"]==len(new) and row["unseen_scenario_decodes"]==90*len(new),"Wrong unseen decode count")
        require(equal(row["hypervolume"],hypervolume(front)),"Unseen HV inconsistent")
        require(equal(row["search_hypervolume"],sr["hypervolume"]),"Search HV inconsistent")
        for k in OBJECTIVE_NAMES:
            require(equal(row["best_"+k],min(p[k] for p in new.values())),"Unseen minimum inconsistent")
            require(equal(row["compromise_"+k],new[sr["compromise_evaluation"]][k]),"Unseen compromise inconsistent")
        search_rows.append({**t,**sr}); unseen_rows.append({**t,**row})
        evidence_files.extend([sp,up,*[folder/name for name in s["artifact_sha256"]]])
    require(len(search_rows)==len(unseen_rows)==plan["task_count"]==summary["task_count"]==574,"Wrong final run count")
    check_csv(final/"search_runs.csv",search_rows)
    check_csv(final/"unseen_runs.csv",unseen_rows)
    print("PASS: 210 validation checkpoints and 574 frozen search/unseen run records",flush=True)

    # Reconstruct statistics only; no fitness evaluation or algorithm rerun.
    search=aggregate(search_rows,c,"search"); unseen=aggregate(unseen_rows,c,"unseen")
    search_pairs=paired(search_rows,c,"search"); unseen_pairs=paired(unseen_rows,c,"unseen")
    for k,v in (
        ("search_summary",search),("unseen_summary",unseen),
        ("paired_comparisons",search_pairs+unseen_pairs),
        ("actual_search_evaluations",sum(r["exact_evaluations"] for r in search_rows)),
        ("actual_search_scenario_decodes",sum(r["scenario_decodes"] for r in search_rows)),
        ("unseen_policy_evaluations",sum(r["unseen_policy_evaluations"] for r in unseen_rows)),
        ("unseen_scenario_decodes",sum(r["unseen_scenario_decodes"] for r in unseen_rows)),
    ):
        require(equal(summary[k],v),f"Final summary inconsistent: {k}")
    for name,rows in (
        ("search_summary.csv",search),("unseen_summary.csv",unseen),
        ("search_paired_comparisons.csv",search_pairs),("unseen_paired_comparisons.csv",unseen_pairs),
        ("final_comparison.csv",search+unseen),
        ("final_paired_comparisons.csv",search_pairs+unseen_pairs),
    ):
        check_csv(final/name,rows)
    print("PASS: final HV, objective, runtime, RF MAE, paired intervals and evaluation counts reproduce from saved records",flush=True)
    return validation_files+evidence_files


def collect_files(root,evidence):
    # Explicit allowlist, not a recursive zip of the working project.
    files=[root/p for p in (
        "README.md","requirements.txt","main.py","app.py","dashboard_helpers.py",
        "run_benchmark.py","run_development.py","run_nsga2.py","run_hybrid.py",
        "run_validation.py","run_final_experiments.py","run_stress_tests.py",
        "package_submission.py","scripts/pin_requirements.py","scripts/prepare_dataset.py",
        "scripts/generate_scenarios.py","data/raw/BENCHMARK_README.md",
        "data/raw/Instance data and solution details.zip",
        "data/sample/README.md","data/sample/jobs.csv","data/sample/downtime.csv",
        "data/processed/jobs.csv","data/processed/machines.csv","data/processed/downtime.csv",
        "data/processed/manifest.csv","data/processed/validation_summary.json",
        "data/scenarios/summary_10.json",
    )]
    for name in ("src","tests"):
        files.extend(sorted((root/name).glob("*.py")))
    if (root/".streamlit/config.toml").is_file():
        files.append(root/".streamlit/config.toml")
    if (root/"verification/clean_install_environment.txt").is_file():
        files.append(root/"verification/clean_install_environment.txt")
    if (root/"verification/clean_install_tests.txt").is_file():
        files.append(root/"verification/clean_install_tests.txt")
    for d,names in (
        (DEFAULT_VALIDATION,("plan.json","frozen_config.json","stage_a_rankings.csv","stage_b_rankings.csv","validation_runs.csv")),
        (DEFAULT_FINAL,("final_plan.json","search_frozen.json","search_runs.csv","search_summary.csv",
          "search_paired_comparisons.csv","unseen_plan.json","unseen_runs.csv","unseen_summary.csv",
          "unseen_paired_comparisons.csv","final_comparison.csv","final_paired_comparisons.csv","final_summary.json")),
    ):
        files.extend(root/d/n for n in names)
    with (root/"data/processed/manifest.csv").open(newline="",encoding="utf-8") as f:
        manifest=list(csv.DictReader(f))
    require(len(manifest)==108 and len({r["instance_id"] for r in manifest})==108,"Invalid dataset manifest")
    for row in manifest:
        ident=row["instance_id"]
        require(Path(ident).name==ident,"Unsafe instance ID")
        files.append(root/"data/processed/instances"/(ident+".json"))
        if int(row["num_jobs"])==10:
            for part,count in (("search",30),("stress",90)):
                p=root/"data/scenarios"/part/(ident+".json")
                data=read_json(p)
                require(data["schema_version"]==2 and len(data["scenarios"])==count,"Incorrect scenario data")
                files.append(p)
    files.extend(evidence)
    for p in files:
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()),
                f"Missing or unsafe packaged file: {p}")
    return sorted(set(files))


def create_archive(root,output,files):
    output=output.resolve()
    require(not output.exists(),f"Output already exists: {output}")
    output.parent.mkdir(parents=True,exist_ok=True)
    # Store a readable digest of every included file, then CRC-check the ZIP.
    entries={str(p.relative_to(root)):file_hash(p) for p in files}
    created=False
    try:
        with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            created=True
            for p in files:
                z.write(p,f"{TOP}/{p.relative_to(root).as_posix()}")
            z.writestr(f"{TOP}/SUBMISSION_SHA256.json",json.dumps(entries,indent=2,sort_keys=True)+"\n")
        with zipfile.ZipFile(output) as z:
            require(z.testzip() is None,"ZIP integrity check failed")
            require(len(z.namelist())==len(entries)+1,"ZIP entry count mismatch")
            for rel,digest in entries.items():
                require(sha256(z.read(f"{TOP}/{rel}")).hexdigest()==digest,f"ZIP digest differs: {rel}")
    except BaseException:
        # Only remove the new incomplete archive, never an existing project file.
        if created and output.is_file(): output.unlink()
        raise
    return len(entries)+1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT.parent/"CI_Scheduling_V2_Submission.zip")
    a=p.parse_args()
    require(not a.output.exists(),f"Output already exists: {a.output}")
    evidence=verify_evidence(ROOT)
    files=collect_files(ROOT,evidence)
    count=create_archive(ROOT,a.output,files)
    print(f"PASS: ZIP CRC and every packaged SHA-256 verified")
    print(f"Files in archive: {count}")
    print(f"Size: {a.output.stat().st_size/1024**2:.2f} MiB")
    print(f"SUBMISSION ZIP: {a.output.resolve()}")
    print("No final jobs rerun. No original experiment files changed.")


if __name__=="__main__":
    main()
