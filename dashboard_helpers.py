"""Read-only presentation helpers for version 2 final results."""
from math import isclose
from pathlib import Path
import json

from src.experiments import METHODS
from src.final_protocol import REFERENCES, REGIMES, checkpoint_name, task_id
from src.objectives import OBJECTIVE_NAMES, evaluate
from src.protocol import read_json, file_hash, object_hash, input_hashes
from src.benchmark import load_benchmark, load_unseen_benchmark
from src.fitness import evaluate_policy, evaluate_frozen_policy, validate_schedule
from src.scheduler import decode

LABELS = ("Mean makespan", "Mean weighted tardiness", "Worst-10% weighted tardiness")
NAMES = {k: k for k in METHODS} | {"RF Screening": "RF-assisted NSGA-II"}


def load_summary(folder):
    s = read_json(Path(folder)/"final_summary.json")
    if s["schema_version"] != 2 or s["settings"]["status"] != "frozen":
        raise ValueError("Expected a completed version 2 experiment")
    if s["actual_search_scenario_decodes"] != 30*s["actual_search_evaluations"] or s["unseen_scenario_decodes"] != 90*s["unseen_policy_evaluations"]:
        raise ValueError("Invalid scenario counts")
    for partition in ("search", "unseen"):
        for regime in REGIMES:
            comparison(s, partition, regime)
    return s


def comparison(s, partition, regime):
    if partition not in ("search", "unseen") or regime not in REGIMES:
        raise ValueError("Invalid comparison scope")
    rows = [r for r in s[partition+"_summary"] if r["regime"] == regime]
    if len(rows) != len(METHODS) or {r["method"] for r in rows} != set(METHODS):
        raise ValueError("Incomplete method comparison")
    return [next(r for r in rows if r["method"] == m) for m in METHODS]


def make_task(config, instance, method, seed, regime):
    if instance not in config["evaluation_instances"] or method not in METHODS or regime not in REGIMES:
        raise ValueError("Invalid final run selection")
    if method in REFERENCES:
        return dict(instance=instance, method=method, seed=None, regime="reference")
    if seed not in config["final_seeds"]:
        raise ValueError("Invalid final seed")
    return dict(instance=instance, method=method, seed=seed, regime=regime)


def load_frozen_run(folder, task, config):
    """Verify selected checkpoint against the recorded search freeze and unseen plan."""
    folder = Path(folder)
    plan = read_json(folder/"final_plan.json")
    freeze = read_json(folder/"search_frozen.json")
    testplan = read_json(folder/"unseen_plan.json")
    path = checkpoint_name(task)/"checkpoint.json"
    key = file_hash(folder/path)
    if (plan["config"] != config or freeze["status"] != "search_policies_frozen"
            or freeze["final_plan_sha256"] != file_hash(folder/"final_plan.json")
            or freeze["checkpoint_sha256"].get(str(path)) != key
            or testplan["search_frozen_sha256"] != file_hash(folder/"search_frozen.json")):
        raise ValueError("Final checkpoint provenance mismatch")
    search = read_json(folder/path)
    unseen = read_json(folder/"unseen_runs"/(task_id(task)+".json"))
    if (search["task"] != task or unseen["task"] != task
            or search["plan_hash"] != object_hash(plan)
            or unseen["plan_hash"] != object_hash(testplan)
            or unseen["search_checkpoint_sha256"] != key):
        raise ValueError("Run identity mismatch")
    p = {r["evaluation"]: r for r in search["pareto"]}
    u = {r["evaluation"]: r for r in unseen["policies"]}
    if set(p) != set(u) or len(p) != len(search["pareto"]) or len(u) != len(unseen["policies"]):
        raise ValueError("Frozen policy coverage mismatch")
    for i, row in p.items():
        if (any(row[k] != u[i][k] for k in ("order","assignment"))
                or any(row[k] != u[i]["search_"+k] for k in OBJECTIVE_NAMES)):
            raise ValueError("Unseen policy differs from frozen search policy")
    return search, unseen, plan, testplan


def verified_benchmark(data, instance, partition, plan, testplan):
    if partition == "search":
        expected, source = plan["evaluation_search_input_sha256"], "search"
        loader = load_benchmark
    elif partition == "unseen":
        expected, source = testplan["unseen_input_sha256"], "stress"
        loader = load_unseen_benchmark
    else:
        raise ValueError("Invalid partition")
    if any(expected.get(k) != v for k,v in input_hashes(data,[instance],source).items()):
        raise ValueError("Scenario data changed since experiment")
    return loader(instance, Path(data))


def replay(benchmark, row):
    """Replay one already selected policy; no candidates are proposed or ranked."""
    order, assignment = json.loads(row["order"]), json.loads(row["assignment"])
    fn = evaluate_policy if benchmark.partition == "search" else evaluate_frozen_policy
    result = fn(benchmark, order, assignment)
    if not all(isclose(x,row[k],rel_tol=1e-9,abs_tol=1e-8)
               for k,x in zip(OBJECTIVE_NAMES,result.objectives)):
        raise ValueError("Replayed objectives do not match the stored result")
    if "tail_scenarios" in row and list(result.tail_scenario_ids) != row["tail_scenarios"]:
        raise ValueError("Replayed risk scenarios do not match")
    return result


def nominal_schedule(benchmark, row):
    order, assignment = json.loads(row["order"]), json.loads(row["assignment"])
    schedule = decode(benchmark.nominal,order,assignment)
    validate_schedule(benchmark.nominal,schedule,order,assignment)
    return schedule


def scenario_rows(result):
    return [dict(scenario=s.scenario_id,makespan=s.objectives[0],
                 weighted_tardiness=s.objectives[1],
                 tail=s.scenario_id in result.tail_scenario_ids) for s in result.scenarios]
