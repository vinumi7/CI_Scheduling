"""Shared method dispatch and summaries; does not read held-out data."""
from time import perf_counter
from statistics import mean
from src.chromosome import Chromosome
from src.fitness import evaluate_policy
from src.hybrid import run_hybrid, run_random_screening, HybridResult
from src.metrics import dispatch_policy, objective_bounds, normalise, hypervolume
from src.nsga2 import run_nsga2, run_random_search, Individual, RunResult, ProposalStats
from src.objectives import OBJECTIVE_NAMES

METHODS = ("FIFO", "EDD", "Random Search", "NSGA-II", "Random Screening", "RF Screening")

def run_method(benchmark, method, population_size=100, budget=2000, seed=42,
               mutation_rate=None, swap_probability=0.20, pool_multiplier=3,
               trees=200, max_depth=None, time_limit=None):
    if benchmark.partition != "search" or len(benchmark.scenarios) != 30:
        raise ValueError("Method must use search scenarios")
    if method in ("FIFO", "EDD"):
        t = perf_counter()
        order, assignment = dispatch_policy(benchmark, method)
        c = Chromosome(tuple(order), tuple(assignment[j.job_id] for j in benchmark.nominal.jobs))
        item = Individual(c, evaluate_policy(benchmark, order, assignment).objectives, 0, 1)
        result = RunResult([item],[item],[item],[dict(generation=0,mode=method,
          exact_evaluations=1,scenario_decodes=30,pareto_size=1)],ProposalStats(attempted=1),
          perf_counter()-t,"deterministic_reference")
        return result, None
    if method == "Random Search":
        return run_random_search(benchmark,population_size,budget,seed,time_limit),None
    common = dict(population_size=population_size,budget=budget,seed=seed,
                  mutation_rate=mutation_rate,swap_probability=swap_probability,time_limit=time_limit)
    if method == "NSGA-II":
        return run_nsga2(benchmark,**common),None
    if method == "Random Screening":
        h = run_random_screening(benchmark,**common,pool_multiplier=pool_multiplier)
    elif method == "RF Screening":
        h = run_hybrid(benchmark,**common,pool_multiplier=pool_multiplier,trees=trees,max_depth=max_depth)
    else:
        raise ValueError(f"Unknown method: {method}")
    return h.run,h


def prediction_summary(aux, eligible_evaluations=None):
    """Out-of-training predictions of subsequently exactly evaluated candidates."""
    rows = [] if aux is None else [r for r in aux.screening_log
        if r["evaluation"] is not None and r["predicted_makespan"] is not None
        and (eligible_evaluations is None or r["evaluation"] <= eligible_evaluations)]
    result = {"rf_prediction_count":len(rows)}
    for name in OBJECTIVE_NAMES:
        result[f"rf_mae_{name}"] = (mean(abs(r[f"predicted_{name}"]-r[f"actual_{name}"]) for r in rows)
                                    if rows else None)
    exploration = [r for r in rows if r["selection"]=="exploration"]
    result["rf_exploration_prediction_count"] = len(exploration)
    for name in OBJECTIVE_NAMES:
        result[f"rf_exploration_mae_{name}"] = (
            mean(abs(r[f"predicted_{name}"]-r[f"actual_{name}"]) for r in exploration) if exploration else None)
    return result


def summarize(benchmark, method, run, aux=None):
    bounds=objective_bounds(benchmark)
    front=run.comparison_pareto
    eligible=len(run.comparison_archive)
    return dict(method=method, exact_evaluations=len(run.archive),
                scenario_decodes=len(benchmark.scenarios)*len(run.archive),
                runtime_seconds=run.seconds, stop_reason=run.stop_reason,
                time_limit_seconds=run.time_limit_seconds, eligible_evaluations=eligible,
                eligible_scenario_decodes=len(benchmark.scenarios)*eligible,
                hypervolume=hypervolume([normalise(p.objectives,bounds) for p in front]),
                pareto_policies=len(front), unique_pareto_objectives=len({p.objectives for p in front}),
                **{f"best_{name}":min((p.objectives[i] for p in front),default=None)
                   for i,name in enumerate(OBJECTIVE_NAMES)},
                **prediction_summary(aux, eligible))
