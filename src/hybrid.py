"""Matched random/RF screening controls, with prequential prediction logs."""
from dataclasses import dataclass
from random import Random
from statistics import mean
from time import perf_counter

from src.nsga2 import RunResult, rank_and_crowd, run_search
from src.objectives import OBJECTIVE_NAMES
from src.rf_surrogate import FeatureExtractor, ObjectiveForests


@dataclass
class HybridResult:
    run: RunResult
    feature_names: list
    features: list
    screening_log: list
    model_updates: list


def select_screened(scores, count, rng):
    if not 0 < count <= len(scores):
        raise ValueError("Invalid screening budget")
    _, ranks, crowd = rank_and_crowd(scores)
    indices = list(range(len(scores)))
    rng.shuffle(indices)
    ranked = sorted(indices, key=lambda i: (ranks[i], -crowd[i]))
    exploit = min(count, int(0.8*count+0.5))
    return ([(i, "predicted") for i in ranked[:exploit]]
            + [(i, "exploration") for i in rng.sample(ranked[exploit:], count-exploit)])


class Screening:
    def __init__(self, benchmark, seed, method, trees, max_depth, retrain_every):
        if method not in ("rf", "random"):
            raise ValueError("Invalid screening method")
        self.method = method
        self.seed = seed
        self.rng = Random(seed+999983)
        self.trees, self.max_depth, self.retrain_every = trees, max_depth, retrain_every
        self.model = None
        self.features, self.logs, self.updates = [], [], []
        self.last_fit = -retrain_every
        self.feature_names = []
        self.extractor = None
        if method == "rf":
            self.extractor = FeatureExtractor(benchmark)
            self.feature_names = self.extractor.names
        self._reset()

    def _reset(self):
        self.batch = []
        self.candidate_features = None
        self.predictions = None
        self.fit_seconds = self.predict_seconds = 0.0
        self.reason = ""
        self.errors = []
        self.exploration_errors = []
        self.selected = {}

    def select(self, candidates, count, archive, generation):
        self._reset()
        if self.method == "random":
            selected = [(i, "random") for i in self.rng.sample(range(len(candidates)), count)]
            mode = "random_screened"
        else:
            if self.model is None or generation-self.last_fit >= self.retrain_every:
                t = perf_counter()
                status = "ok"
                try:
                    model = ObjectiveForests(self.seed+generation*37, self.trees, self.max_depth)
                    model.fit(self.features, [p.objectives for p in archive])
                    self.model, self.last_fit = model, generation
                except (ValueError, RuntimeError) as e:
                    self.model, status, self.reason = None, "failed", str(e)
                self.fit_seconds = perf_counter()-t
                self.updates.append(dict(generation=generation, training_size=len(archive),
                                         status=status, seconds=self.fit_seconds, error=self.reason))
            if self.model is not None:
                t = perf_counter()
                try:
                    self.candidate_features = [self.extractor.transform(c) for c in candidates]
                    self.predictions = self.model.predict(self.candidate_features)
                    selected = select_screened(self.predictions, count, self.rng)
                    mode = "rf_screened"
                except (ValueError, RuntimeError) as e:
                    self.model, self.predictions = None, None
                    self.reason, mode = str(e), "fallback_prediction"
                self.predict_seconds = perf_counter()-t
            else:
                mode = "fallback_training"
            if self.predictions is None:
                selected = [(i, "fallback") for i in self.rng.sample(range(len(candidates)), count)]
        self.selected = dict(selected)
        for i,c in enumerate(candidates):
            predicted = self.predictions[i] if self.predictions is not None else (None,)*3
            self.batch.append(dict(generation=generation, proposal=i+1, order=c.order,
                machines=c.machines, selection=self.selected.get(i, "not_selected"),
                evaluation=None, **{f"predicted_{name}":p for name,p in zip(OBJECTIVE_NAMES,predicted)},
                **{f"actual_{name}":None for name in OBJECTIVE_NAMES}))
        return selected, mode

    def observe(self, index, item, screening):
        if self.extractor is not None:
            f = (self.candidate_features[index] if screening and self.candidate_features is not None
                 else self.extractor.transform(item.chromosome))
            self.features.append(f)
        if screening:
            self.batch[index].update(evaluation=item.evaluation,
                **{f"actual_{name}":v for name,v in zip(OBJECTIVE_NAMES,item.objectives)})
            if self.predictions is not None:
                error = tuple(abs(a-b) for a,b in zip(item.objectives,self.predictions[index]))
                self.errors.append(error)
                if self.selected[index] == "exploration":
                    self.exploration_errors.append(error)

    def finish(self, screening):
        evaluated = [r for r in self.batch if r["evaluation"] is not None]
        self.logs.extend(self.batch)
        stats = {**{f"{label}_selected":sum(r["selection"]==label for r in evaluated)
                     for label in ("predicted","exploration","random","fallback")},
                 "prediction_count":len(self.errors), "exploration_prediction_count":len(self.exploration_errors),
                 "fit_seconds":self.fit_seconds, "predict_seconds":self.predict_seconds,
                 "fallback_reason":self.reason}
        for prefix, errors in (("mae",self.errors),("exploration_mae",self.exploration_errors)):
            values = [mean(c) for c in zip(*errors)] if errors else [None]*3
            stats.update({f"{prefix}_{name}":v for name,v in zip(OBJECTIVE_NAMES,values)})
        self._reset()
        return stats


def _run_screened(benchmark, population_size, budget, seed, method, trees, max_depth,
                  mutation_rate, swap_probability, pool_multiplier, time_limit,
                  warmup_generations, minimum_training, retrain_every):
    if trees < 1 or retrain_every < 1:
        raise ValueError("Invalid RF parameters")
    factory = lambda b,s: Screening(b,s,method,trees,max_depth,retrain_every)
    run, strategy = run_search(benchmark, population_size, budget, seed,
        mutation_rate, swap_probability, time_limit, screening_factory=factory,
        pool_multiplier=pool_multiplier, warmup_generations=warmup_generations,
        minimum_training=minimum_training)
    return HybridResult(run, strategy.feature_names, strategy.features, strategy.logs, strategy.updates)


def run_hybrid(benchmark,population_size=100,budget=10000,seed=42,trees=200,max_depth=None,
               mutation_rate=None,swap_probability=0.20,pool_multiplier=3,time_limit=None,
               warmup_generations=6,minimum_training=300,retrain_every=5):
    return _run_screened(benchmark,population_size,budget,seed,"rf",trees,max_depth,
        mutation_rate,swap_probability,pool_multiplier,time_limit,warmup_generations,
        minimum_training,retrain_every)


def run_random_screening(benchmark,population_size=100,budget=10000,seed=42,
                         mutation_rate=None,swap_probability=0.20,pool_multiplier=3,time_limit=None,
                         warmup_generations=6,minimum_training=300):
    return _run_screened(benchmark,population_size,budget,seed,"random",1,None,
        mutation_rate,swap_probability,pool_multiplier,time_limit,warmup_generations,
        minimum_training,5)
