"""RF-assisted NSGA-II using the existing exact evaluator and genetic operators."""
from dataclasses import dataclass
from random import Random
from statistics import mean
from time import perf_counter
from src.fitness import evaluate_policy
from src.nsga2 import (Individual, ProposalStats, RunResult, propose,
                       rank_and_crowd, survive, update_pareto)
from src.rf_surrogate import FeatureExtractor, ObjectiveForests


@dataclass
class HybridResult:
    run: RunResult
    feature_names: list
    features: list
    screening_log: list
    model_updates: list


def select_screened(scores,count,rng):
    if not 0<count<=len(scores):
        raise ValueError("Invalid screening budget")
    _,ranks,crowd = rank_and_crowd(scores)
    indices = list(range(len(scores)))
    rng.shuffle(indices)
    ranked = sorted(indices,key=lambda i:(ranks[i],-crowd[i]))
    exploit = min(count,int(0.8*count+0.5))
    return ([(i,"predicted") for i in ranked[:exploit]] +
            [(i,"exploration") for i in rng.sample(ranked[exploit:],count-exploit)])


def run_hybrid(benchmark,population_size=100,budget=10000,seed=42,trees=200,max_depth=None):
    if not 2<=population_size<=budget or trees<1:
        raise ValueError("Invalid population, budget or tree count")
    started=perf_counter()
    instance=benchmark.scenarios[0][1]
    rng,screen_rng=Random(seed),Random(seed+999983)
    extractor=FeatureExtractor(benchmark)
    seen,stats=set(),ProposalStats()
    archive,population,front,history=[],[],[],[]
    features,screening_log,updates=[],[],[]
    model=None
    generation=screened=0
    last_fit=-5
    while len(archive)<budget:
        count=min(population_size,budget-len(archive))
        screening=generation>=6 and len(archive)>=300
        mode="warmup" if generation<6 else "insufficient_archive"
        predictions=candidate_features=None
        logs=[]
        fit_seconds=predict_seconds=0.0
        reason=""
        if screening:
            if model is None or screened-last_fit>=5:
                t=perf_counter()
                status="ok"
                try:
                    model=ObjectiveForests(seed+generation*37,trees,max_depth)
                    model.fit(features,[p.objectives for p in archive])
                    last_fit=screened
                except (ValueError,RuntimeError) as e:
                    model,status,reason=None,"failed",str(e)
                fit_seconds=perf_counter()-t
                updates.append(dict(generation=generation,training_size=len(archive),
                                    status=status,seconds=fit_seconds,error=reason))
            try:
                candidates=propose(instance,population,3*count,seen,rng,stats)
            except RuntimeError as e:
                candidates=propose(instance,population,count,seen,rng,stats)
                mode,reason="fallback_shortage",str(e)
            if mode!="fallback_shortage" and model is not None:
                t=perf_counter()
                try:
                    candidate_features=[extractor.transform(c) for c in candidates]
                    predictions=model.predict(candidate_features)
                    selected=select_screened(predictions,count,screen_rng)
                    mode="screened"
                    screened+=1
                except (ValueError,RuntimeError) as e:
                    model,predictions,mode,reason=None,None,"fallback_prediction",str(e)
                predict_seconds=perf_counter()-t
            elif mode!="fallback_shortage":
                mode="fallback_training"
            if mode!="screened":
                selected=[(i,"fallback") for i in screen_rng.sample(range(len(candidates)),count)]
            chosen=dict(selected)
            # Record every prediction and selection before revealing exact scores.
            for i,c in enumerate(candidates):
                p=predictions[i] if predictions is not None else (None,)*3
                logs.append(dict(generation=generation,proposal=i+1,order=c.order,
                    machines=c.machines,selection=chosen.get(i,"not_selected"),
                    predicted_makespan=p[0],predicted_weighted_tardiness=p[1],
                    predicted_direct_waiting=p[2],evaluation=None,actual_makespan=None,
                    actual_weighted_tardiness=None,actual_direct_waiting=None))
        else:
            candidates=propose(instance,population,count,seen,rng,stats)
            selected=[(i,mode) for i in range(count)]
        evaluated,errors=[],[]
        for i,_ in selected:
            c=candidates[i]
            sig=c.signature(instance)
            if sig in seen:
                raise RuntimeError("Duplicate exact evaluation")
            f=candidate_features[i] if candidate_features is not None else extractor.transform(c)
            result=evaluate_policy(benchmark,c.order,c.assignment(instance))
            item=Individual(c,result.mean_objectives,generation,len(archive)+1)
            if logs:
                logs[i].update(evaluation=item.evaluation,actual_makespan=item.objectives[0],
                               actual_weighted_tardiness=item.objectives[1],
                               actual_direct_waiting=item.objectives[2])
            if predictions is not None:
                errors.append(tuple(abs(a-b) for a,b in zip(item.objectives,predictions[i])))
            seen.add(sig)
            archive.append(item)
            features.append(f)
            evaluated.append(item)
            front=update_pareto(front,item)
        screening_log.extend(logs)
        population=survive(population+evaluated,population_size)
        mae=[mean(col) for col in zip(*errors)] if errors else [None]*3
        history.append(dict(generation=generation,mode=mode,exact_evaluations=len(archive),
            scenario_decodes=7*len(archive),pareto_size=len(front),
            best_makespan=min(p.objectives[0] for p in front),
            best_weighted_tardiness=min(p.objectives[1] for p in front),
            best_direct_waiting=min(p.objectives[2] for p in front),
            attempted=stats.attempted,duplicate_proposals=stats.duplicates,
            random_fallback_attempts=stats.random_fallback_attempts,
            candidate_pool=len(candidates),predicted_selected=sum(k=="predicted" for _,k in selected),
            exploration_selected=sum(k=="exploration" for _,k in selected),
            fit_seconds=fit_seconds,predict_seconds=predict_seconds,
            mae_makespan=mae[0],mae_weighted_tardiness=mae[1],mae_direct_waiting=mae[2],
            fallback_reason=reason))
        generation+=1
    return HybridResult(RunResult(archive,front,population,history,stats,perf_counter()-started),
                        extractor.names,features,screening_log,updates)
