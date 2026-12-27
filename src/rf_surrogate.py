"""Extract cheap chromosome features; never call the scheduler or read stress data."""
from statistics import mean, pstdev
from math import isfinite
from sklearn.ensemble import RandomForestRegressor
from src.data import MACHINES


class FeatureExtractor:
    def __init__(self, benchmark):
        if benchmark.partition != "search" or len(benchmark.scenarios) != 30:
            raise ValueError("RF features must come only from search scenarios")
        self.instance = benchmark.nominal
        self.jobs = self.instance.jobs
        self.n = len(self.jobs)
        calendars = [i.downtime for _, i in benchmark.scenarios]
        self.downtime = {m: mean(sum(b-a for a,b in c[m]) for c in calendars)
                         for m in MACHINES}
        scenario_jobs = [{j.job_id:j for j in case.jobs} for _, case in benchmark.scenarios]
        self.duration_stats = {}
        for j in self.jobs:
            for m in j.processing:
                ds = [row[j.job_id].processing[m] for row in scenario_jobs]
                self.duration_stats[j.job_id,m] = (mean(ds), pstdev(ds), max(ds))
        self.overlap = {}
        for j in self.jobs:
            for m,p in j.processing.items():
                lo, hi = j.release, max(j.due,j.release+p)
                self.overlap[j.job_id,m] = mean(
                    sum(max(0,min(hi,b)-max(lo,a)) for a,b in c[m]) for c in calendars)
        self.names = [f"{j.job_id}_{k}" for j in self.jobs
                      for k in ("queue_position","nominal_duration","mean_duration","duration_std","max_duration","M1","M2","M3")]
        self.names += [f"{m}_{k}" for m in MACHINES for k in (
            "job_count","workload","urgency_sum","slack_min","slack_mean","slack_max",
            "slack_std","weighted_workload","mean_downtime","window_overlap")]
        self.names.append("workload_imbalance")

    def transform(self, chromosome):
        assignment = chromosome.assignment(self.instance)
        position = {j:i/max(1,self.n-1) for q in chromosome.signature(self.instance)
                    for i,j in enumerate(q)}
        f, loads = [], []
        for j in self.jobs:
            m = assignment[j.job_id]
            f.extend((position[j.job_id],j.processing[m],*self.duration_stats[j.job_id,m],*(float(m==k) for k in MACHINES)))
        for m in MACHINES:
            jobs = [j for j in self.jobs if assignment[j.job_id]==m]
            slack = [j.due-j.release-j.processing[m] for j in jobs]
            load = sum(j.processing[m] for j in jobs)
            loads.append(load)
            f.extend((len(jobs),load,sum(1/(1+max(0,s)) for s in slack),
                      min(slack,default=0),mean(slack) if slack else 0,max(slack,default=0),
                      pstdev(slack) if slack else 0,
                      sum(j.weight*j.processing[m] for j in jobs),self.downtime[m],
                      sum(self.overlap[j.job_id,m] for j in jobs)))
        f.append(max(loads)-min(loads))
        if len(f)!=len(self.names) or not all(isfinite(v) for v in f):
            raise ValueError("Invalid policy features")
        return tuple(f)


class ObjectiveForests:
    def __init__(self,seed,trees=200,max_depth=None):
        self.models = [RandomForestRegressor(n_estimators=trees,min_samples_leaf=2,
                       max_depth=max_depth,n_jobs=1,random_state=(seed+104729*i)%(2**32))
                       for i in range(3)]

    def fit(self,features,objectives):
        if (not features or len(features)!=len(objectives)
                or any(len(y)!=3 or any(not isfinite(v) or v<0 for v in y) for y in objectives)):
            raise ValueError("Invalid labelled archive")
        for i,model in enumerate(self.models):
            model.fit(features,[y[i] for y in objectives])

    def predict(self,features):
        scores = [tuple(float(v) for v in row)
                  for row in zip(*(m.predict(features) for m in self.models))]
        if any(not all(isfinite(v) and v>=0 for v in row) for row in scores):
            raise ValueError("Invalid predicted objective vector")
        return scores
