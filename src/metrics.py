"""Exact three-objective hypervolume, common bounds and dispatching references."""
from math import isfinite
from src.data import MACHINES
from src.scheduler import earliest_start
from src.fitness import evaluate_policy
from src.objectives import aggregate_objectives
from src.nsga2 import dominates

REFERENCE = (1.1, 1.1, 1.1)


def objective_bounds(benchmark):
    """Conservative input-only bounds, shared across methods on this scenario set.

    All jobs could run serially after the latest release/calendar end; even
    that conservative envelope dominates the decoder's completion times.
    Aggregate the per-scenario bounds using the same definition as fitness.
    """
    bounds = []
    for _, instance in benchmark.scenarios:
        last_release = max(j.release for j in instance.jobs)
        last_downtime_end = max((b for intervals in instance.downtime.values()
                                 for _, b in intervals), default=0)
        completion = max(last_release, last_downtime_end) + sum(
            max(j.processing.values()) for j in instance.jobs)
        tardiness = sum(j.weight * max(0, completion-j.due) for j in instance.jobs)
        bounds.append((completion, tardiness))
    return tuple(max(1.0, v) for v in aggregate_objectives(bounds))


def normalise(point, bounds):
    point = tuple(point)
    if len(point) != 3 or len(bounds) != 3:
        raise ValueError("Expected three objectives")
    if any(not isfinite(x) or x < 0 or x > b+1e-7 for x,b in zip(point,bounds)):
        raise ValueError(f"Objective outside pre-established bounds: {point}")
    return tuple(x/b for x,b in zip(point,bounds))


def insert_nondominated(front, point):
    if point in front or any(dominates(p,point) for p in front):
        return front
    return [p for p in front if not dominates(point,p)] + [point]


def area_2d(points, reference):
    """Area of union of rectangles [y,ref_y] × [z,ref_z]."""
    ry,rz=reference
    ordered=sorted(points)
    area=0.0
    best_z=rz
    for i,(y,z) in enumerate(ordered):
        best_z=min(best_z,z)
        upper=ordered[i+1][0] if i+1<len(ordered) else ry
        area+=(upper-y)*(rz-best_z)
    return area


def hypervolume(points, reference=REFERENCE):
    """Exact union volume of dominated boxes for minimisation in three dimensions."""
    points=sorted(set(tuple(p) for p in points))
    if len(reference)!=3 or any(not isfinite(x) for x in reference):
        raise ValueError("Invalid reference point")
    if any(len(p)!=3 or any(not isfinite(x) or x>r for x,r in zip(p,reference))
           for p in points):
        raise ValueError("Point outside reference box")
    active=[]
    result=0.0
    for i,(x,y,z) in enumerate(points):
        active.append((y,z))
        upper=points[i+1][0] if i+1<len(points) else reference[0]
        if upper>x:
            result+=(upper-x)*area_2d(active,reference[1:])
    return result


def dispatch_policy(benchmark, rule):
    """FIFO or EDD, then choose earliest nominal feasible completion per job."""
    instance=benchmark.nominal
    if rule not in ("FIFO","EDD"):
        raise ValueError("Unknown dispatch rule")
    jobs=sorted(instance.jobs,key=lambda j:((j.release if rule=="FIFO" else j.due),j.job_id))
    ready=dict.fromkeys(MACHINES,0.0)
    assignment={}
    for j in jobs:
        options=[]
        for m in MACHINES:
            if m in j.processing:
                p=j.processing[m]
                start=earliest_start(max(ready[m],j.release),p,instance.downtime[m])
                options.append((start+p,m))
        end,m=min(options)
        ready[m]=end
        assignment[j.job_id]=m
    order=[j.job_id for j in jobs]
    return order,assignment


def dispatch_scores(benchmark,rule):
    order,assignment=dispatch_policy(benchmark,rule)
    return evaluate_policy(benchmark,order,assignment).objectives
