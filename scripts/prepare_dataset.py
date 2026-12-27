"""Convert Xu (2025) benchmark data into derived unrelated-machine instances.

Preserves original job attributes and retained calendars; machine-specific
durations are reproducible synthetic derivatives, not measured benchmark data.
"""
from pathlib import Path
from collections import Counter, defaultdict
from io import BytesIO
import argparse, csv, hashlib, json, math, random, re, zipfile
import openpyxl

SIZES=(10,30,50)
MACHINES=('M1','M2','M3')
SEED=20261224  # Original split allocation; deliberately unchanged.
PROCESSING_SEED=20261225
FACTOR_SCALE=10000
FACTOR_MIN=8000
FACTOR_MAX=12000

def derive_processing_times(jobs, instance_id):
    """Assign distinct reproducible factors to each job's eligible machines."""
    for job in jobs:
        key=f"{PROCESSING_SEED}|{instance_id}|{job['job_id']}"
        seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
        rng=random.Random(seed)
        # Sample without replacement: the three factors must be distinct.
        factors=dict(zip(MACHINES, (v/FACTOR_SCALE for v in
                     rng.sample(range(FACTOR_MIN, FACTOR_MAX+1), len(MACHINES)))))
        job['processing_time_factors']=factors
        job['processing_times']={m:job['processing_time']*factors[m] for m in MACHINES}
        job['processing_time_derivation_seed']=seed
        if len(set(job['processing_times'].values())) != len(MACHINES):
            raise ValueError(f"Machine durations are not distinct: {instance_id} {job['job_id']}")


def display_path(s):
    try:
        return s.encode('cp437').decode('utf-8')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s

def rows(z, path):
    w=openpyxl.load_workbook(BytesIO(z.read(path)),data_only=True,read_only=True)
    try:
        if len(w.sheetnames)!=1: raise ValueError(f'Expected one sheet: {path}')
        return list(w.active.values)
    finally: w.close()

def number(v, label, nonnegative=True):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or (nonnegative and v<0):
        raise ValueError(f'Invalid numeric field {label}: {v!r}')
    return v

def parse(z, jobpath, calpath, n, m=4):
    jr=rows(z,jobpath); cr=rows(z,calpath)
    if len(jr)!=5 or any(len(r)!=n for r in jr): raise ValueError(f'Unexpected job rows: {jobpath}')
    if any(v is not None for v in jr[4][m:]): raise ValueError(f'Unexpected entries after machine counts: {jobpath}')
    counts=jr[4][:m]
    if len(counts)!=m or any(not isinstance(v,int) or v<0 for v in counts): raise ValueError(f'Invalid downtime counts: {jobpath}')
    jobs=[]
    for i,(p,r,d,w) in enumerate(zip(*jr[:4]),1):
        p=number(p,'processing time')
        if p<=0: raise ValueError('Non-positive duration')
        jobs.append(dict(job_id=f'J{i:02}',processing_time=p,release_time=number(r,'release time'),due_date=number(d,'due date'),weight=number(w,'weight'),processing_times={k:p for k in MACHINES},eligible_machines=list(MACHINES)))
    if len(cr)>3*m: raise ValueError(f'Unexpected calendar rows: {calpath}')
    cr+= [tuple()]*(3*m-len(cr))
    calendars=[]
    for i in range(m):
        triple=[list(cr[i]),list(cr[i+m]),list(cr[i+2*m])]
        width=max(map(len,triple))
        triple=[r+[None]*(width-len(r)) for r in triple]
        intervals=[]
        for a,b,dur in zip(*triple):
            if a is None and b is None and dur is None: continue
            a=number(a,'downtime start'); b=number(b,'downtime end'); dur=number(dur,'duration')
            if not a<b or not math.isclose(b-a,dur,rel_tol=0,abs_tol=1e-9): raise ValueError(f'Calendar inconsistency: {calpath}, machine {i+1}')
            intervals.append(dict(start=a,end=b,duration=dur))
        if len(intervals)!=counts[i]: raise ValueError(f'Calendar count mismatch: {jobpath}, machine {i+1}')
        intervals.sort(key=lambda v:v['start'])
        if any(a['end']>b['start'] for a,b in zip(intervals,intervals[1:])): raise ValueError(f'Overlapping downtime: {calpath}')
        calendars.append(intervals)
    return jobs,calendars

def write_csv(path, fields, records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)

def convert(source, output):
    output.mkdir(parents=True,exist_ok=True); (output/'instances').mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z:
        fs=defaultdict(dict)
        for path in z.namelist():
            if path.startswith('__MACOSX') or '/Instance data/' not in path: continue
            match=re.fullmatch(r'(job_information|unavalibilitytime)_(\d+)_(\d+)_(\d+)\.xlsx',Path(path).name)
            if not match:continue
            kind,m,n,rep=match.groups();m,n,rep=map(int,(m,n,rep))
            if m!=4 or n not in SIZES:continue
            group=tuple(re.findall(r'=([\d.]+)',Path(path).parent.name))
            if len(group)!=2:raise ValueError(f'Unrecognised group: {path}')
            key=(n,*group,rep)
            if kind in fs[key]:raise ValueError(f'Duplicate source file: {key} {kind}')
            fs[key][kind]=path
        groups=defaultdict(list)
        for key in sorted(fs): groups[key[:3]].append(key)
        if Counter(key[0] for key in fs)!=Counter({n:36 for n in SIZES}):raise ValueError('Expected 36 instances per size')
        rng=random.Random(SEED);splits={}
        # Within each job size, 22 development, 7 validation, 7 evaluation.
        # Five groups receive 2/1/1, two groups 3/1/0 and two 3/0/1.
        for n in SIZES:
            size_groups=sorted(k for k in groups if k[0]==n)
            rng.shuffle(size_groups)
            for idx,g in enumerate(size_groups):
                keys=sorted(groups[g]);rng.shuffle(keys)
                if len(keys)!=4:raise ValueError('Expected 4 repetitions per group')
                labels= ['development','development','development','validation'] if idx<2 else ['development','development','development','evaluation'] if idx<4 else ['development','development','validation','evaluation']
                splits.update(zip(keys,labels))
        records=[]; job_records=[]; machine_records=[]; downtime_records=[]
        for key,paths in sorted(fs.items()):
            n,theta,beta,rep=key
            if set(paths)!= {'job_information','unavalibilitytime'}:raise ValueError(f'Incomplete pair {key}')
            jp,cp=paths['job_information'],paths['unavalibilitytime']
            jobs,cal=parse(z,jp,cp,n)
            instance_id=f't{theta.replace(".","p")}_b{beta.replace(".","p")}_m3_n{n}_r{rep}'
            derive_processing_times(jobs,instance_id)
            kept=[dict(machine_id=m,unavailable_intervals=cal[i]) for i,m in enumerate(MACHINES)]
            provenance=dict(dataset='Xu (2025), Instance data and solution details, V2',doi='10.17632/7stfkg3fvg.2',license='CC BY 4.0',job_file=display_path(jp),calendar_file=display_path(cp),job_sha256=hashlib.sha256(z.read(jp)).hexdigest(),calendar_sha256=hashlib.sha256(z.read(cp)).hexdigest(),source_machine_count=4,retained_machines=list(MACHINES),removed_machine='M4',processing_time_model='derived unrelated parallel machines; original job duration multiplied by distinct seeded factors',processing_time_origin='synthetic derivative of original benchmark duration, not measured per-machine data',processing_factor_range=[FACTOR_MIN/FACTOR_SCALE,FACTOR_MAX/FACTOR_SCALE],processing_factor_resolution=1/FACTOR_SCALE,processing_base_seed=PROCESSING_SEED,processing_seed_method='SHA-256 of base seed, instance ID, and job ID; first 8 bytes as big-endian integer',eligibility_assumption='all retained machines eligible')
            obj=dict(instance_id=instance_id,theta=float(theta),beta=float(beta),replicate=rep,split=splits[key],num_jobs=n,num_machines=3,jobs=jobs,machines=kept,provenance=provenance)
            (output/'instances'/f'{instance_id}.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
            records.append(dict(instance_id=instance_id,theta=theta,beta=beta,replicate=rep,split=splits[key],num_jobs=n,num_machines=3,retained_intervals=sum(map(len,cal[:3])),removed_m4_intervals=len(cal[3]),job_file=display_path(jp),calendar_file=display_path(cp),job_sha256=provenance['job_sha256'],calendar_sha256=provenance['calendar_sha256']))
            for j in jobs:job_records.append(dict(instance_id=instance_id,job_id=j['job_id'],processing_time=j['processing_time'],release_time=j['release_time'],due_date=j['due_date'],weight=j['weight'],p_M1=j['processing_times']['M1'],p_M2=j['processing_times']['M2'],p_M3=j['processing_times']['M3'],factor_M1=j['processing_time_factors']['M1'],factor_M2=j['processing_time_factors']['M2'],factor_M3=j['processing_time_factors']['M3'],processing_time_origin='derived',processing_time_derivation_seed=j['processing_time_derivation_seed']))
            for m in kept:
                machine_records.append(dict(instance_id=instance_id,machine_id=m['machine_id'],downtime_count=len(m['unavailable_intervals'])))
                for order,iv in enumerate(m['unavailable_intervals'],1):
                    downtime_records.append(dict(instance_id=instance_id,machine_id=m['machine_id'],interval_id=order,**iv))
        write_csv(output/'manifest.csv',list(records[0]),records)
        write_csv(output/'jobs.csv',list(job_records[0]),job_records)
        write_csv(output/'machines.csv',list(machine_records[0]),machine_records)
        write_csv(output/'downtime.csv',list(downtime_records[0]),downtime_records)
        summary={
            'archive_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'instances':len(records),'job_rows':len(job_records),'machine_rows':len(machine_records),'retained_downtime_intervals':len(downtime_records),
            'instances_by_size':{str(n):sum(r['num_jobs']==n for r in records) for n in SIZES},
            'splits_by_size':{str(n):dict(Counter(r['split'] for r in records if r['num_jobs']==n)) for n in SIZES},
            'validation':'All selected source job and machine files parsed; original four-machine counts and duration arithmetic checked; no overlaps; all selected instances passed.',
            'split_seed':SEED,
            'processing_base_seed':PROCESSING_SEED,
            'processing_factor_range':[FACTOR_MIN/FACTOR_SCALE,FACTOR_MAX/FACTOR_SCALE],
            'processing_factor_resolution':1/FACTOR_SCALE,
            'scope':'Derived unrelated-machine instances, not original benchmark results. Original job attributes and retained downtime preserved. Machine-specific durations are synthetic derivatives; scenario uncertainty is generated separately.'
        }
        (output/'validation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path);parser.add_argument('output',type=Path)
    a=parser.parse_args();convert(a.archive,a.output)
