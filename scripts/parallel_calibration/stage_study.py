"""Sequential TP/PP study; freeze existing stage Profiles before fresh validation."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/work/stage-study')
LAYOUTS = [('tp1',1,1,[0]), ('tp2-local',2,1,[0,1]), ('tp2-cross',2,1,[0,4]),
           ('tp4',4,1,[0,1,2,3]), ('tp8',8,1,list(range(8))),
           ('pp2-local',1,2,[0,1]), ('pp2-cross',1,2,[0,4]), ('pp4',1,4,[0,1,2,3]),
           ('tp2-pp2',2,2,[0,1,2,3]), ('tp4-pp2',4,2,list(range(8))),
           ('tp2-pp4',2,4,list(range(8)))]


def save(path, value):
    with path.open('x') as f:
        json.dump(value,f,indent=2)


def select_formal(path):
    normalized = json.loads((path/'normalized.json').read_text())
    if not normalized['canonical_stage_ready']:
        raise RuntimeError('Canonical stage capture is incomplete: '+str(normalized['capture_summary']))
    intervals = json.loads((path/'formal-intervals.json').read_text())
    dataset = deepcopy(normalized['dataset'])
    raw = json.loads((path/'raw-captures.json').read_text())
    eligible = {}
    for channel in raw:
        if channel['kind']!='vllm_internal_capture':
            continue
        for row in channel['records']:
            matches = [i for i in intervals if row.get('start_monotonic_ns',-1)>=i['start_ns']
                       and row.get('end_monotonic_ns',2**64)<=i['end_ns']]
            key=(channel['stage_index'],row['sample_id'])
            eligible.setdefault(key,[]).append(len(matches)==1)
    keep, excluded = [], []
    for row in dataset['records']:
        record = json.loads(row['record_id'].removeprefix('vllm-record:'))
        key=(row['stage_index'],record[-1])
        flags=eligible[key]
        if len(flags)==dataset['identity']['parallelism']['tensor_parallel_size'] and all(flags):
            keep.append(row)
        else:
            excluded.append(row['record_id'])
    if not keep:
        raise RuntimeError('No formal intervals matched')
    dataset['records']=keep
    dataset['dataset_id']+='-formal'
    dataset['notes']['formal_selection']={'rule':'Every participating rank interval contained in a measured generate call',
        'intervals_sha256':hashlib.file_digest((path/'formal-intervals.json').open('rb'),'sha256').hexdigest(),
        'excluded_record_ids':excluded, 'raw_record_count':len(normalized['dataset']['records'])}
    save(path/'formal-dataset.json',dataset)
    return dataset


def acquire(name,tp,pp,devices,cohort):
    out=ROOT/f'{name}-{cohort}'
    env=dict(os.environ, HIP_VISIBLE_DEVICES=','.join(map(str,devices)), PYTHONPATH='/work/repo'+os.pathsep+os.environ.get('PYTHONPATH',''),
             OMP_NUM_THREADS='1', NCCL_DEBUG='WARN')
    cmd=[sys.executable,'/work/stage_session.py','--model','/work/models/Qwen3-4B',
         '--tp',str(tp),'--pp',str(pp),'--out',str(out),'--cohort',cohort]
    with (ROOT/f'{name}-{cohort}.log').open('x') as log:
        subprocess.run(['timeout','--kill-after=30','900',*cmd],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return select_formal(out)


def main():
    from mlsys_sim.calibration import calibrate_dataset, validate_profile_repeats
    ROOT.mkdir(exist_ok=False)
    save(ROOT/'protocol.json',dict(layouts=LAYOUTS, model='Qwen3-4B BF16', lengths=[32,128,512,1024],
        batches=[1,4,8], formal_repeats=4, warmup_repeats=2, output_tokens=8,
        execution='eager synchronous MRv1; no cache/chunk/custom-AllReduce; native mixed-capable scheduling, homogeneous submitted batches',
        validation='New process after profile freeze, exact-shape independent repeats, no unseen-shape claim',
        targets={'coverage_percent':100,'stage_mape_percent':15}, started=time.time()))
    summaries=[]
    for name,tp,pp,devices in LAYOUTS:
        print('START',name,flush=True)
        try:
            training=acquire(name,tp,pp,devices,'train')
            profile=calibrate_dataset(training,profile_version='w7900d-20261128-'+name)
            save(ROOT/f'{name}-profile.json',profile)
            save(ROOT/f'{name}-freeze.json',dict(frozen_at=time.time(),
                sha256=hashlib.file_digest((ROOT/f'{name}-profile.json').open('rb'),'sha256').hexdigest()))
            validation=acquire(name,tp,pp,devices,'validation')
            result=validate_profile_repeats(profile,training,validation)
            save(ROOT/f'{name}-validation-report.json',result)
            summaries.append(dict(layout=name,status='complete',report=str(ROOT/f'{name}-validation-report.json')))
        except Exception as e:
            summaries.append(dict(layout=name,status='failed',error=repr(e)))
        (ROOT/'progress.json').write_text(json.dumps(summaries,indent=2))
        print('END',name,summaries[-1],flush=True)
    save(ROOT/'complete.json',dict(summaries=summaries,completed=time.time()))


if __name__=='__main__':
    main()
