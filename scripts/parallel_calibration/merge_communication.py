"""Combine disjoint byte domains and score only independent acquisitions.

The initial data remains a baseline. A predeclared 100-sample repeat replaces
small-message fits for TP4/TP8; a separately frozen acquisition covers >=16MiB.
No knot is selected according to its validation error.
"""
import hashlib
import json
from pathlib import Path
import statistics

from mlsys_sim.placement_communication import PlacementCommunicationModel
from mlsys_sim.schema import Experiment, InfraSpec, DeviceSpec, StrategySpec, ModelSpec, CalibrationSpec


def digest(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


base=Path('/work/communication-study')
refine=Path('/work/communication-refinement')
large=Path('/work/communication-extension')
profile=json.loads(Path('/work/communication-profile.json').read_text())
profile['training']=[]
lineage=[]
for group in profile['groups']:
    ordinals=[int(x.rsplit('gpu',1)[1]) for x in group['devices']]
    name='-'.join(map(str,ordinals))
    small_dir=refine if (refine/f'{name}-profile.json').exists() else base
    small=json.loads((small_dir/f'{name}-profile.json').read_text())
    big=json.loads((large/f'{name}-profile.json').read_text())
    for op in group['operations']:
        group['operations'][op]=[k for k in small['knots'][op] if k['message_bytes']<16777216]+big['knots'][op]
    for directory,fit in [(small_dir,small),(large,big)]:
        profile['training'].append(dict(group=ordinals,source=str(directory),training_sha256=fit['training_sha256'],
            frozen_profile_sha256=digest(directory/f'{name}-profile.json'),frozen_at_unix=fit['frozen_at_unix']))
    lineage.append((name,group['devices'],small_dir))
profile['composition_policy']='Predeclared small-message replication for groups 0-3/0-7; separate >=16MiB domain; no validation-driven knot selection'
target=Path('/work/communication-profile-v2.json')
with target.open('x') as f:
    json.dump(profile,f,indent=2)
cal=CalibrationSpec(placement_communication_profile_path=str(target),
    **{k:profile['runtime'][k] for k in ['driver_version','rocm_version','rccl_version']})
exp=Experiment(calibration=cal, strategy=StrategySpec(tensor_parallel_size=8,model=ModelSpec(activation_dtype='bfloat16')),
    infra=InfraSpec(devices=tuple(DeviceSpec(**{k:d[k] for k in ['id','name','memory_bytes']}) for d in profile['devices'])))
model=PlacementCommunicationModel(exp)
scores=[]
validation_sources=[]
for name,devices,small_dir in lineage:
    rows=[]
    knots={op:{k['message_bytes'] for k in group['operations'][op]}
           for group in profile['groups'] if group['devices']==devices for op in group['operations']}
    for directory,is_large in [(small_dir,False),(large,True)]:
        path=directory/f'{name}-validation.json'
        val=json.loads(path.read_text())
        validation_sources.append(dict(path=str(path),sha256=digest(path)))
        for row in val['samples']:
            if (row['message_bytes']>=16777216)!=is_large:
                continue
            predicted=model.for_devices(row['operation'],row['message_bytes'],devices)['duration_ms']
            rows.append(dict(operation=row['operation'],message_bytes=row['message_bytes'],
                observed_ms=row['duration_ms'],predicted_ms=predicted,
                ape_percent=100*abs(predicted-row['duration_ms'])/row['duration_ms'],
                absolute_error_ms=abs(predicted-row['duration_ms']),
                unseen_size=row['message_bytes'] not in knots[row['operation']]))
    for op in knots:
        for unseen in (False,True):
            selected=[r for r in rows if r['operation']==op and r['unseen_size']==unseen]
            scores.append(dict(group=devices,operation=op,unseen_size=unseen,n=len(selected),
                mape_percent=statistics.mean(r['ape_percent'] for r in selected),
                mae_ms=statistics.mean(r['absolute_error_ms'] for r in selected)))
    with (large/f'{name}-combined-validation.json').open('x') as f:
        json.dump(rows,f)
with Path('/work/communication-summary-v2.json').open('x') as f:
    json.dump(dict(metrics=scores,validation_sources=validation_sources,profile_sha256=digest(target),
        byte_domain=[256,67108864],composition_policy=profile['composition_policy']),f,indent=2)
print(json.dumps(scores,indent=2))
