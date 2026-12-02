"""Package frozen per-placement fits without refitting on validation data."""
import hashlib
import json
from pathlib import Path
import re

root=Path('/work/communication-study')
inventory=json.loads(Path('/work/probe-all/inventory.json').read_text())
complete=json.loads((root/'complete.json').read_text())
profiles=[]
metrics=[]
bindings={}
for entry in complete['summaries']:
    if entry['status']!='complete':
        continue
    name='-'.join(map(str,entry['group']))
    path=root/f'{name}-profile.json'
    fit=json.loads(path.read_text())
    profiles.append((entry,fit,path))
    for ordinal,metadata in zip(entry['group'],fit['metadata']):
        uuid=re.search(r'uuid=([^,]+)',metadata['device']).group(1)
        if ordinal in bindings and bindings[ordinal]!=uuid:
            raise RuntimeError('Device UUID changed')
        bindings[ordinal]=uuid
    for row in entry['metrics']:
        metrics.append(dict(group=entry['group'],**row))
stacks={(m['torch'],m['hip'],tuple(m['rccl_version']),tuple(x['sha256'] for x in m['rccl_libraries']))
        for _,fit,_ in profiles for m in fit['metadata']}
if len(stacks)!=1:
    raise RuntimeError('Communication stack changed')
torch_version,hip_version,rccl,library_hashes=next(iter(stacks))
profile=dict(schema_version=1,kind='placement_communication_profile',source='measured',
    activation_dtype='bfloat16',timing_boundary='maximum_rank_synchronized_host_completion',
    model='piecewise_linear_bytes_no_extrapolation',
    runtime=dict(inventory['versions'],rccl_version='.'.join(map(str,rccl)),torch_version=torch_version,
                 hip_version=hip_version,rccl_library_sha256=list(library_hashes)),
    devices=[dict(id=f'wx-w7900d-gpu{i}',name=d['name'],memory_bytes=d['memory_bytes'],uuid=bindings[i])
             for i,d in enumerate(inventory['devices'])],
    groups=[dict(devices=[f'wx-w7900d-gpu{i}' for i in entry['group']],operations=fit['knots']) for entry,fit,_ in profiles],
    training=[dict(group=entry['group'],training_sha256=fit['training_sha256'],frozen_at_unix=fit['frozen_at_unix'],
                   frozen_profile_sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()) for entry,fit,path in profiles])
with Path('/work/communication-profile.json').open('x') as f:
    json.dump(profile,f,indent=2)
summary=dict(status='complete',groups=len(profiles),metrics=metrics,failed=[e for e in complete['summaries'] if e['status']!='complete'])
with Path('/work/communication-summary.json').open('x') as f:
    json.dump(summary,f,indent=2)
print(json.dumps(dict(groups=len(profiles),metrics=metrics[:6])))
