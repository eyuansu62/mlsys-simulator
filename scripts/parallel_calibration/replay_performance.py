"""Score the actual simulator against independent formal generation cohorts.

Uses only frozen stage/communication Profiles. No end-to-end residual is fitted
on validation data. TTFT/TPOT use captured server lifecycle, while batch wall
and output-token throughput use complete offline generate() calls.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import statistics

from mlsys_sim.config import experiment_from_dict
from mlsys_sim.engine import simulate
from mlsys_sim.schema import RequestSpec
from mlsys_sim.serialization import experiment_dict


def metrics(rows):
    result={}
    for key in ('ttft_ms','tpot_ms','end_to_end_ms','batch_wall_ms','output_tokens_per_s'):
        selected=[row for row in rows if row['metric']==key]
        if selected:
            errors=sorted(r['ape_percent'] for r in selected)
            result[key]=dict(n=len(selected),mape_percent=statistics.mean(errors),
                mae=statistics.mean(abs(r['predicted']-r['observed']) for r in selected),
                p95_ape_percent=errors[min(len(errors)-1,int(.95*len(errors)))],
                observed_mean=statistics.mean(r['observed'] for r in selected),
                predicted_mean=statistics.mean(r['predicted'] for r in selected))
    return result


def score_layout(root,name):
    path=root/f'{name}-validation'
    normalized=json.loads((path/'normalized.json').read_text())
    observations={r['request_id']:r for r in normalized['observation']['requests']}
    scheduler=next(c for c in normalized['raw_records'] if c['kind']=='vllm_scheduler_capture')
    origin=scheduler['clock_origin_monotonic_ns']
    profile=json.loads((root/f'{name}-profile.json').read_text())
    exp=experiment_from_dict(normalized['experiment'])
    exp=replace(exp,calibration=replace(exp.calibration,backend='profile',
        profile_path=str(root/f'{name}-profile.json'),profile_version=profile['profile_version'],
        placement_communication_profile_path=os.environ.get('COMMUNICATION_PROFILE','/work/communication-profile.json')))
    rows=[]
    cohorts=[]
    for group in json.loads((path/'formal-intervals.json').read_text()):
        # Join by measured enqueue intervals, never guess the internal UUID suffix.
        members=[r for r in scheduler['requests'] if group['start_ns'] <= origin+round(r['arrival_ms']*1e6) <= group['end_ns']]
        if len(members)!=group['batch'] or any(r['input_tokens']!=group['input_tokens'] or r['output_tokens_actual']!=8 for r in members):
            raise RuntimeError('Ambiguous scheduler/generate cohort join')
        workload=tuple(RequestSpec(request_id=r['request_id'],arrival_ms=0,input_tokens=group['input_tokens'],output_tokens=8)
                       for r in members)
        replay=replace(exp,workload=workload)
        try:
            group_rows=[]
            result=simulate(replay)
            if result.result['status']!='COMPLETED' or any(r['status']!='COMPLETED' for r in result.requests):
                raise RuntimeError('Simulation did not complete the measured cohort')
            for predicted in result.requests:
                observed=observations[predicted['request_id']]
                for key in ('ttft_ms','tpot_ms','end_to_end_ms'):
                    value=observed[key]
                    estimate=predicted[key]
                    group_rows.append(dict(batch=group['batch'],input_tokens=group['input_tokens'],iteration=group['iteration'],
                        request_id=predicted['request_id'],metric=key,predicted=estimate,observed=value,
                        ape_percent=100*abs(estimate-value)/value))
            wall=max(r['completion_ms'] for r in result.requests)
            for key,predicted,observed in [('batch_wall_ms',wall,group['wall_ms']),
                ('output_tokens_per_s',group['batch']*8000/wall,group['batch']*8000/group['wall_ms'])]:
                group_rows.append(dict(batch=group['batch'],input_tokens=group['input_tokens'],iteration=group['iteration'],
                    metric=key,predicted=predicted,observed=observed,ape_percent=100*abs(predicted-observed)/observed))
            rows.extend(group_rows)
            cohorts.append(dict(batch=group['batch'],input_tokens=group['input_tokens'],iteration=group['iteration'],status='predicted'))
        except Exception as e:
            cohorts.append(dict(batch=group['batch'],input_tokens=group['input_tokens'],iteration=group['iteration'],status='unsupported',error=repr(e)))
    report=dict(layout=name,metrics=metrics(rows),cohorts=cohorts,rows=rows,
        coverage_percent=100*sum(c['status']=='predicted' for c in cohorts)/len(cohorts),
        scope='Fresh runtime exact-shape homogeneous offline cohorts; server TTFT/TPOT, separate generate wall throughput; no loaded-server SLA claim')
    tag=os.environ.get('REPLAY_TAG','v2')
    for target,data in [(root/f'{name}-replay-{tag}-report.json',report),(root/f'{name}-calibrated-{tag}-experiment.json',experiment_dict(exp))]:
        if target.exists():
            if json.loads(target.read_text())!=data:
                raise RuntimeError('Refusing to replace a different replay artifact: '+str(target))
            continue
        with target.open('x') as f:
            json.dump(data,f,indent=2)
    return dict(layout=name,coverage_percent=report['coverage_percent'],metrics=report['metrics'],
                unsupported=[r for r in cohorts if r['status']!='predicted'][:3])


if __name__=='__main__':
    root=Path('/work/stage-study')
    complete=json.loads((root/'complete.json').read_text())
    retry_root=Path('/work/stage-retry')
    retries={entry['layout']:entry for entry in json.loads((retry_root/'complete.json').read_text())['summaries']} if (retry_root/'complete.json').exists() else {}
    summary=[]
    for entry in complete['summaries']:
        selected_root=root
        if entry['status']!='complete' and retries.get(entry['layout'],{}).get('status')=='complete':
            entry=retries[entry['layout']]
            selected_root=retry_root
        if entry['status']!='complete':
            summary.append(entry)
            continue
        try:
            summary.append(score_layout(selected_root,entry['layout']))
        except Exception as e:
            summary.append(dict(layout=entry['layout'],status='failed',error=repr(e)))
    with (root/'replay-summary.json').open('x') as f:
        json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))
