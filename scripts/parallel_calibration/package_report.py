"""Build portable profiles, experiment examples, accuracy tables and receipts."""
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import statistics
import tarfile

ROOT=Path('/work')
DEST=ROOT/'delivery'


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(data,f,indent=2)


def sha(path):
    return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def avg(rows,key):
    return statistics.mean(r[key] for r in rows) if rows else None


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def fmt(value):
    return '—' if value is None else f'{value:.2f}'


def main():
    DEST.mkdir(exist_ok=False)
    for directory in ['profiles','experiments','reports','receipts']:
        (DEST/directory).mkdir()
    shutil.copy2(ROOT/'communication-profile-v2.json',DEST/'communication-profile.json')
    shutil.copy2(ROOT/'communication-summary-v2.json',DEST/'reports/communication-summary.json')
    shutil.copy2(ROOT/'communication-summary.json',DEST/'reports/communication-baseline-summary.json')
    shutil.copy2(ROOT/'probe-all/inventory.json',DEST/'receipts/inventory.json')
    summaries=json.loads((ROOT/'stage-study/replay-summary.json').read_text())
    accuracy=[]
    measurements=[]
    artifact_sources=[]
    for entry in summaries:
        name=entry['layout']
        directory=ROOT/'stage-retry' if name=='tp8' else ROOT/'stage-study'
        report_path=directory/f'{name}-replay-v3-report.json'
        if not report_path.exists():
            accuracy.append(dict(layout=name,status='failed',details=entry))
            continue
        report=json.loads(report_path.read_text())
        stages=json.loads((directory/f'{name}-validation-report.json').read_text())
        phase_errors={}
        for phase in ['prefill','decode']:
            selected=[r for r in stages['records'] if json.loads(r['shape_key'])[0]==phase and r['status']=='PREDICTED']
            phase_errors[phase]=avg(selected,'absolute_relative_error')*100 if selected else None
        accuracy.append(dict(layout=name,status='complete',coverage_percent=report['coverage_percent'],
            stage=stages['summary'],stage_phase_mape_percent=phase_errors,end_to_end=report['metrics']))
        for batch in [1,4,8]:
            for length in [32,128,512,1024]:
                row=dict(layout=name,batch=batch,input_tokens=length,output_tokens=8)
                for metric in ['ttft_ms','tpot_ms','batch_wall_ms','output_tokens_per_s']:
                    selected=[r for r in report['rows'] if r['batch']==batch and r['input_tokens']==length and r['metric']==metric]
                    row[metric]=avg(selected,'observed')
                measurements.append(row)
        profile=directory/f'{name}-profile.json'
        shutil.copy2(profile,DEST/'profiles'/f'{name}.json')
        shutil.copy2(directory/f'{name}-freeze.json',DEST/'receipts'/f'{name}-freeze.json')
        shutil.copy2(directory/f'{name}-validation-report.json',DEST/'reports'/f'{name}-stage-validation.json')
        shutil.copy2(report_path,DEST/'reports'/f'{name}-end-to-end.json')
        exp=json.loads((directory/f'{name}-calibrated-v3-experiment.json').read_text())
        exp['calibration']['profile_path']=f'../profiles/{name}.json'
        exp['calibration']['placement_communication_profile_path']='../communication-profile.json'
        exp['workload']=[dict(request_id=f'request-{i}',arrival_ms=0,input_tokens=128,output_tokens=8) for i in range(8)]
        save(DEST/'experiments'/f'{name}.json',exp)
        for cohort in ['train','validation']:
            folder=directory/f'{name}-{cohort}'
            for filename in ['raw-captures.json','formal-intervals.json','formal-dataset.json','generation-wall.json','normalized.json','experiment.json','summary.json']:
                path=folder/filename
                artifact_sources.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    comm=json.loads((ROOT/'communication-summary-v2.json').read_text())
    save(DEST/'accuracy.json',dict(layouts=accuracy,communication=comm,
        scope=dict(model='Qwen3-4B BF16',model_revision='1cfa9a7208912126459214e8b04321603b3df60c',
            batches=[1,4,8],input_tokens=[32,128,512,1024],output_tokens=8,train_repetitions=4,validation_repetitions=4,
            stage_validation='Fresh process after frozen profile; retained exact shapes',
            communication_validation='Fresh processes, repeated and unseen midpoint message sizes',
            serving='Synchronous eager MRv1 homogeneous offline cohorts; not loaded-server SLA or general PP pipeline occupancy validation')))
    save(DEST/'measurements.json',measurements)
    save(DEST/'receipts/raw-artifacts-manifest.json',artifact_sources)
    with (DEST/'measurements.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    source_files=list((ROOT/'repo/mlsys_sim').glob('*.py'))+list(ROOT.glob('*.py'))
    save(DEST/'receipts/source-manifest.json',[dict(path=str(p),sha256=sha(p)) for p in source_files])
    model=ROOT/'models/Qwen3-4B'
    save(DEST/'receipts/model-manifest.json',[dict(name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(model.glob('*')) if p.is_file()])
    for directory in ['communication-study','communication-refinement','communication-extension','stage-study','stage-retry']:
        for filename in ['protocol.json','complete.json','progress.json']:
            path=ROOT/directory/filename
            if path.exists():
                shutil.copy2(path,DEST/'receipts'/f'{directory}-{filename}')
    table_rows=[]
    for row in accuracy:
        if row['status']!='complete':
            table_rows.append([row['layout'],'FAILED','—','—','—','—'])
            continue
        e=row['end_to_end']
        table_rows.append([row['layout'],fmt(row['stage']['mape_percent']),fmt(e.get('ttft_ms',{}).get('mape_percent')),
            fmt(e.get('tpot_ms',{}).get('mape_percent')),fmt(e.get('output_tokens_per_s',{}).get('mape_percent')),fmt(row['coverage_percent'])])
    comm_rows=[]
    for op in ['p2p','allreduce','allgather']:
        for unseen in [False,True]:
            selected=[r for r in comm['metrics'] if r['operation']==op and r['unseen_size']==unseen]
            comm_rows.append([op,'未见消息大小' if unseen else '相同消息大小',len(selected),
                fmt(avg(selected,'mape_percent')),fmt(max(r['mape_percent'] for r in selected))])
    perf_rows=[[r['layout'],fmt(r['ttft_ms']),fmt(r['tpot_ms']),fmt(r['output_tokens_per_s'])]
               for r in measurements if r['batch']==8 and r['input_tokens']==128]
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>W7900D TP / PP 校准报告</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#172331;max-width:1160px;margin:40px auto;padding:0 24px;background:#fafbfc}h1{font-size:30px}h2{margin-top:32px}table{border-collapse:collapse;width:100%;background:white;margin:16px 0}th,td{text-align:right;padding:10px 14px;border-bottom:1px solid #dfe5ec}th:first-child,td:first-child{text-align:left}th{background:#eaf0f7}code{background:#edf1f5;padding:2px 5px}a{color:#135cb0}.note{border-left:4px solid #e0a329;padding:12px 20px;background:#fff7e7}</style>
<h1>W7900D 八卡 TP / PP 校准</h1><p>2026-11-28 · Qwen3-4B BF16 · 八张 48 GiB W7900D · PCIe 4.0 ×16 · GPU 0–3 / 4–7 分属两个 NUMA 节点。</p>
<p>训练和验证使用不同运行进程。Stage profile 在验证开始前冻结；通信按实际卡组、操作与消息大小拟合。所有正式慢样本保留，warmup 按事先声明的调用区间排除并保留原始证据。</p>
<h2>独立验证准确度</h2><p>表中误差为 MAPE（%），越低越好。Stage 目标为 ≤15%；端到端列直接来自 simulator 回放，没有使用验证数据拟合额外偏差。</p>'''
    body+=table(['布局','Stage 误差 %','TTFT 误差 %','TPOT 误差 %','吞吐误差 %','端到端覆盖 %'],table_rows)
    body+='<h2>通信模型</h2><p>256 B–64 MiB，BF16。P2P 为单向消息；AllGather 大小为完整输出。均值误差对卡组等权；最大值显示最差卡组，避免掩盖不稳定布局。初始八卡 AllGather 波动大，初始结果和更大样本复测均保留在 reports / receipts。</p>'
    body+=table(['操作','验证类型','卡组数','平均 MAPE %','最差卡组 MAPE %'],comm_rows)
    body+='<h2>实测性能示例</h2><p>Batch 8、输入 128 tokens、每个请求输出 8 tokens。TTFT / TPOT 是服务端计时；吞吐以完整离线 generate() 调用的 wall time 为分母。</p>'
    body+=table(['布局','TTFT ms','TPOT ms','输出 tokens/s'],perf_rows)
    body+='''<h2>适用范围与限制</h2><div class="note">Stage 准确度仅覆盖 batch 1/4/8、输入 32/128/512/1024、输出 8 tokens 的独立重复；native PP profile 不做未见 shape 外推。执行模式是 eager、同步 MRv1，无 prefix cache、无 chunked prefill、关闭 custom AllReduce。Native scheduler 可混批，但本次提交的是同形 batch。结果不代表 CUDA/HIP graphs、其他模型、长期高并发 SLA 或充分填满多 microbatch 的 PP 吞吐。通信模型不模拟共享链路竞争或通信计算重叠。</div>
<h2>可复现产物</h2><p><a href="accuracy.json">完整准确度 JSON</a> · <a href="measurements.csv">逐布局逐 shape 性能 CSV</a> · <a href="measurements.json">性能 JSON</a> · <a href="receipts/raw-artifacts-manifest.json">原始数据 SHA256 清单</a></p>
<p><code>profiles/</code> 为冻结 stage profiles，<code>communication-profile.json</code> 为通信模型，<code>experiments/</code> 为可直接运行的相对路径示例。完整 raw captures 留在专属远程实验目录，清单记录其路径、大小及 SHA256。</p>
<pre>python -m mlsys_sim simulate --experiment experiments/tp4-pp2.json --out replay-tp4-pp2</pre>
<p>源代码新增 TP8 配置支持和 placement_communication_profile_path。基础回归运行 1,799 项，2 项跳过，其余通过；TP8 后续定向回归 58 项、最终通信域校验 9 项均通过。软件测试通过不等于所有硬件域均满足准确度目标。</p></html>'''
    (DEST/'report.html').write_text(body,encoding='utf-8')
    save(DEST/'manifest.json',[dict(path=str(p.relative_to(DEST)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(DEST.rglob('*')) if p.is_file()])
    with tarfile.open(ROOT/'delivery.tar.gz','w:gz') as tar:
        tar.add(DEST,arcname='w7900d-20261128')
    print(json.dumps(dict(path=str(DEST),layouts=len(accuracy),bundle_bytes=(ROOT/'delivery.tar.gz').stat().st_size)))


if __name__=='__main__':
    main()
