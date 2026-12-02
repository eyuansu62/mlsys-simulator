"""Fit existing main parameters to frozen observations; never change model equations.

Requires NumPy/SciPy only for offline fitting. Generated experiment JSON files
run with the ordinary dependency-free simulator. See the adjacent protocol for
the predeclared retrospective split, weighting and limitations.
"""
import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
import gzip
import hashlib
import html
import json
from pathlib import Path
import platform
import statistics
import subprocess

import numpy as np
import scipy
from scipy.optimize import least_squares, lsq_linear

from mlsys_sim.config import experiment_from_dict
from mlsys_sim.engine import simulate
from mlsys_sim.performance import AnalyticalModel, _allgather_ms, ring_allreduce_ms
from mlsys_sim.schema import RequestSpec, SimulationError
from mlsys_sim.serialization import experiment_dict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    if path.suffix == '.gz':
        raw = gzip.compress(raw, mtime=0)
    with path.open('xb') as stream:
        stream.write(raw)


def metric(pairs):
    observed = np.array([r[0] for r in pairs], dtype=float)
    predicted = np.array([r[1] for r in pairs], dtype=float)
    ape = 100 * np.abs(predicted - observed) / observed
    return dict(n=len(pairs), mape_percent=float(ape.mean()),
                p95_ape_percent=float(np.quantile(ape, .95)),
                mae=float(np.abs(predicted - observed).mean()),
                bias=float((predicted - observed).mean()))


def comm_coeff(operation, ranks, size):
    if operation == 'p2p':
        return [1 / 1000, size / 1e6]
    multiplier = 2 if operation == 'allreduce' else 1
    return [multiplier * (ranks - 1) / 1000,
            multiplier * (ranks - 1) / ranks * size / 1e6]


def comm_predict(row, parameters):
    ranks, size = len(row['group']), row['message_bytes']
    bandwidth, latency = parameters['link_bandwidth_gbps'], parameters['link_latency_us']
    if row['operation'] == 'allreduce':
        return ring_allreduce_ms(ranks, size, bandwidth, latency)
    if row['operation'] == 'allgather':
        return _allgather_ms(ranks, size, bandwidth, latency)
    return latency / 1000 + size / (bandwidth * 1e6)


def fit_communication(data):
    groups = defaultdict(list)
    for row in data:
        if row['cohort'] == 'train' and len(row['group']) <= 4:
            groups[(tuple(row['group']), row['operation'], row['message_bytes'])].append(row['duration_ms'])
    counts = Counter((group, op) for group, op, size in groups)
    design, target, weights = [], [], []
    for (group, op, size), values in sorted(groups.items()):
        mean = statistics.mean(values)
        design.append(comm_coeff(op, len(group), size))
        target.append(mean)
        weights.append(1 / mean / np.sqrt(counts[group, op]))
    a, y, w = np.asarray(design), np.asarray(target), np.asarray(weights)
    fit = lsq_linear(a * w[:, None], y * w, bounds=([0, 1e-8], [np.inf, np.inf]), tol=1e-13)
    assert fit.success
    parameters = dict(link_latency_us=float(fit.x[0]), link_bandwidth_gbps=float(1 / fit.x[1]))
    return parameters, dict(training_cells=len(groups), training_rows=sum(map(len, groups.values())),
                            weighted_squared_error=float(np.sum((w * (a @ fit.x - y))**2)),
                            parameters_at_bounds=fit.active_mask.tolist()), groups


def shape_key(row):
    return (row['phase'], row['stage_index'], tuple(row['query_tokens']), tuple(row['context_lengths']))


def input_size(row):
    if row['phase'] == 'prefill':
        assert len(set(row['query_tokens'])) == 1
        return row['query_tokens'][0]
    assert row['phase'] == 'decode' and set(row['query_tokens']) == {1}
    assert len(set(row['context_lengths'])) == 1
    context = row['context_lengths'][0]
    candidates = [size for size in (32, 128, 512, 1024) if size <= context <= size + 6]
    assert len(candidates) == 1, context
    return candidates[0]


def holdout(row):
    return len(row['query_tokens']) == 4 or input_size(row) == 512


def original_experiment(mapping):
    # The acquisition metadata may contain the old draft's optional selector;
    # remove it, without importing or enabling any draft implementation.
    mapping = deepcopy(mapping)
    # Stage features do not depend on arrivals. The measured cohorts are
    # reconstructed explicitly below for end-to-end replay.
    mapping['workload'] = []
    cal = mapping['calibration']
    cal.pop('placement_communication_profile_path', None)
    cal.update(backend='analytical', profile_path=None, profile_version='uncalibrated-v1',
               replica_profile_paths=[], allow_extrapolation=False, allow_test_fixture=False,
               native_pp_communication_profile_path=None, replica_native_pp_communication_profile_paths=[],
               analytical_costs=[], workspace_profile_path=None, replica_workspace_profile_paths=[])
    return experiment_from_dict(mapping)


def features(exp, row, communication):
    nominal = replace(exp, infra=replace(exp.infra, **communication),
                      calibration=replace(exp.calibration, compute_efficiency=1., bandwidth_efficiency=1.,
                                          launch_overhead_us=0., framework_overhead_us=0.))
    args = (row['phase'], row['query_tokens'], row['context_lengths'], row['stage_index'])
    base = AnalyticalModel(nominal).estimate_step(*args)
    launch = AnalyticalModel(replace(nominal, calibration=replace(nominal.calibration,
                                                                 launch_overhead_us=1000.))).estimate_step(*args)
    parts = [base.breakdown[name] for name in ('linear', 'attention', 'misc', 'embedding_and_output')]
    return ([part['compute_ms'] for part in parts], [part['memory_ms'] for part in parts],
            launch.duration_ms - base.duration_ms, float(row['stage_index'] == 0),
            base.breakdown['communication']['duration_ms'])


def predict_features(x, feature_rows):
    compute, memory, launch, framework, communication = feature_rows
    return np.maximum(compute * x[0], memory * x[1]).sum(axis=1) + launch * x[2] + framework * x[3] + communication


def arrays(rows):
    return tuple(np.asarray(values) for values in zip(*rows))


def fit_stages(layouts, experiments, communication):
    cells, provenance = [], []
    for layout in layouts:
        name = layout['layout']
        if name not in experiments:
            continue
        grouped = defaultdict(list)
        for row in layout['train']:
            if not holdout(row):
                grouped[shape_key(row)].append(row)
        for key, records in grouped.items():
            observed = statistics.mean(r['duration_ms'] for r in records)
            cells.append(dict(layout=name, phase=key[0], features=features(experiments[name], records[0], communication),
                              observed=observed, records=[r['record_id'] for r in records]))
        provenance.append(dict(layout=name, dataset_sha256=layout['train_dataset_sha256'],
                               included_records=sum(map(len, grouped.values())),
                               excluded_shape_rows=len(layout['train']) - sum(map(len, grouped.values()))))
        print(json.dumps(dict(prepared_training_layout=name, shape_cells=len(grouped))), flush=True)
    feature_rows = arrays([row['features'] for row in cells])
    target = np.array([row['observed'] for row in cells])
    counts = Counter((row['layout'], row['phase']) for row in cells)
    weights = np.array([1 / row['observed'] / np.sqrt(counts[row['layout'], row['phase']]) for row in cells])

    def residual(x):
        return weights * (predict_features(x, feature_rows) - target)

    starts = [[2, 2, .002, .005], [10, 2, .01, 1], [2, 10, .02, 0],
              [10, 10, .05, 1], [50, 2, .001, 5], [2, 50, .001, 5]]
    fits = [least_squares(residual, start, bounds=([1, 1, 0, 0], [np.inf] * 4),
                          x_scale='jac', ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=2500)
            for start in starts]
    successful = [fit for fit in fits if fit.success]
    if not successful:
        raise RuntimeError('All deterministic optimization starts failed')
    best = min(successful, key=lambda fit: float(np.dot(fit.fun, fit.fun)))
    x = best.x
    parameters = dict(compute_efficiency=float(1 / x[0]), bandwidth_efficiency=float(1 / x[1]),
                      launch_overhead_us=float(1000 * x[2]), framework_overhead_us=float(1000 * x[3]))
    return parameters, dict(training_cells=len(cells), provenance=provenance,
                            chosen_training_loss=float(np.dot(best.fun, best.fun)),
                            starts=[dict(initial=start, success=bool(fit.success),
                                         loss=float(np.dot(fit.fun, fit.fun)), solution=fit.x.tolist())
                                    for start, fit in zip(starts, fits)],
                            jacobian_rank=int(np.linalg.matrix_rank(best.jac)),
                            jacobian_singular_values=np.linalg.svd(best.jac, compute_uv=False).tolist(),
                            active_bounds=best.active_mask.tolist())


def variants(exp, communication, calibration):
    comm = replace(exp, infra=replace(exp.infra, **communication))
    return dict(baseline=exp, communication_only=comm,
                fitted=replace(comm, calibration=replace(comm.calibration, **calibration,
                                                        profile_version='w7900d-main-parameters-v1')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if digest(args.data) != protocol['observations_sha256']:
        raise ValueError('Observation snapshot differs from the frozen protocol')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    tracked_model_changes = subprocess.check_output([
        'git', 'diff', protocol['base_commit'], '--', 'mlsys_sim', ':(exclude)mlsys_sim/config.py'], text=True)
    if tracked_model_changes:
        raise ValueError('Simulator source differs from the main baseline')
    # Permit only the requested file-loading convenience; configuration parsing
    # and validation used by the fitter must remain identical to main.
    original_config = subprocess.check_output(['git', 'show', protocol['base_commit'] + ':mlsys_sim/config.py']).decode('utf-8')
    current_config = (Path(__file__).resolve().parents[1] / 'mlsys_sim/config.py').read_text(encoding='utf-8')
    old_functions = {node.name: ast.dump(node) for node in ast.parse(original_config).body if isinstance(node, ast.FunctionDef)}
    new_functions = {node.name: ast.dump(node) for node in ast.parse(current_config).body if isinstance(node, ast.FunctionDef)}
    if any(new_functions.get(name) != value for name, value in old_functions.items() if name != 'load_experiment'):
        raise ValueError('Main configuration validation semantics changed')
    args.out.mkdir(parents=True, exist_ok=False)
    data = json.loads(gzip.decompress(args.data.read_bytes()))
    experiments, unsupported = {}, []
    for layout in data['layouts']:
        try:
            experiments[layout['layout']] = original_experiment(layout['experiment'])
        except SimulationError as exc:
            unsupported.append(dict(layout=layout['layout'], error_code=exc.code, message=str(exc)))
    if len(experiments) != 10 or [r['layout'] for r in unsupported] != ['tp8']:
        raise RuntimeError('Unexpected supported layout set')
    communication, comm_fit, comm_training = fit_communication(data['communication'])
    calibration, stage_fit = fit_stages(data['layouts'], experiments, communication)
    # Freeze fitted parameters before any validation metrics are computed.
    fitted = dict(infra=communication, calibration={'backend': 'analytical', **calibration},
                  communication_fit=comm_fit, stage_fit=stage_fit, unsupported=unsupported,
                  protocol_sha256=digest(args.protocol), observations_sha256=digest(args.data),
                  base_commit=protocol['base_commit'], checkout_commit=commit, software=dict(python=platform.python_version(),
                                                   numpy=np.__version__, scipy=scipy.__version__))
    save(args.out / 'fit.json', fitted)
    print(json.dumps(dict(parameters={'infra': communication, 'calibration': calibration},
                          unsupported=unsupported)), flush=True)
    validate_and_export(args, data, experiments, fitted, comm_training)


def validate_and_export(args, data, experiments, fitted, comm_training):
    communication = fitted['infra']
    calibration = {k: v for k, v in fitted['calibration'].items() if k != 'backend'}
    baseline_link = dict(link_latency_us=5., link_bandwidth_gbps=20.)
    comm_predictions = []
    for row in data['communication']:
        if row['cohort'] != 'validation':
            continue
        key = (tuple(row['group']), row['operation'], row['message_bytes'])
        comm_predictions.append({**row, 'unseen_size': key not in comm_training,
                                 'main_supported_ranks': len(row['group']) <= 4,
                                 'baseline_ms': comm_predict(row, baseline_link),
                                 'fitted_ms': comm_predict(row, communication)})
    comm_groups = defaultdict(list)
    for row in comm_predictions:
        if row['main_supported_ranks']:
            comm_groups[(tuple(row['group']), row['operation'], row['unseen_size'])].append(row)
    comm_metrics = []
    for (group, operation, unseen), rows in sorted(comm_groups.items()):
        result = dict(group=group, operation=operation, unseen_size=unseen)
        for mode in ('baseline', 'fitted'):
            result[mode] = metric([(row['duration_ms'], row[mode + '_ms']) for row in rows])
        comm_metrics.append(result)
    comm_summary = []
    for operation in ('p2p', 'allreduce', 'allgather'):
        for unseen in (False, True):
            selected = [row for row in comm_metrics if row['operation'] == operation and row['unseen_size'] == unseen]
            comm_summary.append(dict(operation=operation, unseen_size=unseen, groups=len(selected),
                                     **{mode: dict(mean_group_mape_percent=statistics.mean(
                                         row[mode]['mape_percent'] for row in selected),
                                         worst_group_mape_percent=max(row[mode]['mape_percent'] for row in selected))
                                        for mode in ('baseline', 'fitted')}))
    save(args.out / 'communication-predictions.json.gz', comm_predictions)

    stage_predictions, stage_metrics, e2e_predictions, e2e_metrics = [], [], [], []
    for layout in data['layouts']:
        name = layout['layout']
        if name not in experiments:
            continue
        exp = experiments[name]
        selected = variants(exp, communication, calibration)
        models = {mode: AnalyticalModel(experiment) for mode, experiment in selected.items()}
        cache = {}
        layout_rows = []
        for row in layout['validation']:
            key = shape_key(row)
            if key not in cache:
                cache[key] = {mode: model.estimate_step(row['phase'], row['query_tokens'],
                                                       row['context_lengths'], row['stage_index']).duration_ms
                              for mode, model in models.items()}
                # Guard the vectorized optimization against drift from main's implementation.
                feature = arrays([features(exp, row, communication)])
                vector_prediction = predict_features(
                    [1 / calibration['compute_efficiency'], 1 / calibration['bandwidth_efficiency'],
                     calibration['launch_overhead_us'] / 1000, calibration['framework_overhead_us'] / 1000], feature)[0]
                if not np.isclose(vector_prediction, cache[key]['fitted'], rtol=1e-10, atol=1e-10):
                    raise RuntimeError('Fitting feature equation differs from main AnalyticalModel')
            layout_rows.append(dict(layout=name, record_id=row['record_id'], phase=row['phase'],
                                    stage_index=row['stage_index'], query_tokens=row['query_tokens'],
                                    context_lengths=row['context_lengths'], shape_holdout=holdout(row),
                                    observed_ms=row['duration_ms'], **{mode + '_ms': value for mode, value in cache[key].items()}))
        stage_predictions.extend(layout_rows)
        for phase in ('all', 'prefill', 'decode'):
            for split in ('all', 'shape_holdout', 'shape_repeat'):
                rows = [row for row in layout_rows if (phase == 'all' or row['phase'] == phase)
                        and (split == 'all' or row['shape_holdout'] == (split == 'shape_holdout'))]
                stage_metrics.append(dict(layout=name, phase=phase, split=split,
                                          **{mode: metric([(r['observed_ms'], r[mode + '_ms']) for r in rows])
                                             for mode in selected}))
        # Generate self-contained examples, not profile selectors or model patches.
        example_workload = tuple(RequestSpec(request_id=f'request-{i}', arrival_ms=0,
                                            input_tokens=128, output_tokens=8) for i in range(8))
        for mode, experiment in selected.items():
            save(args.out / 'experiments' / f'{name}-{mode}.json',
                 experiment_dict(replace(experiment, workload=example_workload)))
        layout_e2e = []
        for cohort in layout['cohorts']:
            workload = tuple(RequestSpec(request_id=r['request_id'], arrival_ms=0,
                                         input_tokens=cohort['input_tokens'], output_tokens=cohort['output_tokens'])
                             for r in cohort['requests'])
            observed = {r['request_id']: r for r in cohort['requests']}
            for mode, experiment in selected.items():
                result = simulate(replace(experiment, workload=workload))
                if result.result['status'] != 'COMPLETED' or any(r['status'] != 'COMPLETED' for r in result.requests):
                    raise RuntimeError('Replay failed: ' + name + '/' + mode)
                for predicted in result.requests:
                    for field in ('ttft_ms', 'tpot_ms', 'end_to_end_ms'):
                        layout_e2e.append(dict(layout=name, mode=mode, batch=cohort['batch'],
                                               input_tokens=cohort['input_tokens'], iteration=cohort['iteration'],
                                               request_id=predicted['request_id'], metric=field,
                                               observed=observed[predicted['request_id']][field], predicted=predicted[field]))
                wall = max(r['completion_ms'] for r in result.requests)
                for field, estimate, actual in (
                    ('batch_wall_ms', wall, cohort['wall_ms']),
                    ('output_tokens_per_s', 1000 * cohort['batch'] * cohort['output_tokens'] / wall,
                     1000 * cohort['batch'] * cohort['output_tokens'] / cohort['wall_ms'])):
                    layout_e2e.append(dict(layout=name, mode=mode, batch=cohort['batch'],
                                           input_tokens=cohort['input_tokens'], iteration=cohort['iteration'],
                                           metric=field, observed=actual, predicted=estimate))
        e2e_predictions.extend(layout_e2e)
        for field in ('ttft_ms', 'tpot_ms', 'end_to_end_ms', 'batch_wall_ms', 'output_tokens_per_s'):
            e2e_metrics.append(dict(layout=name, metric=field,
                                    **{mode: metric([(r['observed'], r['predicted']) for r in layout_e2e
                                                     if r['mode'] == mode and r['metric'] == field]) for mode in selected}))
        print(json.dumps(dict(layout=name, validated_stage_rows=len(layout_rows),
                              replayed_cohorts=len(layout['cohorts']) * len(selected))), flush=True)
    save(args.out / 'stage-predictions.json.gz', stage_predictions)
    save(args.out / 'end-to-end-predictions.json.gz', e2e_predictions)
    summary = dict(communication=comm_summary, communication_groups=comm_metrics,
                   stage=stage_metrics, end_to_end=e2e_metrics, unsupported=fitted['unsupported'],
                   fit_sha256=digest(args.out / 'fit.json'), scope='Retrospective independent-process validation; no new GPU experiments')
    save(args.out / 'validation.json', summary)
    default = args.out / 'experiments/tp2-pp2-fitted.json'
    save(args.out / 'experiment.json', json.loads(default.read_text()))
    save(args.out / 'baseline-experiment.json', json.loads((args.out / 'experiments/tp2-pp2-baseline.json').read_text()))
    make_report(args.out, fitted, summary)
    save(args.out / 'manifest.json', [dict(path=p.relative_to(args.out).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
                                     for p in sorted(args.out.rglob('*')) if p.is_file()])


def make_report(out, fitted, summary):
    def table(headers, rows):
        return '<table><thead><tr>' + ''.join('<th>' + html.escape(str(v)) + '</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
            '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'

    def error(row, mode):
        return f"{row[mode]['mape_percent']:.2f}"

    body = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>W7900D main 参数拟合</title>
<style>body{font:16px/1.6 system-ui;max-width:1100px;margin:36px auto;padding:0 24px;color:#182431}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border-bottom:1px solid #ddd;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f7}.note{background:#fff6df;padding:16px}pre{overflow:auto;background:#eef2f7;padding:16px}</style>
<h1>W7900D：只拟合 main 现有参数</h1>
<p>固定 main 557a775 的解析公式，不使用 stage/通信查表，不修改模拟器源码。数据来自 2026-11-28 Qwen3-4B BF16 实验；本次为事后分析，验证数据以前已被查看，不能称为新的盲测。</p>
<h2>参数</h2>'''
    old = dict(link_latency_us=5., link_bandwidth_gbps=20., compute_efficiency=.5,
               bandwidth_efficiency=.5, launch_overhead_us=2., framework_overhead_us=5.)
    new = {**fitted['infra'], **{k: v for k, v in fitted['calibration'].items() if k != 'backend'}}
    body += table(['参数', '原值', '拟合值'], [[k, old[k], f'{v:.8g}'] for k, v in new.items()])
    body += '<p>一组共享通信参数，四个共享执行参数；没有按布局或 shape 单独拟合。硬件标称算力/显存带宽保持不变。通信参数先用独立 primitive 训练数据拟合并固定，再拟合执行参数。</p>'
    body += '<h2>通信验证</h2><p>数字为卡组等权平均 MAPE（%），越低越好。原值与拟合值评估同一批独立验证样本。</p>'
    body += table(['操作', '消息大小', '原参数误差 %', '拟合误差 %', '拟合最差卡组 %'], [
        [r['operation'], '未参与拟合的大小' if r['unseen_size'] else '重复大小',
         f"{r['baseline']['mean_group_mape_percent']:.2f}", f"{r['fitted']['mean_group_mape_percent']:.2f}",
         f"{r['fitted']['worst_group_mape_percent']:.2f}"] for r in summary['communication']])
    body += '<h2>Stage 验证</h2><p>表中 MAPE（%）按独立验证样本计算。额外留出 batch=4 或输入=512，未用于拟合四个执行参数。</p>'
    stage = [r for r in summary['stage'] if r['phase'] == 'all' and r['split'] == 'all']
    holdouts = {r['layout']: r for r in summary['stage'] if r['phase'] == 'all' and r['split'] == 'shape_holdout'}
    body += table(['布局', '原参数 %', '仅通信拟合 %', '全部拟合 %', '留出 shape 原 %', '留出 shape 拟合 %'], [
        [r['layout'], error(r, 'baseline'), error(r, 'communication_only'), error(r, 'fitted'),
         error(holdouts[r['layout']], 'baseline'), error(holdouts[r['layout']], 'fitted')] for r in stage])
    body += '<h2>端到端回放</h2><p>每格为原参数 MAPE → 拟合参数 MAPE（%）。TTFT/TPOT 使用服务端生命周期；吞吐使用完整 generate 调用的 wall time。没有拟合端到端残差。</p>'
    end = {(r['layout'], r['metric']): r for r in summary['end_to_end']}
    body += table(['布局', 'TTFT %', 'TPOT %', '吞吐 %'], [
        [r['layout']] + [error(end[r['layout'], key], 'baseline') + ' → ' + error(end[r['layout'], key], 'fitted')
                        for key in ('ttft_ms', 'tpot_ms', 'output_tokens_per_s')] for r in stage])
    body += '''<h2>解释边界</h2><div class="note">main 只有一组通信延迟/带宽，无法同时刻画所有卡组、操作和算法切换；微基准为主机同步完成时间，不等于纯链路延迟或 vLLM 内部开销。launch/framework 拟合值也是有效参数，不能认定为独立测得的 kernel/CPU 开销。训练和验证都只有 Qwen3-4B，不建立跨模型准确度。TP8 被 main 拒绝，未放宽校验，保留为不支持项。没有模拟重叠、竞争或充分填满 PP 的吞吐。</div>
<h2>复现</h2><pre>python -m mlsys_sim simulate --experiment experiment.json --out replay-fitted
python -m mlsys_sim simulate --experiment baseline-experiment.json --out replay-baseline</pre>
<p>从本报告所在目录运行；需先安装仓库。实验 JSON 自包含，可直接供原 main 加载，不需要 NumPy/SciPy。离线重新拟合才需要优化库。</p>
<p><a href="fit.json">拟合参数与训练诊断</a> · <a href="validation.json">完整验证指标</a> · <a href="communication-predictions.json.gz">逐条通信预测</a> · <a href="stage-predictions.json.gz">逐条 stage 预测</a> · <a href="end-to-end-predictions.json.gz">端到端预测</a></p></html>'''
    (out / 'report.html').write_text(body, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
