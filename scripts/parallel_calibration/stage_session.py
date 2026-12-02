"""Fresh-process pinned-vLLM stage capture for a declared TP/PP placement.

Uses the repository's existing strict hooks and normalizer. Warmups stay in raw
evidence; formal selection uses actual CLOCK_MONOTONIC acquisition intervals.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def save(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--tp', type=int, required=True)
    p.add_argument('--pp', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cohort', choices=['pilot','train','validation'], required=True)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--lengths', default='32,128,512,1024')
    p.add_argument('--batches', default='1,4,8')
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER='0', VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn', OMP_NUM_THREADS='1',
                      VLLM_ROCM_USE_AITER='0')
    import torch
    import vllm
    from mlsys_sim.qwen3 import model_from_qwen3_config
    from mlsys_sim.schema import Experiment, StrategySpec, InfraSpec, DeviceSpec, CalibrationSpec, MemoryConfig
    from mlsys_sim.serialization import experiment_dict
    from mlsys_sim.config import validate_experiment
    model_path = Path(args.model)
    config = json.loads((model_path/'config.json').read_text())
    receipt = model_path/'.cache/huggingface/download/config.json.metadata'
    revision = receipt.read_text().splitlines()[0] if receipt.exists() else 'local-config-sha256-'+hashlib.sha256((model_path/'config.json').read_bytes()).hexdigest()
    model = model_from_qwen3_config(config, name=model_path.name, revision=revision)
    inventory = json.loads(Path('/work/probe-all/inventory.json').read_text())
    visible = [int(x) for x in os.environ['HIP_VISIBLE_DEVICES'].split(',')]
    devices = tuple(DeviceSpec(id=f'wx-w7900d-gpu{i}', memory_bytes=inventory['devices'][i]['memory_bytes'],
                      name=inventory['devices'][i]['name'], compute_tflops=61.3, memory_bandwidth_gbps=864) for i in visible)
    exp = Experiment(infra=InfraSpec(devices=devices, topology='wx-w7900d-pcie4x16-dual-numa'),
        strategy=StrategySpec(model=model, tensor_parallel_size=args.tp, pipeline_parallel_size=args.pp,
            max_batch_size=8, max_batch_tokens=8192, preemption='none', mixed_batching=True, pipeline_microbatch_size=8,
            pipeline_max_inflight_microbatches=1, pipeline_transport='vllm_native' if args.pp>1 else 'full_hidden',
            pipeline_transport_max_tokens=8192 if args.pp>1 else 0,
            memory=MemoryConfig(kv_pool_bytes=2147483648)),
        calibration=CalibrationSpec(runtime_name='vllm', runtime_version=vllm.__version__,
            driver_version=inventory['versions']['driver_version'], rocm_version=inventory['versions']['rocm_version'],
            rccl_version='.'.join(map(str,torch.cuda.nccl.version()))))
    validate_experiment(exp)
    save(out/'experiment.json', experiment_dict(exp))
    session = f'{out.name}-{time.time_ns()}'
    activation = dict(schema_version=1, experiment=str(out/'experiment.json'), session_id=session,
        output_dir=str(out/'captures'), capture_scheduler=True, record_prompt_token_ids=True,
        max_records=10000, max_events=200000, source_reference=f'W7900D {args.cohort} TP{args.tp} PP{args.pp}')
    save(out/'capture-config.json', activation)
    os.environ['MLSYS_VLLM_CAPTURE_CONFIG'] = str(out/'capture-config.json')
    from mlsys_sim.vllm_hooks import register_vllm_hooks
    register_vllm_hooks()
    from vllm import LLM, SamplingParams
    llm = None
    summary = dict(status='failed', args=vars(args), session_id=session, visible_devices=visible)
    intervals, wall = [], []
    try:
        started = time.monotonic_ns()
        llm = LLM(str(model_path), tensor_parallel_size=args.tp, pipeline_parallel_size=args.pp,
            dtype='bfloat16', distributed_executor_backend='mp',
            worker_extension_cls='mlsys_sim.vllm_hooks.VllmCaptureWorkerExtension',
            max_model_len=4096, max_num_batched_tokens=8192, max_num_seqs=8,
            block_size=16, enable_prefix_caching=False, enable_chunked_prefill=False,
            async_scheduling=False, enforce_eager=True, kv_cache_memory_bytes=2147483648,
            disable_custom_all_reduce=True, skip_tokenizer_init=True, generation_config='vllm', seed=0)
        summary['load_seconds'] = (time.monotonic_ns()-started)/1e9
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, detokenize=False)
        for batch in map(int,args.batches.split(',')):
            for length in map(int,args.lengths.split(',')):
                for iteration in range(-2, args.repeats):
                    prompts = [{'prompt_token_ids':[100+(j%16)]*length} for j in range(batch)]
                    start = time.monotonic_ns()
                    outputs = llm.generate(prompts, params, use_tqdm=False)
                    end = time.monotonic_ns()
                    if len(outputs)!=batch or any(len(o.outputs[0].token_ids)!=8 or not o.finished for o in outputs):
                        raise RuntimeError('Incomplete generation')
                    row = dict(batch=batch, input_tokens=length, output_tokens=8, iteration=iteration,
                               warmup=iteration<0, start_ns=start, end_ns=end, wall_ms=(end-start)/1e6,
                               request_ids=[o.request_id for o in outputs],
                               output_token_ids=[list(o.outputs[0].token_ids) for o in outputs])
                    wall.append(row)
                    if iteration>=0:
                        intervals.append(row)
                print('SHAPE',batch,length,'complete',flush=True)
        exports = llm.collective_rpc('mlsys_capture_close', timeout=60)
        core = llm.llm_engine.engine_core.engine_core
        capture = core.scheduler._mlsys_scheduler_capture
        capture.flush()
        channels = [e['capture'] for e in exports] + [capture.export_capture()]
        save(out/'raw-captures.json', channels)
        save(out/'formal-intervals.json', intervals)
        save(out/'generation-wall.json', wall)
        from mlsys_sim.vllm_capture import normalize_vllm_capture
        normalized = normalize_vllm_capture(exp, channels, bind_runtime_workload=True)
        save(out/'normalized.json', normalized)
        summary.update(status='completed', capture_summary=normalized['capture_summary'],
                       canonical_stage_ready=normalized['canonical_stage_ready'],
                       errors=[c.get('capture_errors',[]) for c in channels])
    except BaseException as e:
        summary.update(error=repr(e), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if llm is not None:
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception as e:
                summary['shutdown_error']=repr(e)
        save(out/'summary.json',summary)
    return 0 if summary['status']=='completed' else 1


if __name__=='__main__':
    raise SystemExit(main())
