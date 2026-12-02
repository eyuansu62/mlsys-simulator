"""Package already-fitted scalars as a hardware reference; no fitting or GPU work."""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

from mlsys_sim.config import experiment_from_dict, load_experiment
from mlsys_sim.schema import Experiment
from mlsys_sim.serialization import experiment_dict


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    fit_path = args.results / 'fit.json'
    fit = json.loads(fit_path.read_text())
    data = json.loads(gzip.decompress(args.data.read_bytes()))
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != fit['observations_sha256']:
        raise ValueError('Observation identity differs from fitted parameters')
    devices = {}
    for layout in data['layouts']:
        for device in layout['experiment']['infra']['devices']:
            if device['id'] in devices and devices[device['id']] != device:
                raise ValueError('Conflicting hardware specifications')
            devices[device['id']] = device
    infra = deepcopy(data['layouts'][0]['experiment']['infra'])
    infra.update(devices=[devices[key] for key in sorted(devices)], **fit['infra'])
    bundle = dict(schema_version=1, kind='analytical_hardware_parameters',
                  hardware_id='w7900d-pcie4-20261128-effective-v1', infra=infra,
                  calibration={**fit['calibration'], 'profile_version': 'w7900d-main-parameters-v1'},
                  metadata=dict(status='experimental_parameter_fit',
                                model='Original main ring communication and serialized macro roofline equations',
                                units=dict(link_bandwidth_gbps='GB/s (decimal bytes, despite the field suffix)',
                                           memory_bandwidth_gbps='GB/s', link_latency_us='microseconds',
                                           compute_tflops='TFLOP/s'),
                                fit_sha256=hashlib.sha256(fit_path.read_bytes()).hexdigest(),
                                observations_sha256=fit['observations_sha256'], base_commit=fit['base_commit'],
                                validation_report='../results/validation.json',
                                acquired_model='Qwen3-4B BF16', acquisition='2026-11-28, eager synchronous MRv1',
                                communication_runtime=data['communication_identity']['runtime'],
                                limitations=['Single-model retrospective fit, no cross-model validation',
                                             'Shared latency/bandwidth cannot represent all primitives and placements',
                                             'Launch/framework values are effective fit coefficients, not physical measurements',
                                             'Compute efficiency hit its upper bound; overheads hit their lower bounds',
                                             'TP4 validation stage MAPE remains about 47%; not a universally accurate model']))
    write(args.out / 'hardware/w7900d.json', bundle)
    baseline = deepcopy(bundle)
    baseline['hardware_id'] = 'w7900d-original-main-parameters'
    baseline['infra'].update(link_latency_us=5., link_bandwidth_gbps=20.)
    baseline['calibration'].update(profile_version='uncalibrated-v1', compute_efficiency=.5,
                                   bandwidth_efficiency=.5, launch_overhead_us=2., framework_overhead_us=5.)
    baseline['metadata']['status'] = 'original_main_parameters_for_same_hardware'
    write(args.out / 'hardware/w7900d-baseline.json', baseline)
    model = data['layouts'][0]['experiment']['strategy']['model']
    write(args.out / 'model-qwen3-4b.json', model)
    defaults = experiment_dict(Experiment())['calibration']
    checked = 0
    for path in sorted((args.results / 'experiments').glob('*-fitted.json')):
        name = path.name.removesuffix('-fitted.json')
        for mode in ('fitted', 'baseline'):
            inline = json.loads((args.results / f'experiments/{name}-{mode}.json').read_text())
            expected = experiment_from_dict(inline)
            reference = deepcopy(inline)
            reference['hardware'] = dict(path='../hardware/w7900d.json' if mode == 'fitted'
                                         else '../hardware/w7900d-baseline.json',
                                         device_ids=[d['id'] for d in reference.pop('infra')['devices']])
            reference['strategy']['model'] = '../model-qwen3-4b.json'
            reference['calibration'] = {key: value for key, value in reference['calibration'].items()
                                        if key not in bundle['calibration'] and value != defaults.get(key)}
            if not reference['calibration']:
                del reference['calibration']
            destination = args.out / 'experiments' / f'{name}-{mode}.json'
            write(destination, reference)
            if load_experiment(destination) != expected:
                raise ValueError('Hardware reference differs from the measured inline replay: ' + name)
            checked += 1
            if name == 'tp2-pp2':
                reference['hardware']['path'] = reference['hardware']['path'].removeprefix('../')
                reference['strategy']['model'] = 'model-qwen3-4b.json'
                write(args.out / ('experiment.json' if mode == 'fitted' else 'baseline-experiment.json'), reference)
    print(json.dumps(dict(verified_reference_experiments=checked, hardware=str(args.out / 'hardware/w7900d.json'))))


if __name__ == '__main__':
    main()
