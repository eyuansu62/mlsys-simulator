"""A hardware reference expands to the existing analytical experiment contract."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from mlsys_sim.config import experiment_from_dict, load_experiment
from mlsys_sim.engine import simulate
from mlsys_sim.schema import SimulationError
from mlsys_sim.serialization import experiment_dict


class HardwareConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'hardware').mkdir()
        self.bundle = dict(schema_version=1, kind='analytical_hardware_parameters', hardware_id='fixture-v1',
                           infra=dict(devices=[dict(id='g0', memory_bytes=1 << 30, compute_tflops=2., memory_bandwidth_gbps=20.),
                                               dict(id='g1', memory_bytes=1 << 30, compute_tflops=3., memory_bandwidth_gbps=30.)],
                                      link_latency_us=7., link_bandwidth_gbps=12.),
                           calibration=dict(backend='analytical', profile_version='fixture-v1', compute_efficiency=.4,
                                            bandwidth_efficiency=.6, launch_overhead_us=3., framework_overhead_us=8.),
                           metadata=dict(note='Test-only scalar parameters'))
        self.mapping = dict(hardware='hardware/device.json', strategy={'tensor_parallel_size': 2},
                            workload=[dict(request_id='r', arrival_ms=0, input_tokens=16, output_tokens=4)])

    def load(self, mapping=None, bundle=None):
        (self.root / 'hardware/device.json').write_text(json.dumps(bundle or self.bundle))
        path = self.root / 'experiment.json'
        path.write_text(json.dumps(mapping or self.mapping))
        return load_experiment(path)

    def test_reference_matches_inline_parameters_and_simulation(self):
        loaded = self.load()
        inline = experiment_from_dict(dict(workload=self.mapping['workload'],
                                           strategy=self.mapping['strategy'],
                                           infra=self.bundle['infra'], calibration=self.bundle['calibration']))
        self.assertEqual(loaded, inline)
        self.assertEqual(simulate(loaded).requests, simulate(inline).requests)
        self.assertNotIn('hardware', experiment_dict(loaded))

    def test_ordered_device_selection_and_scalar_overrides(self):
        mapping = dict(self.mapping, hardware=dict(path='hardware/device.json', device_ids=['g1', 'g0']),
                       infra=dict(link_latency_us=9.), calibration=dict(framework_overhead_us=11.))
        exp = self.load(mapping)
        self.assertEqual([d.id for d in exp.infra.devices], ['g1', 'g0'])
        self.assertEqual([d.compute_tflops for d in exp.infra.devices], [3., 2.])
        self.assertEqual(exp.infra.link_latency_us, 9.)
        self.assertEqual(exp.calibration.framework_overhead_us, 11.)
        self.assertEqual(exp.calibration.compute_efficiency, .4)
        self.assertEqual(self.load().infra.devices[0].id, 'g0')

    def test_existing_section_references_and_model_paths_still_work(self):
        (self.root / 'specs').mkdir()
        (self.root / 'specs/model.json').write_text('{"name":"custom-model"}')
        (self.root / 'specs/strategy.json').write_text('{"model":"model.json","tensor_parallel_size":2}')
        (self.root / 'calibration.json').write_text('{"framework_overhead_us":19}')
        exp = self.load(dict(self.mapping, strategy='specs/strategy.json', calibration='calibration.json'))
        self.assertEqual(exp.strategy.model.name, 'custom-model')
        self.assertEqual(exp.calibration.framework_overhead_us, 19.)
        self.assertEqual(exp.calibration.compute_efficiency, .4)

    def test_bad_selectors_and_conflicting_devices_are_rejected(self):
        for reference in (None, '', [], {'path': 'hardware/device.json', 'device_ids': []},
                          {'path': 'hardware/device.json', 'device_ids': ['g0', 'g0']},
                          {'path': 'hardware/device.json', 'device_ids': ['missing']},
                          {'path': 'hardware/device.json', 'device_ids': None},
                          {'path': 'hardware/device.json', 'typo': True}):
            with self.subTest(reference=reference), self.assertRaises(SimulationError):
                self.load(dict(self.mapping, hardware=reference))
        with self.assertRaises(SimulationError):
            self.load(dict(self.mapping, infra={'devices': [{'id': 'g0'}]}))

    def test_bundles_cannot_silently_select_profiles_or_model_parameters(self):
        for change in ({'profile_path': 'table.json'}, {'backend': 'profile'}, {'analytical_costs': []},
                       {'compute_efficiency': 0}, {'bandwidth_efficiency': 1.1}):
            bundle = deepcopy(self.bundle)
            bundle['calibration'].update(change)
            with self.subTest(change=change), self.assertRaises(SimulationError):
                self.load(bundle=bundle)
        for backend in ('profile', 'runtime', 'synthetic'):
            with self.assertRaises(SimulationError):
                self.load(dict(self.mapping, calibration={'backend': backend}))

    def test_malformed_bundle_and_unselected_bad_devices_are_rejected(self):
        for key, value in [('schema_version', True), ('hardware_id', ''), ('kind', 'other'), ('metadata', []),
                           ('unexpected', 'ignored?')]:
            bundle = deepcopy(self.bundle)
            bundle[key] = value
            with self.subTest(key=key), self.assertRaises(SimulationError):
                self.load(bundle=bundle)
        for devices in ([{'id': 'g0'}, {'id': 'g0'}], [{'id': 'g0'}, {'id': 'g1', 'compute_tflops': -1}], [{}]):
            bundle = deepcopy(self.bundle)
            bundle['infra']['devices'] = devices
            with self.assertRaises(SimulationError):
                self.load(dict(self.mapping, hardware=dict(path='hardware/device.json', device_ids=['g0'])), bundle)


if __name__ == '__main__':
    unittest.main()
