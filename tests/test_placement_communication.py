from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from mlsys_sim.schema import CalibrationSpec, DeviceSpec, Experiment, InfraSpec, ModelSpec, SimulationError, StrategySpec
from mlsys_sim.placement_communication import PlacementCommunicationModel
from mlsys_sim.performance import AnalyticalModel
from mlsys_sim.pp_transport import estimate_pipeline_transfer
from mlsys_sim.serialization import experiment_dict
from mlsys_sim.config import experiment_from_dict, validate_experiment
from mlsys_sim.calibration import calibrate_dataset
from mlsys_sim.profiles import profile_identity, create_performance_model
from mlsys_sim.pp_transport import native_pp_descriptor


class PlacementCommunicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'comm.json'
        devices=tuple(DeviceSpec(id=f'g{i}',name='fixture') for i in range(4))
        model=replace(ModelSpec(), activation_dtype='bfloat16')
        self.exp=Experiment(infra=InfraSpec(devices=devices),
            strategy=StrategySpec(model=model,tensor_parallel_size=2,pipeline_parallel_size=2,
                pipeline_transport='vllm_native'),
            calibration=CalibrationSpec(allow_test_fixture=True,
                placement_communication_profile_path=str(self.path)))
        self.profile=dict(schema_version=1, kind='placement_communication_profile', source='test_fixture',
            activation_dtype='bfloat16', timing_boundary='maximum_rank_synchronized_host_completion',
            model='piecewise_linear_bytes_no_extrapolation',
            runtime={key:'unspecified' for key in ['driver_version','rocm_version','rccl_version']},
            devices=[asdict(d) for d in devices],groups=[])
        for ids, ops in [(['g0','g1'],['allreduce','allgather']),(['g2','g3'],['allreduce','allgather']),
                         (['g0','g2'],['p2p']),(['g1','g3'],['p2p'])]:
            self.profile['groups'].append(dict(devices=ids,operations={op:[
                dict(message_bytes=128,mean_ms=1.,n=5),dict(message_bytes=512,mean_ms=4.,n=5)] for op in ops}))
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.profile))

    def test_ordered_placement_and_no_extrapolation(self):
        model=PlacementCommunicationModel(self.exp)
        self.assertEqual(model.for_devices('p2p',256,['g0','g2'])['duration_ms'],2.)
        for ids,size in [(['g2','g0'],256),(['g0','g2'],1024)]:
            with self.assertRaises(SimulationError) as ctx:
                model.for_devices('p2p',size,ids)
            self.assertEqual(ctx.exception.code,'OUT_OF_COMMUNICATION_CALIBRATION_DOMAIN')

    def test_native_pp_charges_two_tensors_and_receiver_gather(self):
        transfer=estimate_pipeline_transfer(self.exp,[1],stage_index=0)
        # Each tensor: 128 byte directed P2P (1ms) + 256 byte gather (2ms).
        self.assertEqual(transfer['duration_ms'],6.)
        self.assertEqual(transfer['breakdown']['p2p_ms'],2.)
        self.assertEqual(transfer['breakdown']['receiver_allgather_ms'],4.)

    def test_analytical_tp_replaces_collective_cost_once(self):
        estimate=AnalyticalModel(self.exp).estimate_step('decode',[1],[8],stage_index=0)
        # Two layers on first stage, two reductions per layer, 256 bytes = 2ms.
        self.assertEqual(estimate.breakdown['communication']['allreduce_ms'],8.)

    def test_mismatched_runtime_and_fixture_rejected(self):
        with self.assertRaises(SimulationError):
            PlacementCommunicationModel(replace(self.exp,calibration=replace(self.exp.calibration,allow_test_fixture=False)))
        self.profile['runtime']['rccl_version']='different'
        self.write()
        with self.assertRaises(SimulationError) as ctx:
            PlacementCommunicationModel(self.exp)
        self.assertEqual(ctx.exception.code,'CALIBRATION_MISMATCH')

    def test_default_serialization_unchanged_and_config_roundtrip(self):
        self.assertNotIn('placement_communication_profile_path',experiment_dict(Experiment())['calibration'])
        self.assertEqual(experiment_from_dict(experiment_dict(self.exp)),self.exp)
        with self.assertRaises(SimulationError):
            validate_experiment(replace(self.exp,calibration=replace(self.exp.calibration,native_pp_communication_profile_path='other.json')))

    def test_nonfinite_or_undersampled_knots_rejected(self):
        for field,value in [('mean_ms',float('nan')),('mean_ms',-1),('n',4)]:
            original=self.profile['groups'][0]['operations']['allreduce'][0][field]
            self.profile['groups'][0]['operations']['allreduce'][0][field]=value
            self.write()
            with self.assertRaises(SimulationError):
                PlacementCommunicationModel(self.exp)
            self.profile['groups'][0]['operations']['allreduce'][0][field]=original

    def test_whole_stage_profile_does_not_add_local_tp_again(self):
        records=[]
        for stage,direction in [(0,'outgoing'),(1,'incoming')]:
            records.append(dict(record_id=str(stage),group_id=str(stage),phase='prefill',stage_index=stage,
                query_tokens=[1],context_lengths=[0],duration_ms=3.,workspace_peak_bytes=None,
                pp_transport={direction:native_pp_descriptor(self.exp,1)}))
        data=dict(schema_version=1,dataset_id='fixture',identity=profile_identity(self.exp),
                  source={'kind':'test_fixture','reference':'Declared CPU test values'},records=records)
        profile=calibrate_dataset(data,profile_version='fixture-v1',allow_test_fixture=True)
        path=Path(self.temp.name)/'stage.json'
        path.write_text(json.dumps(profile))
        exp=replace(self.exp,calibration=replace(self.exp.calibration,backend='profile',profile_path=str(path)))
        estimate=create_performance_model(exp).estimate_step('prefill',[1],[0],stage_index=0)
        self.assertEqual(estimate.duration_ms,3.)
        self.assertEqual(estimate_pipeline_transfer(exp,[1],estimate,stage_index=0)['duration_ms'],6.)

    def test_tp8_geometry_and_ring_cost(self):
        from mlsys_sim.layout import local_kv_heads
        from mlsys_sim.performance import ring_allreduce_ms
        model=ModelSpec(num_attention_heads=8,num_kv_heads=2)
        exp=Experiment(strategy=StrategySpec(model=model,tensor_parallel_size=8),
                       infra=InfraSpec(devices=tuple(DeviceSpec(id=f'g{i}') for i in range(8))))
        validate_experiment(exp)
        self.assertEqual(local_kv_heads(model,8),1)
        result=AnalyticalModel(exp).estimate_step('decode',[1],[32])
        expected=2*model.num_layers*ring_allreduce_ms(8,256,20,5)
        self.assertAlmostEqual(result.breakdown['communication']['allreduce_ms'],expected)
        with self.assertRaises(SimulationError):
            validate_experiment(replace(exp,strategy=replace(exp.strategy,model=replace(model,hidden_size=130))))

    def test_malformed_profile_reports_domain_error(self):
        from copy import deepcopy
        baseline=deepcopy(self.profile)
        for field,value in [('schema_version',True),('runtime',[]),('groups',{}),('devices',[{'id':[]}])]:
            self.profile=deepcopy(baseline)
            self.profile[field]=value
            self.write()
            with self.assertRaises(SimulationError) as ctx:
                PlacementCommunicationModel(self.exp)
            self.assertEqual(ctx.exception.code,'INVALID_COMMUNICATION_PROFILE')


if __name__=='__main__':
    unittest.main()
