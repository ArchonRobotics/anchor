# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Offline capture/replay contract checks. No controller, motor or GPU starts."""
from contextlib import nullcontext
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from scripts import replay_deploy_capture as replay


class ReplayCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.validator = Mock()
        self.validator.DIAGNOSTIC_SCHEMA = replay.DIAGNOSTIC_SCHEMA
        actual_validator = replay.compare.load_validator(Path(__file__).resolve().parents[1]/'deploy', 'capture_test')
        self.validator.graph_state.side_effect = actual_validator.graph_state
        self.validator.package_recipe.return_value = 'recipe'
        self.validator.validation_lock.side_effect = lambda *args: nullcontext()
        self.validator.load_package.return_value = {'decoder_recipe': 'recipe'}
        self.selected = dict(validator=self.validator, package={}, root=self.root, deploy=self.root/'deploy',
                             checkpoint=self.root/'model_step_000042', identity={'contract': {'sha256': 'a'*64}},
                             signature={'encoder':'b'*64,'decoder':'c'*64,'FK_XML':'d'*64})
        self.config = {'deployment_contract':'anchor_feedback_v1','error_source':'reconstructed',
                       'feedback_encoder_backend':'tensorrt','is_using_encoder':True,
                       'feedback_diagnostics_available':True,'feedback_diagnostics_schema_version':1,
                       'feedback_diagnostics_schema':replay.DIAGNOSTIC_SCHEMA,'control_frequency':50,
                       'feedback_encoder_onnx_sha256':'b'*64,'feedback_decoder_onnx_sha256':'c'*64,
                       'reference_fk_model_sha256':'d'*64,'feedback_contract_sha256':'a'*64,
                       'feedback_deployment_session_id':'old-session','feedback_observation_config_sha256':'e'*64,
                       'feedback_decoder_compile_recipe':'recipe'}
        self.runtime = {'GPU':{'name':'fake GPU'},'TensorRT_runtime_version_integer':100300,
                        'encoder_backend':'tensorrt','TensorRT_library':{'sha256':None}}
        library = self.root/'fake_nvinfer.so';library.write_bytes(b'inert test file')
        self.runtime['TensorRT_library']['sha256'] = replay.compare.sha(library)
        self.library = library

    def tearDown(self):
        self.temp.cleanup()

    def packet(self, tick=1):
        packet = {'feedback_'+name:[float(tick)]*width for name,width in replay.WIDTHS.items()}
        packet['feedback_decoder_input'][-1] = 0.
        packet.update(feedback_deployment_session_id='old-session',feedback_schema_version=[1],
                      feedback_diagnostics_valid=[1],feedback_error_source=[0],index=tick,
                      feedback_state_index=[tick],feedback_control_tick=[tick],feedback_inference_time_s=[tick*.02],
                      token_state=packet['feedback_decoder_input'][:64])
        return packet

    def rows(self):
        return [replay.sample(self.packet(i+1),self.config) for i in range(8)]

    def capture(self):
        directory = self.root/'capture';directory.mkdir()
        rows = self.rows()
        (directory/'samples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        replay.compare.write_json(directory/'capture.json',dict(schema=replay.SCHEMA,capture_complete=True,
            samples=len(rows),samples_sha256=replay.compare.sha(directory/'samples.jsonl'),
            robot_config=self.config,source_signature=self.selected['signature']))
        return directory

    def metadata(self, rows):
        phases=[]
        for name in replay.compare.GRAPH_PHASES:
            orders=[]
            state = {'status':'ready','nodes':1,'reason':''}
            if name.endswith('graph_off'):state={'status':'disabled','nodes':0,'reason':''}
            if name=='fallback':state={'status':'fallback','nodes':0,'reason':'forced acceptance fallback'}
            for order,indices in [('forward',list(range(8))),('reverse',list(reversed(range(8)))),
                                   ('permuted',[(i*3+1)%8 for i in range(8)])]:
                orders.append({'name':order,'rows':indices,'graph':{'encoder':dict(state),'decoder':dict(state)}})
            phases.append({'name':name,'orders':orders})
        return dict(schema='anchor_feedback_production_api_numeric_v2',samples=len(rows),controller_started=False,
                    feedback_diagnostics_schema=replay.DIAGNOSTIC_SCHEMA,encoder_backend='tensorrt',
                    GPU=self.runtime['GPU'],TensorRT_runtime_version_integer=100300,TensorRT_library=str(self.library),
                    encoder={'sha256':'encoder-engine'},decoder={'sha256':'decoder-engine'},
                    graph_acceptance={'phases':phases,'reinitialize_reset_verified':True})

    def outputs(self, directory, rows, metadata):
        for phase in metadata['graph_acceptance']['phases']:
            for order in phase['orders']:
                target=directory/phase['name']/order['name'];target.mkdir(parents=True)
                vectors={'token':('decoder_input',64)}
                for kind in ('fixed','end_to_end'):
                    vectors['reconstructed_'+kind]=('raw_action',29)
                    for name in ('reconstructed_near','selected_near','error'):
                        vectors[f'reconstructed_{kind}_feedback_{name}']=(name,replay.WIDTHS[name])
                for name,(key,width) in vectors.items():
                    values=[value for index in order['rows'] for value in rows[index][key][:width]]
                    (target/(name+'.bin')).write_bytes(struct.pack('<'+str(len(values))+'f',*values))

    def test_controller_identity_mode_and_recipe_are_required(self):
        replay.check_config(self.config,self.selected)
        for key,value in [('error_source','reference'),('feedback_decoder_onnx_sha256','f'*64),
                          ('feedback_encoder_backend','canonical'),('feedback_decoder_compile_recipe','other'),
                          ('is_using_encoder',1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.check_config(self.config|{key:value},self.selected)

    def test_packet_requires_same_tick_token_and_source(self):
        row=replay.sample(self.packet(),self.config)
        self.assertEqual(row['control_tick'],1)
        self.assertEqual(len(row['decoder_input']),1319)
        for key,value in [('index',3),('feedback_error_source',[1]),('token_state',[2.]*64),
                          ('feedback_deployment_session_id','new-session')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                replay.sample(self.packet()|{key:value},self.config)
        packet=self.packet();packet['feedback_decoder_input'][78]=float('nan')
        with self.assertRaises(ValueError):replay.sample(packet,self.config)
        self.assertIsNone(replay.sample(self.packet()|{'feedback_diagnostics_valid':[0]},self.config))

    def test_float32_overflow_and_incorrect_vectors_fail(self):
        for values in ([float('inf')],[True],[[1.]],['1']):
            with self.assertRaises(ValueError):replay.floats(values,1)
        with self.assertRaises((ValueError,OverflowError)):replay.floats([1e300],1)

    def test_encoder_reconstruction_uses_zero_mode_and_exact_sparse_slice(self):
        rows=self.rows();replay.write_arrays(self.root/'inputs',rows)
        values=struct.unpack('<'+str(8*327)+'f',(self.root/'inputs/encoder_input.bin').read_bytes())
        self.assertEqual(values[:3],(0.,0.,0.))
        self.assertEqual(values[3:327],tuple(rows[0]['decoder_input'][64:388]))
        self.assertEqual(values[327:330],(0.,0.,0.))
        source=struct.unpack('<'+str(8*1319)+'f',(self.root/'inputs/decoder_reconstructed_input.bin').read_bytes())
        self.assertEqual(source[:1319],tuple(rows[0]['decoder_input']))

    def test_modified_or_incomplete_capture_cannot_pass(self):
        directory=self.capture();self.assertEqual(len(replay.load_capture(directory)[1]),8)
        (directory/'samples.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError,'SHA mismatch'):replay.load_capture(directory)
        report=json.loads((directory/'capture.json').read_text());report['capture_complete']=False
        replay.compare.write_json(directory/'capture.json',report)
        with self.assertRaisesRegex(ValueError,'incomplete'):replay.load_capture(directory)

    def test_all_135_reconstructed_outputs_and_worst_tick(self):
        rows=self.rows();metadata=self.metadata(rows);actual=self.root/'actual'
        self.outputs(actual,rows,metadata)
        result=replay.check_outputs(rows,metadata,actual,self.root/'expected',self.validator)
        self.assertEqual(len(result),135)
        self.assertTrue(all(x['passed'] for x in result.values()))
        name='graph_requested/reverse/reconstructed_fixed.bin'
        data=list(struct.unpack('<232f',(actual/name).read_bytes()));data[29+5]+=1
        (actual/name).write_bytes(struct.pack('<232f',*data))
        result=replay.check_outputs(rows,metadata,actual,self.root/'expected2',self.validator)
        self.assertEqual([k for k,v in result.items() if not v['passed']],[name])
        self.assertEqual(result[name]['capture_row'],6)
        self.assertEqual(result[name]['control_tick'],7)
        self.assertEqual(result[name]['worst_component'],5)

    def test_missing_graph_orders_fail(self):
        rows=self.rows();metadata=self.metadata(rows)
        metadata['graph_acceptance']['phases'][0]['orders'].pop()
        with self.assertRaisesRegex(ValueError,'orders'):
            replay.check_outputs(rows,metadata,self.root/'unused',self.root/'expected',self.validator)

    def test_graph_status_must_match_the_actual_phase(self):
        rows=self.rows();metadata=self.metadata(rows)
        metadata['graph_acceptance']['phases'][0]['orders'][0]['graph']['encoder']['status']='ready'
        with self.assertRaisesRegex(ValueError,'Graph state'):
            replay.check_outputs(rows,metadata,self.root/'unused',self.root/'expected',self.validator)

    def native(self,selected,destination):
        destination.mkdir()
        files={}
        for name in ('config','encoder_onnx','decoder_onnx'):
            path=destination/name;path.write_bytes(b'inert');files[name]={'path':str(path)}
        return dict(identity=files,run_directory=str(destination),compile_recipe='recipe',
                    phases=[{'runtime':self.runtime,'engines':{'encoder':{'sha256':'encoder-engine'},
                                                            'decoder':{'sha256':'decoder-engine'}}}]),0.

    def worker(self,command,log):
        rows=self.rows();metadata=self.metadata(rows)
        self.outputs(Path(command[4]),rows,metadata)
        replay.compare.write_json(Path(command[10]),metadata)

    def replay_args(self,framework,directory,baseline=None):
        args=['replay','--framework',framework,'--root',str(self.root),'--capture',str(directory),
              '--output',str(self.root/framework)]
        if baseline:args+=['--baseline',str(baseline)]
        return args

    def test_legacy_then_release_use_same_capture_and_reject_changed_baseline(self):
        directory=self.capture()
        self.validator.run_api.side_effect=self.worker
        self.validator.engine_identity.side_effect=lambda record,*args:record
        with patch.object(replay,'context',return_value=self.selected), \
                patch.object(replay.compare,'run_framework',side_effect=self.native), \
                patch.object(replay.compare,'unchanged'):
            self.assertEqual(replay.main(self.replay_args('legacy',directory)),0)
            self.assertEqual(replay.main(self.replay_args('release',directory,self.root/'legacy')),0)
            report=json.loads((self.root/'release/replay.json').read_text())
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['cross_framework_comparisons']),135)
            self.assertEqual(self.validator.run_api.call_count,2)
            for call in self.validator.run_api.call_args_list:
                self.assertTrue(call.args[0][0].endswith('feedback_numeric_acceptance'))
            changed=self.root/'legacy/replay/graph_off/forward/token.bin';changed.write_bytes(b'tampered')
            args=self.replay_args('release',directory,self.root/'legacy');args[args.index('--output')+1]=str(self.root/'rejected')
            self.assertEqual(replay.main(args),1)
            self.assertEqual(self.validator.run_api.call_count,2)

    def test_release_without_successful_legacy_baseline_never_runs_worker(self):
        directory=self.capture()
        with patch.object(replay,'context',return_value=self.selected),patch.object(replay.compare,'run_framework') as native:
            self.assertEqual(replay.main(self.replay_args('release',directory)),1)
            native.assert_not_called()

    def test_record_over_real_loopback_zmq_is_subscriber_only(self):
        import msgpack
        import zmq
        stopped=threading.Event()
        with zmq.Context() as context, context.socket(zmq.PUB) as publisher:
            publisher.setsockopt(zmq.LINGER,0)
            port=publisher.bind_to_random_port('tcp://127.0.0.1')
            def send():
                time.sleep(.15)
                while not stopped.is_set():
                    publisher.send(b'robot_config'+msgpack.packb(self.config))
                    for tick in (1,1,2,4,5,6,7,8,9):
                        publisher.send(b'g1_debug'+msgpack.packb(self.packet(tick)))
                    time.sleep(.05)
            thread=threading.Thread(target=send);thread.start()
            try:
                with patch.object(replay,'context',return_value=self.selected),patch.object(replay.compare,'unchanged'):
                    result=replay.main(['record','--root',str(self.root),'--output',str(self.root/'recorded'),
                                        '--port',str(port),'--samples','8','--timeout','3'])
                self.assertEqual(result,0)
                report,rows=replay.load_capture(self.root/'recorded')
                self.assertFalse(report['passed'])
                self.assertEqual([r['control_tick'] for r in rows],[1,2,4,5,6,7,8,9])
                self.assertEqual(report['tick_gaps'],[{'after_row':1,'missing_ticks':1}])
                self.assertEqual(report['rejected']['duplicate_or_reordered'],1)
            finally:
                stopped.set();thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
