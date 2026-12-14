# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Comparison/adapter regressions; no real GPU, SDK or controller is started."""
import copy
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock

from scripts import compare_deploy_inference as compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def array_files(self, a, b):
        old, new = self.root/'old.bin', self.root/'new.bin'
        old.write_bytes(struct.pack('<'+'f'*len(a), *a))
        new.write_bytes(struct.pack('<'+'f'*len(b), *b))
        return old, new

    def test_tokens_are_bit_exact_even_with_tiny_numeric_difference(self):
        old, new = self.array_files([0., 1.], [0., 1.0000001])
        self.assertFalse(compare.compare_array(old, new, 1, 2, exact=True)['passed'])
        self.assertTrue(compare.compare_array(old, new, 1, 2)['passed'])

    def test_action_tolerance_and_worst_component(self):
        old, new = self.array_files([0., 1., 2., 3.], [0., 1., 2., 3.001])
        result = compare.compare_array(old, new, 2, 2)
        self.assertFalse(result['passed'])
        self.assertEqual((result['worst_sample'], result['worst_component']), (1, 1))
        self.assertGreater(result['max_abs_error'], compare.ATOL)

    def test_nonfinite_or_wrong_size_never_pass(self):
        for value in (float('nan'), float('inf')):
            old, new = self.array_files([0.], [value])
            with self.assertRaisesRegex(ValueError, 'NaN/Inf'):
                compare.compare_array(old, new, 1, 1)
        old, new = self.array_files([0.], [0., 0.])
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            compare.compare_array(old, new, 1, 1)

    def test_metadata_redaction_allowed_but_actual_weights_must_match(self):
        old = {'signature': {'encoder':'abc', 'decoder':'def', 'fixture':'123'},
               'identity': {'contract': {'sha256':'private'}}}
        new = copy.deepcopy(old)
        new['identity']['contract']['sha256'] = 'public-redacted'
        compare.verify_same_model(old, new)
        new['signature']['encoder'] = 'changed-weights'
        with self.assertRaisesRegex(ValueError, 'encoder'):
            compare.verify_same_model(old, new)

    def test_imports_keep_each_frameworks_own_binder(self):
        modules = []
        for label in ('original', 'standalone'):
            deploy = self.root/label
            scripts = deploy/'scripts'
            scripts.mkdir(parents=True)
            (scripts/'bind_feedback_runtime.py').write_text(f'VALUE={label!r}\n')
            (scripts/'validate_feedback_engine.py').write_text('from bind_feedback_runtime import VALUE\n')
            modules.append(compare.load_validator(deploy, label))
            self.assertFalse((scripts/'__pycache__').exists())
        self.assertEqual([m.VALUE for m in modules], ['original', 'standalone'])

    def test_lazy_recipe_imports_are_local_to_each_framework(self):
        names = ('validate_feedback_engine', 'model_runtime_defaults')
        original = [sys.modules.get(name) for name in names]
        validators = []
        for label in ('baseline', 'release'):
            deploy = self.root / label
            scripts = deploy / 'scripts'
            scripts.mkdir(parents=True)
            (scripts / 'bind_feedback_runtime.py').write_text('')
            (scripts / 'validate_feedback_engine.py').write_text(
                f'FRAMEWORK = {label!r}\ndef recipe():\n    from model_runtime_defaults import read\n    return read()\n')
            (scripts / 'model_runtime_defaults.py').write_text(
                f'def read():\n    from validate_feedback_engine import FRAMEWORK\n    return {label!r}, FRAMEWORK\n')
            validators.append(compare.load_validator(deploy, label))
        for validator in validators:
            with compare.recipe_imports(validator):
                self.assertEqual(validator.recipe(), (validator.FRAMEWORK, validator.FRAMEWORK))
            self.assertEqual([sys.modules.get(name) for name in names], original)

    def test_interface_rename_requires_exact_before_after_lineage(self):
        old = {'signature': {'encoder': 'before', 'decoder': 'same', 'fixture': 'fixture'}}
        new = {'signature': {'encoder': 'after', 'decoder': 'same', 'fixture': 'fixture'},
               'package': {'contract': {'provenance': {
                   'transformation': 'public_interface_rename', 'computation_graph_unchanged': True,
                   'numeric_fixture_unchanged': True, 'models_before_sha256': {'encoder': 'before'},
                   'models_after_sha256': {'encoder': 'after'}}}}}
        compare.verify_same_model(old, new)
        old['signature']['encoder'] = 'unrelated'
        with self.assertRaisesRegex(ValueError, 'encoder'):
            compare.verify_same_model(old, new)

    def test_existing_output_directory_is_never_overwritten(self):
        marker = self.root/'comparison.json'
        marker.write_text('existing evidence')
        result = compare.main(['--baseline-root',str(self.root),'--baseline-deploy',str(self.root),'--baseline-checkpoint',str(self.root),'--baseline-config',str(self.root),'--release',str(self.root),'--output',str(self.root)])
        self.assertEqual(result,1)
        self.assertEqual(marker.read_text(),'existing evidence')

    def test_runner_uses_copied_models_and_caches(self):
        package_dir = self.root/'original models'
        package_dir.mkdir()
        prefix = package_dir/'model_step_000042'
        files = {}
        for role, name in {'config':'observation_config.yaml', 'contract_path':prefix.name+'_feedback_contract.json',
                'manifest_path':prefix.name+'_numeric_manifest.json', 'fixture_path':prefix.name+'_numeric_fixture.npz',
                'encoder':prefix.name+'_encoder.onnx', 'decoder':prefix.name+'_decoder.onnx'}.items():
            files[role] = package_dir/name
            files[role].write_bytes(role.encode())
        cache = package_dir/('encoder_test_'+files['encoder'].stem+'.trt')
        cache.write_bytes(b'original engine')
        deploy = self.root/'deploy'
        runner = deploy/'target/release/feedback_numeric_acceptance'
        runner.parent.mkdir(parents=True)
        runner.write_text('inert test runner')
        validator = Mock(PREFIX='prefix',PORTABLE='portable')
        validator.bind_config.side_effect = lambda config, *args, **kwargs: config
        validator.load_package.return_value = {}
        def validate(package, actual_runner, output, deploy_root):
            self.assertEqual(actual_runner, runner)
            self.assertEqual(deploy_root, deploy)
            staged = package['source_config'].parent
            (staged/cache.name).write_bytes(b'new engine built by validator')
            self.assertEqual(cache.read_bytes(),b'original engine')
            return {'passed':True,'controller_started':False}
        validator.validate.side_effect = validate
        package = {'fields':{'deployment_package':'prefix'},
                   'models':{k:files[k] for k in ('encoder','decoder')},
                   **{k:files[k] for k in ('contract_path','manifest_path','fixture_path')}}
        context = dict(validator=validator,package=package,config=files['config'],checkpoint=prefix,
                       root=self.root,deploy=deploy,identity={})
        compare.run_framework(context,self.root/'result')
        compare.unchanged(context)
        self.assertEqual(files['encoder'].read_bytes(),b'encoder')

    def receipts(self):
        runtime = {'GPU':{'name':'fake'},'TensorRT_runtime_version_integer':100300,
                   'encoder_backend':'tensorrt','TensorRT_library':{'sha256':'same-library'}}
        result = []
        for side in ('old','new'):
            root = self.root/side
            phases = []
            for phase in compare.PHASES:
                phases.append({'phase':phase,'runtime':copy.deepcopy(runtime)})
                for graph in compare.GRAPH_PHASES:
                    for order in compare.ORDERS:
                        directory = root/phase/graph/order
                        directory.mkdir(parents=True)
                        (directory/'token.bin').write_bytes(struct.pack('<64f',*([1.]*64)))
                        for mode in ('reference','reconstructed'):
                            for kind in ('fixed','end_to_end'):
                                (directory/f'{mode}_{kind}.bin').write_bytes(struct.pack('<29f',*([1.]*29)))
                                for name,width in compare.DIAGNOSTICS.items():
                                    (directory/f'{mode}_{kind}_{name}.bin').write_bytes(struct.pack('<'+'f'*width,*([1.]*width)))
            result.append({'phases':phases,'run_directory':str(root)})
        return result

    def test_comparison_covers_both_sources_graph_lifecycle_and_cache_passes(self):
        old,new = self.receipts()
        signature = {'samples':1,'diagnostics':compare.DIAGNOSTICS}
        result = compare.compare_receipts(old,new,signature)
        self.assertEqual(len(result),510)
        self.assertTrue(all(row['passed'] for row in result.values()))
        changed = 'cache_hit/reinitialize_graph_requested/permuted/reference_end_to_end_feedback_error.bin'
        path = Path(new['run_directory'])/changed
        values=[1.]*144;values[27]=1.01
        path.write_bytes(struct.pack('<144f',*values))
        result = compare.compare_receipts(old,new,signature)
        self.assertEqual([name for name,row in result.items() if not row['passed']],[changed])
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            compare.compare_receipts(old,new,signature)

    def test_runtime_mismatch_fails_before_comparing_outputs(self):
        old,new=self.receipts()
        new['phases'][0]['runtime']['TensorRT_library']['sha256']='other-library'
        with self.assertRaisesRegex(ValueError,'different TensorRT'):
            compare.compare_receipts(old,new,{'samples':1,'diagnostics':compare.DIAGNOSTICS})


if __name__ == '__main__':
    unittest.main()
