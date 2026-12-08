# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Integration checks for the offline adapter's reset and input boundaries."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'policy/anchor1_g1'
BOUND = subprocess.check_output([sys.executable, str(ROOT / 'deploy/scripts/bind_feedback_runtime.py'),
    '--config', str(MODEL / 'observation_config.yaml'), '--checkpoint', str(MODEL / 'model_step_059000'),
    '--repo-root', str(ROOT), '--output-dir', str(ROOT / 'deploy/build-cpu/runtime_configs'),
    '--encoder-backend', 'tensorrt'], text=True).strip()
COMMAND = [str(ROOT / 'deploy/target/release/anchor_offline_policy'),
           str(MODEL / 'model_step_059000_encoder.onnx'),
           str(MODEL / 'model_step_059000_decoder.onnx'),
           str(ROOT / '_assets/feedback_fk/g1_29dof_validated_v1.xml'),
           BOUND, 'global']


class ProtocolTests(unittest.TestCase):
    def run_requests(self, change=None):
        with subprocess.Popen(COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, cwd='/tmp') as process:
            metadata = json.loads(process.stdout.readline())
            self.assertEqual(metadata['onnxruntime'], '1.16.3')
            request = dict(root_pos=[0, 0, .8], root_quat=[1, 0, 0, 0],
                           q=metadata['default_angles'], dq=[0] * 29, ang_vel=[0] * 3,
                           positions=[[0, 0, .8], [.2, .2, 1], [.2, -.2, 1],
                                      [0, .1, .08], [0, -.1, .08]] * 5,
                           orientations=[[1, 0, 0, 0]] * 25)
            if change:
                change(request)
            requests = []
            for reset in (True, False, True):
                request['reset'] = reset
                requests.append(json.dumps(request))
            stdout, stderr = process.communicate('\n'.join(requests) + '\n', timeout=20)
            return process.returncode, [json.loads(line) for line in stdout.splitlines()], stderr

    def test_reset_restores_exact_first_tick(self):
        code, results, stderr = self.run_requests()
        self.assertEqual(code, 0, stderr)
        self.assertEqual([r['tick'] for r in results], [0, 1, 0])
        self.assertEqual(results[0], results[2])
        self.assertEqual(len(results[0]['encoder_input']), 327)
        self.assertEqual(len(results[0]['decoder_input']), 1319)
        self.assertEqual(len(results[0]['q_target']), 29)
        self.assertNotEqual(results[0]['decoder_input'], results[1]['decoder_input'])
        self.assertEqual(results[1]['decoder_input'][1259:1288], results[0]['clipped_action'])
        self.assertTrue(all(-20 <= value <= 20 for value in results[0]['clipped_action']))
        for field, width in [('feedback_reconstructed_near', 180), ('feedback_selected_near', 180), ('feedback_error', 144)]:
            self.assertEqual(len(results[0][field]), width)

    def test_rejects_extra_point_components(self):
        code, results, stderr = self.run_requests(lambda r: r['positions'].__setitem__(0, [0, 0, .8, 1]))
        self.assertNotEqual(code, 0)
        self.assertEqual(results, [])
        self.assertIn('invalid position shape', stderr)

    def test_rejects_nonunit_orientation(self):
        code, results, stderr = self.run_requests(lambda r: r.__setitem__('root_quat', [2, 0, 0, 0]))
        self.assertNotEqual(code, 0)
        self.assertEqual(results, [])
        self.assertIn('quaternion must be normalized', stderr)


if __name__ == '__main__':
    unittest.main()
