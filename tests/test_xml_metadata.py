# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

import unittest
import mujoco
import numpy as np
from deploy.data.robot_model.supplemental_info.g1.g1_supplemental_info import G1SupplementalInfo
from deploy.utils.mujoco_sim.deployment_model import training_aligned_torque_limits


class XMLMetadataTests(unittest.TestCase):
    def model(self, custom="", keyframe=""):
        return mujoco.MjModel.from_xml_string(f"<mujoco><custom>{custom}</custom>{keyframe}</mujoco>")

    def test_only_unmarked_legacy_assets_use_legacy_limits(self):
        self.assertIsNone(training_aligned_torque_limits(self.model()))
        for name in ("anchor_training_alignd", "s" + "0_training_aligned"):
            with self.assertRaisesRegex(ValueError, "obsolete torque metadata"):
                training_aligned_torque_limits(self.model(f'<numeric name="{name}" data="1"/>'))
        with self.assertRaisesRegex(ValueError, "no version marker"):
            training_aligned_torque_limits(self.model(keyframe='<keyframe><key name="training_default"/></keyframe>'))
        with self.assertRaisesRegex(ValueError, "missing named software"):
            training_aligned_torque_limits(self.model('<numeric name="anchor_training_aligned" data="1"/>'))

    def test_named_limits_follow_actuator_order_and_reject_inconsistent_clamps(self):
        names = G1SupplementalInfo().body_actuated_joints
        bodies = ''.join(f'<body><joint name="{name}" actuatorfrclimited="true" actuatorfrcrange="-{10+index} {10+index}"/>'
                         '<geom type="sphere" size=".01" mass="1"/></body>' for index, name in enumerate(names))
        motors = ''.join(f'<motor joint="{name}" ctrllimited="true" ctrlrange="-{10+index} {10+index}" '
                         f'forcelimited="true" forcerange="-{10+index} {10+index}"/>' for index, name in reversed(list(enumerate(names))))
        xml = ('<mujoco><worldbody><body><freejoint name="floating_base_joint"/>'
               '<geom type="sphere" size=".1" mass="1"/>'+bodies+'</body></worldbody><actuator>'+motors+
               '</actuator><custom><numeric name="anchor_training_aligned" data="1"/>'
               '<numeric name="anchor_software_torque_limits" data="'+' '.join(str(10+i) for i in range(29))+'"/>'
               '<text name="anchor_training_joint_order" data="'+' '.join(names)+'"/></custom></mujoco>')
        model = mujoco.MjModel.from_xml_string(xml)
        np.testing.assert_array_equal(training_aligned_torque_limits(model), np.arange(38, 9, -1))
        model.actuator_ctrlrange[0] = [-9, 9]
        with self.assertRaisesRegex(ValueError, "disagrees with software limit"):
            training_aligned_torque_limits(model)


if __name__ == "__main__":
    unittest.main()
