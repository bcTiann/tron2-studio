import unittest

import numpy as np

from tron2_pose_studio import assets, client, prepare, self_collision


class CollisionGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _, xml = assets.full_model(assets.CACHE)
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.model = self_collision.Tron2MoveJCollisionCheck(client.PROTOCOL_JOINT_NAMES, xml)
        cls.start = np.r_[prepare.PARK_RAD, 0.0, 0.0]

    def test_gripper_stroke_matches_both_oem_models(self):
        from xml.etree import ElementTree
        from tron2_pose_studio.gripper import drive_from_opening

        urdf, xml = assets.full_model(assets.CACHE)
        for side in "LR":
            joint = f"grasper_{side}_drive_Joint"
            limit = ElementTree.parse(urdf).find(f".//joint[@name='{joint}']/limit")
            mj = ElementTree.parse(xml).find(f".//joint[@name='{joint}']")
            bounds = [drive_from_opening(x) for x in (0, 1)]
            np.testing.assert_allclose(bounds, [float(limit.get(k)) for k in ("lower", "upper")])
            np.testing.assert_allclose(bounds, list(map(float, mj.get("range").split())))
            self.assertAlmostEqual(drive_from_opening(.5), .33890)

    def test_only_opposing_pads_on_the_same_gripper_are_exempt(self):
        import mujoco as mj
        from tron2_pose_studio.gripper import drive_from_opening

        raw = mj.MjModel.from_xml_path(str(assets.full_model(assets.CACHE)[1]))
        m = self.model._model
        pairs = [(m.body(f"grasper_{side}_jaw_left_Link").id, m.body(f"grasper_{side}_jaw_right_Link").id)
                 for side in "LR"]
        self.assertEqual(set(m.exclude_signature) - set(raw.exclude_signature),
                         {(min(a, b) << 16) + max(a, b) for a, b in pairs})
        self.assertEqual(drive_from_opening(0), -.09522)
        self.model.check(self.start, self.start[:14], (0., 0.))

    def test_prepare_reference_segments(self):
        for path in prepare.PREPARE_PATHS.values():
            for a, b in zip(path.arms, path.arms[1:]):
                self.model.check(np.r_[a, 0.0, 0.0], np.asarray(b), (0.0, 0.0))

    def test_intermediate_contact_despite_clear_endpoints(self):
        goal = self.start.copy()
        goal[:4] = np.deg2rad([0, -10, -160, -140])
        self.model.check(goal, goal[:14], (0.0, 0.0))
        with self.assertRaises(self_collision.Tron2SelfCollision) as error:
            self.model.check(self.start, goal[:14], (0.0, 0.0))
        self.assertTrue(0 < error.exception.fraction < 1)
        self.assertGreater(error.exception.penetration_m, 0)

    def test_target_and_start_overlap(self):
        goal = self.start.copy()
        goal[:4] = np.deg2rad([0, -14, 0, -2])
        for a, b, fraction in ((self.start, goal, 1), (goal, self.start, 0)):
            with self.assertRaises(self_collision.Tron2SelfCollision) as error:
                self.model.check(a, b[:14], (0.0, 0.0))
            self.assertEqual(error.exception.fraction, fraction)
