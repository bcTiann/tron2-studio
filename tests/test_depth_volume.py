"""Exercise the full-depth path with calibrated artificial camera frames only."""
from concurrent.futures import ThreadPoolExecutor
import json
import struct
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless

import numpy as np

from tron2_pose_studio.station.camera_edit import camera_packet
from tron2_pose_studio.station.depth_volume import Volume, library
from tron2_pose_studio.station.vision import View, pixel_rays

POSE = (0., 0., .45, 1., 0.)
CAL = Obj(distortion=np.zeros(5))


def frame(name="head", stamp=1, shift=0., depth=450):
    k = np.array([[400., 0, 6], [0, 400., 6], [0, 0, 1.]])
    mm = np.full((13, 13), depth, np.uint16)
    pose = np.eye(4)
    pose[0, 3] = shift
    rays = pixel_rays(mm.shape, tuple(k.ravel()), 1)
    f = Obj(rgb=np.full((13,13,3), 180, np.uint8), timestamp_ns=stamp, matrix=k, depth=mm, rays=rays)
    return name, View(f, pose), None, CAL


def unpack(buf):
    n = struct.unpack_from("<I", buf)[0]
    meta = json.loads(buf[4:4+n])
    p = np.frombuffer(buf, "<i2", count=7*meta["count"], offset=4+n).reshape(-1,7)[:,:4]
    return p.astype(float)/10000


@skipUnless(library(), "C++17 compiler required")
class VolumeTests(TestCase):
    def setUp(self):
        self.volume = Volume()
        self.pool = ThreadPoolExecutor(3)
        self.addCleanup(self.pool.shutdown)

    def run_frame(self, *views, stride=1, pose=POSE):
        return self.volume.update(views, pose, stride, False, self.pool, self.volume.frame+1)

    def test_every_pixel_even_without_head_or_3d(self):
        wrist = frame("left_wrist")
        cloud, packet = self.run_frame(wrist, stride=0)
        self.assertFalse(cloud)
        self.assertEqual(len(unpack(packet)), 169)
        self.assertNotIn("z", camera_packet(wrist[1], CAL, metadata_only=True))

    def test_coincident_sources_remain_independently_selectable(self):
        head = frame()
        left = frame("left_wrist", shift=.055)
        right = frame("right_wrist")
        cloud, packet = self.run_frame(head, left, right)
        pts = unpack(packet)
        self.assertEqual(len(pts), 507)
        self.assertEqual((pts[:,0]>.04).sum(),169)
        self.assertTrue(np.isfinite(cloud["fused"].measured).all())

    def test_asynchronous_wrist_retains_color_and_stamp_but_is_not_pickable(self):
        stamp = 1797999999999999999
        wrist = frame("right_wrist", stamp=stamp, shift=.06)
        wrist[1].frame.rgb[:] = [215, 9, 173]
        self.run_frame(wrist)
        cloud, packet = self.run_frame(frame(), wrist)
        size = struct.unpack_from("<I", packet)[0]
        meta = json.loads(packet[4:4+size])
        self.assertEqual(meta["eyes"][2], "right_wrist")
        records = np.frombuffer(packet, np.uint8, count=14*meta["count"], offset=4+size).reshape(-1,14)
        right = records[records[:,11]==2]
        self.assertEqual(len(right),169)
        self.assertTrue((right[:,8:11] == [215,9,173]).all())
        capture = int.from_bytes(right[0,12:14], "little")
        self.assertEqual(meta["captureNs"][str(capture)][2], str(stamp))
        self.assertTrue((unpack(packet)[:,3]>0).all())
        self.assertEqual(np.isnan(cloud["fused"].measured[:,0]).sum(),169)
        self.volume.origin -= .2
        _, packet = self.run_frame(frame(stamp=2), wrist)
        self.assertEqual((unpack(packet)[:,3]<0).sum(),169)

    def test_body_toggle_rebuilds_existing_capture_without_filter_residue(self):
        from unittest.mock import patch

        shot = frame()
        xyz = np.ascontiguousarray(shot[1].frame.rays.reshape(-1,3)*.45, np.float32)
        parts = [(np.zeros(3),np.eye(3),xyz,.004)]
        with patch.object(self.volume,"snapshot",return_value=(parts,{})):
            for keep in [False, True, False]:
                _, packet = self.volume.update([shot], POSE, 0, keep, self.pool, 7)
                self.assertEqual(len(unpack(packet))==169, keep)

    def test_history_fades_and_cannot_be_picked_or_refreshed_by_repeated_frame(self):
        v = frame()
        _, p0 = self.run_frame(v)
        self.volume.origin -= 1.25
        c, p1 = self.run_frame(v)
        self.assertTrue(np.isnan(c["fused"].measured).all())
        self.assertLess(unpack(p1)[:,3].mean(),unpack(p0)[:,3].mean())
        self.volume.origin -= 1
        c,p2 = self.run_frame(v)
        self.assertFalse(c)
        self.assertEqual(len(unpack(p2)),0)

    def test_table_below_high_grasp_is_still_in_the_section(self):
        _, packet = self.run_frame(frame("left_wrist"), stride=0, pose=(0., 0., .85, 1., 0.))
        self.assertEqual(len(unpack(packet)), 169)

    def test_moving_virtual_goal_preserves_history(self):
        sensor = frame("right_wrist")
        self.run_frame(sensor, pose=(.31,.24,.45,1.,0.))
        _,buf = self.run_frame(sensor, stride=0)
        self.assertEqual(len(unpack(buf)),169)

    def test_soft_mask_discontinuity_and_foreground(self):
        eye, view, _, spec = frame()
        xyz = np.ascontiguousarray(view.frame.rays.reshape(-1,3)*.45, np.float32)
        body = [(np.zeros(3),np.eye(3),xyz,.004)]
        view.frame.depth[5,5]=385
        view.frame.depth[8,8]=453
        obs=self.volume.observe((eye,view,body,spec))
        flags=obs.samples["flag"].reshape(13,13)
        self.assertEqual(flags[5,5],0)
        self.assertEqual(flags[5,6],1)
        self.assertEqual(flags[8,8],1)
        self.assertEqual(flags[3,3],2)
        self.assertEqual(view.frame.depth[5,5],385)

    def test_off_axis_and_measured_hand_neighborhoods(self):
        name, view, mask, spec = frame("right_wrist", shift=.51)
        view.transform[1,3] = .32
        target = (0., 0., .45, 1., 0., "right", 30.)
        from unittest.mock import patch

        mask = Obj(hand_frames={"right": (np.array([.4,.22,.45]),np.eye(3))})
        with patch.object(self.volume,"snapshot",return_value=([],{})):
            _, packet = self.run_frame((name, view, mask, spec), pose=target, stride=0)
        size = struct.unpack_from("<I", packet)[0]
        hand = json.loads(packet[4:4+size])["hand"]
        self.assertEqual(hand["side"],"right")
        np.testing.assert_allclose(hand["point"],[.43,.22,.45])
        self.assertEqual(len(unpack(packet)),169)

    def test_reframe_frozen_capture_keeps_projection(self):
        view = frame("head")
        self.volume.update([view], POSE, 0, False, self.pool, 7)
        self.volume.origin -= 5
        _, packet = self.volume.update([view], (.08,.08,.45,1.,0.), 0, False, self.pool, 7)
        samples = unpack(packet)
        self.assertEqual(len(samples),169)
        self.assertTrue((samples[:,3] > 0).all())

    def test_full_table_is_on_demand_and_only_current_observations_expand(self):
        far = frame("head", shift=.68)
        far[1].transform[1,3] = .35
        near = frame("left_wrist")
        def sample(serial, full, *views):
            _, packet = self.volume.update(views, (*POSE, "left", 42., full), 0, False, self.pool, serial)
            return unpack(packet)
        self.assertEqual(len(sample(1, False, near, far)), 169)
        self.assertEqual(len(sample(1, True, near, far)), 338)
        self.assertEqual(len(sample(1, False, near, far)), 169)
        self.volume.origin -= .3
        self.assertEqual(len(sample(2, True, frame("left_wrist", stamp=2))),169)
