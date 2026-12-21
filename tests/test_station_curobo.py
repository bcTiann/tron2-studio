from threading import Event
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from tron2_pose_studio.station import curobo


class RemoteScanTests(TestCase):
    def receive(self, all_solutions=False, cancel=False, bad=False):
        a = np.array([1, 0, 1, 1], np.uint8)
        n = np.array([0, 0, 2, 1], "<u2")
        rows = np.zeros((3 if all_solutions else 2, 7), "<f4")
        rows[-1, 0] = 0.1
        if bad:
            a[-1] = 0
        body = a.tobytes() + n.tobytes() + rows.tobytes()
        e = MagicMock()
        e.world.within.return_value = np.ones(len(rows), bool)
        flag = Event()
        if cancel:
            flag.set()
        with (
            patch.object(curobo, "request_data", return_value={}),
            patch.object(curobo.channel, "request", return_value=({"solutions": 3, "final": 2}, body)),
        ):
            return curobo.scan_chunk(e, None, np.array([5, 7, 0, 2]), flag, all_solutions)

    def test_unordered_ids_and_colliding_ik(self):
        result = self.receive()
        self.assertTrue(result[5]["A"])
        self.assertFalse(result[5]["B"])
        self.assertFalse(result[7]["A"])
        self.assertTrue(result[0]["B"])
        self.assertFalse(result[0]["C"])
        self.assertEqual(len(result[0]["solutions"]), 1)
        self.assertAlmostEqual(result[2]["solutions"][0][0], 0.1)

    def test_paths_receive_all_candidates(self):
        result = self.receive(all_solutions=True)
        self.assertEqual(len(result[0]["solutions"]), 2)
        self.assertAlmostEqual(result[2]["solutions"][0][0], 0.1)

    def test_inconsistent_or_cancelled_reply(self):
        with self.assertRaises(ValueError):
            self.receive(bad=True)
        with self.assertRaises(curobo.CancelledError):
            self.receive(cancel=True)
