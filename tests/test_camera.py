import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("cv2"), "install the camera extra")
class CameraErrors(unittest.TestCase):
    def setUp(self):
        from tron2_pose_studio.camera import capture

        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / "head_config.json"
        self.config.write_text("{}")
        self.capture = lambda: capture("camera.invalid", self.config)
        mock = patch("tron2_pose_studio.camera.subprocess.run")
        self.run = mock.start()
        self.addCleanup(mock.stop)

    def test_ssh_failure_keeps_bounded_stderr_tail(self):
        stderr = b"noise " * 100 + b"\xff\nPermission denied (publickey).\n"
        self.run.return_value = subprocess.CompletedProcess([], 255, stderr=stderr)
        with self.assertRaisesRegex(RuntimeError, "Permission denied") as error:
            self.capture()
        message = str(error.exception)
        self.assertIn("255", message)
        self.assertNotIn("\n", message)
        self.assertLessEqual(len(message.split(" · ")[-1]), 240)

    def test_empty_stderr_keeps_fallback(self):
        self.run.return_value = subprocess.CompletedProcess([], 1, stderr=b"  ")
        with self.assertRaisesRegex(RuntimeError, "Check SSH access"):
            self.capture()

    def test_no_synchronized_frame_retains_ros_diagnosis(self):
        self.run.return_value = subprocess.CompletedProcess([], 2, stderr=b"topic unavailable")
        with self.assertRaisesRegex(TimeoutError, "ROS.*topic unavailable"):
            self.capture()

    def test_ui_shows_partial_stderr_on_ssh_timeout(self):
        from tron2_pose_studio.studio import Studio

        self.run.side_effect = subprocess.TimeoutExpired("ssh", 8, stderr=b"connection stalled")
        app = Studio.__new__(Studio)
        app.args = SimpleNamespace(camera_host="camera.invalid")
        app.camera_config = self.config
        app.stop = Mock()
        app.stop.is_set.return_value = False
        app.camera_status = Mock()
        app.camera = Mock()
        app.capture_head()
        self.assertIn("SSH timed out", app.camera_status.content)
        self.assertIn("connection stalled", app.camera_status.content)
        self.assertNotIn("ROS", app.camera_status.content)
        self.assertFalse(app.camera.disabled)
