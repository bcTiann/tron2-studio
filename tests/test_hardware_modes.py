import io
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tron2_pose_studio import assets, cli, studio


class HardwareModes(TestCase):
    device = ["--robot-id", "DACH_TRON2A_TEST", "--robot-host", "controller.invalid"]

    def test_sdk_default_is_read_only(self):
        args = cli.parse_options(self.device)
        self.assertTrue(args.connect and args.read_only)
        self.assertFalse(cli.parse_options(self.device + ["--enable-motion"]).read_only)
        self.assertFalse(cli.parse_options(["--offline"]).connect)

    def test_read_only_blocks_all_write_titles_before_transport(self):
        client = studio.ReadOnlyClient.__new__(studio.ReadOnlyClient)
        with patch.object(studio.Tron2OfficialClient, "_send_request") as send:
            for title in ["request_movej", "request_moveh", "request_set_limx_2fclaw_cmd", "request_other"]:
                with self.assertRaises(RuntimeError):
                    client._send_request(title, {}, "test")
            send.assert_not_called()
            client._send_request("request_get_joint_state", {}, "test")
            send.assert_called_once()

    def test_reject_invalid_hardware_options(self):
        for options in [
            [],
            ["--enable-motion", "--read-only"],
            ["--offline", "--enable-motion"],
            ["--robot-id", "wrong", "--robot-host", "test.invalid"],
            [*self.device, "--camera-host", "test.invalid"],
        ]:
            with patch("sys.stdin.isatty", return_value=False), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cli.parse_options(options)

    def test_presets_are_tied_to_device(self):
        with TemporaryDirectory() as home:
            path = Path(home) / "presets.json"
            studio.write_presets(path, "first", {"test": (studio.OFFLINE_POSE,)})
            self.assertEqual(studio.read_presets(path, "first")["test"], (studio.OFFLINE_POSE,))
            with self.assertRaises(ValueError):
                studio.read_presets(path, "second")

    def test_corrupt_asset_rejected(self):
        with self.assertRaises(ValueError):
            assets.verify(b"bad", 3, "0" * 64, "test")
