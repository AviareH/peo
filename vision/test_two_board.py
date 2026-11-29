"""Two-board routing: video from the camera board, everything else from the motor board."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2

from cli import parse_args
from live_capture import ModeMonitor
from tape_run import run_tape
from test_tape import lane, synthetic_calibration


class TwoBoardRoutingTests(unittest.TestCase):
    def test_drive_host_defaults_to_the_motor_board(self):
        with patch.object(sys, "argv", ["run", "--method", "tape", "--stream", "http://192.168.4.1/stream"]):
            self.assertEqual(parse_args().drive_host, "192.168.4.2")
        with patch.object(sys, "argv", ["run", "--method", "tape", "--stream", "http://192.168.4.1/stream",
                                        "--drive-host", "10.0.0.7"]):
            self.assertEqual(parse_args().drive_host, "10.0.0.7")

    def test_mode_comes_from_the_motor_board_status_port(self):
        with patch("live_capture.HTTPConnection") as connection, patch("live_capture.threading.Thread"):
            ModeMonitor("http://192.168.4.1/stream", "192.168.4.2")
        connection.assert_called_once_with("192.168.4.2", 81, timeout=.5)
        with patch("live_capture.HTTPConnection") as connection, patch("live_capture.threading.Thread"):
            connection.default_port = 80
            ModeMonitor("http://192.168.4.1/stream")  # single board: stream host's next port
        connection.assert_called_once_with("192.168.4.1", 81, timeout=.5)

    def test_actuated_tape_run_sends_commands_and_polls_encoders_at_the_drive_host(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = path / "cal.json"
            config.write_text(json.dumps(synthetic_calibration()))
            argv = ["run", "--method", "tape", "--stream", "http://192.168.4.1/stream", "--actuate-encoders",
                    "--calibration", str(config), "--output-dir", str(path), "--max-frames", "1",
                    "--drive-host", "192.168.4.2"]
            with patch.object(sys, "argv", argv):
                args = parse_args()
            capture = MagicMock(received_at=10., frame_id=1, error="", drive_mode="AUTONOMOUS")
            capture.read.return_value = True, lane((80, 119), (80, 43))
            capture.get.side_effect = lambda prop: 30. if prop == cv2.CAP_PROP_FPS else 0.
            sink = MagicMock(status=None)
            sink.publish.side_effect = lambda proposal: proposal
            with (patch("tape_run.LiveCapture", return_value=capture) as live,
                  patch("esp32_drive.Esp32DriveSink", return_value=sink) as drive,
                  patch("blackbox.BlackBox") as box,
                  patch("tape_run.time.monotonic", return_value=10.01)):
                box.return_value.path = path / "bb.jsonl"
                run_tape(args, args.stream)
            self.assertEqual(live.call_args.args[0], "http://192.168.4.1/stream")
            self.assertEqual(live.call_args.args[3], "192.168.4.2")
            self.assertEqual(drive.call_args.args[0], "192.168.4.2")
            self.assertEqual(box.call_args.args[1], "192.168.4.2")


if __name__ == "__main__":
    unittest.main()
