"""Black box recording and report against a simulated ESP32 (UDP moves + /encoders)."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from blackbox import BlackBox, action_summary, fetch_encoders
from blackbox_view import analyse, load, measure, report
from esp32_drive import Esp32DriveSink
from tape_proposal import Drive, Proposal, Turn

CPM = 10000  # simulated: 10 counts per mm


class FakeBoard:
    """Executes ENC moves over time like vision_drive.h; serves encoder counts over HTTP."""

    def __init__(self, speed_mm_s=600., left_scale=.97, coast_mm=6., fault_drive_mm=None):
        self.session, self.move, self.state = 42, 0, "IDLE"
        self.left = self.right = 50000.
        self.speed, self.left_scale, self.coast, self.fault_drive = speed_mm_s, left_scale, coast_mm, fault_drive_mm
        self.lock = threading.Lock()
        self.target = None
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.udp.settimeout(.02)
        board = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                with board.lock:
                    body = json.dumps({"left": {"status": "ok", "count": int(board.left)},
                                       "right": {"status": "ok", "count": int(board.right)}}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.running = True
        self.threads = [threading.Thread(target=self.http.serve_forever, daemon=True),
                        threading.Thread(target=self._serve, daemon=True)]
        for t in self.threads:
            t.start()

    def _step(self, now):
        with self.lock:
            coasting = getattr(self, "coasting", None)
            if coasting:  # keep rolling for 0.2 s after DONE, like a real robot
                origins, signs, started = coasting
                done = min(1., (now - started) / .2)
                for side in origins:
                    setattr(self, side, origins[side] + signs[side] * self.coast * 10 * done)
                if done >= 1:
                    self.coasting = None
            if self.state != "RUNNING" or self.target is None:
                return
            sides, total, started, drive = self.target
            done = min(1., (now - started) * self.speed / max(total, 1e-6))
            if drive == self.fault_drive and done > .5:
                self.state = "FAULT"
                return
            for side, (origin, distance) in sides.items():
                scale = self.left_scale if side == "left" else 1.
                setattr(self, side, origin + distance * done * scale * 10)
            if done >= 1:
                self.coasting = ({side: getattr(self, side) for side in sides},
                                 {side: 1 if d >= 0 else -1 for side, (_, d) in sides.items()}, now)
                self.state = "DONE"

    def _serve(self):
        while self.running:
            self._step(time.monotonic())
            try:
                data, peer = self.udp.recvfrom(64)
            except OSError:
                continue
            tag, seq, session, move, turn, drive = data.decode().split(",")
            session, move, turn, drive = int(session), int(move), int(turn), int(drive)
            with self.lock:
                if session == self.session and move > self.move and tag in ("ENC", "CV"):
                    self.move = move
                    if not turn and not drive:
                        self.state = "STOPPED"
                    else:
                        arc = turn * 105 / 1000  # mm per side for a 210 mm track
                        sides = ({"left": (self.left, drive), "right": (self.right, drive)} if drive else
                                 {"left": (self.left, -arc), "right": (self.right, arc)})
                        self.target = (sides, abs(drive or arc), time.monotonic(), drive)
                        self.state = "RUNNING"
                reply = f"CV,{seq},{self.session},{self.move},{self.state}"
            self.udp.sendto(reply.encode(), peer)

    def close(self):
        self.running = False
        self.http.shutdown()
        self.udp.close()


def run_session(directory, board, plans, frame_s=.04):
    """Feed proposals to the real ESP32 sink like tape mode does, with a black box attached."""
    port, status_port = board.udp.getsockname()[1], board.http.server_port
    box = BlackBox(Path(directory) / "bb.jsonl", "127.0.0.1", poll_s=.02,
                   fetch=lambda host: fetch_encoders(host, status_port, timeout=.2))
    real_connect = socket.socket.connect
    with patch.object(socket.socket, "connect", lambda self, addr: real_connect(self, ("127.0.0.1", port))):
        sink = Esp32DriveSink("127.0.0.1", recorder=box.record)
    frame = 0
    for actions, frames in plans:
        for _ in range(frames):
            now = time.monotonic()
            proposal = Proposal(f"r:{frame}", frame, now, now + 2, "valid", status="PROPOSED",
                                reason="lane_follow", actions=actions)
            published = sink.publish(proposal)
            box.record("frame", frame=frame, received=round(now, 4), armed=True, status=published.status,
                       reason=published.reason, **action_summary(published.actions))
            frame += 1
            time.sleep(frame_s)
    sink.close()
    time.sleep(.1)
    box.close()
    return box.path


class BlackBoxTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def test_records_moves_replies_and_encoders_and_reports_them(self):
        board = FakeBoard(fault_drive_mm=200)
        self.addCleanup(board.close)
        plans = [((Turn(0.), Drive(.30)), 25),      # move 1: drive 300 mm
                 ((Turn(math.radians(-30)),), 20),  # move 2: turn right 30 deg
                 ((Turn(0.), Drive(.20)), 25)]      # move 3: faults half way
        path = run_session(self.dir, board, plans)
        records = load(path)
        kinds = {r["type"] for r in records}
        self.assertTrue({"blackbox", "send", "reply", "enc", "frame"} <= kinds)
        moves, samples, frames, health = analyse(records)
        motion = [m for m in moves if not m.is_stop]
        # Tape mode re-plans every frame, so one decision can produce several moves.
        drives = [m for m in motion if (m.turn, m.drive) == (0, 300)]
        turns = [m for m in motion if (m.turn, m.drive) == (-524, 0)]
        faulted = [m for m in motion if (m.turn, m.drive) == (0, 200)]
        self.assertTrue(drives and turns and faulted)
        self.assertEqual(drives[0].state, "DONE")
        self.assertEqual(turns[0].state, "DONE")
        self.assertEqual(faulted[0].state, "FAULT")
        drive = measure(drives[0], CPM, 210)
        # Left wheel is 3% slow in the simulator. Coasting (up to 6 mm) is counted until
        # the robot settles or the next move starts, whichever comes first.
        self.assertGreaterEqual(drive["right_mm"], 299)
        self.assertLessEqual(drive["right_mm"], 307)
        self.assertAlmostEqual(drive["right_mm"] - drive["left_mm"], 9, delta=2)
        self.assertGreaterEqual(drive["coast_right_mm"], 0)
        self.assertLessEqual(drive["coast_right_mm"], 6.5)
        self.assertGreater(drive["veer_deg"], 0)  # right wheel further: heading turned left
        turn = measure(turns[0], CPM, 210)
        self.assertAlmostEqual(turn["measured"], -30 * 1.0, delta=3)  # encoder-implied rotation
        self.assertIsNotNone(drives[0].frame)
        self.assertGreater(health["enc_samples"], 50)
        out, _ = report(path, CPM, 210)
        page = out.read_text(encoding="utf-8")
        for text in ("Autonomous black box", "✓ Done", "✕ Fault", "drive 300 mm", "turn -30.0°", "<svg"):
            self.assertIn(text, page)

    def test_unreachable_encoder_page_is_logged_once_and_never_raises(self):
        calls = []

        def broken(host):
            calls.append(host)
            raise OSError("host unreachable")

        box = BlackBox(self.dir / "x.jsonl", "robot", poll_s=.01, fetch=broken)
        time.sleep(.08)
        box.close()
        records = load(self.dir / "x.jsonl")
        self.assertGreater(len(calls), 2)
        self.assertEqual(sum(r["type"] == "enc_error" for r in records), 1)
        out, moves = report(self.dir / "x.jsonl", CPM, 210)
        self.assertEqual(moves, [])
        self.assertIn("Encoder page unreachable", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
