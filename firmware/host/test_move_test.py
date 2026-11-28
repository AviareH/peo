import math
import unittest

from move_test import (corrected_counts_per_metre, counts_per_metre, effective_track_mm, enc_packet,
                       parse_reply, summarise)


class MoveTestMaths(unittest.TestCase):
    def test_counts_per_metre_matches_firmware(self):
        # firmware/include/encoder_config.h: 1000 * 4096 / (pi * 82) rounded.
        self.assertEqual(counts_per_metre(82.0), round(1000 * 4096 / (math.pi * 82)))

    def test_packets_match_the_firmware_protocol(self):
        self.assertEqual(enc_packet(12, 7, 3, -524, 0), b"ENC,12,7,3,-524,0")
        self.assertEqual(parse_reply(b"CV,12,7,3,DONE"), dict(echo=12, session=7, move=3, state="DONE"))
        for bad in (b"PAD,1,M,0,0", b"CV,1,2,3", b"CV,a,2,3,DONE"):
            self.assertIsNone(parse_reply(bad))

    def test_drive_summary_reports_travel_coast_and_veer(self):
        cpm = 10000  # 10 counts per mm
        r = summarise((0, 0), (2950, 3000), (3050, 3100), 0, 300, cpm, 210)
        self.assertAlmostEqual(r["left_mm"], 305)
        self.assertAlmostEqual(r["right_mm"], 310)
        self.assertAlmostEqual(r["coast_left_mm"], 10)
        self.assertAlmostEqual(r["average_mm"], 307.5)
        self.assertAlmostEqual(r["veer_deg"], math.degrees(5 / 210))  # right wheel further: turned left

    def test_turn_summary_and_corrections(self):
        cpm = 10000
        # Left turn of 0.5 rad on a 210 mm track: each side moves 52.5 mm.
        r = summarise((0, 0), (-525, 525), (-525, 525), 500, 0, cpm, 210)
        self.assertAlmostEqual(r["encoder_deg"], math.degrees(.5))
        self.assertAlmostEqual(r["requested_deg"], math.degrees(.5))
        # Robot only rotated 25 deg while the arcs say 28.6: the effective track is wider.
        self.assertAlmostEqual(effective_track_mm(210, r["encoder_deg"], 25), 210 * math.degrees(.5) / 25)
        # Encoders said 300 mm, tape said 290 mm: more counts per metre than assumed.
        self.assertAlmostEqual(corrected_counts_per_metre(15900, 300, 290), 15900 * 300 / 290)



class FakeRobot:
    """Stand-in for the ESP32: answers ENC/CV like vision_drive.h and serves /mode and /encoders."""

    def __init__(self, coast_counts=40):
        import json
        import socket
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        self.session, self.move, self.state = 5, 0, "IDLE"
        self.left = self.right = 1000
        self.coast = coast_counts
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.udp.settimeout(.1)
        robot = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = (b"AUTONOMOUS" if self.path == "/mode" else json.dumps(
                    {"left": {"status": "ok", "count": robot.left},
                     "right": {"status": "ok", "count": robot.right}}).encode())
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.running = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while self.running:
            try:
                data, peer = self.udp.recvfrom(64)
            except OSError:
                continue
            tag, seq, session, move, turn, drive = data.decode().split(",")
            session, move, turn, drive = int(session), int(move), int(turn), int(drive)
            if session == self.session and move > self.move:
                self.move = move
                if turn or drive:
                    # Pretend the move ran: 10 counts per mm, then coast a little.
                    arc = drive * 10 if drive else turn * 105 // 100
                    self.left += arc if drive else -arc
                    self.right += arc
                    self.state = "DONE"
                    self.left += self.coast
                    self.right += self.coast
                else:
                    self.state = "STOPPED"
            self.udp.sendto(f"CV,{seq},{self.session},{self.move},{self.state}".encode(), peer)

    def close(self):
        self.running = False
        self.http.shutdown()
        self.udp.close()


class MoveTestProtocol(unittest.TestCase):
    def test_tool_reads_session_moves_and_confirms_with_encoders(self):
        from move_test import Robot
        fake = FakeRobot()
        self.addCleanup(fake.close)
        robot = Robot("127.0.0.1", port=fake.udp.getsockname()[1], status_port=fake.http.server_port)
        self.assertEqual(robot.mode(), "AUTONOMOUS")
        status = robot.status()
        self.assertEqual((status["session"], status["move"], status["state"]), (5, 0, "IDLE"))
        start = robot.encoders()
        state, _ = robot.move(status["session"], status["move"] + 1, 0, 300)
        self.assertEqual(state, "DONE")
        settled = robot.settle(quiet_s=.1)
        r = summarise(start, settled, settled, 0, 300, 10000, 210)
        self.assertAlmostEqual(r["average_mm"], 304)  # 300 mm plus 4 mm of coast
        robot.stop(status["session"], 2)
        self.assertEqual(robot.status()["state"], "STOPPED")


if __name__ == "__main__":
    unittest.main()
