"""Send one autonomous encoder move to the ESP32 and confirm it with the encoders.

Uses exactly the command autonomous mode uses (ENC over UDP 4210) and reads the
wheel counts from the motor board (http://<host>:81/encoders) before
and after, so you can see whether "drive 300 mm" really drove 300 mm.

Before running:
  1. Start the controller sender in its own terminal and press Share so the
     robot is in AUTONOMOUS. Share again stops the move at any time.
  2. Put the robot on the floor with room ahead (or around it for turns).

Examples (from the repository root):
  python firmware/host/move_test.py --drive 300
  python firmware/host/move_test.py --turn -30          # negative = right
  python firmware/host/move_test.py --drive 300 --measured-mm 296

After a drive, measure how far the robot actually went with a tape measure
and pass it with --measured-mm (or type it when asked) to get the encoder
counts per metre that match your wheels. After a turn, measure the real angle
and pass --measured-deg to get the effective track width for turning.
"""

import argparse
import json
import math
import socket
import time
import urllib.request

PORT = 4210
STATUS_PORT = 81
AS5600_COUNTS_PER_REV = 4096
FIRMWARE_WHEEL_DIAMETER_MM = 82.0   # firmware/include/encoder_config.h
FIRMWARE_TRACK_WIDTH_MM = 210.0
MAX_DRIVE_MM = 300                  # firmware limit for one encoder move
MAX_TURN_MRAD = 700
RESEND_S = .05                      # firmware stops a move after 250 ms without a resend
FINISHED = ("DONE", "STOPPED", "FAULT")


def counts_per_metre(diameter_mm=FIRMWARE_WHEEL_DIAMETER_MM):
    return round(1000 * AS5600_COUNTS_PER_REV / (math.pi * diameter_mm))


def parse_reply(packet: bytes):
    """CV,echo,session,move,state -> dict, or None for anything else."""
    try:
        tag, echo, session, move, state = packet.decode("ascii").split(",")
        if tag != "CV":
            return None
        return dict(echo=int(echo), session=int(session), move=int(move), state=state)
    except ValueError:
        return None


def enc_packet(sequence, session, move, turn_mrad, drive_mm, tag="ENC"):
    """ENC moves are in mrad / mm (encoders); CV moves are in milliseconds of motor time."""
    return f"{tag},{sequence},{session},{move},{turn_mrad},{drive_mm}".encode("ascii")


MAX_TIMED_MS = 1500                 # firmware limit for one timed drive
MAX_TIMED_TURN_MS = 7000            # firmware limit for one timed turn


def timed_scale(duration_ms, measured):
    """Milliseconds per metre (measured in m) or per radian (measured in rad) for --actuate."""
    return duration_ms / measured


def summarise(start, done, settled, turn_mrad, drive_mm, cpm, track_mm):
    """Distances in mm from encoder counts. Each sample is (left, right) counts."""
    def mm(a, b):
        return ((b[0] - a[0]) * 1000 / cpm, (b[1] - a[1]) * 1000 / cpm)
    at_done, final = mm(start, done), mm(start, settled)
    result = dict(left_mm_at_done=at_done[0], right_mm_at_done=at_done[1],
                  left_mm=final[0], right_mm=final[1],
                  coast_left_mm=final[0] - at_done[0], coast_right_mm=final[1] - at_done[1])
    if drive_mm and not turn_mrad:
        result["requested_mm"] = drive_mm
        result["average_mm"] = (final[0] + final[1]) / 2
        result["left_minus_right_mm"] = final[0] - final[1]
        # Heading change implied by unequal wheel travel (positive = turned left).
        result["veer_deg"] = math.degrees((final[1] - final[0]) / track_mm)
    if turn_mrad and not drive_mm:
        result["requested_deg"] = math.degrees(turn_mrad / 1000)
        result["encoder_deg"] = math.degrees((final[1] - final[0]) / track_mm)
    return result


def corrected_counts_per_metre(cpm, encoder_mm, measured_mm):
    """Counts per metre that would have reported the tape-measured distance."""
    return cpm * encoder_mm / measured_mm


def effective_track_mm(track_mm, encoder_deg, measured_deg):
    """Track width that makes encoder turns match the real rotation (skid-steer slip)."""
    return track_mm * encoder_deg / measured_deg


class Robot:
    def __init__(self, host, timeout=.3, port=PORT, status_port=STATUS_PORT):
        self.host, self.status_port = host, status_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)
        self.sock.connect((host, port))
        self.sequence = 0

    def _next_sequence(self):
        self.sequence = max(self.sequence + 1, time.monotonic_ns() // 1000)
        return self.sequence

    def mode(self):
        with urllib.request.urlopen(f"http://{self.host}:{self.status_port}/mode", timeout=1) as reply:
            return reply.read().decode("ascii").strip()

    def encoders(self):
        with urllib.request.urlopen(f"http://{self.host}:{self.status_port}/encoders", timeout=1) as reply:
            data = json.loads(reply.read())
        if data["left"]["status"] != "ok" or data["right"]["status"] != "ok":
            raise RuntimeError(f"Encoders not ready: left {data['left']['status']}, right {data['right']['status']}")
        return data["left"]["count"], data["right"]["count"]

    def exchange(self, packet):
        self.sock.send(packet)
        try:
            return parse_reply(self.sock.recv(64))
        except (socket.timeout, OSError):
            return None

    def status(self):
        for _ in range(5):
            reply = self.exchange(f"CV,{self._next_sequence()},0,0,0,0".encode("ascii"))
            if reply:
                return reply
        raise RuntimeError("No reply from the ESP32 on UDP 4210. Is the laptop on PEO-Camera "
                           "and is the controller sender running in AUTONOMOUS?")

    def move(self, session, move_id, turn_mrad, drive_mm, limit_s=6., tag="ENC"):
        started = time.monotonic()
        last = None
        while time.monotonic() - started < limit_s:
            reply = self.exchange(enc_packet(self._next_sequence(), session, move_id, turn_mrad, drive_mm, tag))
            if reply:
                last = reply
                if reply["session"] != session:
                    raise RuntimeError("Autonomous session ended (Share pressed or controller link lost)")
                if reply["move"] == move_id and reply["state"] in FINISHED:
                    return reply["state"], time.monotonic() - started
            time.sleep(RESEND_S)
        self.stop(session, move_id + 1)
        raise RuntimeError(f"Move did not finish within {limit_s:.0f} s (last reply {last})")

    def stop(self, session, move_id):
        for _ in range(3):
            self.exchange(enc_packet(self._next_sequence(), session, move_id, 0, 0))

    def settle(self, quiet_s=.3, limit_s=2.):
        """Wait until the wheels stop coasting; return the final counts."""
        started = time.monotonic()
        last, still_since = self.encoders(), time.monotonic()
        while time.monotonic() - started < limit_s:
            time.sleep(.05)
            now = self.encoders()
            if max(abs(now[0] - last[0]), abs(now[1] - last[1])) > 2:
                last, still_since = now, time.monotonic()
            elif time.monotonic() - still_since >= quiet_s:
                break
        return last


def ask_number(prompt):
    try:
        text = input(prompt).strip()
    except EOFError:
        return None
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        print("  Not a number; skipped.")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--drive", type=int, metavar="MM", help=f"Drive forward 1..{MAX_DRIVE_MM} mm")
    action.add_argument("--turn", type=float, metavar="DEG",
                        help=f"Turn in place, + left / - right, up to {math.degrees(MAX_TURN_MRAD / 1000):.0f} deg")
    parser.add_argument("--host", default="192.168.4.2", help="Motor board IP (default 192.168.4.2)")
    parser.add_argument("--wheel-mm", type=float, default=FIRMWARE_WHEEL_DIAMETER_MM,
                        help="Encoder wheel diameter the firmware was built with (default 82)")
    parser.add_argument("--track-mm", type=float, default=FIRMWARE_TRACK_WIDTH_MM,
                        help="Encoder wheel track width the firmware was built with (default 210)")
    parser.add_argument("--measured-mm", type=float, help="Tape-measured distance for a drive")
    parser.add_argument("--measured-deg", type=float, help="Measured rotation for a turn (+ left)")
    action.add_argument("--drive-ms", type=int, metavar="MS",
                        help=f"Timed drive, no encoders: run both sides forward this long (1..{MAX_TIMED_MS})")
    action.add_argument("--turn-ms", type=int, metavar="MS",
                        help=f"Timed turn in place, no encoders: + left / - right (1..{MAX_TIMED_TURN_MS})")
    parser.add_argument("--no-prompt", action="store_true", help="Do not ask for measurements")
    args = parser.parse_args()
    if args.drive_ms is not None or args.turn_ms is not None:
        return timed(args, parser)

    drive_mm = args.drive or 0
    turn_mrad = round(math.radians(args.turn) * 1000) if args.turn is not None else 0
    if args.drive is not None and not 1 <= drive_mm <= MAX_DRIVE_MM:
        parser.error(f"--drive must be 1..{MAX_DRIVE_MM} mm (firmware limit for one move)")
    if args.turn is not None and not 0 < abs(turn_mrad) <= MAX_TURN_MRAD:
        parser.error(f"--turn must be non-zero and at most {math.degrees(MAX_TURN_MRAD / 1000):.0f} deg")
    cpm = counts_per_metre(args.wheel_mm)

    robot = Robot(args.host)
    mode = robot.mode()
    if mode != "AUTONOMOUS":
        raise SystemExit(f"Robot is in {mode}. Run the controller sender and press Share for AUTONOMOUS first.")
    status = robot.status()
    if status["session"] <= 0 or status["state"] not in ("IDLE", "DONE", "STOPPED"):
        raise SystemExit(f"Robot is not ready for a move (session {status['session']}, state {status['state']}).")
    start = robot.encoders()
    what = f"drive {drive_mm} mm" if drive_mm else f"turn {args.turn:+.1f} deg"
    print(f"Sending {what} (move {status['move'] + 1}); Share on the controller stops it.")
    try:
        state, seconds = robot.move(status["session"], status["move"] + 1, turn_mrad, drive_mm)
    except KeyboardInterrupt:
        robot.stop(status["session"], status["move"] + 2)
        raise SystemExit("Stopped.")
    done = robot.encoders()
    settled = robot.settle()
    r = summarise(start, done, settled, turn_mrad, drive_mm, cpm, args.track_mm)
    print(f"\nResult: {state} after {seconds:.2f} s")
    print(f"  Encoders at stop:  left {r['left_mm_at_done']:+7.1f} mm  right {r['right_mm_at_done']:+7.1f} mm")
    print(f"  After coasting:    left {r['left_mm']:+7.1f} mm  right {r['right_mm']:+7.1f} mm  "
          f"(coast {r['coast_left_mm']:+.1f} / {r['coast_right_mm']:+.1f} mm)")
    if state != "DONE":
        print("  The move did not complete. FAULT means an encoder dropped out, a wheel stalled for 0.6 s,"
              " a wheel ran backwards, or the move took over 3 s.")
    if drive_mm:
        print(f"  Requested {drive_mm} mm, encoders say {r['average_mm']:.1f} mm on average; "
              f"left-right {r['left_minus_right_mm']:+.1f} mm (about {r['veer_deg']:+.1f} deg of heading change)")
        measured = args.measured_mm
        if measured is None and not args.no_prompt:
            measured = ask_number("  Tape-measured distance in mm (Enter to skip): ")
        if measured:
            new_cpm = corrected_counts_per_metre(cpm, r["average_mm"], measured)
            print(f"  Firmware uses {cpm} counts/m; this run says {new_cpm:.0f} counts/m "
                  f"(encoder wheel about {1000 * AS5600_COUNTS_PER_REV / (math.pi * new_cpm):.1f} mm diameter).")
    else:
        print(f"  Requested {r['requested_deg']:+.1f} deg, encoder arcs imply {r['encoder_deg']:+.1f} deg "
              f"with a {args.track_mm:.0f} mm track")
        measured = args.measured_deg
        if measured is None and not args.no_prompt:
            measured = ask_number("  Measured rotation in degrees, + left (Enter to skip): ")
        if measured:
            print(f"  Effective track width for turns: {effective_track_mm(args.track_mm, r['encoder_deg'], measured):.0f} mm "
                  f"(firmware uses {args.track_mm:.0f} mm)")


def timed(args, parser):
    """Timed move (what --actuate uses): measure the result to get ms per metre or per radian."""
    drive_ms = args.drive_ms or 0
    turn_ms = args.turn_ms or 0
    if (not (drive_ms or turn_ms) or (drive_ms and not 0 < drive_ms <= MAX_TIMED_MS)
            or (turn_ms and not 0 < abs(turn_ms) <= MAX_TIMED_TURN_MS)):
        parser.error(f"Timed drives must be 1..{MAX_TIMED_MS} ms and turns 1..{MAX_TIMED_TURN_MS} ms "
                     "(negative turns go right)")
    robot = Robot(args.host)
    mode = robot.mode()
    if mode != "AUTONOMOUS":
        raise SystemExit(f"Robot is in {mode}. Run the controller sender and press Share for AUTONOMOUS first.")
    status = robot.status()
    if status["session"] <= 0 or status["state"] not in ("IDLE", "DONE", "STOPPED"):
        raise SystemExit(f"Robot is not ready for a move (session {status['session']}, state {status['state']}).")
    what = f"drive for {drive_ms} ms" if drive_ms else f"turn {'left' if turn_ms > 0 else 'right'} for {abs(turn_ms)} ms"
    print(f"Sending timed {what} (move {status['move'] + 1}); Share on the controller stops it.")
    try:
        state, seconds = robot.move(status["session"], status["move"] + 1, turn_ms, drive_ms, tag="CV")
    except KeyboardInterrupt:
        robot.stop(status["session"], status["move"] + 2)
        raise SystemExit("Stopped.")
    print(f"\nResult: {state} after {seconds:.2f} s")
    if args.no_prompt:
        return
    if drive_ms:
        measured = args.measured_mm or ask_number("  Tape-measured distance in mm (Enter to skip): ")
        if measured:
            scale = timed_scale(drive_ms, measured / 1000)
            print(f"  DRIVE_MS_PER_M = {scale:.0f}  ({measured / drive_ms * 1000:.0f} mm/s)")
    else:
        measured = args.measured_deg or ask_number("  Measured rotation in degrees, size only (Enter to skip): ")
        if measured:
            scale = timed_scale(abs(turn_ms), math.radians(abs(measured)))
            print(f"  TURN_MS_PER_RAD = {scale:.0f}  ({abs(measured) / abs(turn_ms) * 1000:.0f} deg/s)")


if __name__ == "__main__":
    main()
