"""Tape replay/live loop. The sink sees terminal STOP before resources close."""

from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np
from drawing import draw_drive_mode

from live_capture import LiveCapture
from tape import detect_tape
from tape_geometry import Calibration
from tape_proposal import MockProposalSink, Proposal, SingleLineRecovery, propose
from tape_view import render_tape
from blackbox import action_summary
from tape_ground import GroundPlanner, render_birdseye, to_proposal, to_tape_route
from video_io import PREVIEW_TITLE, open_preview, output_paths, prepare, preview_key, start_capture


def write_record(log, **record):
    log.write(json.dumps(record, allow_nan=False) + "\n")
    log.flush()


def obstacle_summary(route, points=False):
    """Obstacle fields for the log and black box; empty when obstacle detection is off."""
    if route is None or route.obstacles is None:
        return {}
    view = route.obstacles
    nearest = None
    if len(view.points):
        i = int(view.points[:, 1].argmin())
        nearest = [round(float(v), 3) for v in view.points[i]]
    summary = dict(obstacle_status=route.obstacle_status, obstacle_cells=len(view.points),
                   obstacle_nearest_m=nearest, detour_m=None if route.detour is None else round(route.detour, 3),
                   avoidance_state=route.avoidance_state,
                   avoidance_initial_offset_m=route.avoidance_initial_offset,
                   avoidance_target_m=route.avoidance_target, avoidance_side=route.avoidance_side,
                   obstacle_footprints_mm=[
                       dict(x=round(item.x_obs_mm, 1), z=round(item.z_obs_mm, 1),
                            width=round(item.width_mm, 1), height=round(item.height_mm, 1))
                       for item in view.footprints],
                   odometry=view.odometry,
                   moved_m=None if view.moved is None else [round(v, 4) for v in view.moved])
    if points:
        summary["obstacle_points_m"] = np.round(view.points, 3).tolist()
    return summary


SERVO_MAX_AGE_S = .25  # the motor board's own vision timeout


def servo_command(controller, route, candidate, armed, now):
    """This frame's side PWMs; zero unless armed, calibrated, fresh and planned."""
    if not armed:
        return controller.stop("actuation_disarmed", now, keep_state=False)
    if candidate.calibration != "valid":
        return controller.stop("calibration_" + candidate.calibration, now)
    if (route is None or not candidate.fresh_at(now) or candidate.reason == "stale_frame"
            or now - candidate.received_monotonic_s >= SERVO_MAX_AGE_S):
        return controller.stop("stale_frame", now)
    return controller.update(route, now)


def servo_text(command, sink):
    if command is None:
        return None
    text = f"SERVO {command.phase.upper()}: L {command.left:+d}  R {command.right:+d}   ({command.reason})"
    status = getattr(sink, "status", None)
    if isinstance(status, dict) and "left_pwm" in status:
        text += f"   |   board {status['state']}"
    return text


def run_tape(args, source, sink=None):
    run_id = uuid4().hex
    live = bool(args.stream)
    servo = bool(getattr(args, "servo", False))
    actuate = sink is None and (args.actuate is not None or args.actuate_encoders or servo)
    armed = actuate and not args.preview
    cal = None
    calibration = "required"
    detail = None
    reason = "processing_failure"
    log = None
    count = 0
    recovery = SingleLineRecovery()
    obstacle_settings = getattr(args, "obstacle_settings", None)
    ground = GroundPlanner(obstacles=obstacle_settings, mirrored_return=servo) \
        if args.tape_planner == "ground" else None
    controller = None
    if servo:
        from servo import ServoController, ServoSettings
        controller = ServoController(getattr(args, "servo_settings", None) or ServoSettings())
    command = None
    raw_writer = raw_path = None
    recorded = 0
    with ExitStack() as resources:
        blackbox = None
        if live and (actuate or args.blackbox):
            from blackbox import BlackBox
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            blackbox = BlackBox(args.output_dir / "blackbox" / f"esp32_{stamp}_blackbox.jsonl",
                                args.drive_host)
            # Registered first so it closes last, after the final STOP is sent and logged.
            resources.callback(blackbox.close)
            blackbox.record("note", event="start", actuation=actuate, encoders=bool(args.actuate_encoders),
                            planner=args.tape_planner, step_limits=asdict(args.step_limits), servo=servo,
                            servo_settings=asdict(controller.cfg) if controller else None)
            print(f"Black box: {blackbox.path}")
        if actuate and servo:
            from esp32_drive import Esp32VelocitySink
            sink = Esp32VelocitySink(args.drive_host, recorder=blackbox.record if blackbox else None)
            resources.callback(sink.close)
        elif actuate:
            from esp32_drive import Esp32DriveSink
            sink = Esp32DriveSink(args.drive_host, *(args.actuate or ()),
                                  recorder=blackbox.record if blackbox else None)
            resources.callback(sink.close)
        elif sink is None:
            sink = MockProposalSink()
        try:
            if args.calibration:
                try:
                    cal = Calibration.load(args.calibration).expanded(args.calibration_margin)
                    calibration = "loaded"
                except ValueError as exc:
                    calibration, detail = "invalid", str(exc)
                    print(detail)
            name = Path("esp32_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")) if live else source
            video_path, log_path = output_paths(name, args.output_dir)
            log = resources.enter_context(log_path.open("x", encoding="utf-8"))
            write_record(log, type="run", run_id=run_id, input=str(source), method="tape",
                         tape_layout="two_boundaries",
                         input_mode="live" if live else "replay", frame_age_reference="laptop_decode",
                         actuation_enabled=actuate, motor_timing_scales=args.actuate if actuate else None,
                         encoder_actuation=actuate and args.actuate_encoders,
                         motion_authorized=armed, tape_settings=asdict(args.tape_settings),
                         step_limits=asdict(args.step_limits), max_frame_age_ms=args.max_frame_age_ms,
                         calibration_file=str(args.calibration) if args.calibration else None,
                         calibration_margin=args.calibration_margin,
                         expected_geometry=dict(source_size=cal.source_size, processed_size=cal.processed_size,
                                                rotate=cal.rotate) if cal else None,
                         calibration_error=detail, rotate=args.rotate, max_width=args.max_width,
                         debug=args.debug, start_seconds=args.start_seconds,
                         tape_planner=args.tape_planner, drive_host=args.drive_host if live else None,
                         servo_settings=asdict(controller.cfg) if controller else None,
                         obstacle_settings=asdict(obstacle_settings) if obstacle_settings else None,
                         blackbox_file=str(blackbox.path) if blackbox else None)
            reason = "source_failure"
            capture = (LiveCapture(source, args.stream_timeout_ms, args.max_frame_age_ms, args.drive_host)
                       if live else cv2.VideoCapture(str(source)))
            resources.callback(capture.release)
            fps, raw = start_capture(capture, args.start_seconds, live=live, auto_orientation=False)
            writer = None
            if args.record_raw:
                # Unprocessed camera frames (before rotate/resize), so the file
                # replays through tape mode exactly like the live stream.
                args.record_dir.mkdir(parents=True, exist_ok=True)
                raw_path = args.record_dir / f"{name.stem}_raw.avi"
                if raw_path.exists():
                    raise ValueError(f"Raw recording already exists: {raw_path}")
                raw_size = raw.shape[1::-1]
                raw_writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"),
                                             fps, raw_size)
                resources.callback(raw_writer.release)
                if not raw_writer.isOpened():
                    raise ValueError("Cannot create raw recording")
                write_record(log, type="raw_recording", path=str(raw_path), nominal_fps=fps)
                print(f"Recording raw camera frames to {raw_path}")
            while True:
                if raw_writer is not None:
                    if raw.shape[1::-1] != raw_size:
                        raise ValueError("Camera image size changed during raw recording")
                    raw_writer.write(raw)
                    recorded += 1
                received = capture.received_at if live else time.monotonic()
                frame_id = capture.frame_id if live else count
                reason = "processing_failure"
                started = time.perf_counter()
                frame = prepare(raw, args)
                source_size = raw.shape[1::-1]
                size = frame.shape[1::-1]
                if cal is not None:
                    calibration = "valid" if cal.matches(source_size, size, args.rotate) else "incompatible"
                base = Proposal(f"{run_id}:{frame_id}", frame_id, received,
                                received + args.max_frame_age_ms / 1000, calibration)
                route = ground_route = None
                if base.fresh_at(time.monotonic()) and ground is not None:
                    ground_route = ground.update(frame, cal if calibration == "valid" else None,
                                                 args.tape_settings, args.step_limits)
                    candidate = to_proposal(base, ground_route, ground._projector)
                    route = to_tape_route(ground_route, ground._projector)
                elif base.fresh_at(time.monotonic()):
                    route = detect_tape(frame, args.tape_settings)
                    candidate = propose(base, route, cal, args.step_limits)
                    candidate = recovery.apply(candidate, route)
                else:
                    candidate = base.stop("stale_frame")
                side_panel = None
                if args.debug and ground_route is not None and ground._projector is not None:
                    body = (obstacle_settings.robot_half_width_m, obstacle_settings.front_reach_m) \
                        if obstacle_settings else None
                    side_panel = render_birdseye(ground_route, ground._projector, args.step_limits, body)
                seen = ground_route.obstacles if ground_route is not None else None
                obstacle_px = seen.contact_px if seen is not None else None
                now = time.monotonic()
                processing_ms = (time.perf_counter() - started) * 1000
                if not candidate.fresh_at(now):
                    candidate = candidate.stop("stale_frame")
                if controller is not None:
                    command = servo_command(controller, ground_route, candidate, armed, now)
                    if ground is not None and command.reason in ("mirror_return_complete", "actuation_disarmed"):
                        ground.complete_avoidance_return()
                drive_mode = capture.drive_mode if live else None
                overlay = render_tape(frame, route, candidate, cal, args.tape_settings,
                                      processing_ms, (now-received)*1000, args.debug, armed,
                                      actuate and args.preview, side_panel, obstacle_px,
                                      servo_text(command, sink))
                if writer is None:
                    output_size = overlay.shape[1::-1]
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, output_size)
                    resources.callback(writer.release)
                    if not writer.isOpened():
                        raise ValueError("Cannot create tape preview MP4")
                    if args.preview:
                        resources.callback(cv2.destroyAllWindows)
                        open_preview(*output_size)
                elif overlay.shape[1::-1] != output_size:
                    raise ValueError("Image dimensions changed during recording")
                if live and capture.error:
                    reason = "stale_frame" if "stale" in capture.error.lower() else "source_failure"
                    raise ValueError(capture.error)
                if live:
                    draw_drive_mode(overlay, drive_mode)
                was_armed = armed
                if args.preview:
                    key = preview_key(overlay, fps, live, allow_pause=not live)
                    if key in (ord("q"), ord("Q"), 27):
                        reason = "user_exit"
                        break
                    if actuate:
                        if key in (ord("a"), ord("A")):
                            armed = True
                        elif key in (ord("s"), ord("S")):
                            armed = False
                # Publication checks the clock again after rendering and writer/window setup.
                if controller is not None and actuate:
                    if armed != was_armed:
                        command = servo_command(controller, ground_route, candidate, armed, time.monotonic())
                        if ground is not None and command.reason in ("mirror_return_complete", "actuation_disarmed"):
                            ground.complete_avoidance_return()
                    if actuate and not armed:
                        stopped = sink.publish(candidate.stop("actuation_disarmed"), command)
                        published = candidate.stop("stale_frame") if stopped.reason == "stale_frame" else candidate
                    else:
                        published = sink.publish(candidate, command)
                elif actuate and not armed:
                    stopped = sink.publish(candidate.stop("actuation_disarmed"))
                    published = candidate.stop("stale_frame") if stopped.reason == "stale_frame" else candidate
                else:
                    published = sink.publish(candidate)
                age_ms = (time.monotonic()-received)*1000
                if blackbox is not None:
                    blackbox.record("frame", frame=frame_id, received=round(received, 4), armed=armed,
                                    drive_mode=drive_mode, status=published.status, reason=published.reason,
                                    detection=published.detection, **action_summary(published.actions),
                                    target_m=published.target_left_forward_m,
                                    ground_mode=ground_route.mode if ground_route is not None else None,
                                    **(command.summary() if command is not None else {}),
                                    **obstacle_summary(ground_route))
                stop_changed = not published.actions and published != candidate
                if stop_changed or armed != was_armed:
                    overlay = render_tape(frame, route, published, cal, args.tape_settings,
                                          processing_ms, age_ms, args.debug, armed, actuate and args.preview,
                                          side_panel, obstacle_px, servo_text(command, sink))
                    if live:
                        draw_drive_mode(overlay, drive_mode)
                    if args.preview:
                        cv2.imshow(PREVIEW_TITLE, overlay)
                position = capture.get(cv2.CAP_PROP_POS_MSEC)
                write_record(log, type="frame", frame=frame_id,
                             drive_mode=drive_mode,
                             actuation_armed=armed,
                             esp32_control=sink.status if actuate else None,
                             servo=command.summary() if command is not None else None,
                             source_time_ms=position if math.isfinite(position) else None,
                             source_size=source_size, processed_size=size,
                             frame_age_ms=round(age_ms, 3), processing_ms=round(processing_ms, 3),
                             evidence=asdict(route.evidence) if route else None,
                             centreline_px=route.points if route else (),
                             visible_side=route.visible_side if route else 0,
                             turn_direction=route.turn_direction if route else 0,
                             approach_end=route.approach_end if route else None,
                             turn_arm_px=route.turn_arm if route else (),
                             short_pair=route.short_pair if route else False,
                             left_edge_px=route.left_edge if route else (),
                             right_edge_px=route.right_edge if route else (),
                             image_target_px=route.image_target if route else None,
                             ground=None if ground_route is None else dict(
                                 mode=ground_route.mode, heading_deg=None if ground_route.heading is None
                                 else round(math.degrees(ground_route.heading), 2),
                                 centre_m=ground_route.centre, crossing_ahead_m=ground_route.cross_ahead,
                                 turn_dir=ground_route.turn_dir,
                                 segments_m=[(s.a, s.b) for s in ground_route.segments],
                                 **obstacle_summary(ground_route, points=True)),
                             proposal=asdict(published))
                writer.write(overlay)
                count += 1
                if args.max_frames and count >= args.max_frames:
                    reason = "frame_limit"
                    break
                reason = "source_failure"
                ok, raw = capture.read()
                if not ok:
                    if live:
                        if "stale" in capture.error.lower():
                            reason = "stale_frame"
                        raise ValueError(capture.error)
                    reason = "end_of_input"
                    break
        except KeyboardInterrupt:
            reason = "interrupted"
            raise
        except Exception as exc:
            detail = str(exc)
            raise
        finally:
            stopped = sink.publish(Proposal(f"{run_id}:end", None, None, None, calibration,
                                            reason=reason))
            if log is not None:
                write_record(log, type="end", frames=count, reason=reason, detail=detail,
                             proposal=asdict(stopped))
    mode = "LIVE ACTUATION AVAILABLE" if actuate else "DRY RUN / NOT SENT"
    print(f"Processed {count} tape frames. {mode}\nVideo: {video_path}\nLog: {log_path}")
    if raw_path is not None:
        print(f"Raw recording ({recorded} frames): {raw_path}")
