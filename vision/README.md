# Robot vision

Laptop-side camera processing and path estimation for PEO CV. 99% vibecoded

## Connect to the robot

The robot has two ESP32s (see [firmware/README.md](../firmware/README.md)): the camera board at
`192.168.4.1` hosts **PEO-Camera** and the video stream, and the motor board at `192.168.4.2`
takes commands and reports the drive mode and encoders. Vision reads video from `--stream` and
sends commands, polls `/mode` and records encoders at `--drive-host` (default `192.168.4.2`).

1. Power the camera board, then the motor board.
2. Connect the laptop to **PEO-Camera**, password **peocamera123**.
3. Close any browser tab viewing the camera stream.
4. Run from the repository root:

```powershell
.\vision\.venv\Scripts\python.exe vision/run.py --stream http://192.168.4.1/stream --preview
```

For semantic detection and depth with cached models:

```powershell
.\vision\.venv\Scripts\python.exe vision/run.py --stream http://192.168.4.1/stream --method semantic --model b0 --depth --offline --preview
```

Press **Q** to exit. Results save under `vision/outputs`.

## Follow the corridor between two blue tape strips

Tape mode treats the two blue strips as the left and right course boundaries. The desired route is midway between their **inside edges**. The course diagram gives a nominal 90 cm track width. Camera calibration supplies the pixel-to-ground mapping. Tape mode bases each proposal on the visible local lane, including at bends and beside a neighbouring lane.

The debug view shows the prepared camera image, the annotated corridor, and the cleaned mask. Green highlights the two selected strips. Short cross-lines show how the inside edges are paired, yellow traces their midpoints, and magenta marks the target. The footer shows the proposed command and the robot's turning reference. An image-only `FORWARD` hint describes the visible corridor and carries no motor command. Tape mode defaults to dry-run.

Run these PowerShell commands from the repository root to open the file picker in `vision/footage`. Choose a recording to start the preview. Each run gets a fresh output directory.

```powershell
$out = "vision/outputs/tape-$(Get-Date -Format yyyyMMdd-HHmmss-fff)"
.\vision\.venv\Scripts\python.exe vision/run.py --method tape --preview --debug --output-dir $out
```

For the ESP32, connect as described above and run

```powershell
.\vision\.venv\Scripts\python.exe vision/run.py --stream http://192.168.4.1/stream --method tape --preview --debug
```

Omit `--preview` for headless processing. Q or Esc ends preview, and Space pauses recorded footage. Live tape preview continues consuming the newest frame. Without a matching calibration, the overlay shows **CALIBRATION REQUIRED**. A reliable pair still has an image target one third of the way along the sampled corridor. All proposals in this state have an empty action list.

Add `--record-raw` to a live tape run to also save the unprocessed camera frames as `vision/footage/esp32_<time>_raw.avi` (change the folder with `--record-dir`). Replay it later with `vision/run.py vision/footage/<file>_raw.avi --method tape --calibration vision/camera_calibration.json --preview --debug` to see exactly what tape mode decided at each frame. Recordings are not committed.

### Black box for autonomous runs

Every live tape run with `--actuate-encoders` or `--actuate` records a black box in `vision/outputs/blackbox/esp32_<time>_blackbox.jsonl`. Add `--blackbox` to record one during a dry run too. On one shared clock it logs what vision decided each frame (reason, turn, drive, armed), every packet sent to the ESP32 and every reply (move number, requested turn/drive, RUNNING/DONE/STOPPED/FAULT), and both encoder counts from the motor board's `http://192.168.4.2:81/encoders` 20 times a second. The run's detections log names its black box file.

Turn a recording into a report (written next to it as `.html`; with no file it uses the newest):

```powershell
.\vision\.venv\Scripts\python.exe vision\blackbox_view.py
.\vision\.venv\Scripts\python.exe vision\blackbox_view.py vision\outputs\blackbox\esp32_..._blackbox.jsonl --counts-per-metre 15900 --track-mm 210
```

The report has a row per move: what was requested, the result, how long it took, each wheel's measured travel, the measured distance or encoder-implied turn and its error, how far the robot coasted after the board said it was done, veer on drives, and the camera frame and reason that triggered it. A timeline plots both wheels with each move shaded; hover a band for details. Warnings at the top flag an unreachable encoder page or sensors that were not ready. Travel is counted until the robot settles (up to 1 s) or the next move starts; tape mode starts the next move as soon as the board is done and a fresh frame arrives, so some coasting can overlap the next move. Pass the counts per metre and track width that match the flashed firmware.

### Top-down planner for corners (`--tape-planner ground`)

The default image planner needs both strips to reach the bottom of the picture, so it loses the lane near corners, where the low camera often sees one side line, the line crossing in front, or only the bend. `--tape-planner ground` uses the camera calibration to project the tape onto the floor, finds straight tape segments in metres and uses the course layout (90 cm lane, square 90° corners):

* **follow**: aim at the lane centre 0.8 m ahead. With one side line visible, the centre is 45 cm in from it.
* **approach**: a line crossing the lane ahead is a corner. The open side is where a side line stops short or the next corner's line starts; the side whose line runs into the crossing is closed. Evidence is accumulated over frames. The robot drives to the pivot, half a lane before the crossing line.
* **turn**: at the pivot it turns in place, up to `--max-turn-deg` per move, until the new lane is straight ahead, then follows again. If the direction is unclear near the pivot it stops (`corner_direction_unknown`).

With `--debug`, the right panel is the top-down map: green lines along the lane, magenta crossing lines, the yellow lane centre, an orange pivot marker and the planned move. Calibration is required.

```powershell
.\vision\.venv\Scripts\python.exe vision\run.py --stream http://192.168.4.1/stream --method tape --tape-planner ground --calibration vision\camera_calibration.json --preview --debug
```

### Continuous steering (`--servo`)

`--servo` replaces the discrete Turn/Drive moves with side speeds recalculated every frame (`servo.py`). Each frame sends `VEL,<seq>,<session>,<left>,<right>` (signed PWM, positive forward) to the motor board, which needs the VEL firmware. The board stops by itself if no valid VEL arrives for 250 ms. Current wheel commands are refreshed every frame; UDP send errors are surfaced and stop the vision run rather than being silently ignored. It needs `--tape-planner ground`, `--stream` and `--calibration`, and it cannot be combined with `--actuate` or `--actuate-encoders`. Arming works as above: press **A** to arm and **S** to disarm, and also press **Share** to put the board in autonomous mode. The footer shows the commanded `L`/`R` PWM and the board state. The log and black box record both on every frame.

```powershell
.\vision\.venv\Scripts\python.exe vision\run.py --stream http://192.168.4.1/stream --method tape --tape-planner ground `
  --calibration vision\camera_calibration.json --servo --preview --debug
```

* **Follow / approach**: Stanley steering. The steering angle is `k_heading * heading + atan(k_offset * e / (v + 0.1))`, where `e` is the lane centre's offset at the robot's front. The cross-track part is capped at 20°. The steering angle sets a curvature, and the curvature sets the left/right split. The inner side never drops below `--servo-min-pwm`. Above 25° the robot turns in place until it is back under 12°. Speed drops from `--servo-cruise-pwm` to the minimum over the last 0.4 m before the pivot. The robot stops 4 cm plus one latency of travel before the pivot.
* **Obstacle avoidance**: with `--obstacles`, continuous servo mode shifts to a clear side, holds a parallel heading until the obstacle clears the robot's configured rear reach, then replays the shift's recorded wheel commands in reverse order with left/right swapped. This mirrors steering and timing to return to the original lane-relative offset before line following resumes. The maneuver state, command index, wheel speeds, and duration are logged.
* **Corner / U-turn** (a U-turn is two corners): the robot turns in place at `--servo-turn-pwm` toward the open side. It follows the new lane's heading from frame to frame and stops `rate x latency + 3°` early, about 9°. Driving and steering then remove what is left. If no tape is in view, it keeps turning by dead reckoning for up to 2.5 s. Any single turn is limited to 4 s.
* **Stops**: lost tape, an obstacle, a camera block, a stale frame (over 250 ms), a calibration mismatch, a mirror-replay timing gap, disarming or any planner stop sends zeros at once. Increases in speed are rate-limited to 600 PWM/s.

Tuning, on the floor, with the black box running:
1. Find the minimum PWM that still moves the robot with both sides equal. Set `--servo-min-pwm` a little above it.
2. If the robot weaves on straights, lower `--servo-k-heading`. If it is slow to correct a heading error, raise it.
3. If the robot drifts off the centre line, raise `--servo-k-offset`. If it snakes around the centre line, lower it.
4. Corners are timed quarter turns: at the pivot the robot turns in place for 90 degrees at the measured rate for that direction, then lane following lines up the rest from the camera. If left corners end well short of the new lane, lower `--servo-left-turn-dps` (the turn runs longer); if they overshoot, raise it. The same applies to right corners with `--servo-right-turn-dps`. The defaults, 33 and 17 deg/s, were measured on the course; right turns are slower on this robot.
More constants (slow zone, timeouts, ramp, skid-steer track) are in `ServoSettings` in `servo.py`.

### Obstacles (`--obstacles`)

Add `--obstacles` to the ground planner to detect obstacles with the camera and drive round them. Nothing is assumed about what they look like:

* **Color-agnostic**: the floor's appearance is learned from clear floor (brightness is compared within each image row, so glare and light falloff do not count). A patch that differs counts when it rises from the ground plane. Blue pixels are excluded only where calibrated, narrow, continuous tape strips are expected, so compact blue objects between the lines remain obstacle candidates; flat marks and shadows are rejected.
* **Where it is**: each object's floor-contact bottom-centre and lateral edges are projected with the camera calibration into millimetres. Objects are only considered for avoidance when their footprint overlaps the 325 mm robot-width forward corridor (162.5 mm half-width plus `--obstacle-clearance-margin-mm`) and lies within the lookahead.
* **Memory**: the robot's own motion is measured from the floor texture (visual odometry, about 1 % error in tests), so obstacles are remembered after they leave the narrow view, for example while passing them. Out of view they fade after about 7 s.
* **Inside the course only**: anything seen through a tape line (walls, chairs, posts beyond the tape) does not cause a detour, but drive and turn checks still keep the robot off it.
* **Detour**: the robot body is 32.5 cm wide with its front 24 cm ahead of the middle-wheel axle; 6 cm of clearance (`--obstacle-clearance-cm`) is added when selecting a path. The planner chooses the side with room, staying inside the tape when possible (up to 8 cm over is allowed), and retains the chosen side until the obstacle is behind the configured rear reach (`--obstacle-rear-reach-cm`). `--obstacle-clearance-margin-mm` optionally expands the corridor trigger beyond the 162.5 mm half-width. Every drive is shortened to stop short of an obstacle (`obstacle_ahead`), a turn in place needs room for the front corners (`obstacle_too_close_to_turn`), and a lane with no gap stops the robot (`obstacle_blocked`).

`--obstacle-parallax` also flags things that do not move like the floor when the robot moves, which catches floor-coloured objects; it is off by default until it has been checked on real footage.

With `--debug`, obstacle contacts are red dots on the camera view; on the top-down map remembered obstacles are red, this frame's contacts yellow, the detour line orange and the robot outline grey. The log and black box record the obstacle status, nearest obstacle, detour offset and measured motion per frame.

```powershell
.\vision\.venv\Scripts\python.exe vision\run.py --stream http://192.168.4.1/stream --method tape --tape-planner ground --calibration vision\camera_calibration.json --obstacles --preview --debug
```

Limits: tested on rendered scenes and on the four tape recordings (no obstacles, 1.8 % of frames flagged, all real objects at the far end of the lane). Not yet tested on real obstacles. Low objects (a few cm) and thin chair legs may be missed; floor-coloured objects need `--obstacle-parallax`. The rear of the robot is not measured, so reversing is never planned. Processing is about 55 ms per frame.

### Tune detection on recordings

1. Record the actual tape, floor, shadows and lighting with the intended camera settings. Start with `--tape-hsv-low 88 38 40 --tape-hsv-high 140 255 255`. OpenCV hue spans 0–179 and saturation/value span 0–255. The lower saturation and value limits help retain washed-out blue tape under glare; adjust hue and lower limits while watching which background pixels enter the mask.
2. Set `--roi-top .35` at the top of the usable floor and `--tape-near-y .80` near the robot. Both are fractions of full prepared image height, measured down from the top. The two grey lines mark these settings. A 3×3 opening removes specks. A second pass retains thin, faint horizontal tape connected to a selected strip's far tip. `--tape-gap-px 4` closes short aligned breaks and enables the scaled horizontal closing at far tips. Use 0 to disable gap closing or an even value up to 8.
3. At a near-field row the detector chooses the closest qualifying strip on either side of the image centre. This assumes a forward-facing camera aligned with the robot. A neighbouring lane outside that pair is ignored. Tune `--min-area .003` (fraction of ROI area), `--tape-min-extent .15` (fraction of ROI height), and `--tape-max-width .20` (maximum near-field strip width as a fraction of image width). Set `--tape-min-lane-width .08` to the smallest usable gap between inside edges, also as a fraction of image width.
4. From the near-field pair, the detector samples across the lane and rotates the sampling direction as the boundaries turn. When both strips form elbows in the same direction, it follows the visible arms around the corner and shows the first target on the approach. A short pair can also start above the near-field line if a strip visibly exits the side of the frame. It still needs both edges over a continuous overlapping segment. With one clearly observed outside elbow that turns across the image centre, the preview shows a turn in place. Joined strips, detected forks and insufficient evidence produce STOP.
5. When only one strip is visible, the preview records which side it is on. With valid calibration, the first such frame proposes a 0.10 m straight probe; if the same boundary is still missing on the next frame, it proposes a 15° in-place turn toward that missing side. Tracking both strips resets recovery. Invalid calibration or no visible strip remains STOP.
6. Inspect the JSONL evidence. Extent is the fraction of ROI height covered by the traced centreline. Continuity is the fraction of sampled crossings with original blue pixels at both ends. Near support is the fraction of near-field rows showing both strips. Tracking requires at least 85% continuity and 15% near support. Their product with extent is a heuristic quality score. Single-line recovery carries state across frames; other detections remain frame-specific.

### Live HSV tuner and synthetic benchmark

`tape_tune.py` shows the camera, the detected corridor and the mask side by side with sliders for the HSV range, `--roi-top` and `--tape-near-y`. Click the tape to centre the hue range on it. It never sends motion. Q prints the matching flags.

```powershell
.\vision\.venv\Scripts\python.exe vision/tape_tune.py --stream http://192.168.4.1/stream
```

`tape_benchmark.py` renders the course's 90 cm corridor (48 mm tape, straights and square 90° corners) through the camera calibration, adds noise, shadows, glare, colour cast and JPEG, and reports how often the pair is tracked, how often a move is proposed, whether each move ends safely inside the lane and the centreline error in millimetres. Use it to compare a change before and after. It is synthetic and does not model lens distortion; confirm on real footage.

```powershell
.\vision\.venv\Scripts\python.exe vision/tape_benchmark.py --calibration-margin 1
```

Before thresholding, a median filter (`TapeSettings.denoise`, 7 px at 640 wide) removes JPEG/sensor speckle that otherwise roughens the strip edges into false forks. Faint far-tape recovery still uses unfiltered pixels.

### Calibrate the mounted camera

**Guided helper:** put four crosses on the floor, measure each from the turn centre, then run the command below. Click the crosses in the order shown (far left, far right, near right, near left), type the measurements, and it validates and saves `camera_calibration.json` (the old file is kept as a `.bak`). It then shows a 10 cm floor grid and the floor position under the mouse so you can check against a tape measure. Add `--verify` to check an existing file. It never sends motion.

```powershell
.\vision\.venv\Scripts\python.exe vision/calibrate.py --stream http://192.168.4.1/stream
```

The manual steps below explain what the helper fills in.

Start with [`camera_calibration.json`](camera_calibration.json). It is prefilled for the ESP32's VGA stream at 640 × 480 with `--rotate 0` and the default `--max-width 960`. If you change those settings, copy the `[width, height]` pairs from `source_size` and `processed_size` in a tape run's frame record, and set `rotate` to match the run.

1. Lock the camera mount. Put four marks on a level floor, around the patch where both tape edges should be tracked. **Put the marks on or just outside the two tape strips** (about ±0.47 m left/right on the 90 cm course) at a near and a far distance. Planning only uses cross-sections where *both* inside edges lie in this patch, so a patch narrower than the lane never produces a move. `--calibration-margin .5` trusts the fitted projection 50% beyond the measured patch as a stop-gap; check projected points against a tape measure first. For each list, fill the rows in this order: far left, far right, near right, near left as seen by the robot.
2. In `valid_image_quad_px`, enter each mark's `[x, y]` pixel in the prepared camera frame. The top-left pixel is `[0, 0]`. At the default VGA resolution, the left panel of the saved `--debug` video frame shows the prepared image at its original pixel scale.
3. In `ground_quad_left_forward_m`, enter the corresponding `[left_m, forward_m]` (left first; the loader rejects a file whose far rows are not further forward or whose left rows are not more positive, which catches swapped values) from the point on the floor under the robot's turn centre. Left is positive, right is negative, and forward is positive. Leave `camera_offset_left_forward_m` at `[0, 0]` when using this origin.
4. Run tape mode with `--calibration vision/camera_calibration.json` in dry-run. The runner fits the projection from the four pairs. Check the projected position against a separately measured point before using it to drive.

Existing version 1 files can also supply a fitted matrix in `image_to_ground_m`. **The following JSON is synthetic replay/test geometry only. Hardware requires its own measurements.**

```json
{
  "description": "Synthetic 160 x 120 replay example only",
  "version": 1,
  "source_size": [160, 120],
  "processed_size": [160, 120],
  "rotate": 0,
  "valid_image_quad_px": [[0, 42], [159, 42], [159, 119], [0, 119]],
  "image_to_ground_m": [[-0.005, 0, 0.4], [0, -0.005, 0.595], [0, 0, 1]],
  "camera_offset_left_forward_m": [0, 0.05]
}
```

- Lock the camera mount and use a level floor. Tape mode reads the decoder image with automatic orientation disabled, applies the explicit clockwise `--rotate`, then resizes to `--max-width` (default 960) with even dimensions. Read the actual `[width, height]` pairs from a frame record. The homography uses **prepared** pixel coordinates with origin at the top left. The floor ROI masks rows in this coordinate system. The preparation pipeline uses the full image without cropping.
- Measure at least four non-collinear floor points spanning the intended planning area. Record their corresponding pixels in the prepared camera image and their ground positions in metres. Use the camera's floor projection as ground origin, with axes parallel to the robot's left and forward directions. Fit the 3×3 image-to-ground homography (for example with `cv2.findHomography`). Dividing its first two output coordinates by the third gives `[left_m, forward_m]`. Measure the camera floor origin relative to the robot's turn centre and enter that left/forward offset. The planner adds it once. If the measured ground points already use the turn centre as origin, set the offset to `[0, 0]`.
- Store four measured boundary pixels in perimeter order as `valid_image_quad_px`. Use a convex patch where independent measured check points confirm acceptable error, including near its edges. Validate lens distortion, mount angle, actual field of view and ground planarity. A changed mount, zoom, external crop or different camera can have identical pixel dimensions and needs a new calibration. The loader checks dimensions, rotation, finite values, matrix conditioning, polygon bounds and the projection horizon. Invalid or incompatible configurations keep the preview in image space.

### Read a movement proposal

For each cross-section, both inside edges must lie in the measured patch. The planner projects the two edges into metres and averages their ground positions. Starting at the first supported midpoint, the planner walks up to `--lookahead-m .20` along the ground route. It stops at the first exit, visible endpoint or intersection with the `--max-step-m` radius. The default radius is 0.65 m in dry run and 0.30 m with actuation. The ESP32 accepts encoder drive commands up to 300 mm. When there is enough measured approach left for a separate step, the first target stays on that approach. A fresh frame can choose a turning target once the bend is closer. Targets must lie ahead of the turn centre. The camera cannot see the floor just in front of the robot, so the first measured midpoint is often further than one move. When it is beyond `--max-step-m` but within `--max-reach-m` (default 1.5 m), the planner keeps the aim direction toward the lookahead point and shortens the drive to `--max-step-m`; the next frame re-plans from closer in. Before planning, the ground centreline is smoothed with a `--smooth-window 5` moving average (separately on each side of a detected corner, and only for densely sampled traces) to remove pixel quantisation jitter. A first point beyond `--max-reach-m`, a turn over `--max-turn-deg 40`, or a drive under `--min-step-m .03` yields STOP.

For target `[left, forward]`, the ordered actions are **TURN** by `atan2(left, forward)` radians (positive left), then **DRIVE** by `hypot(left, forward)` metres. The drive uses the straight line from the robot to the target. Inside `--steering-deadband-deg 2` the proposed turn is zero, accepting a small lateral error. Validate these starting distances and angles against the camera visibility and how far the robot actually moves. A straight drive that crosses either measured tape edge produces STOP. Obstacle and chassis clearance still require separate checks.

For a single outside elbow, the incoming tape can enter through the side of the frame just above the near-field line. A clearly measured outgoing arm gives a turn in place up to `--max-turn-deg`. When the measured arm is short, a single continuous strip entering from the side and sloping inward can still support an estimated pivot away from that side. The pivot is limited to 12° or `--max-turn-deg`, whichever is smaller. It requires a matching camera calibration and carries zero forward distance. After either pivot, live control waits for a fresh frame before planning again.

The MP4 and `*_detections.jsonl` are written together. To inspect the first few proposals from the replay above, run

```powershell
Get-Content (Get-ChildItem $out -Filter '*_detections.jsonl').FullName |
  ForEach-Object { $_ | ConvertFrom-Json } |
  Where-Object type -eq 'frame' | Select-Object -First 5 -ExpandProperty proposal |
  ConvertTo-Json -Depth 6
```

Frame records include the paired inside-edge samples (`left_edge_px` and `right_edge_px`), image-space centreline, image target, evidence, processing time and receipt age. Each proposal carries a run-scoped ID, frame ID, local monotonic receipt/expiry times, calibration and detection status, metric target when available, and ordered actions or a STOP reason. Replay frames use a run-local index and the decoder's media time. Live frames use the receiver sequence and can skip IDs as newer images arrive. HTTP MJPEG provides no verified camera exposure time. The age limit (`--max-frame-age-ms`, default 2000) starts at laptop decode, so camera and network buffering before receipt are unmeasured.

In **DRY RUN / NOT SENT**, the mock sink replaces its single slot on each publication, rejects expired movements and receives a final STOP on input end, failure or shutdown. A replay decoder can report the same read failure for EOF and truncated input. JSONL is a history of proposals.

The live overlay and frame records show the ESP32's latest reported drive mode. The preview polls `/mode` on the motor board (`--drive-host`, port 81) on a background thread. Missing or stale status shows **UNKNOWN**. The mode reflects the board at status read time. Replay has no live board mode.

### Drive from live tape

1. Flash the updated firmware. Connect to **PEO-Camera** and run `python firmware/host/ps4_drive.py` in its own terminal on the same laptop as vision. Centre both sticks to establish the controller session.
2. Verify the mounted camera calibration in dry-run. Set and calibrate the encoder pins and wheel geometry in the firmware. Use the rotation and resolution from the camera calibration. [AS5600 setup](../firmware/README.md#as5600-wheel-encoders)
3. Run live tape tracking with encoder feedback from the repository root.

```powershell
.\vision\.venv\Scripts\python.exe vision/run.py --stream http://192.168.4.1/stream `
  --method tape --calibration vision/camera_calibration.json --preview --actuate-encoders
```

4. The preview starts disarmed. Press **A** in the preview to arm CV and **Share** on the controller to enter autonomous. Both are required for CV motion. Press **S** to stop and disarm CV while keeping the preview open, **Q** or **Esc** to stop and quit, or **Share** to stop CV motion and return to manual. Headless actuation uses the controller mode as its enable. A lost tape pair, incompatible camera calibration, or stale frame causes a stop. Live actuation limits frame age to 250 ms from laptop decode. The board stops if vision stalls while the PS4 remains connected. The JSONL `esp32_control` record includes the requested move and the board's state. [Firmware controls and protocol](../firmware/README.md#cv-movement-protocol)

For timed trials, supply the measured duration in milliseconds per radian of turn and milliseconds per metre forward. Measure short trial moves at the firmware's drive setting on the intended floor to refine the scales. The log records requested phase durations. Timing varies with the load, battery and floor.

```powershell
$turnMsPerRad = [double](Read-Host 'Turn milliseconds per radian')
$driveMsPerMetre = [double](Read-Host 'Forward milliseconds per metre')
.\vision\.venv\Scripts\python.exe vision/run.py --stream http://192.168.4.1/stream `
  --method tape --calibration vision/camera_calibration.json --preview --actuate $turnMsPerRad $driveMsPerMetre
```
