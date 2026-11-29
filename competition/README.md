# Competition commands

Everything here runs from the `peo` folder in PowerShell. Open it with:

```powershell
cd C:\Users\avih2\Downloads\peo
```

While the laptop is on PEO-Camera there is **no internet**, so this sheet and the scripts are all local.

## Before the run (setup, about 5 minutes)

| Step | Do this |
|---|---|
| 1 | Power the **camera board first**, then the **motor board** (BEC). Wait 10 s. |
| 2 | Join the robot Wi-Fi and check both boards: `powershell -ExecutionPolicy Bypass -File competition\connect.ps1` |
| 3 | Open a **second** PowerShell window, `cd` to `peo`, start the controller: `powershell -ExecutionPolicy Bypass -File competition\controller.ps1` |
| 4 | Check manual driving works. Keep this window open all the time. |
| 5 | If the camera or its mount moved: `powershell -ExecutionPolicy Bypass -File competition\calibrate.ps1` |
| 6 | Optional dry run on the course (shows the plan, never moves): `powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1 -DryRun` |

`connect.ps1` is good when it prints `OK` for the camera stream and motor status. Wi-Fi password, if asked: `peocamera123`.

## Manual run

Window 2 (`controller.ps1`) only. Sticks drive tank-style. The robot must be in MANUAL (Share toggles).

## Autonomous run

1. Robot centred in the lane at the start.
2. Controller window running, press **Share**: robot is in **AUTONOMOUS**.
3. In a third window:

```powershell
powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1
```

With obstacles on the course:

```powershell
powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1 -Obstacles
```

4. **Click the preview window**, then press **A** on the keyboard to arm. The robot starts.

| Key / button | Does |
|---|---|
| **A** (keyboard, preview focused) | Arm: start driving |
| **S** (keyboard, preview focused) | Disarm: stop, stays ready |
| **Q** (keyboard, preview focused) | Quit the autonomous program |
| **Share** (controller) | Stop autonomous at once and take manual control |
| Ctrl+C in the controller window | Stops everything (robot stops within 0.15 s) |
| Power cut-off switch | Physical stop, always works |

If the robot stops by itself and the preview says `corner_turn_timeout` or `spin_timeout`, it hit a safety limit: press **S** then **A** to re-arm.

## Tuning on the spot

Add any of these to the `autonomous.ps1` line:

| Problem | Add |
|---|---|
| A side stalls when steering gently | `-MinPwm 190` (up to 255) |
| Too slow or too fast on straights | `-Cruise 230` (or lower) |
| Left corners end short of the new lane | lower `-LeftTurn`, e.g. `-LeftTurn 28` |
| Left corners overshoot | raise `-LeftTurn`, e.g. `-LeftTurn 40` |
| Right corners short / overshoot | same with `-RightTurn` |
| Record camera video for later | `-Record` |

Example: `powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1 -Obstacles -Cruise 220 -RightTurn 30`

### Measure turn rates on a new floor

Controller window in AUTONOMOUS, robot on the floor, heading marked with tape. Type the angle it turned when asked and use the **deg/s** number it prints.

```powershell
powershell -ExecutionPolicy Bypass -File competition\measure-turn.ps1 -Direction right
```

```powershell
powershell -ExecutionPolicy Bypass -File competition\measure-turn.ps1 -Direction left
```

## After the run

| Do | Command |
|---|---|
| Report of the last autonomous run | `powershell -ExecutionPolicy Bypass -File competition\report.ps1` |
| Back to home Wi-Fi | `powershell -ExecutionPolicy Bypass -File competition\home-wifi.ps1` |

Every run is saved automatically: annotated video and log in `vision\outputs\`, black box in `vision\outputs\blackbox\`, raw video (with `-Record`) in `vision\footage\`.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `connect.ps1` says unreachable | Laptop not on PEO-Camera: run `connect.ps1` again; check the camera board is powered |
| Camera OK, motor board not | Motor board off or still joining: wait 10 s, re-run `connect.ps1` |
| Controller does nothing | Controller window closed or controller unplugged; restart `controller.ps1` |
| Autonomous does nothing | Not armed (click the preview, press A) or not in AUTONOMOUS (press Share) |
| Preview says `calibration_...` | Calibration does not match the camera: run `calibrate.ps1` |
| Preview says `camera_blocked` | Lens covered or very blurry: clean it |
| Run ends with "Timed out waiting for a new camera frame" | Wi-Fi dropped: robot stopped by itself; re-run `autonomous.ps1` |
| A board needs reflashing | Plug it in by USB (BEC off for the motor board): `powershell -ExecutionPolicy Bypass -File competition\flash.ps1 -Board motor` (or `-Board camera`) |

## Addresses (for reference)

| Thing | Address |
|---|---|
| Camera viewer in a browser | http://192.168.4.1:81/ |
| Camera stream | http://192.168.4.1/stream |
| Motor board link status | http://192.168.4.2:81/link |
| Motor board mode | http://192.168.4.2:81/mode |
