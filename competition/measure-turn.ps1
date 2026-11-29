# Measure the turn-in-place rate for one direction, to set -LeftTurn / -RightTurn in
# autonomous.ps1. Robot on the floor, controller window running in AUTONOMOUS.
# Mark the robot's heading with tape, run, then type the angle it turned when asked.
#
#   powershell -ExecutionPolicy Bypass -File competition\measure-turn.ps1 -Direction right
#   powershell -ExecutionPolicy Bypass -File competition\measure-turn.ps1 -Direction left
#
# It prints TURN_MS_PER_RAD and deg/s; use the deg/s number.

param(
    [ValidateSet('left', 'right')][string]$Direction = 'right',
    [int]$Ms = 2000
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$signed = if ($Direction -eq 'right') { -$Ms } else { $Ms }
& "$root\vision\.venv\Scripts\python.exe" firmware\host\move_test.py --turn-ms $signed
