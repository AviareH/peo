# Autonomous run with camera steering. The controller window must be running and in
# AUTONOMOUS (press Share). In the preview window press A to arm, S to disarm, Q to quit.
#
#   powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1
#   powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1 -Obstacles
#   powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1 -Obstacles -Record
#   powershell -ExecutionPolicy Bypass -File competition\autonomous.ps1 -DryRun     (never moves)
#
# Tuning (defaults shown):
#   -Cruise 210      straight-line power, 0-255
#   -MinPwm 170      slowest side when steering; raise if a side stalls
#   -LeftTurn 33     left turn rate in place, deg/s (measure with measure-turn.ps1)
#   -RightTurn 17    right turn rate in place, deg/s

param(
    [switch]$Obstacles,
    [switch]$Record,
    [switch]$DryRun,
    [int]$Cruise = 210,
    [int]$MinPwm = 170,
    [double]$LeftTurn = 33,
    [double]$RightTurn = 17
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$runArgs = @('vision\run.py', '--stream', 'http://192.168.4.1/stream', '--method', 'tape',
             '--tape-planner', 'ground', '--calibration', 'vision\camera_calibration.json',
             '--preview', '--debug')
if (-not $DryRun) {
    $runArgs += @('--servo', '--servo-cruise-pwm', $Cruise, '--servo-min-pwm', $MinPwm,
                  '--servo-left-turn-dps', $LeftTurn, '--servo-right-turn-dps', $RightTurn)
}
if ($Obstacles) { $runArgs += '--obstacles' }
if ($Record) { $runArgs += '--record-raw' }

if ($DryRun) { Write-Host "DRY RUN: shows the plan, never moves the robot." }
else { Write-Host "Click the preview window, press A to arm. Share on the controller stops everything." }
& "$root\vision\.venv\Scripts\python.exe" @runArgs
