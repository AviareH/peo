# Camera-to-floor calibration. Redo it whenever the camera or its mount moves.
# Needs PEO-Camera Wi-Fi and the four floor marks laid out (see vision\README.md,
# "Calibrate the mounted camera"). Never moves the robot.
# Run:  powershell -ExecutionPolicy Bypass -File competition\calibrate.ps1

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& "$root\vision\.venv\Scripts\python.exe" vision\calibrate.py --stream http://192.168.4.1/stream
