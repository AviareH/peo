# Manual driving with the PS4 controller. Keep this window open for the WHOLE run,
# including autonomous: the controller's Share button switches MANUAL <-> AUTONOMOUS
# and is the stop button. Ctrl+C here stops sending and the robot stops.
# Run:  powershell -ExecutionPolicy Bypass -File competition\controller.ps1

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& "$root\vision\.venv\Scripts\python.exe" firmware\host\ps4_drive.py
