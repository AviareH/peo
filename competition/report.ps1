# Open the latest run: its annotated video (camera, detected tape, top-down plan) and its
# black box report. For camera-steering runs the video is the useful part; the report's
# move table only lists the older timed or encoder moves.
# Run:  powershell -ExecutionPolicy Bypass -File competition\report.ps1

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& "$root\vision\.venv\Scripts\python.exe" vision\blackbox_view.py | Out-Null
$video = Get-ChildItem vision\outputs\*_annotated.mp4 | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$report = Get-ChildItem vision\outputs\blackbox\*.html | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($video) { Write-Host "Video:  $($video.FullName)"; Start-Process $video.FullName }
if ($report) { Write-Host "Report: $($report.FullName)"; Start-Process $report.FullName }
Write-Host "Log:    vision\outputs (newest *_detections.jsonl). Send these if something went wrong."
