# Join the robot's Wi-Fi (PEO-Camera) and check both boards answer.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File competition\connect.ps1
# Power the camera board first, then the motor board.

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Stop Windows jumping back to home Wi-Fi because PEO-Camera has no internet.
netsh wlan set profileparameter name="BELL788" connectionmode=manual | Out-Null
netsh wlan connect name="PEO-Camera"
Write-Host "Waiting for an address on PEO-Camera..."
Start-Sleep -Seconds 6
ipconfig | Select-String "IPv4"
Write-Host "Expect 192.168.4.100 or similar above. Checking both boards..."
& "$root\vision\.venv\Scripts\python.exe" firmware\host\net_check.py
Write-Host ""
Write-Host "Camera stream and motor status should both say OK. Report saved to outputs\net_check.txt"
