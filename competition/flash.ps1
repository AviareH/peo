# Flash a board over USB. Only needed if a board was replaced or its code changed.
# Motor board: disconnect the BEC first, then plug in USB (Silicon Labs CP210x port).
# Camera board: CH340 port.
#
#   powershell -ExecutionPolicy Bypass -File competition\flash.ps1 -Board motor
#   powershell -ExecutionPolicy Bypass -File competition\flash.ps1 -Board camera
#
# The COM port is found automatically; pass -Port COM6 to choose it yourself.

param(
    [Parameter(Mandatory = $true)][ValidateSet('motor', 'camera')][string]$Board,
    [string]$Port
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not $Port) {
    $match = if ($Board -eq 'motor') { 'CP210x' } else { 'CH340' }
    $device = Get-PnpDevice -Class Ports -PresentOnly | Where-Object FriendlyName -match $match | Select-Object -First 1
    if (-not $device) { Write-Host "No $Board board found on USB ($match). Plug it in or pass -Port COMx."; exit 1 }
    $Port = [regex]::Match($device.FriendlyName, 'COM\d+').Value
}
Write-Host "Flashing the $Board board on $Port ..."
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -d firmware -e $Board -t upload --upload-port $Port
