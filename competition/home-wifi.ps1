# Go back to home Wi-Fi after the robot (restores automatic connection to BELL788).
# Run:  powershell -ExecutionPolicy Bypass -File competition\home-wifi.ps1

netsh wlan set profileparameter name="BELL788" connectionmode=auto | Out-Null
netsh wlan connect name="BELL788"
