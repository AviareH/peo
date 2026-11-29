"""Check the laptop's link to both robot boards and save the result.

Run it while joined to PEO-Camera. The report is printed and also written to
outputs/net_check.txt, so it can be read after switching back to home Wi-Fi.
"""

import pathlib
import socket
import subprocess
import time
import urllib.request

CHECKS = [
    ("camera viewer", "http://192.168.4.1:81/"),
    ("camera stream", "http://192.168.4.1/stream?raw=1"),
    ("motor status", "http://192.168.4.2:81/link"),
    ("motor encoders", "http://192.168.4.2:81/encoders"),
]


def run(command):
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    return (result.stdout + result.stderr).strip()


def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            body = response.read(200)
            return f"OK {response.status}: {body[:120]!r}"
    except Exception as error:  # report every failure kind, never stop the check
        return f"FAILED: {error}"


def main():
    lines = [f"Network check {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    wlan = run(["netsh", "wlan", "show", "interfaces"])
    lines += [line.strip() for line in wlan.splitlines() if any(k in line for k in ("SSID", "State", "Signal"))]
    lines.append("")
    ipconfig = run(["ipconfig"])
    lines += [line.rstrip() for line in ipconfig.splitlines()
              if any(k in line for k in ("adapter", "IPv4", "Autoconfiguration", "Subnet", "Gateway"))]
    lines.append("")
    for host in ("192.168.4.1", "192.168.4.2"):
        ping = run(["ping", "-n", "3", "-w", "1000", host])
        summary = [line.strip() for line in ping.splitlines() if "Reply" in line or "Lost" in line or "unreachable" in line or "timed out" in line]
        lines.append(f"ping {host}: " + " | ".join(summary[-4:]))
    lines.append("")
    for name, url in CHECKS:
        lines.append(f"{name} ({url}): {fetch(url)}")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(b"PAD,1,M,0,0", ("192.168.4.2", 4210))
        lines.append("UDP send to motor board: OK")
    except OSError as error:
        lines.append(f"UDP send to motor board: FAILED: {error}")

    report = "\n".join(lines)
    print(report)
    out = pathlib.Path(__file__).resolve().parents[2] / "outputs" / "net_check.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
