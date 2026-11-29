#pragma once

// Motor board networking. Normally joins the camera board's PEO-Camera
// network as 192.168.4.2. Built with DRIVE_STANDALONE_AP, it instead hosts its
// own PEO-Drive network at the same address, for bench tests without a camera.
static constexpr const char* DRIVE_ADDRESS = "192.168.4.2";

bool startDriveWifi();
