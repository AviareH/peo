#pragma once

#include <cstdint>

// Start the core-1 UDP listener for joystick commands sent by the host computer.
bool startPS4Controller();
const char* driveModeName();
// Since boot: link timeouts (robot stopped), gaps over 100 ms between controller
// packets, and the longest gap seen while connected.
void readDriveLinkStats(uint32_t& timeouts, uint32_t& gapsOver100Ms, uint32_t& longestGapMs);
