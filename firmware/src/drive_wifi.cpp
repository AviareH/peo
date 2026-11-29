#include <Arduino.h>
#include <WiFi.h>
#include "drive_wifi.h"

static const char* const cameraNetwork = "PEO-Camera";
static const char* const networkPassword = "peocamera123";

#ifdef DRIVE_STANDALONE_AP

bool startDriveWifi() {
  // Bench mode: no camera board. Keep the same address so laptop tools work unchanged.
  const IPAddress address(192, 168, 4, 2);
  WiFi.mode(WIFI_AP);
  if (!WiFi.softAPConfig(address, address, IPAddress(255, 255, 255, 0)) ||
      !WiFi.softAP("PEO-Drive", networkPassword)) {
    Serial.println("Standalone Wi-Fi startup failed");
    return false;
  }
  Serial.printf("Standalone network PEO-Drive (password %s) at %s\n", networkPassword,
                WiFi.softAPIP().toString().c_str());
  return true;
}

#else

static void onWifiEvent(WiFiEvent_t event) {
  if (event == ARDUINO_EVENT_WIFI_STA_GOT_IP) {
    Serial.printf("Joined %s as %s\n", cameraNetwork, WiFi.localIP().toString().c_str());
  } else if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
    Serial.printf("Not connected to %s; retrying (motors stop on the controller timeout)\n", cameraNetwork);
  }
}

bool startDriveWifi() {
  WiFi.mode(WIFI_STA);
  // Modem sleep adds tens of milliseconds of latency to every controller packet.
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.onEvent(onWifiEvent);
  // Fixed address so the laptop always knows where to send commands.
  if (!WiFi.config(IPAddress(192, 168, 4, 2), IPAddress(192, 168, 4, 1), IPAddress(255, 255, 255, 0))) {
    Serial.println("Static address setup failed");
    return false;
  }
  WiFi.begin(cameraNetwork, networkPassword);
  Serial.printf("Joining %s as %s ...\n", cameraNetwork, DRIVE_ADDRESS);
  // Wait a little so the boot log shows the result, but never block driving
  // setup on the camera board: reconnection continues in the background.
  const uint32_t started = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - started < 10000) delay(100);
  if (WiFi.status() != WL_CONNECTED) {
    Serial.printf("%s not found yet; is the camera board on? Still trying.\n", cameraNetwork);
  }
  return true;
}

#endif
