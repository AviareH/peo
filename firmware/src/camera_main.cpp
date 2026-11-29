// Camera board (ESP32-S3): hosts the PEO-Camera Wi-Fi network and streams
// video. It has no motor, encoder or command code and no wires to the robot's
// motor side, so a motor-side fault cannot reach it.
#include <Arduino.h>
#include "camera_stream.h"

void setup() {
  Serial.begin(115200);
  Serial.printf("PEO camera board. PSRAM: %d bytes\n", ESP.getPsramSize());
  if (!startCameraStreaming()) {
    Serial.println("Camera board startup failed");
  }
}

void loop() {
  delay(1000);
}
