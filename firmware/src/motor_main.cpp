// Motor board (classic ESP32): drives both DRV8871s, reads the AS5600
// encoders, and takes controller and autonomous commands over UDP 4210 at
// 192.168.4.2 on the camera board's network. Status pages are on port 81.
#include <Arduino.h>
#include "as5600.h"
#include "drive_wifi.h"
#include "motors.h"
#include "ps4_controller.h"
#include "status_server.h"

void setup() {
  // Motor outputs first so both drivers sit stopped before anything else starts.
  Serial.begin(115200);
  Serial.println("PEO motor board");
  if (!startMotorControl()) {
    Serial.println("Motor control startup failed");
    return;
  }
  if (!startDriveWifi()) {
    Serial.println("Wi-Fi startup failed");
    return;
  }
  startWheelEncoders();
  startStatusServer();
  if (!startPS4Controller()) {
    Serial.println("Motor command receiver startup failed");
  }
}

void loop() {
  // UDP input, encoder sampling and PWM updates run in their own tasks.
  delay(1000);
}
