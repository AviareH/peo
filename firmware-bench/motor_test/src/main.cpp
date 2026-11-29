// One-motor DRV8871 bench test, controlled from the serial monitor.
//
// Wiring (classic ESP32):
//   GPIO 25 -> 2.2k -> DRV8871 IN1
//   GPIO 26 -> 2.2k -> DRV8871 IN2
//   GND     -> DRV8871 header GND
//   DRV8871 VM/GND power terminal -> bench supply (12 V, current-limited)
//
// Commands (type, then Enter):
//   f 40    forward at 40 %          b 40    backward at 40 %
//   s       stop (coast)             x       brake (both inputs high)
//   r       ramp test: 0 -> 60 % forward, back down, then the same backward
//   ?       show status and help
//   An empty line also stops. With no command for 30 s the motor stops.

#include <Arduino.h>

static const int IN1_PIN = 25;
static const int IN2_PIN = 26;
static const int IN1_CHANNEL = 0;
static const int IN2_CHANNEL = 1;
static const int PWM_HZ = 20000;
static const int PWM_BITS = 8;
static const int PWM_MAX = 255;
static const int RAMP_STEP = 3;               // PWM counts per 10 ms, like the robot
static const uint32_t IDLE_STOP_MS = 30000;   // safety stop without commands

static int target = 0;    // -255..255, positive forward
static int current = 0;
static bool braking = false;
static uint32_t lastCommand = 0;
static String line;

static void writeOutputs(int speed) {
  if (braking) {
    ledcWrite(IN1_CHANNEL, PWM_MAX);
    ledcWrite(IN2_CHANNEL, PWM_MAX);
  } else if (speed > 0) {
    ledcWrite(IN1_CHANNEL, speed);
    ledcWrite(IN2_CHANNEL, 0);
  } else if (speed < 0) {
    ledcWrite(IN1_CHANNEL, 0);
    ledcWrite(IN2_CHANNEL, -speed);
  } else {
    ledcWrite(IN1_CHANNEL, 0);  // both low: coast
    ledcWrite(IN2_CHANNEL, 0);
  }
}

static void printStatus() {
  const char* mode = braking ? "BRAKE" : current > 0 ? "FORWARD" : current < 0 ? "BACKWARD" : "STOPPED";
  Serial.printf("[%s] now %d%% -> target %d%%  (IN1 duty %d, IN2 duty %d of 255)\n", mode,
                current * 100 / PWM_MAX, target * 100 / PWM_MAX,
                braking ? PWM_MAX : max(current, 0), braking ? PWM_MAX : max(-current, 0));
}

static void printHelp() {
  Serial.println("Commands: f <0-100> forward | b <0-100> backward | s stop | x brake | r ramp test | ? status");
}

static void setTarget(int percent, int direction) {
  percent = constrain(percent, 0, 100);
  braking = false;
  target = direction * percent * PWM_MAX / 100;
}

static void waitRamped(uint32_t holdMs) {
  // Let the ramp reach the target, then hold, while still honouring a stop.
  const uint32_t until = millis() + holdMs;
  while (current != target || millis() < until) {
    if (Serial.available()) {
      target = 0;
      current = 0;
      writeOutputs(0);
      while (Serial.available()) Serial.read();
      Serial.println("Ramp test interrupted: stopped.");
      return;
    }
    current = current < target ? min(current + RAMP_STEP, target) : max(current - RAMP_STEP, target);
    writeOutputs(current);
    delay(10);
  }
}

static void rampTest() {
  Serial.println("Ramp test: forward up to 60 %, down, backward up to 60 %, down. Any key stops.");
  for (int direction : {1, -1}) {
    for (int percent : {20, 40, 60, 0}) {
      setTarget(percent, direction);
      Serial.printf("  %s %d%%\n", direction > 0 ? "forward" : "backward", percent);
      waitRamped(percent ? 1500 : 500);
      if (target == 0 && current == 0 && percent != 0) return;  // interrupted
    }
  }
  Serial.println("Ramp test done.");
}

static void handle(String text) {
  text.trim();
  lastCommand = millis();
  if (text.length() == 0 || text == "s") {
    setTarget(0, 1);
    Serial.println("Stop (coast).");
  } else if (text == "x") {
    target = current = 0;
    braking = true;
    Serial.println("Brake.");
  } else if (text == "r") {
    rampTest();
  } else if (text == "?" || text == "h" || text == "help") {
    printHelp();
  } else if ((text[0] == 'f' || text[0] == 'b') && text.length() > 1) {
    const int percent = text.substring(1).toInt();
    setTarget(percent, text[0] == 'f' ? 1 : -1);
    Serial.printf("%s %d%%\n", text[0] == 'f' ? "Forward" : "Backward", constrain(percent, 0, 100));
  } else {
    Serial.printf("Unknown command '%s'. ", text.c_str());
    printHelp();
    return;
  }
  printStatus();
}

void setup() {
  // Hold both inputs low before PWM starts so the motor never twitches at boot.
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  ledcSetup(IN1_CHANNEL, PWM_HZ, PWM_BITS);
  ledcSetup(IN2_CHANNEL, PWM_HZ, PWM_BITS);
  ledcAttachPin(IN1_PIN, IN1_CHANNEL);
  ledcAttachPin(IN2_PIN, IN2_CHANNEL);
  writeOutputs(0);
  Serial.begin(115200);
  delay(300);
  Serial.println("\nDRV8871 one-motor bench test (IN1 = GPIO 25, IN2 = GPIO 26, 20 kHz)");
  printHelp();
  printStatus();
  lastCommand = millis();
}

void loop() {
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (c == '\n' || line.length()) handle(line);
      line = "";
    } else if (line.length() < 32) {
      line += c;
    }
  }
  if ((target || braking) && millis() - lastCommand > IDLE_STOP_MS) {
    target = 0;
    braking = false;
    Serial.println("No command for 30 s: stopped.");
    printStatus();
  }
  const int before = current;
  current = current < target ? min(current + RAMP_STEP, target) : max(current - RAMP_STEP, target);
  writeOutputs(current);
  if (before != current && current == target) printStatus();
  delay(10);
}
