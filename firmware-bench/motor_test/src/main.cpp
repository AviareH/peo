// Two-side DRV8871 bench test, controlled from the serial monitor.
//
// Wiring (classic ESP32), each IN through a 2.2k resistor:
//   Left driver:  GPIO 25 -> IN1, GPIO 26 -> IN2
//   Right driver: GPIO 32 -> IN1, GPIO 33 -> IN2
//   ESP32 GND -> both drivers' header GND
//   Driver VM/GND power terminals -> bench supply (12 V, current-limited)
//
// Commands (type, then Enter):
//   f 40 / b 40       both sides forward / backward at 40 %
//   lf 40 / lb 40     left side only        rf 40 / rb 40   right side only
//   tl 40 / tr 40     turn in place left / right (sides opposite)
//   s                 stop both (coast)     x               brake both
//   ramp              ramp test, both sides together; any key stops it
//   ?                 status and help
//   An empty line also stops. With no command for 30 s everything stops.

#include <Arduino.h>

static const int PWM_HZ = 20000;
static const int PWM_BITS = 8;
static const int PWM_MAX = 255;
static const int RAMP_STEP = 3;               // PWM counts per 10 ms, like the robot
static const uint32_t IDLE_STOP_MS = 30000;   // safety stop without commands

struct Side {
  const char* name;
  int in1Pin, in2Pin, in1Channel, in2Channel;
  int target = 0;    // -255..255, positive forward
  int current = 0;
  bool braking = false;

  Side(const char* n, int p1, int p2, int c1, int c2)
      : name(n), in1Pin(p1), in2Pin(p2), in1Channel(c1), in2Channel(c2) {}

  void begin() {
    // Hold both inputs low before PWM starts so the motor never twitches at boot.
    pinMode(in1Pin, OUTPUT);
    pinMode(in2Pin, OUTPUT);
    digitalWrite(in1Pin, LOW);
    digitalWrite(in2Pin, LOW);
    ledcSetup(in1Channel, PWM_HZ, PWM_BITS);
    ledcSetup(in2Channel, PWM_HZ, PWM_BITS);
    ledcAttachPin(in1Pin, in1Channel);
    ledcAttachPin(in2Pin, in2Channel);
    write();
  }

  void set(int percent, int direction) {
    braking = false;
    target = direction * constrain(percent, 0, 100) * PWM_MAX / 100;
  }

  void brake() {
    target = current = 0;
    braking = true;
    write();
  }

  void stopNow() {
    target = current = 0;
    braking = false;
    write();
  }

  bool step() {  // returns true when it just reached its target
    const int before = current;
    current = current < target ? min(current + RAMP_STEP, target) : max(current - RAMP_STEP, target);
    write();
    return before != current && current == target;
  }

  void write() const {
    const int a = braking ? PWM_MAX : max(current, 0);
    const int b = braking ? PWM_MAX : max(-current, 0);
    ledcWrite(in1Channel, a);  // both low: coast; both high: brake
    ledcWrite(in2Channel, b);
  }

  void print() const {
    const char* mode = braking ? "BRAKE" : current > 0 ? "FORWARD" : current < 0 ? "BACKWARD" : "STOPPED";
    Serial.printf("  %-5s [%-8s] now %4d%% -> target %4d%%  (IN1 duty %3d, IN2 duty %3d of 255)\n", name, mode,
                  current * 100 / PWM_MAX, target * 100 / PWM_MAX,
                  braking ? PWM_MAX : max(current, 0), braking ? PWM_MAX : max(-current, 0));
  }
};

static Side leftSide("LEFT", 25, 26, 0, 1);
static Side rightSide("RIGHT", 32, 33, 2, 3);
static uint32_t lastCommand = 0;
static String line;

static void printStatus() {
  leftSide.print();
  rightSide.print();
}

static void printHelp() {
  Serial.println("Commands: f/b <0-100> both | lf/lb, rf/rb <0-100> one side | tl/tr <0-100> turn in place");
  Serial.println("          s stop | x brake | ramp test | ? status");
}

static void stopAll() {
  leftSide.set(0, 1);
  rightSide.set(0, 1);
}

static bool runFor(uint32_t holdMs) {
  // Ramp both sides to their targets, then hold. Any key stops immediately.
  const uint32_t started = millis();
  while (leftSide.current != leftSide.target || rightSide.current != rightSide.target ||
         millis() - started < holdMs) {
    if (Serial.available()) {
      leftSide.stopNow();
      rightSide.stopNow();
      while (Serial.available()) Serial.read();
      Serial.println("Ramp test interrupted: stopped.");
      return false;
    }
    leftSide.step();
    rightSide.step();
    delay(10);
  }
  return true;
}

static void rampTest() {
  Serial.println("Ramp test: both sides forward 20/40/60 %, down, then backward. Any key stops.");
  for (int direction : {1, -1}) {
    for (int percent : {20, 40, 60, 0}) {
      leftSide.set(percent, direction);
      rightSide.set(percent, direction);
      Serial.printf("  %s %d%%\n", direction > 0 ? "forward" : "backward", percent);
      if (!runFor(percent ? 1500 : 500)) return;
    }
  }
  Serial.println("Ramp test done.");
}

static void handle(String text) {
  text.trim();
  text.toLowerCase();
  lastCommand = millis();
  const int space = text.indexOf(' ');
  const String word = space < 0 ? text : text.substring(0, space);
  const int percent = space < 0 ? 0 : constrain(text.substring(space + 1).toInt(), 0, 100);
  const bool needsSpeed = word == "f" || word == "b" || word == "lf" || word == "lb" || word == "rf" ||
                          word == "rb" || word == "tl" || word == "tr";
  if (needsSpeed && space < 0) {
    Serial.printf("'%s' needs a speed, e.g. '%s 30'.\n", word.c_str(), word.c_str());
    return;
  }
  if (text.length() == 0 || word == "s") {
    stopAll();
    Serial.println("Stop both (coast).");
  } else if (word == "x") {
    leftSide.brake();
    rightSide.brake();
    Serial.println("Brake both.");
  } else if (word == "ramp") {
    rampTest();
  } else if (word == "?" || word == "h" || word == "help") {
    printHelp();
  } else if (word == "f" || word == "b") {
    const int dir = word == "f" ? 1 : -1;
    leftSide.set(percent, dir);
    rightSide.set(percent, dir);
    Serial.printf("Both %s %d%%\n", dir > 0 ? "forward" : "backward", percent);
  } else if (word == "lf" || word == "lb") {
    leftSide.set(percent, word == "lf" ? 1 : -1);
    Serial.printf("Left %s %d%%\n", word == "lf" ? "forward" : "backward", percent);
  } else if (word == "rf" || word == "rb") {
    rightSide.set(percent, word == "rf" ? 1 : -1);
    Serial.printf("Right %s %d%%\n", word == "rf" ? "forward" : "backward", percent);
  } else if (word == "tl" || word == "tr") {
    // Tank turn, matching the robot: turning right runs the left side forward
    // and the right side backward.
    const int dir = word == "tr" ? 1 : -1;
    leftSide.set(percent, dir);
    rightSide.set(percent, -dir);
    Serial.printf("Turn %s in place %d%%\n", word == "tr" ? "right" : "left", percent);
  } else {
    Serial.printf("Unknown command '%s'.\n", text.c_str());
    printHelp();
    return;
  }
  printStatus();
}

void setup() {
  leftSide.begin();
  rightSide.begin();
  Serial.begin(115200);
  delay(300);
  Serial.println("\nDRV8871 two-side bench test, 20 kHz");
  Serial.println("  LEFT:  IN1 = GPIO 25, IN2 = GPIO 26");
  Serial.println("  RIGHT: IN1 = GPIO 32, IN2 = GPIO 33");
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
  const bool moving = leftSide.target || rightSide.target || leftSide.braking || rightSide.braking;
  if (moving && millis() - lastCommand > IDLE_STOP_MS) {
    leftSide.set(0, 1);
    rightSide.set(0, 1);
    Serial.println("No command for 30 s: stopped.");
    printStatus();
  }
  const bool leftArrived = leftSide.step();
  const bool rightArrived = rightSide.step();
  if (leftArrived || rightArrived) printStatus();
  delay(10);
}
