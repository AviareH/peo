#include "../include/drive_input.h"
#include "../include/vision_drive.h"
#include <cassert>

static void testVisionDrive() {
  using Action = InputAction;
  VisionDrive vision;
  MotorCommand pwm{};
  VisionRequest request{};
  assert(VisionRequest::parse("CV,1,0,0,0,0", request));
  assert(vision.receive(request, 0, pwm) == Action::Ignore);
  assert(!VisionRequest::parse("CV,2,100,2,7001,250", request));  // turn over 7 s
  assert(!VisionRequest::parse("CV,2,100,2,0,-1", request));
  assert(!VisionRequest::parse("CV,2,100,2,0,100x", request));
  assert(VisionRequest::parse("CV,2,100,2,200,300", request));
  assert(vision.receive(request, 0, pwm) == Action::Ignore);
  vision.setSession(101);
  assert(vision.receive(request, 1, pwm) == Action::Ignore);
  vision.setSession(100);
  assert(vision.receive(request, 10, pwm) == Action::Drive);
  assert(pwm.leftSpeed == -255 && pwm.rightSpeed == 255);
  assert(vision.receive({3, 100, 3, -200, 300}, 20, pwm) == Action::Ignore);
  assert(vision.move() == 2);
  assert(vision.update(209, pwm) == Action::Ignore);
  request.sequence = 4;
  assert(vision.receive(request, 209, pwm) == Action::Ignore);
  assert(vision.update(210, pwm) == Action::Stop);
  assert(vision.update(269, pwm) == Action::Ignore);
  assert(vision.update(270, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 180 && pwm.rightSpeed == 180);
  request.sequence = 5;
  assert(vision.receive(request, 450, pwm) == Action::Ignore);
  assert(vision.update(570, pwm) == Action::Stop);
  assert(std::strcmp(vision.state(), "DONE") == 0);
  request.sequence = 6;
  assert(vision.receive(request, 571, pwm) == Action::Ignore);
  assert(vision.receive({7, 100, 7, -300, 100}, 580, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 255 && pwm.rightSpeed == -255);
  assert(vision.receive({7, 100, 7, -300, 100}, 800, pwm) == Action::Ignore);
  assert(vision.update(830, pwm) == Action::Stop);  // A replay cannot renew the lease.
  assert(std::strcmp(vision.state(), "STOPPED") == 0);
  assert(vision.receive({8, 100, 7, -300, 100}, 831, pwm) == Action::Ignore);
  assert(vision.receive({9, 100, 9, 0, 100}, 840, pwm) == Action::Drive);
  assert(vision.receive({10, 100, 10, 0, 0}, 850, pwm) == Action::Stop);
  assert(vision.receive({11, 100, 9, 0, 100}, 851, pwm) == Action::Ignore);
  vision.setSession(0);
  assert(vision.update(1000, pwm) == Action::Ignore);
  assert(std::strcmp(vision.state(), "MANUAL") == 0);
}

static void testEncoderDrive() {
  using Action = InputAction;
  assert(as5600Delta(10, 4090) == 16);
  assert(as5600Delta(4090, 10) == -16);
  assert(as5600Delta(100, 105) == -5);
  VisionDrive vision({10000, 20000, 200});
  MotorCommand pwm{};
  VisionRequest move;
  assert(!VisionRequest::parse("ENC,1,100,1,701,100", move));
  assert(VisionRequest::parse("ENC,1,100,1,200,100", move));
  vision.setSession(100);
  assert(vision.receive(move, 10, pwm, {0, 0, 10, 0, true}) == Action::Drive);
  assert(pwm.leftSpeed == -255 && pwm.rightSpeed == 255 && pwm.cutZero);
  assert(vision.update(20, pwm, {-200, 300, 20, 0, true}) == Action::Drive);
  assert(pwm.leftSpeed == 0 && pwm.rightSpeed == 255 && pwm.cutZero);
  assert(vision.update(30, pwm, {-200, 400, 30, 0, true}) == Action::Stop);
  assert(vision.update(90, pwm, {-210, 410, 90, 0, true}) == Action::Drive);
  assert(pwm.leftSpeed == 180 && pwm.rightSpeed == 180);
  assert(vision.update(100, pwm, {790, 2410, 100, 0, true}) == Action::Stop);
  assert(std::strcmp(vision.state(), "DONE") == 0);
  assert(vision.receive({2, 100, 2, 0, 100, true}, 110, pwm, {790, 2410, 110, 0, true}) == Action::Drive);
  assert(vision.update(120, pwm, {790, 2410, 120, 1, true}) == Action::Stop);
  assert(std::strcmp(vision.state(), "FAULT") == 0);
  assert(vision.receive({3, 100, 3, 0, 100, true}, 130, pwm, {0, 0, 130, 1, true}) == Action::Ignore);
  vision.setSession(101);
  assert(vision.receive({4, 101, 4, 0, 100, true}, 140, pwm) == Action::Stop);
  assert(std::strcmp(vision.state(), "FAULT") == 0);

  vision.setSession(102);
  move = {5, 102, 5, 0, 100, true};
  assert(vision.receive(move, 150, pwm, {0, 0, 150, 0, true}) == Action::Drive);
  for (uint32_t now = 250; now < 750; now += 100) {
    assert(vision.receive({++move.sequence, 102, 5, 0, 100, true}, now, pwm) == Action::Ignore);
    assert(vision.update(now, pwm, {0, 0, now, 0, true}) == Action::Ignore);
  }
  assert(vision.update(750, pwm, {0, 0, 750, 0, true}) == Action::Stop);
  assert(std::strcmp(vision.state(), "FAULT") == 0);
}

static void testTurnOnly() {
  using Action = InputAction;
  VisionDrive vision({10000, 20000, 200});
  MotorCommand pwm{};
  VisionRequest turn;
  assert(VisionRequest::parse("ENC,1,100,1,200,0", turn));
  vision.setSession(100);
  assert(vision.receive(turn, 10, pwm, {0, 0, 10, 0, true}) == Action::Drive);
  assert(pwm.leftSpeed == -255 && pwm.rightSpeed == 255);
  assert(vision.update(20, pwm, {-200, 400, 20, 0, true}) == Action::Stop);
  assert(std::strcmp(vision.state(), "DONE") == 0);
  assert(vision.update(100, pwm, {-200, 400, 100, 0, true}) == Action::Ignore);

  assert(VisionRequest::parse("CV,2,100,2,-60,0", turn));
  assert(vision.receive(turn, 110, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 255 && pwm.rightSpeed == -255);
  assert(vision.update(170, pwm) == Action::Stop);
  assert(std::strcmp(vision.state(), "DONE") == 0);
  assert(vision.update(230, pwm) == Action::Ignore);
}

static void testVelocityStream() {
  using Action = InputAction;
  VisionDrive vision;
  MotorCommand pwm{};
  VisionRequest speeds;
  assert(VisionRequest::parse("VEL,1,100,-255,255", speeds));
  assert(speeds.velocity && speeds.left == -255 && speeds.right == 255 && !speeds.move);
  assert(!VisionRequest::parse("VEL,1,100,256,0", speeds));
  assert(!VisionRequest::parse("VEL,1,100,0,-256", speeds));
  assert(!VisionRequest::parse("VEL,1,100,10000,0", speeds));
  assert(!VisionRequest::parse("VEL,0,100,10,10", speeds));
  assert(!VisionRequest::parse("VEL,1,100,10,10x", speeds));
  assert(!VisionRequest::parse("VEL,1,100,10", speeds));
  assert(VisionRequest::parse("CV,1,100,1,0,100", speeds) && !speeds.velocity);

  // Manual mode and the status poll never move.
  assert(VisionRequest::parse("VEL,1,0,0,0", speeds));
  assert(vision.receive(speeds, 0, pwm) == Action::Ignore);
  assert(std::strcmp(vision.state(), "MANUAL") == 0);
  vision.setSession(100);
  assert(VisionRequest::parse("VEL,2,0,0,0", speeds));
  assert(vision.receive(speeds, 0, pwm) == Action::Ignore);
  assert(std::strcmp(vision.state(), "IDLE") == 0);
  assert(vision.receive(VisionRequest::speeds(3, 101, 100, 100), 0, pwm) == Action::Ignore);

  // Speeds apply at once with the fast ramp; a zero side cuts.
  pwm = {};
  assert(vision.receive(VisionRequest::speeds(4, 100, 150, 0), 10, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 150 && pwm.rightSpeed == 0 && pwm.cutZero && pwm.rampStep == 12);
  assert(std::strcmp(vision.state(), "RUNNING") == 0);
  assert(vision.receive(VisionRequest::speeds(4, 100, 90, 90), 20, pwm) == Action::Ignore);
  assert(vision.receive(VisionRequest::speeds(3, 100, 90, 90), 20, pwm) == Action::Ignore);
  assert(pwm.leftSpeed == 150 && pwm.rightSpeed == 0);
  assert(vision.receive(VisionRequest::speeds(5, 100, -90, 120), 60, pwm) == Action::Drive);
  assert(pwm.leftSpeed == -90 && pwm.rightSpeed == 120);
  assert(vision.update(309, pwm) == Action::Ignore);
  assert(vision.update(310, pwm) == Action::Stop);  // 250 ms without a VEL
  assert(std::strcmp(vision.state(), "STOPPED") == 0);
  assert(vision.update(400, pwm) == Action::Ignore);

  // Zero speeds stop and report IDLE.
  assert(vision.receive(VisionRequest::speeds(6, 100, 80, 80), 500, pwm) == Action::Drive);
  assert(vision.receive(VisionRequest::speeds(7, 100, 0, 0), 550, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 0 && pwm.rightSpeed == 0 && pwm.cutZero);
  assert(std::strcmp(vision.state(), "IDLE") == 0);

  // A VEL aborts a running CV move, and a new CV move replaces the stream.
  assert(vision.receive({8, 100, 8, 0, 1000}, 600, pwm) == Action::Drive);
  assert(std::strcmp(vision.state(), "RUNNING") == 0 && vision.move() == 8);
  assert(vision.receive(VisionRequest::speeds(9, 100, 60, -60), 650, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 60 && pwm.rightSpeed == -60);
  assert(vision.receive({10, 100, 8, 0, 1000}, 700, pwm) == Action::Ignore);  // old move stays dead
  assert(vision.update(1650, pwm) == Action::Stop);  // stream lease, not the move, ends it
  assert(std::strcmp(vision.state(), "STOPPED") == 0);
  assert(vision.receive(VisionRequest::speeds(11, 100, 70, 70), 1700, pwm) == Action::Drive);
  assert(vision.receive({12, 100, 12, 0, 200}, 1750, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 180 && pwm.rightSpeed == 180 && !pwm.cutZero);
  assert(vision.update(1950, pwm) == Action::Stop);
  assert(std::strcmp(vision.state(), "DONE") == 0);

  // Leaving AUTONOMOUS or a new session drops the stream.
  assert(vision.receive(VisionRequest::speeds(13, 100, 70, 70), 2100, pwm) == Action::Drive);
  vision.setSession(0);
  assert(vision.update(2400, pwm) == Action::Ignore);
  assert(vision.receive(VisionRequest::speeds(14, 100, 70, 70), 2400, pwm) == Action::Ignore);
  vision.setSession(200);
  assert(vision.receive(VisionRequest::speeds(15, 100, 70, 70), 2400, pwm) == Action::Ignore);
  assert(std::strcmp(vision.state(), "IDLE") == 0);
}

int main() {
  testVisionDrive();
  testEncoderDrive();
  testTurnOnly();
  testVelocityStream();
  DriveInput input;
  MotorCommand pwm{};
  using Action = InputAction;
  assert(!input.autonomous);
  assert(input.receive("300,-400", 1, pwm) == Action::Drive);
  assert(pwm.leftSpeed == 255 && pwm.rightSpeed == -255);
  assert(input.receive("PAD,1,M,120,120", 2, pwm) == Action::Ignore);
  assert(input.receive("PAD,2,M,0,0", 2, pwm) == Action::Stop);
  assert(input.receive("PAD,3,M,-30,80", 2, pwm) == Action::Drive);
  assert(pwm.leftSpeed == -30 && pwm.rightSpeed == 80);
  assert(input.receive("PAD,4,A,0,0", 2, pwm) == Action::Stop);
  assert(input.autonomous);
  assert(input.receive("PAD,5,A,0,0", 2, pwm) == Action::Heartbeat);
  assert(input.receive("PAD,5,M,30,30", 2, pwm) == Action::Ignore);  // duplicate
  assert(input.receive("PAD,3,M,30,30", 2, pwm) == Action::Ignore);  // reordered
  assert(input.receive("PAD,6,M,0,0", 1, pwm) == Action::Ignore);    // other sender
  assert(input.receive("40,40", 2, pwm) == Action::Ignore);
  assert(input.receive("PAD,6,A,30,30", 2, pwm) == Action::Ignore);
  assert(input.receive("PAD,6,M,0,0more", 2, pwm) == Action::Ignore);
  assert(input.autonomous);
  assert(input.receive("PAD,7,M,80,80", 2, pwm) == Action::Stop);
  assert(!input.autonomous);
  assert(input.receive("PAD,8,M,80,80", 2, pwm) == Action::Heartbeat);
  assert(input.receive("PAD,9,M,0,0", 2, pwm) == Action::Drive);
  assert(input.receive("PAD,10,M,80,80", 2, pwm) == Action::Drive);
  assert(input.receive("PAD,11,A,0,0", 2, pwm) == Action::Stop);
  input.disconnect();
  assert(!input.autonomous);
  assert(input.receive("PAD,12,A,0,0", 2, pwm) == Action::Ignore);
  assert(input.receive("PAD,9,M,0,0", 2, pwm) == Action::Ignore);
  assert(input.receive("PAD,13,M,80,80", 2, pwm) == Action::Ignore);
  assert(input.receive("PAD,14,M,0,0", 2, pwm) == Action::Stop);

  DriveInput peers;
  assert(peers.receive("PAD,1,M,0,0", 0x00010001, pwm) == Action::Stop);
  assert(peers.isPadHost(0x00010002));
  assert(!peers.isPadHost(0x00020001));
  peers.disconnect();
  assert(!peers.isPadHost(0x00010002));
}
