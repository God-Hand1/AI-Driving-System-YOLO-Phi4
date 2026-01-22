/*
 * Arduino Firmware for AI Autonomous Vehicle Vision System
 * 
 * This firmware receives navigation commands via serial communication
 * and controls motor drivers accordingly.
 * 
 * Protocol:
 * - Receives single character commands: F, L, R, S, E
 * - Sends acknowledgment: ACK:<COMMAND>
 * 
 * Requirements: 6.1, 6.2, 12.1, 12.2, 12.3, 12.4
 */

// Motor control pins
// Left motor
const int LEFT_PWM = 5;      // PWM pin for left motor speed
const int LEFT_DIR = 6;      // Direction pin for left motor
const int LEFT_ENABLE = 7;   // Enable pin for left motor

// Right motor
const int RIGHT_PWM = 9;     // PWM pin for right motor speed
const int RIGHT_DIR = 10;    // Direction pin for right motor
const int RIGHT_ENABLE = 8;  // Enable pin for right motor

// Motor speeds
const int NORMAL_SPEED = 200;  // Normal forward speed (0-255)
const int TURN_SPEED = 150;    // Speed during turns
const int SLOW_SPEED = 100;    // Slow speed for gentle turns

// Serial communication
const int BAUD_RATE = 9600;
const int SERIAL_TIMEOUT = 100;  // milliseconds

// Current state
char currentCommand = 'S';  // Start in STOP state


void setup() {
  // Initialize serial communication
  Serial.begin(BAUD_RATE);
  Serial.setTimeout(SERIAL_TIMEOUT);
  
  // Configure motor pins as outputs
  pinMode(LEFT_PWM, OUTPUT);
  pinMode(LEFT_DIR, OUTPUT);
  pinMode(LEFT_ENABLE, OUTPUT);
  
  pinMode(RIGHT_PWM, OUTPUT);
  pinMode(RIGHT_DIR, OUTPUT);
  pinMode(RIGHT_ENABLE, OUTPUT);
  
  // Enable motors
  digitalWrite(LEFT_ENABLE, HIGH);
  digitalWrite(RIGHT_ENABLE, HIGH);
  
  // Start in stopped state
  stopMotors();
  
  // Send ready message
  Serial.println("READY");
}


void loop() {
  // Check for incoming commands
  if (Serial.available() > 0) {
    char command = Serial.read();
    
    // Process command
    processCommand(command);
    
    // Send acknowledgment
    sendAck(command);
  }
}


void processCommand(char cmd) {
  /*
   * Process navigation command and control motors.
   * 
   * Commands:
   * F - Move Forward
   * L - Turn Left
   * R - Turn Right
   * S - Stop
   * E - Emergency Stop
   */
  
  currentCommand = cmd;
  
  switch (cmd) {
    case 'F':
      moveForward();
      break;
      
    case 'L':
      turnLeft();
      break;
      
    case 'R':
      turnRight();
      break;
      
    case 'S':
      stopMotors();
      break;
      
    case 'E':
      emergencyStop();
      break;
      
    default:
      // Unknown command - stop for safety
      stopMotors();
      break;
  }
}


void sendAck(char cmd) {
  /*
   * Send acknowledgment in format: ACK:<COMMAND>
   * 
   * Requirements: 12.4
   */
  Serial.print("ACK:");
  Serial.println(cmd);
}


void moveForward() {
  /*
   * Move both motors forward at normal speed.
   * 
   * Requirements: 6.2, 12.2
   */
  // Set direction forward
  digitalWrite(LEFT_DIR, HIGH);
  digitalWrite(RIGHT_DIR, HIGH);
  
  // Set speed
  analogWrite(LEFT_PWM, NORMAL_SPEED);
  analogWrite(RIGHT_PWM, NORMAL_SPEED);
}


void turnLeft() {
  /*
   * Turn left by slowing/reversing left motor and maintaining right motor.
   * 
   * Requirements: 6.2, 12.2
   */
  // Left motor slow/reverse
  digitalWrite(LEFT_DIR, LOW);
  analogWrite(LEFT_PWM, SLOW_SPEED);
  
  // Right motor forward
  digitalWrite(RIGHT_DIR, HIGH);
  analogWrite(RIGHT_PWM, TURN_SPEED);
}


void turnRight() {
  /*
   * Turn right by slowing/reversing right motor and maintaining left motor.
   * 
   * Requirements: 6.2, 12.2
   */
  // Left motor forward
  digitalWrite(LEFT_DIR, HIGH);
  analogWrite(LEFT_PWM, TURN_SPEED);
  
  // Right motor slow/reverse
  digitalWrite(RIGHT_DIR, LOW);
  analogWrite(RIGHT_PWM, SLOW_SPEED);
}


void stopMotors() {
  /*
   * Stop motors with gradual deceleration.
   * 
   * Requirements: 6.2, 12.2
   */
  // Gradual deceleration
  int currentSpeed = NORMAL_SPEED;
  while (currentSpeed > 0) {
    analogWrite(LEFT_PWM, currentSpeed);
    analogWrite(RIGHT_PWM, currentSpeed);
    currentSpeed -= 20;
    delay(50);
  }
  
  // Full stop
  analogWrite(LEFT_PWM, 0);
  analogWrite(RIGHT_PWM, 0);
}


void emergencyStop() {
  /*
   * Immediate motor cutoff for emergency situations.
   * 
   * Requirements: 6.2, 12.2
   */
  // Immediate stop - no deceleration
  analogWrite(LEFT_PWM, 0);
  analogWrite(RIGHT_PWM, 0);
  
  // Optionally disable motors for extra safety
  // digitalWrite(LEFT_ENABLE, LOW);
  // digitalWrite(RIGHT_ENABLE, LOW);
}
