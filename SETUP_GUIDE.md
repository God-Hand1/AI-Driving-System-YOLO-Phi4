# Complete Setup and Run Guide

## AI Autonomous Vehicle Vision System - Setup Guide

This guide contains **everything** you need to set up and run the AI Autonomous Vehicle Vision System from scratch.

---

## 📋 Table of Contents

1. [System Requirements](#system-requirements)
2. [Prerequisites Installation](#prerequisites-installation)
3. [Project Setup](#project-setup)
4. [Environment Configuration](#environment-configuration)
5. [Dependencies Installation](#dependencies-installation)
6. [YOLO Model Download](#yolo-model-download)
7. [Hardware Setup (Optional)](#hardware-setup-optional)
8. [Running the System](#running-the-system)
9. [Testing](#testing)
10. [Troubleshooting](#troubleshooting)
11. [Configuration Reference](#configuration-reference)

---

## 1. System Requirements

### Minimum Requirements
- **OS**: Linux (Ubuntu 20.04+), macOS (10.15+), or Windows 10/11
- **Python**: 3.8 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space
- **CPU**: Multi-core processor (4+ cores recommended)
- **GPU**: Optional (NVIDIA GPU for faster YOLO inference)

### Optional Hardware
- **Camera**: USB webcam or Raspberry Pi camera
- **Arduino**: Arduino Uno/Mega for motor control
- **Motors**: DC motors with motor driver (L298N or similar)

---

## 2. Prerequisites Installation

### 2.1 Install Python 3.8+

#### Ubuntu/Debian
```bash
# Update package list
sudo apt update

# Install Python 3 and pip
sudo apt install python3 python3-pip python3-venv

# Verify installation
python3 --version  # Should show 3.8 or higher
pip3 --version
```

#### macOS
```bash
# Install Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python
brew install python@3.11

# Verify installation
python3 --version
pip3 --version
```

#### Windows
1. Download Python from [python.org](https://www.python.org/downloads/)
2. Run installer and **check "Add Python to PATH"**
3. Verify in Command Prompt:
   ```cmd
   python --version
   pip --version
   ```

### 2.2 Install Git

#### Ubuntu/Debian
```bash
sudo apt install git
git --version
```

#### macOS
```bash
brew install git
git --version
```

#### Windows
Download and install from [git-scm.com](https://git-scm.com/download/win)

### 2.3 Install System Dependencies

#### Ubuntu/Debian
```bash
# Install OpenCV dependencies
sudo apt install -y \
    libopencv-dev \
    python3-opencv \
    libgl1-mesa-glx \
    libglib2.0-0

# Install camera support
sudo apt install -y \
    v4l-utils \
    libv4l-dev

# Install serial port support
sudo apt install -y \
    python3-serial
```

#### macOS
```bash
# Install OpenCV dependencies
brew install opencv

# Install camera support (built-in)
# No additional packages needed
```

#### Windows
- OpenCV will be installed via pip
- Camera support is built-in
- Serial port support will be installed via pip

---

## 3. Project Setup

### 3.1 Clone Repository

```bash
# Clone the repository
git clone <your-repository-url>
cd autonomous-vehicle-vision

# Verify files
ls -la
```

Expected files:
```
.env.example
.gitignore
README.md
SETUP_GUIDE.md
requirements.txt
arduino_firmware.ino
modular_driver.py
run_test_mode.py
run_simulation.py
config/
src/
tests/
```

### 3.2 Create Virtual Environment

#### Linux/macOS
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Your prompt should now show (venv)
```

#### Windows
```cmd
# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate

# Your prompt should now show (venv)
```

**Important**: Always activate the virtual environment before running the system!

---

## 4. Environment Configuration

### 4.1 Get NVIDIA API Key

1. Go to [NVIDIA NIM](https://build.nvidia.com/)
2. Sign up or log in
3. Navigate to Phi-4 Multimodal model
4. Generate API key
5. Copy the API key (starts with `nvapi-`)

### 4.2 Create .env File

```bash
# Copy the example file
cp .env.example .env

# Edit the .env file
nano .env  # or use any text editor
```

Add your API key:
```bash
# .env file content
NVIDIA_API_KEY=your-actual-api-key-here

# Optional overrides
# API_TIMEOUT=5
# CAMERA_DEVICE_ID=0
# SERIAL_PORT=/dev/ttyUSB0
```

**Example**:
```bash
NVIDIA_API_KEY=nvapi-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz
```

### 4.3 Verify .env File

```bash
# Check file exists
ls -la .env

# Verify content (first 10 characters only)
head -c 20 .env
```

**Security Note**: Never commit the `.env` file to git! It's already in `.gitignore`.

---

## 5. Dependencies Installation

### 5.1 Upgrade pip

```bash
# Upgrade pip to latest version
pip install --upgrade pip
```

### 5.2 Install Python Dependencies

```bash
# Install all dependencies from requirements.txt
pip install -r requirements.txt
```

This will install:
- `ultralytics` - YOLO models (YOLOv8/v11)
- `opencv-python` - Computer vision and camera
- `requests` - HTTP client for API calls
- `pyserial` - Serial communication with Arduino
- `pyyaml` - YAML configuration parsing
- `Pillow` - Image processing
- `numpy` - Numerical operations
- `pytest` - Testing framework
- `hypothesis` - Property-based testing

### 5.3 Verify Installation

```bash
# Test imports
python3 << EOF
import cv2
import yaml
import serial
import requests
from PIL import Image
import numpy as np
from ultralytics import YOLO
print("✅ All dependencies installed successfully!")
EOF
```

Expected output: `✅ All dependencies installed successfully!`

### 5.4 Troubleshooting Dependencies

#### Issue: OpenCV not working
```bash
# Ubuntu/Debian
sudo apt install python3-opencv libopencv-dev

# Reinstall via pip
pip uninstall opencv-python
pip install opencv-python
```

#### Issue: Serial port access denied
```bash
# Linux: Add user to dialout group
sudo usermod -a -G dialout $USER

# Log out and log back in for changes to take effect
```

#### Issue: YOLO model download fails
```bash
# Install with verbose output
pip install ultralytics --verbose

# Or download manually (see section 6)
```

---

## 6. YOLO Model Download

### 6.1 Automatic Download (Recommended)

The system will automatically download the YOLO model on first run, but you can download it manually:

```bash
# Download YOLOv8 nano model (6.3 MB)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# Verify download
ls -lh yolov8n.pt
```

Expected output: `yolov8n.pt` file (~6.3 MB)

### 6.2 Alternative Download Methods

#### Using curl
```bash
curl -L -o yolov8n.pt https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

#### Using Python
```python
from ultralytics import YOLO

# This will auto-download the model
model = YOLO('yolov8n.pt')
print("✅ Model downloaded successfully!")
```

#### Manual Download
1. Go to [Ultralytics Releases](https://github.com/ultralytics/assets/releases)
2. Download `yolov8n.pt`
3. Place in project root directory

### 6.3 Other YOLO Models (Optional)

You can use different YOLO models for different performance/accuracy trade-offs:

```bash
# YOLOv8 Nano (fastest, lowest accuracy) - 6.3 MB
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# YOLOv8 Small (balanced) - 22 MB
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt

# YOLOv8 Medium (better accuracy) - 52 MB
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt

# YOLOv8 Large (high accuracy) - 87 MB
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8l.pt

# YOLOv8 Extra Large (best accuracy, slowest) - 136 MB
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt
```

Update `config/default_config.yaml` to use different model:
```yaml
yolo:
  model_path: "yolov8s.pt"  # Change to your preferred model
```

---

## 7. Hardware Setup (Optional)

### 7.1 Camera Setup

#### USB Webcam (Linux)
```bash
# List available cameras
ls /dev/video*

# Test camera
python3 -c "import cv2; cap = cv2.VideoCapture(0); print('✅ Camera OK' if cap.isOpened() else '❌ Camera FAIL')"

# If permission denied
sudo usermod -a -G video $USER
# Log out and log back in
```

#### USB Webcam (macOS)
```bash
# Test camera
python3 -c "import cv2; cap = cv2.VideoCapture(0); print('✅ Camera OK' if cap.isOpened() else '❌ Camera FAIL')"

# Grant camera permissions in System Preferences > Security & Privacy
```

#### USB Webcam (Windows)
```cmd
# Test camera
python -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'FAIL')"

# Grant camera permissions in Settings > Privacy > Camera
```

#### Raspberry Pi Camera
```bash
# Enable camera interface
sudo raspi-config
# Navigate to: Interface Options > Camera > Enable

# Test camera
raspistill -o test.jpg

# Update config to use Pi camera
# Edit config/default_config.yaml:
# camera:
#   device_id: 0  # Usually 0 for Pi camera
```

### 7.2 Arduino Setup

#### Install Arduino IDE
1. Download from [arduino.cc](https://www.arduino.cc/en/software)
2. Install Arduino IDE
3. Connect Arduino via USB

#### Upload Firmware
1. Open Arduino IDE
2. Open `arduino_firmware.ino` from project directory
3. Select board: Tools > Board > Arduino Uno (or your board)
4. Select port: Tools > Port > /dev/ttyUSB0 (or COM3 on Windows)
5. Click Upload button
6. Wait for "Done uploading" message

#### Verify Upload
```bash
# Linux: Check serial port
ls /dev/ttyUSB* /dev/ttyACM*

# Test serial communication
python3 << EOF
import serial
import time
ser = serial.Serial('/dev/ttyUSB0', 9600, timeout=1)
time.sleep(2)
ser.write(b'F\n')
response = ser.readline()
print(f"Response: {response}")
ser.close()
EOF
```

#### Motor Connections

Connect motors to Arduino according to this pinout:

```
Arduino Pin  →  Motor Driver  →  Motor
─────────────────────────────────────────
PWM 5        →  Left Speed    →  Left Motor
Pin 6        →  Left Direction
Pin 7        →  Left Enable

PWM 9        →  Right Speed   →  Right Motor
Pin 10       →  Right Direction
Pin 8        →  Right Enable
```

**Motor Driver Connections** (L298N example):
```
Arduino 5V   →  Motor Driver 5V
Arduino GND  →  Motor Driver GND
Arduino Pin 5  →  ENA (Left Enable)
Arduino Pin 6  →  IN1 (Left Direction 1)
Arduino Pin 7  →  IN2 (Left Direction 2)
Arduino Pin 9  →  ENB (Right Enable)
Arduino Pin 10 →  IN3 (Right Direction 1)
Arduino Pin 8  →  IN4 (Right Direction 2)

Motor Driver OUT1/OUT2 → Left Motor
Motor Driver OUT3/OUT4 → Right Motor
External Power Supply → Motor Driver 12V input
```

### 7.3 Update Configuration

Edit `config/default_config.yaml`:

```yaml
camera:
  device_id: 0  # Change if using different camera

hardware:
  serial_port: "/dev/ttyUSB0"  # Linux
  # serial_port: "COM3"        # Windows
  # serial_port: "/dev/cu.usbserial-0001"  # macOS
  baud_rate: 9600
  test_mode: false  # Set to false for real hardware
```

---

## 8. Running the System

### 8.1 Test Mode (No Hardware Required)

Perfect for testing without camera or Arduino:

```bash
# Activate virtual environment (if not already)
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Run test mode
python3 run_test_mode.py
```

Expected output:
```
╔══════════════════════════════════════════════════════════════════════╗
║   AI AUTONOMOUS VEHICLE VISION SYSTEM - TEST MODE                    ║
╚══════════════════════════════════════════════════════════════════════╝

Running in TEST MODE:
  • No hardware required (Arduino, camera)
  • Simulated commands and detections
  • Perfect for testing software logic

Press Ctrl+C to stop
══════════════════════════════════════════════════════════════════════

📋 Loading configuration: config/default_config.yaml
✅ Configuration loaded

🚀 Initializing Vision System...
✅ Vision System initialized

▶️  Starting Vision System...
✅ Vision System running

══════════════════════════════════════════════════════════════════════
SYSTEM STATUS: RUNNING
══════════════════════════════════════════════════════════════════════

📊 Monitor the system:
   • Log file: logs/vision_system.log
   • Fast Stream: YOLO detection on every frame
   • Smart Stream: Phi-4 reasoning every 10 frames
   • Command Execution: Hardware updates at 10 Hz

Press Ctrl+C to stop gracefully
```

### 8.2 Simulation Mode

Runs with synthetic data, no camera needed:

```bash
python3 run_simulation.py
```

### 8.3 Production Mode (With Hardware)

Requires camera and optionally Arduino:

```bash
# Update config first
nano config/default_config.yaml
# Set test_mode: false in both hardware and system sections

# Run production mode
python3 modular_driver.py
```

Expected output:
```
[2026-01-23 10:00:00] SYSTEM  | Vision System started successfully
[2026-01-23 10:00:01] YOLO    | Frame 30: 2 objects detected, safe: YES (29.5 FPS)
[2026-01-23 10:00:02] PHI-4   | Command: MOVE_FORWARD (latency: 1.2s)
[2026-01-23 10:00:03] COMMAND | Sent: MOVE_FORWARD → ACK
```

### 8.4 Command Line Options

```bash
# Run with custom configuration
python3 modular_driver.py --config my_config.yaml

# Run with verbose logging (DEBUG level)
python3 modular_driver.py --verbose

# Run in test mode (override config)
python3 modular_driver.py --test-mode

# Combine options
python3 modular_driver.py --config my_config.yaml --verbose
```

### 8.5 Stopping the System

Press `Ctrl+C` to stop gracefully. The system will:
1. Stop all processing threads
2. Send final STOP command to hardware
3. Release camera and serial port
4. Close log files
5. Exit cleanly

---

## 9. Testing

### 9.1 Run System Tests

```bash
# Activate virtual environment
source venv/bin/activate

# Run component tests
python3 test_system.py
```

Expected output:
```
══════════════════════════════════════════════════════════════════════
AI AUTONOMOUS VEHICLE VISION SYSTEM - COMPONENT TESTS
══════════════════════════════════════════════════════════════════════

══════════════════════════════════════════════════════════════════════
TESTING MODULE IMPORTS
══════════════════════════════════════════════════════════════════════
  ✓ NumPy           - OK
  ✓ OpenCV          - OK
  ✓ PyYAML          - OK
  ✓ PySerial        - OK
  ✓ Requests        - OK
  ✓ Pillow          - OK

══════════════════════════════════════════════════════════════════════
TESTING YOLO MODEL
══════════════════════════════════════════════════════════════════════
  Loading model: yolov8n.pt
  ✓ Model loaded successfully
  Testing inference on dummy image...
  ✓ Inference successful

══════════════════════════════════════════════════════════════════════
TEST SUMMARY
══════════════════════════════════════════════════════════════════════
  ✓ PASS   - Module Imports
  ✓ PASS   - YOLO Model
  ✓ PASS   - Configuration
  ✓ PASS   - Data Models
  ✓ PASS   - YOLO Detector
  ✓ PASS   - Command Prioritizer
  ✓ PASS   - Phi-4 Reasoner

  Total: 7/7 tests passed

  🎉 All tests passed! System is ready to run.
```

### 9.2 Run Unit Tests

```bash
# Install pytest if not already installed
pip install pytest pytest-cov

# Run all unit tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_yolo_detector.py -v
```

### 9.3 Run Property-Based Tests

```bash
# Run property tests
pytest tests/test_yolo_detector_properties.py -v
pytest tests/test_models_properties.py -v
```

---

## 10. Troubleshooting

### 10.1 Common Issues

#### Issue: "ModuleNotFoundError: No module named 'cv2'"
**Solution**:
```bash
# Activate virtual environment
source venv/bin/activate

# Reinstall OpenCV
pip install opencv-python

# If still fails, install system package
sudo apt install python3-opencv  # Ubuntu/Debian
```

#### Issue: "NVIDIA_API_KEY not found"
**Solution**:
```bash
# Check .env file exists
ls -la .env

# Verify content
cat .env | grep NVIDIA_API_KEY

# If missing, create it
cp .env.example .env
nano .env  # Add your API key
```

#### Issue: "Camera not found" or "Cannot open camera"
**Solution**:
```bash
# List available cameras
ls /dev/video*

# Test camera
python3 -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"

# Fix permissions
sudo usermod -a -G video $USER
# Log out and log back in

# Try different device ID
# Edit config/default_config.yaml:
# camera:
#   device_id: 1  # Try 1, 2, etc.
```

#### Issue: "Serial port permission denied"
**Solution**:
```bash
# Linux: Add user to dialout group
sudo usermod -a -G dialout $USER

# Check current groups
groups

# Log out and log back in

# Or run with sudo (not recommended)
sudo python3 modular_driver.py
```

#### Issue: "YOLO model not found"
**Solution**:
```bash
# Download model manually
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# Verify file exists
ls -lh yolov8n.pt

# Check config points to correct file
grep "model_path" config/default_config.yaml
```

#### Issue: "API request failed: 500 Server Error"
**Solution**:
- This is normal - NVIDIA API sometimes has issues
- System will use fallback command (cached or STOP)
- Check API key is valid at [build.nvidia.com](https://build.nvidia.com/)
- Wait a few minutes and try again

#### Issue: "Safety buffer violation" warnings
**Solution**:
- This is normal - YOLO detected objects too close
- System is working correctly (triggering EMERGENCY_STOP)
- Point camera at empty space to test normal navigation
- Adjust safety buffer in config:
  ```yaml
  yolo:
    safety_buffer_pixels: 100  # Reduce from 150
  ```

### 10.2 Log Files

Check logs for detailed error information:

```bash
# View latest logs
tail -f logs/vision_system.log

# View errors only
tail -f logs/vision_system.log | grep ERROR

# View last 100 lines
tail -n 100 logs/vision_system.log

# Search for specific error
grep "Camera" logs/vision_system.log
```

### 10.3 Reset and Clean Start

```bash
# Deactivate virtual environment
deactivate

# Remove virtual environment
rm -rf venv/

# Remove logs
rm -rf logs/

# Remove Python cache
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -type f -name "*.pyc" -delete

# Start fresh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 test_system.py
```

---

## 11. Configuration Reference

### 11.1 Complete Configuration File

`config/default_config.yaml`:

```yaml
# Camera Configuration
camera:
  device_id: 0                    # Camera device ID (0 for default)
  buffer_size: 10                 # Frame buffer size
  reconnect_interval: 5.0         # Seconds between reconnection attempts
  max_reconnect_attempts: 10      # Maximum reconnection attempts
  frame_timeout: 1.0              # Frame capture timeout in seconds

# YOLO Object Detection Configuration
yolo:
  model_path: "yolov8n.pt"        # Path to YOLO model file
  safety_buffer_pixels: 150       # Minimum safe distance in pixels
  confidence_threshold: 0.5       # Minimum confidence (0.0 to 1.0)

# Phi-4 Cloud Reasoning Configuration
phi4:
  api_key: "${NVIDIA_API_KEY}"    # From .env file
  api_endpoint: "https://integrate.api.nvidia.com/v1/chat/completions"
  timeout_seconds: 5              # Request timeout
  frame_interval: 10              # Process every Nth frame
  max_retries: 3                  # Retry attempts for failures
  retry_delay: 2.0                # Initial retry delay (exponential backoff)
  circuit_breaker_threshold: 5    # Failures before circuit opens
  circuit_breaker_timeout: 60     # Seconds before circuit resets

# Hardware Communication Configuration
hardware:
  serial_port: "/dev/ttyUSB0"     # Serial port (Linux: /dev/ttyUSB0, Windows: COM3)
  baud_rate: 9600                 # Serial baud rate
  command_timeout: 0.5            # Command acknowledgment timeout
  test_mode: true                 # Set false for real hardware

# System Configuration
system:
  command_timeout_seconds: 2.0    # Command staleness timeout
  log_file: "logs/vision_system.log"  # Log file path
  log_max_bytes: 10485760         # Max log file size (10MB)
  log_backup_count: 5             # Number of backup log files
  test_mode: true                 # Set false for production
  enable_metrics: true            # Enable performance metrics
  metrics_interval: 10.0          # Metrics logging interval
  watchdog_interval: 5.0          # Thread health check interval
  structured_logging: false       # Use JSON logging (for production)
```

### 11.2 Environment Variables

`.env` file:

```bash
# Required
NVIDIA_API_KEY=your-api-key-here

# Optional overrides
API_TIMEOUT=5
CAMERA_DEVICE_ID=0
SERIAL_PORT=/dev/ttyUSB0
```

### 11.3 Performance Tuning

#### For Higher FPS
```yaml
camera:
  buffer_size: 5  # Reduce buffer

yolo:
  model_path: "yolov8n.pt"  # Use nano model (fastest)

phi4:
  frame_interval: 20  # Process less frequently
```

#### For Better Accuracy
```yaml
yolo:
  model_path: "yolov8m.pt"  # Use medium model
  confidence_threshold: 0.7  # Higher threshold

phi4:
  frame_interval: 5  # Process more frequently
```

#### For Lower Memory Usage
```yaml
camera:
  buffer_size: 5  # Smaller buffer

yolo:
  model_path: "yolov8n.pt"  # Smallest model
```

---

## 12. Quick Reference

### Essential Commands

```bash
# Setup
cp .env.example .env
nano .env  # Add API key
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# Run
python3 test_system.py        # Test components
python3 run_test_mode.py      # Test mode (no hardware)
python3 run_simulation.py     # Simulation mode
python3 modular_driver.py     # Production mode

# Monitor
tail -f logs/vision_system.log

# Stop
Ctrl+C
```

### File Locations

```
.env                          # API keys (create from .env.example)
config/default_config.yaml    # System configuration
logs/vision_system.log        # System logs
yolov8n.pt                    # YOLO model (download)
src/                          # Source code
tests/                        # Test files
```

### Support

- **Documentation**: README.md, PRODUCTION_DEPLOYMENT.md
- **Issues**: Check logs in `logs/vision_system.log`
- **Configuration**: `config/default_config.yaml`
- **Testing**: `python3 test_system.py`

---

## ✅ Setup Complete!

If you've followed all steps, your system should be ready to run!

**Quick Test**:
```bash
source venv/bin/activate
python3 test_system.py
```

If all tests pass (7/7), you're ready to go! 🎉

**Next Steps**:
1. Run test mode: `python3 run_test_mode.py`
2. Check logs: `tail -f logs/vision_system.log`
3. Configure for your hardware
4. Run production mode: `python3 modular_driver.py`

---

**Version**: 2.0.0
**Last Updated**: January 23, 2026
**Status**: Production-Ready ✅
