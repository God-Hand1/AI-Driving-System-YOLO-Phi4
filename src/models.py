"""
Core data models for the AI Autonomous Vehicle Vision System.

This module defines the fundamental data structures used throughout the system:
- Frame: Represents a single camera frame
- BoundingBox: Represents object detection bounding boxes
- Detection: Represents a detected object with metadata
- NavigationCommand: Enum for vehicle navigation commands
- Config: Configuration dataclasses for system parameters
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
else:
    # Make numpy optional for testing config manager
    try:
        import numpy as np
    except ImportError:
        # Create a dummy numpy module for type annotations
        class _DummyNumpy:
            ndarray = Any
        np = _DummyNumpy()  # type: ignore


class NavigationCommand(Enum):
    """Navigation commands for vehicle control.
    
    These commands are sent to the Arduino motor controller to control
    the vehicle's movement. EMERGENCY_STOP has the highest priority.
    """
    MOVE_FORWARD = "MOVE_FORWARD"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STOP = "STOP"
    EMERGENCY_STOP = "EMERGENCY_STOP"


@dataclass
class BoundingBox:
    """Bounding box coordinates for object detection.
    
    Coordinates are in pixel space with origin at top-left.
    
    Attributes:
        x1: Top-left x coordinate
        y1: Top-left y coordinate
        x2: Bottom-right x coordinate
        y2: Bottom-right y coordinate
    """
    x1: int
    y1: int
    x2: int
    y2: int
    
    @property
    def bottom(self) -> int:
        """Get the bottom y-coordinate of the bounding box."""
        return self.y2
    
    @property
    def center_x(self) -> int:
        """Get the center x-coordinate of the bounding box."""
        return (self.x1 + self.x2) // 2
    
    @property
    def width(self) -> int:
        """Get the width of the bounding box."""
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        """Get the height of the bounding box."""
        return self.y2 - self.y1


@dataclass
class Detection:
    """Represents a single object detection from YOLO.
    
    Attributes:
        class_name: Name of the detected object class (e.g., 'car', 'person')
        confidence: Detection confidence score (0.0 to 1.0)
        bbox: Bounding box coordinates
        pixel_distance: Distance from vehicle to object in pixels
        timestamp: Unix timestamp when detection was made
    """
    class_name: str
    confidence: float
    bbox: BoundingBox
    pixel_distance: int
    timestamp: float


@dataclass
class Frame:
    """Represents a single camera frame.
    
    Attributes:
        image: OpenCV image in BGR format (numpy array)
        timestamp: Unix timestamp when frame was captured
        frame_id: Sequential frame number for tracking
    """
    image: np.ndarray
    timestamp: float
    frame_id: int


# Configuration dataclasses

@dataclass
class CameraConfig:
    """Configuration for camera capture.
    
    Attributes:
        device_id: Camera device ID (0 for default camera)
        buffer_size: Maximum number of frames to buffer
        reconnect_interval: Seconds between reconnection attempts
        max_reconnect_attempts: Maximum reconnection attempts (0 = infinite)
        frame_timeout: Timeout for frame capture in seconds
    """
    device_id: int = 0
    buffer_size: int = 10
    reconnect_interval: float = 5.0
    max_reconnect_attempts: int = 10
    frame_timeout: float = 1.0


@dataclass
class YOLOConfig:
    """Configuration for YOLO object detection.
    
    Attributes:
        model_path: Path to YOLO model file (e.g., 'yolov8n.pt')
        safety_buffer_pixels: Minimum safe distance in pixels
        confidence_threshold: Minimum confidence for detections (0.0 to 1.0)
    """
    model_path: str = "yolov8n.pt"
    safety_buffer_pixels: int = 150
    confidence_threshold: float = 0.5


@dataclass
class Phi4Config:
    """Configuration for Phi-4 cloud reasoning.
    
    Attributes:
        api_key: NVIDIA NIM API key (use environment variable)
        api_endpoint: API endpoint URL
        timeout_seconds: Request timeout in seconds
        frame_interval: Process every Nth frame
        max_retries: Maximum retry attempts for transient failures
        retry_delay: Initial retry delay in seconds (exponential backoff)
        circuit_breaker_threshold: Failures before circuit breaker opens
        circuit_breaker_timeout: Seconds before circuit breaker resets
    """
    api_key: str = ""
    api_endpoint: str = "https://integrate.api.nvidia.com/v1/chat/completions"
    timeout_seconds: float = 5.0
    frame_interval: int = 10
    max_retries: int = 3
    retry_delay: float = 2.0
    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout: float = 60.0
    api_key: str
    api_endpoint: str = "https://integrate.api.nvidia.com/v1/chat/completions"
    timeout_seconds: int = 5
    frame_interval: int = 10


@dataclass
class HardwareConfig:
    """Configuration for Arduino hardware communication.
    
    Attributes:
        serial_port: Serial port name (e.g., '/dev/ttyUSB0' or 'COM3')
        baud_rate: Serial communication baud rate
        command_timeout: Timeout for command acknowledgment in seconds
        test_mode: If True, run without hardware (simulation mode)
    """
    serial_port: str = "/dev/ttyUSB0"
    baud_rate: int = 9600
    command_timeout: float = 0.5
    test_mode: bool = False


@dataclass
class SystemConfig:
    """Configuration for overall system behavior.
    
    Attributes:
        command_timeout_seconds: Timeout for command staleness
        log_file: Path to log file
        log_max_bytes: Maximum log file size in bytes
        log_backup_count: Number of backup log files to keep
        test_mode: If True, run in test mode (no hardware required)
        enable_metrics: Enable performance metrics collection
        metrics_interval: Seconds between metrics logging
        watchdog_interval: Seconds between thread health checks
        structured_logging: Use JSON structured logging
    """
    command_timeout_seconds: float = 2.0
    log_file: str = "logs/vision_system.log"
    log_max_bytes: int = 10485760  # 10MB
    log_backup_count: int = 5
    test_mode: bool = False
    enable_metrics: bool = True
    metrics_interval: float = 10.0
    watchdog_interval: float = 5.0
    structured_logging: bool = False


@dataclass
class Config:
    """Complete system configuration.
    
    Attributes:
        camera: Camera configuration
        yolo: YOLO detector configuration
        phi4: Phi-4 reasoner configuration
        hardware: Hardware controller configuration
        system: System-level configuration
    """
    camera: CameraConfig
    yolo: YOLOConfig
    phi4: Phi4Config
    hardware: HardwareConfig
    system: SystemConfig
