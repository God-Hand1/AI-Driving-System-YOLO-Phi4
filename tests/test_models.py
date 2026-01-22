"""
Unit tests for core data models.

Tests the basic functionality of Frame, Detection, BoundingBox,
NavigationCommand, and Config dataclasses.
"""

import pytest
import numpy as np
import time
from src.models import (
    Frame,
    Detection,
    BoundingBox,
    NavigationCommand,
    CameraConfig,
    YOLOConfig,
    Phi4Config,
    HardwareConfig,
    SystemConfig,
    Config
)


class TestBoundingBox:
    """Test BoundingBox dataclass and properties."""
    
    def test_bounding_box_creation(self):
        """Test basic BoundingBox creation."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.x1 == 10
        assert bbox.y1 == 20
        assert bbox.x2 == 100
        assert bbox.y2 == 200
    
    def test_bottom_property(self):
        """Test bottom property returns y2."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.bottom == 200
    
    def test_center_x_property(self):
        """Test center_x property calculates correctly."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.center_x == 55  # (10 + 100) // 2
    
    def test_width_property(self):
        """Test width property calculates correctly."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.width == 90  # 100 - 10
    
    def test_height_property(self):
        """Test height property calculates correctly."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.height == 180  # 200 - 20


class TestDetection:
    """Test Detection dataclass."""
    
    def test_detection_creation(self):
        """Test basic Detection creation."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        timestamp = time.time()
        detection = Detection(
            class_name="car",
            confidence=0.95,
            bbox=bbox,
            pixel_distance=280,
            timestamp=timestamp
        )
        assert detection.class_name == "car"
        assert detection.confidence == 0.95
        assert detection.bbox == bbox
        assert detection.pixel_distance == 280
        assert detection.timestamp == timestamp


class TestFrame:
    """Test Frame dataclass."""
    
    def test_frame_creation(self):
        """Test basic Frame creation."""
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        timestamp = time.time()
        frame = Frame(image=image, timestamp=timestamp, frame_id=1)
        assert frame.image.shape == (480, 640, 3)
        assert frame.timestamp == timestamp
        assert frame.frame_id == 1


class TestNavigationCommand:
    """Test NavigationCommand enum."""
    
    def test_all_commands_exist(self):
        """Test all navigation commands are defined."""
        assert NavigationCommand.MOVE_FORWARD.value == "MOVE_FORWARD"
        assert NavigationCommand.TURN_LEFT.value == "TURN_LEFT"
        assert NavigationCommand.TURN_RIGHT.value == "TURN_RIGHT"
        assert NavigationCommand.STOP.value == "STOP"
        assert NavigationCommand.EMERGENCY_STOP.value == "EMERGENCY_STOP"
    
    def test_command_comparison(self):
        """Test navigation commands can be compared."""
        cmd1 = NavigationCommand.MOVE_FORWARD
        cmd2 = NavigationCommand.MOVE_FORWARD
        cmd3 = NavigationCommand.STOP
        assert cmd1 == cmd2
        assert cmd1 != cmd3


class TestConfigDataclasses:
    """Test configuration dataclasses."""
    
    def test_camera_config_defaults(self):
        """Test CameraConfig default values."""
        config = CameraConfig()
        assert config.device_id == 0
        assert config.buffer_size == 10
    
    def test_camera_config_custom(self):
        """Test CameraConfig with custom values."""
        config = CameraConfig(device_id=1, buffer_size=20)
        assert config.device_id == 1
        assert config.buffer_size == 20
    
    def test_yolo_config_defaults(self):
        """Test YOLOConfig default values."""
        config = YOLOConfig()
        assert config.model_path == "yolov8n.pt"
        assert config.safety_buffer_pixels == 150
        assert config.confidence_threshold == 0.5
    
    def test_phi4_config_required_api_key(self):
        """Test Phi4Config requires api_key."""
        config = Phi4Config(api_key="test-key")
        assert config.api_key == "test-key"
        assert config.timeout_seconds == 5
        assert config.frame_interval == 10
    
    def test_hardware_config_defaults(self):
        """Test HardwareConfig default values."""
        config = HardwareConfig()
        assert config.serial_port == "/dev/ttyUSB0"
        assert config.baud_rate == 9600
        assert config.command_timeout == 0.5
    
    def test_system_config_defaults(self):
        """Test SystemConfig default values."""
        config = SystemConfig()
        assert config.command_timeout_seconds == 2.0
        assert config.log_file == "logs/vision_system.log"
        assert config.log_max_bytes == 10485760
        assert config.log_backup_count == 5
    
    def test_complete_config_creation(self):
        """Test creating a complete Config object."""
        config = Config(
            camera=CameraConfig(),
            yolo=YOLOConfig(),
            phi4=Phi4Config(api_key="test-key"),
            hardware=HardwareConfig(),
            system=SystemConfig()
        )
        assert isinstance(config.camera, CameraConfig)
        assert isinstance(config.yolo, YOLOConfig)
        assert isinstance(config.phi4, Phi4Config)
        assert isinstance(config.hardware, HardwareConfig)
        assert isinstance(config.system, SystemConfig)
