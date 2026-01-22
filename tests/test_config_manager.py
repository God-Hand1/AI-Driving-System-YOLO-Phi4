"""
Unit tests for ConfigManager.

Tests the configuration loading and parsing functionality to ensure
YAML files are correctly loaded and converted to Config dataclasses.
"""

import pytest
import tempfile
import os
from pathlib import Path
from src.config_manager import ConfigManager, ConfigurationError
from src.models import (
    Config,
    CameraConfig,
    YOLOConfig,
    Phi4Config,
    HardwareConfig,
    SystemConfig
)


class TestConfigManager:
    """Test suite for ConfigManager class."""
    
    def test_load_valid_config(self):
        """Test loading a valid configuration file."""
        # Use the existing default config file
        config_path = "config/default_config.yaml"
        
        config = ConfigManager.load_config(config_path)
        
        # Verify config is a Config object
        assert isinstance(config, Config)
        
        # Verify all sub-configs are present
        assert isinstance(config.camera, CameraConfig)
        assert isinstance(config.yolo, YOLOConfig)
        assert isinstance(config.phi4, Phi4Config)
        assert isinstance(config.hardware, HardwareConfig)
        assert isinstance(config.system, SystemConfig)
        
        # Verify some specific values from default config
        assert config.camera.device_id == 0
        assert config.camera.buffer_size == 10
        assert config.yolo.model_path == "yolov8n.pt"
        assert config.yolo.safety_buffer_pixels == 150
        assert config.yolo.confidence_threshold == 0.5
        assert config.phi4.frame_interval == 10
        assert config.phi4.timeout_seconds == 5
        assert config.hardware.baud_rate == 9600
        assert config.system.command_timeout_seconds == 2.0
    
    def test_load_config_file_not_found(self):
        """Test that FileNotFoundError is raised for non-existent file."""
        with pytest.raises(FileNotFoundError):
            ConfigManager.load_config("nonexistent_config.yaml")
    
    def test_load_config_empty_file(self):
        """Test that ConfigurationError is raised for empty file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            # Write empty file
            f.write("")
        
        try:
            with pytest.raises(ConfigurationError, match="Configuration file is empty"):
                ConfigManager.load_config(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_load_config_invalid_yaml(self):
        """Test that ConfigurationError is raised for invalid YAML."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            # Write invalid YAML
            f.write("invalid: yaml: content: [")
        
        try:
            with pytest.raises(ConfigurationError, match="Failed to parse YAML"):
                ConfigManager.load_config(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_load_config_missing_yolo_model_path(self):
        """Test that ConfigurationError is raised when YOLO model_path is missing."""
        config_content = """
camera:
  device_id: 0
  buffer_size: 10

yolo:
  safety_buffer_pixels: 150
  confidence_threshold: 0.5

phi4:
  api_key: "test-key"
  api_endpoint: "https://test.api.com"
  timeout_seconds: 5
  frame_interval: 10

hardware:
  serial_port: "/dev/ttyUSB0"
  baud_rate: 9600
  command_timeout: 0.5

system:
  command_timeout_seconds: 2.0
  log_file: "logs/test.log"
  log_max_bytes: 10485760
  log_backup_count: 5
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            f.write(config_content)
        
        try:
            with pytest.raises(ConfigurationError, match="model_path"):
                ConfigManager.load_config(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_load_config_missing_phi4_api_key(self):
        """Test that ConfigurationError is raised when Phi-4 api_key is missing."""
        config_content = """
camera:
  device_id: 0
  buffer_size: 10

yolo:
  model_path: "yolov8n.pt"
  safety_buffer_pixels: 150
  confidence_threshold: 0.5

phi4:
  api_endpoint: "https://test.api.com"
  timeout_seconds: 5
  frame_interval: 10

hardware:
  serial_port: "/dev/ttyUSB0"
  baud_rate: 9600
  command_timeout: 0.5

system:
  command_timeout_seconds: 2.0
  log_file: "logs/test.log"
  log_max_bytes: 10485760
  log_backup_count: 5
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            f.write(config_content)
        
        try:
            with pytest.raises(ConfigurationError, match="api_key"):
                ConfigManager.load_config(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_load_config_with_defaults(self):
        """Test that default values are used when optional fields are missing."""
        config_content = """
camera:
  device_id: 1

yolo:
  model_path: "yolov8s.pt"

phi4:
  api_key: "test-key-123"

hardware:
  serial_port: "/dev/ttyUSB1"

system:
  log_file: "logs/custom.log"
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            f.write(config_content)
        
        try:
            config = ConfigManager.load_config(temp_path)
            
            # Verify custom values
            assert config.camera.device_id == 1
            assert config.yolo.model_path == "yolov8s.pt"
            assert config.phi4.api_key == "test-key-123"
            assert config.hardware.serial_port == "/dev/ttyUSB1"
            assert config.system.log_file == "logs/custom.log"
            
            # Verify defaults are used for missing fields
            assert config.camera.buffer_size == 10  # default
            assert config.yolo.safety_buffer_pixels == 150  # default
            assert config.yolo.confidence_threshold == 0.5  # default
            assert config.phi4.timeout_seconds == 5  # default
            assert config.phi4.frame_interval == 10  # default
            assert config.hardware.baud_rate == 9600  # default
            assert config.hardware.command_timeout == 0.5  # default
            assert config.system.command_timeout_seconds == 2.0  # default
            assert config.system.log_max_bytes == 10485760  # default
            assert config.system.log_backup_count == 5  # default
        finally:
            os.unlink(temp_path)
    
    def test_load_config_custom_values(self):
        """Test loading configuration with all custom values."""
        config_content = """
camera:
  device_id: 2
  buffer_size: 20

yolo:
  model_path: "yolov8m.pt"
  safety_buffer_pixels: 200
  confidence_threshold: 0.7

phi4:
  api_key: "custom-api-key"
  api_endpoint: "https://custom.api.com/v1/chat"
  timeout_seconds: 10
  frame_interval: 5

hardware:
  serial_port: "COM3"
  baud_rate: 115200
  command_timeout: 1.0

system:
  command_timeout_seconds: 3.0
  log_file: "logs/custom_system.log"
  log_max_bytes: 20971520
  log_backup_count: 10
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            f.write(config_content)
        
        try:
            config = ConfigManager.load_config(temp_path)
            
            # Verify all custom values
            assert config.camera.device_id == 2
            assert config.camera.buffer_size == 20
            assert config.yolo.model_path == "yolov8m.pt"
            assert config.yolo.safety_buffer_pixels == 200
            assert config.yolo.confidence_threshold == 0.7
            assert config.phi4.api_key == "custom-api-key"
            assert config.phi4.api_endpoint == "https://custom.api.com/v1/chat"
            assert config.phi4.timeout_seconds == 10
            assert config.phi4.frame_interval == 5
            assert config.hardware.serial_port == "COM3"
            assert config.hardware.baud_rate == 115200
            assert config.hardware.command_timeout == 1.0
            assert config.system.command_timeout_seconds == 3.0
            assert config.system.log_file == "logs/custom_system.log"
            assert config.system.log_max_bytes == 20971520
            assert config.system.log_backup_count == 10
        finally:
            os.unlink(temp_path)
    
    def test_load_config_missing_sections(self):
        """Test that default configs are created for missing sections."""
        config_content = """
yolo:
  model_path: "yolov8n.pt"

phi4:
  api_key: "test-key"
"""
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
            f.write(config_content)
        
        try:
            config = ConfigManager.load_config(temp_path)
            
            # Verify that missing sections get default values
            assert config.camera.device_id == 0
            assert config.camera.buffer_size == 10
            assert config.hardware.serial_port == "/dev/ttyUSB0"
            assert config.hardware.baud_rate == 9600
            assert config.system.command_timeout_seconds == 2.0
        finally:
            os.unlink(temp_path)


class TestConfigValidation:
    """Test suite for configuration validation."""
    
    def test_validate_valid_config(self):
        """Test that a valid configuration passes validation."""
        config_path = "config/default_config.yaml"
        config = ConfigManager.load_config(config_path)
        
        # Should not raise any exception
        ConfigManager.validate_config(config)
    
    def test_validate_negative_camera_device_id(self):
        """Test that negative camera device_id raises error."""
        config = Config(
            camera=CameraConfig(device_id=-1, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="device_id must be non-negative"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_camera_buffer_size(self):
        """Test that zero camera buffer_size raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=0),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="buffer_size must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_empty_yolo_model_path(self):
        """Test that empty YOLO model_path raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="model_path cannot be empty"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_safety_buffer(self):
        """Test that zero safety_buffer_pixels raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=0, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="safety_buffer_pixels must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_negative_safety_buffer(self):
        """Test that negative safety_buffer_pixels raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=-10, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="safety_buffer_pixels must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_confidence_threshold_too_low(self):
        """Test that confidence_threshold < 0.0 raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=-0.1),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="confidence_threshold must be between 0.0 and 1.0"):
            ConfigManager.validate_config(config)
    
    def test_validate_confidence_threshold_too_high(self):
        """Test that confidence_threshold > 1.0 raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=1.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="confidence_threshold must be between 0.0 and 1.0"):
            ConfigManager.validate_config(config)
    
    def test_validate_empty_phi4_api_key(self):
        """Test that empty Phi4 api_key raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="api_key cannot be empty"):
            ConfigManager.validate_config(config)
    
    def test_validate_empty_phi4_api_endpoint(self):
        """Test that empty Phi4 api_endpoint raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="api_endpoint cannot be empty"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_phi4_timeout(self):
        """Test that zero Phi4 timeout_seconds raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=0, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="timeout_seconds must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_negative_phi4_timeout(self):
        """Test that negative Phi4 timeout_seconds raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=-5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="timeout_seconds must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_frame_interval(self):
        """Test that zero frame_interval raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=0),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="frame_interval must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_empty_serial_port(self):
        """Test that empty serial_port raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="serial_port cannot be empty"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_baud_rate(self):
        """Test that zero baud_rate raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=0, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="baud_rate must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_hardware_command_timeout(self):
        """Test that zero hardware command_timeout raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="command_timeout must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_system_command_timeout(self):
        """Test that zero system command_timeout_seconds raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=0, log_file="test.log", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="command_timeout_seconds must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_empty_log_file(self):
        """Test that empty log_file raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="", log_max_bytes=1000, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="log_file cannot be empty"):
            ConfigManager.validate_config(config)
    
    def test_validate_zero_log_max_bytes(self):
        """Test that zero log_max_bytes raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=0, log_backup_count=5)
        )
        
        with pytest.raises(ConfigurationError, match="log_max_bytes must be positive"):
            ConfigManager.validate_config(config)
    
    def test_validate_negative_log_backup_count(self):
        """Test that negative log_backup_count raises error."""
        config = Config(
            camera=CameraConfig(device_id=0, buffer_size=10),
            yolo=YOLOConfig(model_path="test.pt", safety_buffer_pixels=150, confidence_threshold=0.5),
            phi4=Phi4Config(api_key="test-key", api_endpoint="https://test.com", timeout_seconds=5, frame_interval=10),
            hardware=HardwareConfig(serial_port="/dev/ttyUSB0", baud_rate=9600, command_timeout=0.5),
            system=SystemConfig(command_timeout_seconds=2.0, log_file="test.log", log_max_bytes=1000, log_backup_count=-1)
        )
        
        with pytest.raises(ConfigurationError, match="log_backup_count must be non-negative"):
            ConfigManager.validate_config(config)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
