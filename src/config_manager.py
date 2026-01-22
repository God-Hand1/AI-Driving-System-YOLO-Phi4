"""
Configuration Manager for the AI Autonomous Vehicle Vision System.

This module provides functionality to load and validate system configuration
from YAML files. It handles parsing of configuration files, environment variable
substitution, and construction of the Config dataclass hierarchy.

Requirements:
- 10.1: Load configuration from YAML file at startup
- 10.2: Support configuration of Safety_Buffer pixel threshold
- 10.3: Support configuration of Smart_Stream frame interval
- 10.4: Support configuration of API endpoint URL and timeout values
- 10.5: Support configuration of serial port name and baud rate
"""

import os
import re
import yaml
import logging
from pathlib import Path
from typing import Any, Dict
from src.models import (
    Config,
    CameraConfig,
    YOLOConfig,
    Phi4Config,
    HardwareConfig,
    SystemConfig
)

logger = logging.getLogger(__name__)


def load_env_file(env_path: str = ".env") -> None:
    """Load environment variables from .env file.
    
    Args:
        env_path: Path to .env file (default: ".env")
    """
    env_file = Path(env_path)
    if not env_file.exists():
        logger.debug(f".env file not found at {env_path}")
        return
    
    try:
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if not line or line.startswith('#'):
                    continue
                
                # Parse KEY=VALUE
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    # Remove quotes if present
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.startswith("'") and value.endswith("'"):
                        value = value[1:-1]
                    
                    # Set environment variable
                    os.environ[key] = value
        
        logger.info(f"Loaded environment variables from {env_path}")
    except Exception as e:
        logger.warning(f"Failed to load .env file: {e}")


class ConfigurationError(Exception):
    """Exception raised for configuration-related errors."""
    pass


class ConfigManager:
    """Manages loading and validation of system configuration.
    
    This class provides static methods to load configuration from YAML files,
    substitute environment variables, and construct the appropriate Config
    dataclass instances with comprehensive validation.
    """
    
    # Environment variable pattern: ${VAR_NAME} or ${VAR_NAME:default_value}
    ENV_VAR_PATTERN = re.compile(r'\$\{([^}:]+)(?::([^}]*))?\}')
    
    @staticmethod
    def _substitute_env_vars(value: Any) -> Any:
        """Recursively substitute environment variables in configuration values.
        
        Supports syntax: ${VAR_NAME} or ${VAR_NAME:default_value}
        
        Args:
            value: Configuration value (can be str, dict, list, or primitive)
            
        Returns:
            Value with environment variables substituted
            
        Example:
            >>> os.environ['API_KEY'] = 'secret123'
            >>> ConfigManager._substitute_env_vars('${API_KEY}')
            'secret123'
            >>> ConfigManager._substitute_env_vars('${MISSING:default}')
            'default'
        """
        if isinstance(value, str):
            def replacer(match):
                var_name = match.group(1)
                default_value = match.group(2) if match.group(2) is not None else ''
                env_value = os.environ.get(var_name, default_value)
                if not env_value and not default_value:
                    logger.warning(
                        f"Environment variable '{var_name}' not set and no default provided"
                    )
                return env_value
            return ConfigManager.ENV_VAR_PATTERN.sub(replacer, value)
        elif isinstance(value, dict):
            return {k: ConfigManager._substitute_env_vars(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [ConfigManager._substitute_env_vars(item) for item in value]
        else:
            return value
    
    @staticmethod
    def load_config(config_path: str) -> Config:
        """Load configuration from a YAML file.
        
        Reads a YAML configuration file and constructs a Config object with
        all necessary configuration dataclasses (CameraConfig, YOLOConfig,
        Phi4Config, HardwareConfig, SystemConfig).
        
        Automatically loads environment variables from .env file if present.
        
        Args:
            config_path: Path to the YAML configuration file
            
        Returns:
            Config object containing all system configuration
            
        Raises:
            ConfigurationError: If the file cannot be read or parsed
            FileNotFoundError: If the configuration file does not exist
            
        Example:
            >>> config = ConfigManager.load_config("config/default_config.yaml")
            >>> print(config.yolo.safety_buffer_pixels)
            150
        """
        # Load .env file first
        load_env_file()
        
        # Convert to Path object for better path handling
        path = Path(config_path)
        
        # Check if file exists
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        # Read and parse YAML file
        try:
            with open(path, 'r') as f:
                config_dict = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Failed to parse YAML configuration: {e}")
        except Exception as e:
            raise ConfigurationError(f"Failed to read configuration file: {e}")
        
        # Validate that config_dict is not None or empty
        if not config_dict:
            raise ConfigurationError("Configuration file is empty")
        
        # Substitute environment variables
        config_dict = ConfigManager._substitute_env_vars(config_dict)
        
        # Parse configuration sections
        try:
            camera_config = ConfigManager._parse_camera_config(
                config_dict.get('camera', {})
            )
            yolo_config = ConfigManager._parse_yolo_config(
                config_dict.get('yolo', {})
            )
            phi4_config = ConfigManager._parse_phi4_config(
                config_dict.get('phi4', {})
            )
            hardware_config = ConfigManager._parse_hardware_config(
                config_dict.get('hardware', {})
            )
            system_config = ConfigManager._parse_system_config(
                config_dict.get('system', {})
            )
            
            # Construct and return Config object
            return Config(
                camera=camera_config,
                yolo=yolo_config,
                phi4=phi4_config,
                hardware=hardware_config,
                system=system_config
            )
            
        except Exception as e:
            raise ConfigurationError(f"Failed to parse configuration: {e}")
    
    @staticmethod
    def _parse_camera_config(camera_dict: Dict[str, Any]) -> CameraConfig:
        """Parse camera configuration section.
        
        Args:
            camera_dict: Dictionary containing camera configuration
            
        Returns:
            CameraConfig object
        """
        return CameraConfig(
            device_id=camera_dict.get('device_id', 0),
            buffer_size=camera_dict.get('buffer_size', 10),
            reconnect_interval=camera_dict.get('reconnect_interval', 5.0),
            max_reconnect_attempts=camera_dict.get('max_reconnect_attempts', 10),
            frame_timeout=camera_dict.get('frame_timeout', 1.0)
        )
    
    @staticmethod
    def _parse_yolo_config(yolo_dict: Dict[str, Any]) -> YOLOConfig:
        """Parse YOLO configuration section.
        
        Args:
            yolo_dict: Dictionary containing YOLO configuration
            
        Returns:
            YOLOConfig object
            
        Raises:
            ConfigurationError: If required fields are missing
        """
        # model_path is required
        if 'model_path' not in yolo_dict:
            raise ConfigurationError("YOLO configuration missing required field: model_path")
        
        return YOLOConfig(
            model_path=yolo_dict['model_path'],
            safety_buffer_pixels=yolo_dict.get('safety_buffer_pixels', 150),
            confidence_threshold=yolo_dict.get('confidence_threshold', 0.5)
        )
    
    @staticmethod
    def _parse_phi4_config(phi4_dict: Dict[str, Any]) -> Phi4Config:
        """Parse Phi-4 configuration section.
        
        Args:
            phi4_dict: Dictionary containing Phi-4 configuration
            
        Returns:
            Phi4Config object
            
        Raises:
            ConfigurationError: If required fields are missing
        """
        # api_key is required (can be empty if using environment variable)
        api_key = phi4_dict.get('api_key', '')
        
        return Phi4Config(
            api_key=api_key,
            api_endpoint=phi4_dict.get(
                'api_endpoint',
                "https://integrate.api.nvidia.com/v1/chat/completions"
            ),
            timeout_seconds=phi4_dict.get('timeout_seconds', 5.0),
            frame_interval=phi4_dict.get('frame_interval', 10),
            max_retries=phi4_dict.get('max_retries', 3),
            retry_delay=phi4_dict.get('retry_delay', 2.0),
            circuit_breaker_threshold=phi4_dict.get('circuit_breaker_threshold', 5),
            circuit_breaker_timeout=phi4_dict.get('circuit_breaker_timeout', 60.0)
        )
    
    @staticmethod
    def _parse_hardware_config(hardware_dict: Dict[str, Any]) -> HardwareConfig:
        """Parse hardware configuration section.
        
        Args:
            hardware_dict: Dictionary containing hardware configuration
            
        Returns:
            HardwareConfig object
        """
        return HardwareConfig(
            serial_port=hardware_dict.get('serial_port', '/dev/ttyUSB0'),
            baud_rate=hardware_dict.get('baud_rate', 9600),
            command_timeout=hardware_dict.get('command_timeout', 0.5),
            test_mode=hardware_dict.get('test_mode', False)
        )
    
    @staticmethod
    def _parse_system_config(system_dict: Dict[str, Any]) -> SystemConfig:
        """Parse system configuration section.
        
        Args:
            system_dict: Dictionary containing system configuration
            
        Returns:
            SystemConfig object
        """
        return SystemConfig(
            command_timeout_seconds=system_dict.get('command_timeout_seconds', 2.0),
            log_file=system_dict.get('log_file', 'logs/vision_system.log'),
            log_max_bytes=system_dict.get('log_max_bytes', 10485760),
            log_backup_count=system_dict.get('log_backup_count', 5),
            test_mode=system_dict.get('test_mode', False),
            enable_metrics=system_dict.get('enable_metrics', True),
            metrics_interval=system_dict.get('metrics_interval', 10.0),
            watchdog_interval=system_dict.get('watchdog_interval', 5.0),
            structured_logging=system_dict.get('structured_logging', False)
        )
    
    @staticmethod
    def validate_config(config: Config) -> None:
        """Validate configuration parameters and check resource availability.
        
        Checks that all configuration values are within valid ranges,
        required fields are properly set, and critical resources exist.
        
        Args:
            config: Config object to validate
            
        Raises:
            ConfigurationError: If any configuration value is invalid
        """
        # Validate Camera Configuration
        if config.camera.device_id < 0:
            raise ConfigurationError(
                f"Camera device_id must be non-negative, got: {config.camera.device_id}"
            )
        
        if config.camera.buffer_size <= 0:
            raise ConfigurationError(
                f"Camera buffer_size must be positive, got: {config.camera.buffer_size}"
            )
        
        if config.camera.reconnect_interval <= 0:
            raise ConfigurationError(
                f"Camera reconnect_interval must be positive, got: {config.camera.reconnect_interval}"
            )
        
        if config.camera.max_reconnect_attempts < 0:
            raise ConfigurationError(
                f"Camera max_reconnect_attempts must be non-negative, got: {config.camera.max_reconnect_attempts}"
            )
        
        if config.camera.frame_timeout <= 0:
            raise ConfigurationError(
                f"Camera frame_timeout must be positive, got: {config.camera.frame_timeout}"
            )
        
        # Validate YOLO Configuration
        if not config.yolo.model_path:
            raise ConfigurationError("YOLO model_path cannot be empty")
        
        # Check if YOLO model file exists
        model_path = Path(config.yolo.model_path)
        if not model_path.exists():
            logger.warning(
                f"YOLO model file not found: {config.yolo.model_path}. "
                "System will attempt to download it on first run."
            )
        
        if config.yolo.safety_buffer_pixels <= 0:
            raise ConfigurationError(
                f"YOLO safety_buffer_pixels must be positive, got: {config.yolo.safety_buffer_pixels}"
            )
        
        if not (0.0 <= config.yolo.confidence_threshold <= 1.0):
            raise ConfigurationError(
                f"YOLO confidence_threshold must be between 0.0 and 1.0, got: {config.yolo.confidence_threshold}"
            )
        
        # Validate Phi4 Configuration
        if not config.phi4.api_key:
            logger.warning(
                "Phi4 API key is empty. Set NVIDIA_API_KEY environment variable "
                "or update configuration file."
            )
        
        if not config.phi4.api_endpoint:
            raise ConfigurationError("Phi4 api_endpoint cannot be empty")
        
        if config.phi4.timeout_seconds <= 0:
            raise ConfigurationError(
                f"Phi4 timeout_seconds must be positive, got: {config.phi4.timeout_seconds}"
            )
        
        if config.phi4.frame_interval <= 0:
            raise ConfigurationError(
                f"Phi4 frame_interval must be positive, got: {config.phi4.frame_interval}"
            )
        
        if config.phi4.max_retries < 0:
            raise ConfigurationError(
                f"Phi4 max_retries must be non-negative, got: {config.phi4.max_retries}"
            )
        
        if config.phi4.retry_delay <= 0:
            raise ConfigurationError(
                f"Phi4 retry_delay must be positive, got: {config.phi4.retry_delay}"
            )
        
        if config.phi4.circuit_breaker_threshold <= 0:
            raise ConfigurationError(
                f"Phi4 circuit_breaker_threshold must be positive, got: {config.phi4.circuit_breaker_threshold}"
            )
        
        if config.phi4.circuit_breaker_timeout <= 0:
            raise ConfigurationError(
                f"Phi4 circuit_breaker_timeout must be positive, got: {config.phi4.circuit_breaker_timeout}"
            )
        
        # Validate Hardware Configuration
        if not config.hardware.serial_port:
            raise ConfigurationError("Hardware serial_port cannot be empty")
        
        if config.hardware.baud_rate <= 0:
            raise ConfigurationError(
                f"Hardware baud_rate must be positive, got: {config.hardware.baud_rate}"
            )
        
        if config.hardware.command_timeout <= 0:
            raise ConfigurationError(
                f"Hardware command_timeout must be positive, got: {config.hardware.command_timeout}"
            )
        
        # Validate System Configuration
        if config.system.command_timeout_seconds <= 0:
            raise ConfigurationError(
                f"System command_timeout_seconds must be positive, got: {config.system.command_timeout_seconds}"
            )
        
        if not config.system.log_file:
            raise ConfigurationError("System log_file cannot be empty")
        
        # Ensure log directory exists
        log_dir = Path(config.system.log_file).parent
        if not log_dir.exists():
            logger.info(f"Creating log directory: {log_dir}")
            log_dir.mkdir(parents=True, exist_ok=True)
        
        if config.system.log_max_bytes <= 0:
            raise ConfigurationError(
                f"System log_max_bytes must be positive, got: {config.system.log_max_bytes}"
            )
        
        if config.system.log_backup_count < 0:
            raise ConfigurationError(
                f"System log_backup_count must be non-negative, got: {config.system.log_backup_count}"
            )
        
        if config.system.metrics_interval <= 0:
            raise ConfigurationError(
                f"System metrics_interval must be positive, got: {config.system.metrics_interval}"
            )
        
        if config.system.watchdog_interval <= 0:
            raise ConfigurationError(
                f"System watchdog_interval must be positive, got: {config.system.watchdog_interval}"
            )
        
        logger.info("Configuration validation successful")
