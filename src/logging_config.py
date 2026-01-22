"""
Logging Configuration Module for AI Autonomous Vehicle Vision System.

This module provides centralized logging configuration with rotating file
handlers and structured log formats.

Requirements: 8.1, 8.2, 8.3, 8.4, 8.5
"""

import logging
import logging.handlers
import os
from pathlib import Path


def setup_logging(
    log_file: str = "logs/vision_system.log",
    log_level: int = logging.INFO,
    max_bytes: int = 10485760,  # 10MB
    backup_count: int = 5
) -> None:
    """Set up logging configuration with rotating file handler.
    
    Args:
        log_file: Path to log file
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        max_bytes: Maximum log file size in bytes
        backup_count: Number of backup files to keep
        
    Requirements: 8.5
    """
    # Create logs directory if it doesn't exist
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create formatter with timestamps, levels, and module names
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Create rotating file handler
    file_handler = logging.handlers.RotatingFileHandler(
        filename=log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # Add handlers
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    # Log initial message
    root_logger.info("Logging configured successfully")
    root_logger.info(f"Log file: {log_file}")
    root_logger.info(f"Log level: {logging.getLevelName(log_level)}")
    root_logger.info(f"Max file size: {max_bytes} bytes")
    root_logger.info(f"Backup count: {backup_count}")


def log_detection(detection, frame_id: int) -> None:
    """Log YOLO detection with all required fields.
    
    Args:
        detection: Detection object
        frame_id: Frame ID
        
    Requirements: 8.1
    """
    logger = logging.getLogger('detection')
    logger.info(
        f"Detection [Frame {frame_id}]: "
        f"class={detection.class_name}, "
        f"confidence={detection.confidence:.3f}, "
        f"bbox=({detection.bbox.x1},{detection.bbox.y1},{detection.bbox.x2},{detection.bbox.y2}), "
        f"pixel_distance={detection.pixel_distance}px, "
        f"timestamp={detection.timestamp:.3f}"
    )


def log_api_request(frame_id: int, payload_size: int) -> None:
    """Log Phi-4 API request.
    
    Args:
        frame_id: Frame ID being analyzed
        payload_size: Size of payload in bytes
        
    Requirements: 8.2
    """
    logger = logging.getLogger('api')
    logger.info(
        f"API Request [Frame {frame_id}]: "
        f"payload_size={payload_size} bytes"
    )


def log_api_response(frame_id: int, command: str, response_time: float) -> None:
    """Log Phi-4 API response.
    
    Args:
        frame_id: Frame ID that was analyzed
        command: Navigation command from API
        response_time: API response time in seconds
        
    Requirements: 8.2
    """
    logger = logging.getLogger('api')
    logger.info(
        f"API Response [Frame {frame_id}]: "
        f"command={command}, "
        f"response_time={response_time:.3f}s"
    )


def log_command(command: str, source: str) -> None:
    """Log hardware command.
    
    Args:
        command: Navigation command being sent
        source: Source of command (YOLO, Phi4, Prioritizer)
        
    Requirements: 8.3
    """
    logger = logging.getLogger('command')
    logger.info(
        f"Command: {command} (source={source})"
    )


def log_exception(exception: Exception, context: str) -> None:
    """Log exception with stack trace.
    
    Args:
        exception: Exception object
        context: Context where exception occurred
        
    Requirements: 8.4
    """
    logger = logging.getLogger('exception')
    logger.error(
        f"Exception in {context}: {type(exception).__name__}: {exception}",
        exc_info=True
    )
