"""
Unit tests for logging configuration.

Tests the logging setup and helper functions.
"""

import pytest
import logging
import tempfile
import os
from pathlib import Path
from src.logging_config import (
    setup_logging,
    log_detection,
    log_api_request,
    log_api_response,
    log_command,
    log_exception,
    log_performance_metrics
)
from src.models import Detection, BoundingBox
import time


class TestLoggingSetup:
    """Test logging configuration setup."""
    
    def test_setup_logging_creates_logger(self):
        """Test that setup_logging creates a logger."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "test.log")
            logger = setup_logging(log_file=log_file)
            assert logger is not None
            assert logger.name == "VisionSystem"
            assert logger.level == logging.DEBUG
    
    def test_setup_logging_creates_log_file(self):
        """Test that setup_logging creates the log file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "test.log")
            logger = setup_logging(log_file=log_file)
            logger.info("Test message")
            assert os.path.exists(log_file)
    
    def test_setup_logging_creates_directory(self):
        """Test that setup_logging creates log directory if needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "subdir", "test.log")
            logger = setup_logging(log_file=log_file)
            logger.info("Test message")
            assert os.path.exists(log_file)
    
    def test_logger_has_handlers(self):
        """Test that logger has both file and console handlers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "test.log")
            logger = setup_logging(log_file=log_file)
            assert len(logger.handlers) == 2  # File and console handlers


class TestLoggingHelpers:
    """Test logging helper functions."""
    
    @pytest.fixture
    def logger(self):
        """Create a test logger."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = os.path.join(tmpdir, "test.log")
            yield setup_logging(log_file=log_file)
    
    def test_log_detection(self, logger):
        """Test log_detection helper."""
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        detection = Detection(
            class_name="car",
            confidence=0.95,
            bbox=bbox,
            pixel_distance=280,
            timestamp=time.time()
        )
        # Should not raise exception
        log_detection(logger, detection, frame_id=1)
    
    def test_log_api_request(self, logger):
        """Test log_api_request helper."""
        # Should not raise exception
        log_api_request(
            logger,
            endpoint="https://api.example.com",
            frame_id=1,
            payload_size=1024
        )
    
    def test_log_api_response(self, logger):
        """Test log_api_response helper."""
        # Should not raise exception
        log_api_response(
            logger,
            command="MOVE_FORWARD",
            response_time=0.5,
            frame_id=1,
            status_code=200
        )
    
    def test_log_command(self, logger):
        """Test log_command helper."""
        # Should not raise exception
        log_command(
            logger,
            command="MOVE_FORWARD",
            source="YOLO",
            timestamp=time.time()
        )
    
    def test_log_exception(self, logger):
        """Test log_exception helper."""
        try:
            raise ValueError("Test exception")
        except ValueError as e:
            # Should not raise exception
            log_exception(logger, e, context="Test context")
    
    def test_log_performance_metrics(self, logger):
        """Test log_performance_metrics helper."""
        metrics = {
            "fps": 30.5,
            "latency_ms": 50.2,
            "detections": 5
        }
        # Should not raise exception
        log_performance_metrics(logger, metrics)
