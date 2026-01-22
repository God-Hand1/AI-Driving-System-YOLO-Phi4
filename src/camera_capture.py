"""
Camera Capture Module for AI Autonomous Vehicle Vision System.

This module provides thread-safe camera frame acquisition with automatic
reconnection and error handling. The CameraCapture class runs in a dedicated
thread to prevent blocking the main processing pipelines.

Requirements: 1.1, 1.2, 1.3
"""

import cv2
import threading
import time
import logging
from collections import deque
from typing import Optional

from src.models import Frame

logger = logging.getLogger(__name__)


class CameraCapture:
    """Thread-safe camera capture with automatic reconnection.
    
    This class manages camera frame acquisition in a dedicated thread,
    maintaining a thread-safe buffer for frame distribution to multiple
    consumers (Fast Stream and Smart Stream pipelines).
    
    Attributes:
        camera_id: Camera device ID (0 for default camera)
        buffer_size: Maximum number of frames to buffer
    """
    
    def __init__(self, camera_id: int, buffer_size: int = 10):
        """Initialize camera capture with specified device ID and buffer size.
        
        Args:
            camera_id: Camera device ID (0 for default camera)
            buffer_size: Maximum number of frames to buffer (default: 10)
        """
        self.camera_id = camera_id
        self.buffer_size = buffer_size
        
        # Thread-safe frame buffer using deque with maxlen
        self._frame_buffer: deque = deque(maxlen=buffer_size)
        self._buffer_lock = threading.Lock()
        
        # Thread management
        self._capture_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        
        # Camera state
        self._camera: Optional[cv2.VideoCapture] = None
        self._frame_counter = 0
        self._last_frame_time = 0.0
        
        # Performance tracking
        self._frames_captured = 0
        self._last_fps_log_time = time.time()
        
        logger.info(f"CameraCapture initialized with camera_id={camera_id}, buffer_size={buffer_size}")
    
    def start(self) -> None:
        """Start the camera capture thread.
        
        Launches a dedicated thread that continuously captures frames from
        the camera and adds them to the thread-safe buffer.
        
        Raises:
            RuntimeError: If camera is already running
        """
        if self._running:
            raise RuntimeError("Camera capture is already running")
        
        logger.info("Starting camera capture thread...")
        self._stop_event.clear()
        self._running = True
        
        # Initialize camera
        if not self._initialize_camera():
            logger.error("Failed to initialize camera on start")
            self._running = False
            return
        
        # Start capture thread
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()
        
        logger.info("Camera capture thread started successfully")
    
    def stop(self) -> None:
        """Stop the camera capture thread and release resources.
        
        Performs graceful shutdown by signaling the capture thread to stop,
        waiting for it to finish, and releasing the camera resources.
        """
        if not self._running:
            logger.warning("Camera capture is not running")
            return
        
        logger.info("Stopping camera capture thread...")
        self._stop_event.set()
        self._running = False
        
        # Wait for capture thread to finish
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
            if self._capture_thread.is_alive():
                logger.warning("Capture thread did not stop within timeout")
        
        # Release camera resources
        self._release_camera()
        
        logger.info("Camera capture stopped")
    
    def get_latest_frame(self) -> Optional[Frame]:
        """Get the most recent frame from the buffer (non-blocking).
        
        Returns the latest frame from the thread-safe buffer without blocking.
        If no frames are available, returns None.
        
        Returns:
            The most recent Frame object, or None if buffer is empty
        """
        with self._buffer_lock:
            if len(self._frame_buffer) == 0:
                return None
            return self._frame_buffer[-1]  # Return most recent frame
    
    def is_running(self) -> bool:
        """Check if camera capture thread is active.
        
        Returns:
            True if camera is capturing frames, False otherwise
        """
        return self._running
    
    def _initialize_camera(self) -> bool:
        """Initialize camera connection.
        
        Returns:
            True if camera initialized successfully, False otherwise
        """
        try:
            self._camera = cv2.VideoCapture(self.camera_id)
            
            if not self._camera.isOpened():
                timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                logger.error(f"[{timestamp}] Failed to open camera {self.camera_id}")
                return False
            
            # Test frame capture
            ret, frame = self._camera.read()
            if not ret or frame is None:
                timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                logger.error(f"[{timestamp}] Failed to capture test frame from camera {self.camera_id}")
                self._camera.release()
                self._camera = None
                return False
            
            logger.info(f"Camera {self.camera_id} initialized successfully")
            return True
            
        except Exception as e:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            logger.error(f"[{timestamp}] Exception during camera initialization: {e}", exc_info=True)
            return False
    
    def _release_camera(self) -> None:
        """Release camera resources."""
        if self._camera is not None:
            try:
                self._camera.release()
                logger.debug("Camera resources released")
            except Exception as e:
                logger.error(f"Error releasing camera: {e}", exc_info=True)
            finally:
                self._camera = None
    
    def _capture_loop(self) -> None:
        """Main capture loop running in dedicated thread.
        
        Continuously captures frames from the camera and adds them to the
        buffer. Implements automatic reconnection on failure.
        
        Requirements: 1.4 - Camera error handling and reconnection
        """
        logger.info("Capture loop started")
        
        while not self._stop_event.is_set():
            try:
                # Check if camera is available
                if self._camera is None or not self._camera.isOpened():
                    timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                    logger.warning(f"[{timestamp}] Camera not available, attempting reconnection...")
                    if not self._reconnect_camera():
                        time.sleep(5.0)  # Wait 5 seconds before retry (Requirement 1.4)
                        continue
                
                # Capture frame with error handling (Requirement 1.4)
                try:
                    ret, image = self._camera.read()
                    
                    if not ret or image is None:
                        timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                        logger.error(f"[{timestamp}] Camera failed to capture frame (camera_id={self.camera_id})")
                        self._release_camera()
                        time.sleep(5.0)  # Wait 5 seconds before reconnection attempt (Requirement 1.4)
                        continue
                    
                except cv2.error as e:
                    timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                    logger.error(f"[{timestamp}] OpenCV error during frame capture: {e}", exc_info=True)
                    self._release_camera()
                    time.sleep(5.0)  # Wait 5 seconds before reconnection attempt (Requirement 1.4)
                    continue
                
                # Create Frame object
                current_time = time.time()
                frame = Frame(
                    image=image,
                    timestamp=current_time,
                    frame_id=self._frame_counter
                )
                
                # Add to buffer (thread-safe)
                with self._buffer_lock:
                    self._frame_buffer.append(frame)
                
                # Update counters
                self._frame_counter += 1
                self._frames_captured += 1
                self._last_frame_time = current_time
                
                # Log frame capture rate every 100 frames
                if self._frames_captured % 100 == 0:
                    elapsed = current_time - self._last_fps_log_time
                    if elapsed > 0:
                        fps = 100 / elapsed
                        logger.debug(f"Frame capture rate: {fps:.2f} FPS")
                        self._last_fps_log_time = current_time
                
            except Exception as e:
                timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
                logger.error(f"[{timestamp}] Unexpected exception in capture loop: {e}", exc_info=True)
                self._release_camera()
                time.sleep(5.0)  # Wait 5 seconds before reconnection attempt (Requirement 1.4)
        
        logger.info("Capture loop ended")
    
    def _reconnect_camera(self) -> bool:
        """Attempt to reconnect to camera.
        
        Implements automatic reconnection logic as per Requirement 1.4.
        
        Returns:
            True if reconnection successful, False otherwise
        """
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        logger.info(f"[{timestamp}] Attempting to reconnect to camera {self.camera_id}...")
        
        # Release existing camera if any
        self._release_camera()
        
        # Try to initialize camera
        if self._initialize_camera():
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            logger.info(f"[{timestamp}] Camera reconnection successful")
            return True
        else:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            logger.error(f"[{timestamp}] Camera reconnection failed")
            return False
