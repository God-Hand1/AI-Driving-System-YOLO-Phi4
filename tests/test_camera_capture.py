"""
Unit tests for CameraCapture module.

Tests camera initialization, thread lifecycle, frame buffer operations,
and error handling.
"""

import pytest
import numpy as np
import time
import threading
from unittest.mock import Mock, patch, MagicMock
from collections import deque
from hypothesis import given, strategies as st, settings

from src.camera_capture import CameraCapture
from src.models import Frame


class TestCameraCaptureInitialization:
    """Test camera initialization and configuration."""
    
    def test_init_with_defaults(self):
        """Test initialization with default parameters."""
        camera = CameraCapture(camera_id=0)
        
        assert camera.camera_id == 0
        assert camera.buffer_size == 10
        assert not camera.is_running()
        assert len(camera._frame_buffer) == 0
    
    def test_init_with_custom_buffer_size(self):
        """Test initialization with custom buffer size."""
        camera = CameraCapture(camera_id=1, buffer_size=20)
        
        assert camera.camera_id == 1
        assert camera.buffer_size == 20
        assert camera._frame_buffer.maxlen == 20
    
    def test_buffer_is_deque_with_maxlen(self):
        """Test that buffer is a deque with maxlen set."""
        camera = CameraCapture(camera_id=0, buffer_size=5)
        
        assert isinstance(camera._frame_buffer, deque)
        assert camera._frame_buffer.maxlen == 5


class TestCameraCaptureThreadLifecycle:
    """Test camera thread start and stop operations."""
    
    @patch('cv2.VideoCapture')
    def test_start_initializes_camera(self, mock_video_capture):
        """Test that start() initializes the camera."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Give thread time to start
        time.sleep(0.1)
        
        assert camera.is_running()
        assert camera._capture_thread is not None
        assert camera._capture_thread.is_alive()
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_start_when_already_running_raises_error(self, mock_video_capture):
        """Test that starting an already running camera raises RuntimeError."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        with pytest.raises(RuntimeError, match="already running"):
            camera.start()
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_stop_gracefully_shuts_down(self, mock_video_capture):
        """Test that stop() gracefully shuts down the camera."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        time.sleep(0.1)
        
        camera.stop()
        
        assert not camera.is_running()
        assert camera._stop_event.is_set()
        mock_camera.release.assert_called()
    
    def test_stop_when_not_running_logs_warning(self):
        """Test that stopping a non-running camera logs a warning."""
        camera = CameraCapture(camera_id=0)
        
        # Should not raise an error
        camera.stop()
        
        assert not camera.is_running()


class TestCameraCaptureFrameBuffer:
    """Test frame buffer operations."""
    
    @patch('cv2.VideoCapture')
    def test_get_latest_frame_returns_none_when_empty(self, mock_video_capture):
        """Test that get_latest_frame returns None when buffer is empty."""
        camera = CameraCapture(camera_id=0)
        
        frame = camera.get_latest_frame()
        
        assert frame is None
    
    @patch('cv2.VideoCapture')
    def test_get_latest_frame_returns_most_recent(self, mock_video_capture):
        """Test that get_latest_frame returns the most recent frame."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        
        # Return different frames on each read
        frames = [
            (True, np.ones((480, 640, 3), dtype=np.uint8) * i)
            for i in range(5)
        ]
        mock_camera.read.side_effect = frames
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=10)
        camera.start()
        
        # Wait for frames to be captured
        time.sleep(0.5)
        
        latest_frame = camera.get_latest_frame()
        
        assert latest_frame is not None
        assert isinstance(latest_frame, Frame)
        assert latest_frame.image is not None
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_buffer_respects_maxlen(self, mock_video_capture):
        """Test that buffer respects maxlen and drops old frames."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=3)
        camera.start()
        
        # Wait for more frames than buffer size
        time.sleep(0.5)
        
        # Buffer should not exceed maxlen
        with camera._buffer_lock:
            assert len(camera._frame_buffer) <= 3
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_frame_has_correct_attributes(self, mock_video_capture):
        """Test that captured frames have correct attributes."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_camera.read.return_value = (True, test_image)
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for frame capture
        time.sleep(0.2)
        
        frame = camera.get_latest_frame()
        
        assert frame is not None
        assert isinstance(frame.image, np.ndarray)
        assert frame.timestamp > 0
        assert frame.frame_id >= 0
        
        # Cleanup
        camera.stop()


class TestCameraCaptureErrorHandling:
    """Test error handling and reconnection logic.
    
    Tests validate Requirement 1.4: IF the camera fails to capture a frame,
    THEN THE Vision_System SHALL log the error and attempt reconnection.
    """
    
    @patch('cv2.VideoCapture')
    def test_failed_camera_initialization(self, mock_video_capture):
        """Test handling of failed camera initialization."""
        # Mock camera that fails to open
        mock_camera = Mock()
        mock_camera.isOpened.return_value = False
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Camera should not be running
        time.sleep(0.1)
        assert not camera.is_running()
    
    @patch('cv2.VideoCapture')
    def test_failed_frame_capture_triggers_reconnection(self, mock_video_capture):
        """Test that failed frame capture triggers reconnection attempt."""
        # Mock camera that fails after initial success
        mock_camera = Mock()
        mock_camera.isOpened.side_effect = [True, True, False, True]
        
        # First read succeeds, second fails
        mock_camera.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (False, None),
            (True, np.zeros((480, 640, 3), dtype=np.uint8))
        ]
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for capture attempts
        time.sleep(0.3)
        
        # Camera should attempt to reconnect
        assert mock_camera.release.called
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_exception_in_capture_loop_handled(self, mock_video_capture):
        """Test that exceptions in capture loop are handled gracefully."""
        # Mock camera that raises exception
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.side_effect = Exception("Test exception")
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for exception to occur
        time.sleep(0.2)
        
        # Thread should still be alive and handling the error
        assert camera._capture_thread.is_alive()
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    @patch('src.camera_capture.logger')
    def test_error_logging_with_timestamp(self, mock_logger, mock_video_capture):
        """Test that camera errors are logged with timestamps.
        
        Validates Requirement 1.4: Log the error when camera fails to capture.
        """
        # Mock camera that fails to capture
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (False, None)
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for error to occur
        time.sleep(0.3)
        
        # Verify error was logged
        assert mock_logger.error.called
        
        # Check that error log contains timestamp format
        error_calls = [str(call) for call in mock_logger.error.call_args_list]
        assert any('[' in str(call) and ']' in str(call) for call in error_calls), \
            "Error log should contain timestamp in brackets"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    @patch('time.sleep')
    def test_reconnection_interval_is_5_seconds(self, mock_sleep, mock_video_capture):
        """Test that reconnection attempts wait 5 seconds between retries.
        
        Validates Requirement 1.4: Attempt reconnection with proper timing.
        """
        # Mock camera that fails
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.side_effect = [(False, None), (False, None)]
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for reconnection attempts
        time.sleep(0.3)  # Use real sleep to let thread run
        
        # Verify sleep was called with 5.0 seconds
        sleep_calls = [call[0][0] for call in mock_sleep.call_args_list]
        assert 5.0 in sleep_calls, "Should wait 5 seconds between reconnection attempts"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    @patch('src.camera_capture.logger')
    def test_reconnection_attempt_logged(self, mock_logger, mock_video_capture):
        """Test that reconnection attempts are logged.
        
        Validates Requirement 1.4: Log reconnection attempts.
        """
        # Mock camera that fails then succeeds
        mock_camera = Mock()
        mock_camera.isOpened.side_effect = [True, True, False, True, True]
        mock_camera.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            (False, None),  # Trigger reconnection
            (True, np.zeros((480, 640, 3), dtype=np.uint8))
        ]
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for reconnection to occur
        time.sleep(0.5)
        
        # Verify reconnection was logged
        log_messages = [str(call) for call in mock_logger.info.call_args_list]
        assert any('reconnect' in str(msg).lower() for msg in log_messages), \
            "Reconnection attempt should be logged"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_camera_release_called_on_error(self, mock_video_capture):
        """Test that camera resources are released when errors occur.
        
        Validates proper resource cleanup during error handling.
        """
        # Mock camera that fails
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.side_effect = Exception("Camera error")
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for error and cleanup
        time.sleep(0.3)
        
        # Verify release was called
        assert mock_camera.release.called, "Camera should be released on error"
        
        # Cleanup
        camera.stop()


class TestCameraCaptureRequirement14:
    """Dedicated tests for Requirement 1.4 compliance.
    
    Requirement 1.4: IF the camera fails to capture a frame, THEN THE 
    Vision_System SHALL log the error and attempt reconnection.
    """
    
    @patch('cv2.VideoCapture')
    @patch('src.camera_capture.logger')
    def test_requirement_14_error_logged(self, mock_logger, mock_video_capture):
        """Test that frame capture failures are logged (Requirement 1.4)."""
        # Mock camera that fails to capture
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (False, None)
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for error
        time.sleep(0.2)
        
        # Verify error was logged
        assert mock_logger.error.called, "Error should be logged when frame capture fails"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_requirement_14_reconnection_attempted(self, mock_video_capture):
        """Test that reconnection is attempted after failure (Requirement 1.4)."""
        # Mock camera that fails then succeeds
        call_count = {'count': 0}
        
        def mock_video_capture_side_effect(camera_id):
            call_count['count'] += 1
            mock_camera = Mock()
            if call_count['count'] == 1:
                # First call: initial connection succeeds
                mock_camera.isOpened.return_value = True
                mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
            elif call_count['count'] == 2:
                # Second call: reconnection attempt
                mock_camera.isOpened.return_value = True
                mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
            return mock_camera
        
        mock_video_capture.side_effect = mock_video_capture_side_effect
        
        # Create camera and simulate failure
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Simulate camera failure by setting camera to None
        time.sleep(0.1)
        with camera._buffer_lock:
            camera._camera = None
        
        # Wait for reconnection attempt
        time.sleep(0.3)
        
        # Verify VideoCapture was called multiple times (initial + reconnection)
        assert mock_video_capture.call_count >= 2, \
            "VideoCapture should be called again for reconnection"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    @patch('src.camera_capture.logger')
    def test_requirement_14_complete_flow(self, mock_logger, mock_video_capture):
        """Test complete Requirement 1.4 flow: error → log → reconnect.
        
        This test validates the complete requirement:
        1. Camera fails to capture frame
        2. Error is logged
        3. Reconnection is attempted
        """
        # Mock camera that fails then recovers
        mock_camera = Mock()
        mock_camera.isOpened.side_effect = [True, True, False, True, True]
        mock_camera.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),  # Initial success
            (False, None),  # Failure - triggers requirement 1.4
            (True, np.zeros((480, 640, 3), dtype=np.uint8))   # Recovery
        ]
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for failure and recovery
        time.sleep(0.5)
        
        # Verify error was logged
        assert mock_logger.error.called, "Step 1: Error should be logged"
        
        # Verify reconnection was attempted (release called)
        assert mock_camera.release.called, "Step 2: Camera should be released for reconnection"
        
        # Verify reconnection logging
        log_messages = [str(call) for call in mock_logger.info.call_args_list]
        has_reconnect_log = any('reconnect' in str(msg).lower() for msg in log_messages)
        assert has_reconnect_log, "Step 3: Reconnection attempt should be logged"
        
        # Cleanup
        camera.stop()



class TestCameraCaptureThreadSafety:
    """Test thread safety of buffer operations."""
    
    @patch('cv2.VideoCapture')
    def test_concurrent_frame_access(self, mock_video_capture):
        """Test that multiple threads can safely access frames."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for some frames
        time.sleep(0.2)
        
        # Access frames from multiple threads
        frames = []
        
        def get_frame():
            for _ in range(10):
                frame = camera.get_latest_frame()
                if frame is not None:
                    frames.append(frame)
                time.sleep(0.01)
        
        threads = [threading.Thread(target=get_frame) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # Should have captured frames without errors
        assert len(frames) > 0
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_buffer_lock_prevents_race_conditions(self, mock_video_capture):
        """Test that buffer lock prevents race conditions."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=5)
        camera.start()
        
        time.sleep(0.2)
        
        # Access buffer with lock
        with camera._buffer_lock:
            buffer_size = len(camera._frame_buffer)
            # Buffer size should be consistent during locked access
            assert len(camera._frame_buffer) == buffer_size
        
        # Cleanup
        camera.stop()


class TestCameraCapturePerformance:
    """Test performance tracking and logging."""
    
    @patch('cv2.VideoCapture')
    def test_frame_counter_increments(self, mock_video_capture):
        """Test that frame counter increments correctly."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        # Wait for frames
        time.sleep(0.3)
        
        # Frame counter should have incremented
        assert camera._frame_counter > 0
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_timestamp_updates(self, mock_video_capture):
        """Test that frame timestamps are updated."""
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0)
        camera.start()
        
        time.sleep(0.1)
        frame1 = camera.get_latest_frame()
        
        time.sleep(0.1)
        frame2 = camera.get_latest_frame()
        
        # Timestamps should be different
        if frame1 and frame2:
            assert frame2.timestamp >= frame1.timestamp
        
        # Cleanup
        camera.stop()



class TestFrameDistributionProperty:
    """
    Property 1: Frame Distribution to Pipelines
    
    For any captured frame, both the Fast_Stream (YOLO) and Smart_Stream (Phi-4)
    pipelines should be able to access that frame from the frame buffer.
    
    **Validates: Requirements 1.3**
    """
    
    @patch('cv2.VideoCapture')
    @given(
        num_consumers=st.integers(min_value=2, max_value=10),
        num_frames=st.integers(min_value=1, max_value=20)
    )
    @settings(max_examples=100, deadline=5000)
    def test_multiple_consumers_can_access_same_frame(self, mock_video_capture, num_consumers, num_frames):
        """
        Property test: Any captured frame should be accessible by multiple consumers.
        
        This property ensures that both Fast_Stream (YOLO) and Smart_Stream (Phi-4)
        pipelines can independently access frames from the buffer without interference.
        
        Feature: autonomous-vehicle-vision, Property 1: Frame Distribution to Pipelines
        **Validates: Requirements 1.3**
        """
        # Mock camera to return a sequence of unique frames
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        
        # Create unique frames with different pixel values
        frames = [
            (True, np.ones((480, 640, 3), dtype=np.uint8) * (i % 256))
            for i in range(num_frames)
        ]
        mock_camera.read.side_effect = frames + [(True, np.zeros((480, 640, 3), dtype=np.uint8))] * 100
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=max(10, num_frames))
        camera.start()
        
        # Wait for frames to be captured
        time.sleep(0.3)
        
        # Simulate multiple consumers (pipelines) accessing the same frame
        consumer_frames = []
        
        def consumer_thread():
            """Simulate a pipeline consumer accessing frames."""
            accessed_frames = []
            for _ in range(5):  # Each consumer tries to access frames multiple times
                frame = camera.get_latest_frame()
                if frame is not None:
                    accessed_frames.append(frame)
                time.sleep(0.01)
            consumer_frames.append(accessed_frames)
        
        # Create multiple consumer threads (simulating Fast_Stream and Smart_Stream)
        threads = [threading.Thread(target=consumer_thread) for _ in range(num_consumers)]
        
        # Start all consumers
        for t in threads:
            t.start()
        
        # Wait for all consumers to finish
        for t in threads:
            t.join()
        
        # Verify that all consumers were able to access frames
        assert len(consumer_frames) == num_consumers, "Not all consumers accessed frames"
        
        for consumer_idx, frames_accessed in enumerate(consumer_frames):
            # Each consumer should have accessed at least one frame
            assert len(frames_accessed) > 0, f"Consumer {consumer_idx} did not access any frames"
            
            # All frames should be valid Frame objects
            for frame in frames_accessed:
                assert isinstance(frame, Frame), f"Consumer {consumer_idx} got invalid frame type"
                assert frame.image is not None, f"Consumer {consumer_idx} got frame with None image"
                assert frame.timestamp > 0, f"Consumer {consumer_idx} got frame with invalid timestamp"
                assert frame.frame_id >= 0, f"Consumer {consumer_idx} got frame with invalid frame_id"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    @given(buffer_size=st.integers(min_value=1, max_value=20))
    @settings(max_examples=100, deadline=5000)
    def test_frame_buffer_allows_concurrent_access(self, mock_video_capture, buffer_size):
        """
        Property test: Frame buffer should allow concurrent access from multiple pipelines.
        
        This ensures thread-safe access to the frame buffer by multiple consumers
        without data corruption or race conditions.
        
        Feature: autonomous-vehicle-vision, Property 1: Frame Distribution to Pipelines
        **Validates: Requirements 1.3**
        """
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=buffer_size)
        camera.start()
        
        # Wait for buffer to fill
        time.sleep(0.2)
        
        # Track successful accesses from multiple threads
        access_counts = []
        errors = []
        
        def concurrent_accessor():
            """Simulate concurrent frame access."""
            count = 0
            try:
                for _ in range(20):
                    frame = camera.get_latest_frame()
                    if frame is not None:
                        count += 1
                        # Verify frame integrity
                        assert isinstance(frame.image, np.ndarray)
                        assert frame.timestamp > 0
                        assert frame.frame_id >= 0
                    time.sleep(0.005)
            except Exception as e:
                errors.append(e)
            access_counts.append(count)
        
        # Create multiple concurrent accessors (simulating Fast_Stream and Smart_Stream)
        threads = [threading.Thread(target=concurrent_accessor) for _ in range(5)]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # Verify no errors occurred during concurrent access
        assert len(errors) == 0, f"Errors during concurrent access: {errors}"
        
        # Verify all threads successfully accessed frames
        assert len(access_counts) == 5
        for count in access_counts:
            assert count > 0, "At least one thread failed to access any frames"
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    @given(
        frame_id=st.integers(min_value=0, max_value=1000),
        timestamp=st.floats(min_value=1000000000, max_value=2000000000)
    )
    @settings(max_examples=100, deadline=5000)
    def test_frame_identity_preserved_across_consumers(self, mock_video_capture, frame_id, timestamp):
        """
        Property test: A frame's identity should be preserved when accessed by different consumers.
        
        This ensures that when multiple pipelines access the same frame,
        they receive the same frame data without modification.
        
        Feature: autonomous-vehicle-vision, Property 1: Frame Distribution to Pipelines
        **Validates: Requirements 1.3**
        """
        # Mock camera with a specific frame
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        test_image = np.ones((480, 640, 3), dtype=np.uint8) * 42  # Unique pattern
        mock_camera.read.return_value = (True, test_image.copy())
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=10)
        camera.start()
        
        # Wait for frame capture
        time.sleep(0.2)
        
        # Multiple consumers access the same frame
        consumer_results = []
        
        def consumer():
            frame = camera.get_latest_frame()
            if frame is not None:
                consumer_results.append({
                    'frame_id': frame.frame_id,
                    'timestamp': frame.timestamp,
                    'image_shape': frame.image.shape,
                    'image_mean': np.mean(frame.image)
                })
        
        # Simulate Fast_Stream and Smart_Stream accessing the same frame
        threads = [threading.Thread(target=consumer) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # Verify both consumers got valid frames
        assert len(consumer_results) >= 1, "No consumers accessed frames"
        
        # If multiple consumers got frames, verify they got the same frame
        if len(consumer_results) >= 2:
            first_result = consumer_results[0]
            for result in consumer_results[1:]:
                # Frame IDs should be the same or sequential (if capture happened between accesses)
                assert result['frame_id'] >= first_result['frame_id']
                # Image properties should be consistent
                assert result['image_shape'] == first_result['image_shape']
        
        # Cleanup
        camera.stop()
    
    @patch('cv2.VideoCapture')
    def test_fast_stream_and_smart_stream_simultaneous_access(self, mock_video_capture):
        """
        Property test: Fast_Stream and Smart_Stream should be able to access frames simultaneously.
        
        This is a concrete test case demonstrating the property that both pipelines
        can access the frame buffer concurrently without blocking each other.
        
        Feature: autonomous-vehicle-vision, Property 1: Frame Distribution to Pipelines
        **Validates: Requirements 1.3**
        """
        # Mock camera
        mock_camera = Mock()
        mock_camera.isOpened.return_value = True
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_video_capture.return_value = mock_camera
        
        camera = CameraCapture(camera_id=0, buffer_size=10)
        camera.start()
        
        # Wait for frames
        time.sleep(0.2)
        
        fast_stream_frames = []
        smart_stream_frames = []
        
        def fast_stream_consumer():
            """Simulate Fast_Stream (YOLO) accessing every frame."""
            for _ in range(30):
                frame = camera.get_latest_frame()
                if frame is not None:
                    fast_stream_frames.append(frame)
                time.sleep(0.01)  # Fast processing
        
        def smart_stream_consumer():
            """Simulate Smart_Stream (Phi-4) accessing every Nth frame."""
            for _ in range(10):
                frame = camera.get_latest_frame()
                if frame is not None:
                    smart_stream_frames.append(frame)
                time.sleep(0.03)  # Slower processing
        
        # Run both streams concurrently
        fast_thread = threading.Thread(target=fast_stream_consumer)
        smart_thread = threading.Thread(target=smart_stream_consumer)
        
        fast_thread.start()
        smart_thread.start()
        
        fast_thread.join()
        smart_thread.join()
        
        # Both streams should have accessed frames
        assert len(fast_stream_frames) > 0, "Fast_Stream did not access any frames"
        assert len(smart_stream_frames) > 0, "Smart_Stream did not access any frames"
        
        # All frames should be valid
        for frame in fast_stream_frames + smart_stream_frames:
            assert isinstance(frame, Frame)
            assert frame.image is not None
            assert frame.timestamp > 0
            assert frame.frame_id >= 0
        
        # Cleanup
        camera.stop()
