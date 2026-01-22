"""
Unit tests for YOLO Detector Module.

This module tests the YOLODetector class functionality including:
- Model loading with valid and invalid paths
- Detection with sample images
- Confidence filtering
- Pixel distance calculation
- Safety buffer checking

Validates: Requirements 7.3
"""

import pytest
import time
import numpy as np
from unittest.mock import Mock, MagicMock, patch
import sys

# Mock ultralytics before importing yolo_detector
sys.modules['ultralytics'] = MagicMock()

from src.models import BoundingBox, Detection, Frame
from src.yolo_detector import YOLODetector


class TestModelLoading:
    """Test YOLO model loading with valid and invalid paths."""
    
    def test_load_valid_model_path(self):
        """Test that a valid model path loads successfully."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            # Verify YOLO was called with the correct path
            mock_yolo.assert_called_once_with("yolov8n.pt")
            assert detector.model == mock_model
            assert detector.safety_buffer == 150
            assert detector.confidence_threshold == 0.5
    
    def test_load_invalid_model_path(self):
        """Test that an invalid model path raises RuntimeError."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            # Simulate model loading failure
            mock_yolo.side_effect = Exception("Model file not found")
            
            with pytest.raises(RuntimeError, match="Failed to load YOLO model"):
                YOLODetector(
                    model_path="nonexistent_model.pt",
                    safety_buffer=150,
                    confidence_threshold=0.5
                )
    
    def test_load_corrupted_model(self):
        """Test that a corrupted model file raises RuntimeError."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            # Simulate corrupted model
            mock_yolo.side_effect = Exception("Invalid model format")
            
            with pytest.raises(RuntimeError, match="Failed to load YOLO model"):
                YOLODetector(
                    model_path="corrupted_model.pt",
                    safety_buffer=150,
                    confidence_threshold=0.5
                )
    
    def test_ultralytics_not_installed(self):
        """Test that missing ultralytics package raises ImportError."""
        # Temporarily set YOLO to None to simulate missing package
        import src.yolo_detector
        original_yolo = src.yolo_detector.YOLO
        src.yolo_detector.YOLO = None
        
        try:
            with pytest.raises(ImportError, match="ultralytics package is required"):
                YOLODetector(
                    model_path="yolov8n.pt",
                    safety_buffer=150,
                    confidence_threshold=0.5
                )
        finally:
            # Restore original YOLO
            src.yolo_detector.YOLO = original_yolo


class TestDetectionWithSampleImages:
    """Test object detection with sample images."""
    
    def test_detect_with_valid_frame(self):
        """Test detection on a valid frame with objects."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            # Create mock model and results
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            # Create mock detection results
            mock_result = MagicMock()
            mock_result.boxes = MagicMock()
            
            # Mock detection: one car at position (100, 100, 200, 300)
            mock_result.boxes.xyxy = MagicMock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300]  # x1, y1, x2, y2
            ])
            mock_result.boxes.conf = MagicMock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.85])
            mock_result.boxes.cls = MagicMock()
            mock_result.boxes.cls.cpu.return_value.numpy.return_value = np.array([0])
            mock_result.names = {0: 'car'}
            
            mock_model.return_value = [mock_result]
            
            # Create detector
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            # Create test frame
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            # Run detection
            detections = detector.detect(frame)
            
            # Verify results
            assert len(detections) == 1
            assert detections[0].class_name == 'car'
            assert detections[0].confidence == 0.85
            assert detections[0].bbox.x1 == 100
            assert detections[0].bbox.y1 == 100
            assert detections[0].bbox.x2 == 200
            assert detections[0].bbox.y2 == 300
            assert detections[0].pixel_distance == 180  # 480 - 300
    
    def test_detect_multiple_objects(self):
        """Test detection with multiple objects in frame."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            # Create mock results with multiple detections
            mock_result = MagicMock()
            mock_result.boxes = MagicMock()
            
            # Mock detections: car and person
            mock_result.boxes.xyxy = MagicMock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300],  # car
                [300, 150, 400, 350]   # person
            ])
            mock_result.boxes.conf = MagicMock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.85, 0.92])
            mock_result.boxes.cls = MagicMock()
            mock_result.boxes.cls.cpu.return_value.numpy.return_value = np.array([0, 1])
            mock_result.names = {0: 'car', 1: 'person'}
            
            mock_model.return_value = [mock_result]
            
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            detections = detector.detect(frame)
            
            assert len(detections) == 2
            assert detections[0].class_name == 'car'
            assert detections[1].class_name == 'person'
    
    def test_detect_empty_frame(self):
        """Test detection on frame with no objects."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            # Create mock result with no detections
            mock_result = MagicMock()
            mock_result.boxes = None  # No detections
            
            mock_model.return_value = [mock_result]
            
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            detections = detector.detect(frame)
            
            assert len(detections) == 0
    
    def test_detect_filters_non_target_classes(self):
        """Test that non-target classes are filtered out."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            mock_result = MagicMock()
            mock_result.boxes = MagicMock()
            
            # Mock detections: car (target) and chair (non-target)
            mock_result.boxes.xyxy = MagicMock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300],  # car (target)
                [300, 150, 400, 350]   # chair (non-target)
            ])
            mock_result.boxes.conf = MagicMock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.85, 0.92])
            mock_result.boxes.cls = MagicMock()
            mock_result.boxes.cls.cpu.return_value.numpy.return_value = np.array([0, 1])
            mock_result.names = {0: 'car', 1: 'chair'}
            
            mock_model.return_value = [mock_result]
            
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            detections = detector.detect(frame)
            
            # Only car should be detected, chair filtered out
            assert len(detections) == 1
            assert detections[0].class_name == 'car'
    
    def test_detect_handles_inference_error(self):
        """Test that detection errors are handled gracefully."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            # Simulate inference error
            mock_model.side_effect = Exception("CUDA out of memory")
            
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            # Should return empty list on error, not crash
            detections = detector.detect(frame)
            assert len(detections) == 0


class TestConfidenceFiltering:
    """Test confidence threshold filtering."""
    
    def test_filter_low_confidence_detections(self):
        """Test that detections below confidence threshold are filtered."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            mock_result = MagicMock()
            mock_result.boxes = MagicMock()
            
            # Mock detections with varying confidence
            mock_result.boxes.xyxy = MagicMock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300],  # High confidence
                [300, 150, 400, 350],  # Low confidence
                [500, 200, 600, 400]   # Medium confidence
            ])
            mock_result.boxes.conf = MagicMock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.85, 0.3, 0.6])
            mock_result.boxes.cls = MagicMock()
            mock_result.boxes.cls.cpu.return_value.numpy.return_value = np.array([0, 0, 0])
            mock_result.names = {0: 'car'}
            
            mock_model.return_value = [mock_result]
            
            # Set confidence threshold to 0.5
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            detections = detector.detect(frame)
            
            # Only detections with confidence >= 0.5 should be returned
            assert len(detections) == 2
            assert detections[0].confidence == 0.85
            assert detections[1].confidence == 0.6
    
    def test_confidence_threshold_boundary(self):
        """Test detection at exact confidence threshold."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            mock_result = MagicMock()
            mock_result.boxes = MagicMock()
            
            # Detection exactly at threshold
            mock_result.boxes.xyxy = MagicMock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300]
            ])
            mock_result.boxes.conf = MagicMock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.5])
            mock_result.boxes.cls = MagicMock()
            mock_result.boxes.cls.cpu.return_value.numpy.return_value = np.array([0])
            mock_result.names = {0: 'car'}
            
            mock_model.return_value = [mock_result]
            
            detector = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            detections = detector.detect(frame)
            
            # Detection at exact threshold should NOT be included (< threshold)
            assert len(detections) == 0
    
    def test_different_confidence_thresholds(self):
        """Test detection with different confidence thresholds."""
        with patch('src.yolo_detector.YOLO') as mock_yolo:
            mock_model = MagicMock()
            mock_yolo.return_value = mock_model
            
            mock_result = MagicMock()
            mock_result.boxes = MagicMock()
            
            # Mock detections with varying confidence
            mock_result.boxes.xyxy = MagicMock()
            mock_result.boxes.xyxy.cpu.return_value.numpy.return_value = np.array([
                [100, 100, 200, 300],  # 0.9
                [300, 150, 400, 350],  # 0.7
                [500, 200, 600, 400]   # 0.4
            ])
            mock_result.boxes.conf = MagicMock()
            mock_result.boxes.conf.cpu.return_value.numpy.return_value = np.array([0.9, 0.7, 0.4])
            mock_result.boxes.cls = MagicMock()
            mock_result.boxes.cls.cpu.return_value.numpy.return_value = np.array([0, 0, 0])
            mock_result.names = {0: 'car'}
            
            mock_model.return_value = [mock_result]
            
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            frame = Frame(image=test_image, timestamp=time.time(), frame_id=1)
            
            # Test with threshold 0.3 - all should pass
            detector_low = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.3
            )
            detections_low = detector_low.detect(frame)
            assert len(detections_low) == 3
            
            # Test with threshold 0.6 - only 0.9 and 0.7 should pass
            detector_med = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.6
            )
            detections_med = detector_med.detect(frame)
            assert len(detections_med) == 2
            
            # Test with threshold 0.8 - only 0.9 should pass
            detector_high = YOLODetector(
                model_path="yolov8n.pt",
                safety_buffer=150,
                confidence_threshold=0.8
            )
            detections_high = detector_high.detect(frame)
            assert len(detections_high) == 1


class TestPixelDistanceCalculation:
    """Test pixel distance calculation method."""
    
    def test_calculate_pixel_distance_basic(self):
        """Test basic pixel distance calculation."""
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Test case 1: Object in lower part of frame
        bbox1 = BoundingBox(x1=10, y1=20, x2=100, y2=400)
        distance1 = detector.calculate_pixel_distance(bbox1, frame_height=480)
        assert distance1 == 80, f"Expected 80, got {distance1}"
        
        # Test case 2: Object in middle of frame
        bbox2 = BoundingBox(x1=10, y1=20, x2=100, y2=300)
        distance2 = detector.calculate_pixel_distance(bbox2, frame_height=480)
        assert distance2 == 180, f"Expected 180, got {distance2}"
        
        # Test case 3: Object at bottom edge
        bbox3 = BoundingBox(x1=10, y1=20, x2=100, y2=640)
        distance3 = detector.calculate_pixel_distance(bbox3, frame_height=640)
        assert distance3 == 0, f"Expected 0, got {distance3}"
    
    def test_calculate_pixel_distance_formula(self):
        """Test that the formula frame_height - bbox.bottom is used."""
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        frame_height = 720
        bbox = BoundingBox(x1=50, y1=100, x2=200, y2=500)
        
        distance = detector.calculate_pixel_distance(bbox, frame_height)
        expected = frame_height - bbox.bottom
        
        assert distance == expected
        assert distance == 220


class TestSafetyBufferChecking:
    """Test safety buffer violation detection."""
    
    def test_check_safety_buffer_safe(self):
        """Test that safe detections return True."""
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Create detections that are all safe (distance >= 150)
        detections = [
            Detection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=10, y1=20, x2=100, y2=200),
                pixel_distance=200,  # Safe
                timestamp=time.time()
            ),
            Detection(
                class_name="person",
                confidence=0.85,
                bbox=BoundingBox(x1=50, y1=30, x2=150, y2=250),
                pixel_distance=150,  # Exactly at threshold (safe)
                timestamp=time.time()
            ),
        ]
        
        is_safe = detector.check_safety_buffer(detections)
        assert is_safe is True
    
    def test_check_safety_buffer_violation(self):
        """Test that unsafe detections return False."""
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Create detections with one violation
        detections = [
            Detection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=10, y1=20, x2=100, y2=200),
                pixel_distance=200,  # Safe
                timestamp=time.time()
            ),
            Detection(
                class_name="person",
                confidence=0.85,
                bbox=BoundingBox(x1=50, y1=30, x2=150, y2=400),
                pixel_distance=100,  # VIOLATION (< 150)
                timestamp=time.time()
            ),
        ]
        
        is_safe = detector.check_safety_buffer(detections)
        assert is_safe is False
    
    def test_check_safety_buffer_empty_list(self):
        """Test that empty detection list is safe."""
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        is_safe = detector.check_safety_buffer([])
        assert is_safe is True
    
    def test_check_safety_buffer_multiple_violations(self):
        """Test detection of multiple violations."""
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Create multiple violations
        detections = [
            Detection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=10, y1=20, x2=100, y2=400),
                pixel_distance=50,  # VIOLATION
                timestamp=time.time()
            ),
            Detection(
                class_name="person",
                confidence=0.85,
                bbox=BoundingBox(x1=50, y1=30, x2=150, y2=450),
                pixel_distance=30,  # VIOLATION
                timestamp=time.time()
            ),
        ]
        
        is_safe = detector.check_safety_buffer(detections)
        assert is_safe is False


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
