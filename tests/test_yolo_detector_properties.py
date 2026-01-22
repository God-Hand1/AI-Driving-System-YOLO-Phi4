"""
Property-based tests for YOLO Detector Module.

This module uses Hypothesis to test universal properties that should hold
across all valid inputs for the YOLODetector class.

Feature: autonomous-vehicle-vision
"""

import pytest
from hypothesis import given, strategies as st, assume
from unittest.mock import patch, MagicMock
import sys

# Mock ultralytics before importing yolo_detector
sys.modules['ultralytics'] = MagicMock()

from src.models import BoundingBox
from src.yolo_detector import YOLODetector


# Strategy for generating valid bounding boxes
@st.composite
def bounding_box_strategy(draw):
    """Generate valid bounding boxes with x1 < x2 and y1 < y2."""
    x1 = draw(st.integers(min_value=0, max_value=1000))
    y1 = draw(st.integers(min_value=0, max_value=1000))
    x2 = draw(st.integers(min_value=x1 + 1, max_value=x1 + 500))
    y2 = draw(st.integers(min_value=y1 + 1, max_value=y1 + 500))
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


class TestPixelDistanceCalculationProperty:
    """
    Property 2: Pixel Distance Calculation Accuracy
    
    For any detection with a bounding box, the calculated pixel distance
    should equal frame_height - bbox.bottom, representing the distance from
    the bottom of the frame to the bottom of the detected object.
    
    **Validates: Requirements 2.3**
    """
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_matches_formula(self, bbox, frame_height):
        """
        Property test: YOLODetector.calculate_pixel_distance should always
        return frame_height - bbox.bottom.
        
        This property ensures that the pixel distance calculation in the
        YOLODetector class is always accurate regardless of the bounding box
        position or frame dimensions.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Only test valid cases where bbox is within frame bounds
        assume(bbox.bottom <= frame_height)
        
        # Create a YOLODetector instance (mock the YOLO model)
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Calculate pixel distance using the detector's method
        calculated_distance = detector.calculate_pixel_distance(bbox, frame_height)
        
        # Expected distance based on the formula
        expected_distance = frame_height - bbox.bottom
        
        # Verify the calculation matches the formula
        assert calculated_distance == expected_distance, (
            f"Pixel distance calculation incorrect: "
            f"got {calculated_distance}, expected {expected_distance} "
            f"(frame_height={frame_height}, bbox.bottom={bbox.bottom})"
        )
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_is_non_negative(self, bbox, frame_height):
        """
        Property test: Pixel distance should always be non-negative for
        valid detections where bbox is within frame bounds.
        
        This ensures that when a bounding box is within frame bounds,
        the calculated distance is always >= 0.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Only test valid cases where bbox is within frame
        assume(bbox.bottom <= frame_height)
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        pixel_distance = detector.calculate_pixel_distance(bbox, frame_height)
        
        # Distance should always be non-negative for valid detections
        assert pixel_distance >= 0, (
            f"Pixel distance should be non-negative, got {pixel_distance} "
            f"(frame_height={frame_height}, bbox.bottom={bbox.bottom})"
        )
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_at_frame_bottom_is_zero(self, bbox, frame_height):
        """
        Property test: When bbox.bottom equals frame_height, pixel distance
        should be exactly 0.
        
        This validates the edge case where an object is at the very bottom
        of the frame (where the vehicle is assumed to be).
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Create a bbox at the bottom of the frame
        bbox_at_bottom = BoundingBox(
            x1=bbox.x1,
            y1=bbox.y1,
            x2=bbox.x2,
            y2=frame_height  # Bottom edge of frame
        )
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        pixel_distance = detector.calculate_pixel_distance(bbox_at_bottom, frame_height)
        
        # Distance should be exactly 0 when object is at frame bottom
        assert pixel_distance == 0, (
            f"Pixel distance should be 0 when bbox.bottom == frame_height, "
            f"got {pixel_distance}"
        )
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_increases_as_object_moves_up(self, bbox, frame_height):
        """
        Property test: As an object moves up in the frame (smaller y2),
        the pixel distance should increase.
        
        This validates the inverse relationship between bbox.bottom and distance.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Only test valid cases where we can move the object up
        assume(bbox.bottom <= frame_height)
        assume(bbox.bottom >= 20)  # Need room to move up
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Calculate distance for original position
        distance1 = detector.calculate_pixel_distance(bbox, frame_height)
        
        # Move object up by 10 pixels (decrease y2)
        bbox_moved_up = BoundingBox(
            x1=bbox.x1,
            y1=max(0, bbox.y1 - 10),
            x2=bbox.x2,
            y2=bbox.y2 - 10
        )
        distance2 = detector.calculate_pixel_distance(bbox_moved_up, frame_height)
        
        # Distance should increase when object moves up
        assert distance2 > distance1, (
            f"Distance should increase when object moves up: "
            f"original distance={distance1}, moved up distance={distance2}"
        )
        
        # The increase should be exactly 10 pixels
        assert distance2 - distance1 == 10, (
            f"Distance should increase by exactly 10 pixels, "
            f"got increase of {distance2 - distance1}"
        )
    
    @given(
        y2=st.integers(min_value=50, max_value=1000),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_only_depends_on_bottom_coordinate(self, y2, frame_height):
        """
        Property test: The pixel distance should only depend on bbox.bottom
        (y2 coordinate) and frame_height, not on other bbox properties.
        
        This ensures that x coordinates and y1 don't affect the calculation.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Only test valid cases
        assume(y2 <= frame_height)
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Create two different bounding boxes with same bottom coordinate
        bbox1 = BoundingBox(x1=10, y1=20, x2=100, y2=y2)
        bbox2 = BoundingBox(x1=500, y1=300, x2=800, y2=y2)
        
        # Calculate distances
        distance1 = detector.calculate_pixel_distance(bbox1, frame_height)
        distance2 = detector.calculate_pixel_distance(bbox2, frame_height)
        
        # Distances should be identical since bottom coordinate is the same
        assert distance1 == distance2, (
            f"Pixel distance should only depend on bbox.bottom: "
            f"bbox1 distance={distance1}, bbox2 distance={distance2}"
        )
        assert distance1 == frame_height - y2
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height1=st.integers(min_value=100, max_value=2000),
        frame_height2=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_changes_with_frame_height(self, bbox, frame_height1, frame_height2):
        """
        Property test: For the same bounding box, pixel distance should
        change proportionally with frame height.
        
        This validates that the calculation correctly uses frame_height.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Only test valid cases
        assume(bbox.bottom <= min(frame_height1, frame_height2))
        assume(frame_height1 != frame_height2)  # Need different heights
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        # Calculate distances for different frame heights
        distance1 = detector.calculate_pixel_distance(bbox, frame_height1)
        distance2 = detector.calculate_pixel_distance(bbox, frame_height2)
        
        # The difference in distances should equal the difference in frame heights
        expected_difference = frame_height2 - frame_height1
        actual_difference = distance2 - distance1
        
        assert actual_difference == expected_difference, (
            f"Distance difference should equal frame height difference: "
            f"expected {expected_difference}, got {actual_difference}"
        )
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_equals_bbox_bottom_property(self, bbox, frame_height):
        """
        Property test: Verify that bbox.bottom property is used correctly
        in the calculation.
        
        This ensures the calculation uses bbox.bottom (which equals bbox.y2).
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        **Validates: Requirements 2.3**
        """
        # Only test valid cases
        assume(bbox.bottom <= frame_height)
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=150,
                confidence_threshold=0.5
            )
        
        pixel_distance = detector.calculate_pixel_distance(bbox, frame_height)
        
        # Verify using both bbox.bottom and bbox.y2
        assert pixel_distance == frame_height - bbox.bottom
        assert pixel_distance == frame_height - bbox.y2
        assert bbox.bottom == bbox.y2  # Verify the property itself


class TestSafetyBufferViolationDetection:
    """
    Property 3: Safety Buffer Violation Detection
    
    For any detection where the pixel distance is less than the configured
    Safety_Buffer threshold, the YOLO_Detector should trigger an EMERGENCY_STOP
    command (return False from check_safety_buffer).
    
    **Validates: Requirements 2.4**
    """
    
    @given(
        pixel_distance=st.integers(min_value=0, max_value=500),
        safety_buffer=st.integers(min_value=50, max_value=300)
    )
    def test_safety_buffer_violation_detection(self, pixel_distance, safety_buffer):
        """
        Property test: check_safety_buffer should return False (violation)
        when any detection has pixel_distance < safety_buffer, and True
        (safe) when all detections have pixel_distance >= safety_buffer.
        
        This property ensures that the safety buffer checking logic correctly
        identifies when objects are too close to the vehicle.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        from src.models import Detection, BoundingBox
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        # Create a detection with the given pixel distance
        detection = Detection(
            class_name="car",
            confidence=0.9,
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
            pixel_distance=pixel_distance,
            timestamp=1234567890.0
        )
        
        # Check safety buffer
        is_safe = detector.check_safety_buffer([detection])
        
        # Verify the result matches the expected behavior
        if pixel_distance < safety_buffer:
            # Violation: object is too close
            assert is_safe is False, (
                f"Expected safety violation (False) when pixel_distance={pixel_distance} "
                f"< safety_buffer={safety_buffer}, but got is_safe={is_safe}"
            )
        else:
            # Safe: object is at safe distance
            assert is_safe is True, (
                f"Expected safe (True) when pixel_distance={pixel_distance} "
                f">= safety_buffer={safety_buffer}, but got is_safe={is_safe}"
            )
    
    @given(
        safety_buffer=st.integers(min_value=50, max_value=300)
    )
    def test_empty_detections_list_is_safe(self, safety_buffer):
        """
        Property test: An empty detections list should always be considered
        safe (return True).
        
        This validates the edge case where no objects are detected.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        # Check safety buffer with empty list
        is_safe = detector.check_safety_buffer([])
        
        # Empty list should always be safe
        assert is_safe is True, (
            f"Empty detections list should be safe, but got is_safe={is_safe}"
        )
    
    @given(
        num_detections=st.integers(min_value=1, max_value=10),
        safety_buffer=st.integers(min_value=100, max_value=300)
    )
    def test_all_safe_detections_returns_true(self, num_detections, safety_buffer):
        """
        Property test: When all detections are at safe distances
        (>= safety_buffer), check_safety_buffer should return True.
        
        This validates that multiple safe detections don't trigger false alarms.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        from src.models import Detection, BoundingBox
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        # Create multiple detections, all at safe distances
        detections = []
        for i in range(num_detections):
            # All detections have distance >= safety_buffer
            safe_distance = safety_buffer + i * 10
            detection = Detection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
                pixel_distance=safe_distance,
                timestamp=1234567890.0
            )
            detections.append(detection)
        
        # Check safety buffer
        is_safe = detector.check_safety_buffer(detections)
        
        # All detections are safe, so result should be True
        assert is_safe is True, (
            f"Expected safe (True) when all {num_detections} detections "
            f"have distance >= {safety_buffer}, but got is_safe={is_safe}"
        )
    
    @given(
        num_safe=st.integers(min_value=0, max_value=5),
        violation_distance=st.integers(min_value=0, max_value=99),
        safety_buffer=st.integers(min_value=100, max_value=300)
    )
    def test_one_violation_triggers_unsafe(self, num_safe, violation_distance, safety_buffer):
        """
        Property test: If even one detection violates the safety buffer,
        check_safety_buffer should return False, regardless of other safe detections.
        
        This validates that a single close object triggers emergency response.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        from src.models import Detection, BoundingBox
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        detections = []
        
        # Add safe detections
        for i in range(num_safe):
            safe_distance = safety_buffer + i * 10
            detection = Detection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
                pixel_distance=safe_distance,
                timestamp=1234567890.0
            )
            detections.append(detection)
        
        # Add one detection that violates the safety buffer
        violation = Detection(
            class_name="person",
            confidence=0.95,
            bbox=BoundingBox(x1=300, y1=300, x2=400, y2=400),
            pixel_distance=violation_distance,
            timestamp=1234567890.0
        )
        detections.append(violation)
        
        # Check safety buffer
        is_safe = detector.check_safety_buffer(detections)
        
        # Should be unsafe due to the one violation
        assert is_safe is False, (
            f"Expected unsafe (False) when one detection has distance={violation_distance} "
            f"< safety_buffer={safety_buffer}, even with {num_safe} safe detections, "
            f"but got is_safe={is_safe}"
        )
    
    @given(
        safety_buffer=st.integers(min_value=50, max_value=300)
    )
    def test_boundary_case_exactly_at_buffer(self, safety_buffer):
        """
        Property test: A detection exactly at the safety buffer distance
        should be considered safe (distance >= buffer).
        
        This validates the boundary condition.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        from src.models import Detection, BoundingBox
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        # Create detection exactly at the safety buffer distance
        detection = Detection(
            class_name="car",
            confidence=0.9,
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
            pixel_distance=safety_buffer,  # Exactly at the threshold
            timestamp=1234567890.0
        )
        
        # Check safety buffer
        is_safe = detector.check_safety_buffer([detection])
        
        # Should be safe (>= is the condition, not >)
        assert is_safe is True, (
            f"Expected safe (True) when pixel_distance={safety_buffer} "
            f"equals safety_buffer={safety_buffer}, but got is_safe={is_safe}"
        )
    
    @given(
        safety_buffer=st.integers(min_value=50, max_value=300)
    )
    def test_boundary_case_one_pixel_below_buffer(self, safety_buffer):
        """
        Property test: A detection one pixel below the safety buffer
        should trigger a violation.
        
        This validates the strict boundary condition.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        from src.models import Detection, BoundingBox
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        # Create detection one pixel below the safety buffer
        detection = Detection(
            class_name="car",
            confidence=0.9,
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
            pixel_distance=safety_buffer - 1,  # One pixel too close
            timestamp=1234567890.0
        )
        
        # Check safety buffer
        is_safe = detector.check_safety_buffer([detection])
        
        # Should be unsafe
        assert is_safe is False, (
            f"Expected unsafe (False) when pixel_distance={safety_buffer - 1} "
            f"< safety_buffer={safety_buffer}, but got is_safe={is_safe}"
        )
    
    @given(
        num_violations=st.integers(min_value=1, max_value=10),
        safety_buffer=st.integers(min_value=100, max_value=300)
    )
    def test_multiple_violations_returns_false(self, num_violations, safety_buffer):
        """
        Property test: When multiple detections violate the safety buffer,
        check_safety_buffer should return False.
        
        This validates that multiple violations are correctly detected.
        
        Feature: autonomous-vehicle-vision, Property 3: Safety Buffer Violation Detection
        **Validates: Requirements 2.4**
        """
        from src.models import Detection, BoundingBox
        
        with patch('src.yolo_detector.YOLO'):
            detector = YOLODetector(
                model_path="mock_model.pt",
                safety_buffer=safety_buffer,
                confidence_threshold=0.5
            )
        
        # Create multiple detections, all violating the safety buffer
        detections = []
        for i in range(num_violations):
            # All detections have distance < safety_buffer
            violation_distance = safety_buffer - 10 - i * 5
            if violation_distance < 0:
                violation_distance = 0
            detection = Detection(
                class_name="car",
                confidence=0.9,
                bbox=BoundingBox(x1=100, y1=100, x2=200, y2=200),
                pixel_distance=violation_distance,
                timestamp=1234567890.0
            )
            detections.append(detection)
        
        # Check safety buffer
        is_safe = detector.check_safety_buffer(detections)
        
        # Should be unsafe due to violations
        assert is_safe is False, (
            f"Expected unsafe (False) when all {num_violations} detections "
            f"violate safety_buffer={safety_buffer}, but got is_safe={is_safe}"
        )


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
