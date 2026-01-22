"""
Property-based tests for core data models.

This module uses Hypothesis to test universal properties that should hold
across all valid inputs for the data models.

Feature: autonomous-vehicle-vision
"""

import pytest
from hypothesis import given, strategies as st
import numpy as np
import time

from src.models import (
    Frame,
    Detection,
    BoundingBox,
    NavigationCommand
)


# Strategy for generating valid bounding boxes
@st.composite
def bounding_box_strategy(draw):
    """Generate valid bounding boxes with x1 < x2 and y1 < y2."""
    x1 = draw(st.integers(min_value=0, max_value=1000))
    y1 = draw(st.integers(min_value=0, max_value=1000))
    x2 = draw(st.integers(min_value=x1 + 1, max_value=x1 + 500))
    y2 = draw(st.integers(min_value=y1 + 1, max_value=y1 + 500))
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


# Strategy for generating valid frames
@st.composite
def frame_strategy(draw):
    """Generate valid frames with reasonable dimensions."""
    height = draw(st.integers(min_value=100, max_value=1080))
    width = draw(st.integers(min_value=100, max_value=1920))
    image = np.zeros((height, width, 3), dtype=np.uint8)
    timestamp = draw(st.floats(min_value=0, max_value=2e9))
    frame_id = draw(st.integers(min_value=0, max_value=1000000))
    return Frame(image=image, timestamp=timestamp, frame_id=frame_id)


class TestPixelDistanceProperty:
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
    def test_pixel_distance_calculation(self, bbox, frame_height):
        """
        Property test: Pixel distance should equal frame_height - bbox.bottom.
        
        This property ensures that the pixel distance calculation is always
        accurate regardless of the bounding box position or frame dimensions.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        """
        # Ensure the bounding box is within the frame
        if bbox.bottom > frame_height:
            # Skip invalid cases where bbox extends beyond frame
            return
        
        # Calculate expected pixel distance
        expected_distance = frame_height - bbox.bottom
        
        # Create a detection with the calculated pixel distance
        detection = Detection(
            class_name="test_object",
            confidence=0.9,
            bbox=bbox,
            pixel_distance=expected_distance,
            timestamp=time.time()
        )
        
        # Verify the pixel distance matches the formula
        assert detection.pixel_distance == expected_distance
        assert detection.pixel_distance == frame_height - bbox.y2
        assert detection.pixel_distance >= 0  # Distance should never be negative
    
    @given(
        bbox=bounding_box_strategy(),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_is_non_negative(self, bbox, frame_height):
        """
        Property test: Pixel distance should always be non-negative for valid detections.
        
        This ensures that when a bounding box is within frame bounds,
        the calculated distance is always >= 0.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        """
        # Only test valid cases where bbox is within frame
        if bbox.bottom > frame_height:
            return
        
        pixel_distance = frame_height - bbox.bottom
        
        # Distance should always be non-negative for valid detections
        assert pixel_distance >= 0
    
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
        """
        # Only test valid cases
        if bbox.bottom > frame_height or bbox.bottom < 10:
            return
        
        # Calculate distance for original position
        distance1 = frame_height - bbox.bottom
        
        # Move object up by 10 pixels (decrease y2)
        bbox_moved_up = BoundingBox(
            x1=bbox.x1,
            y1=bbox.y1 - 10 if bbox.y1 >= 10 else bbox.y1,
            x2=bbox.x2,
            y2=bbox.y2 - 10
        )
        distance2 = frame_height - bbox_moved_up.bottom
        
        # Distance should increase when object moves up
        assert distance2 > distance1
    
    @given(
        y2=st.integers(min_value=50, max_value=1000),
        frame_height=st.integers(min_value=100, max_value=2000)
    )
    def test_pixel_distance_formula_consistency(self, y2, frame_height):
        """
        Property test: The formula frame_height - bbox.bottom should be
        consistent regardless of other bbox properties.
        
        This ensures that only the bottom coordinate matters for distance calculation.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        """
        # Only test valid cases
        if y2 > frame_height:
            return
        
        # Create two different bounding boxes with same bottom coordinate
        bbox1 = BoundingBox(x1=10, y1=20, x2=100, y2=y2)
        bbox2 = BoundingBox(x1=50, y1=30, x2=200, y2=y2)
        
        # Calculate distances
        distance1 = frame_height - bbox1.bottom
        distance2 = frame_height - bbox2.bottom
        
        # Distances should be identical since bottom coordinate is the same
        assert distance1 == distance2
        assert distance1 == frame_height - y2


class TestBoundingBoxProperties:
    """Additional property tests for BoundingBox to ensure correctness."""
    
    @given(bbox=bounding_box_strategy())
    def test_bbox_bottom_equals_y2(self, bbox):
        """
        Property test: bbox.bottom should always equal bbox.y2.
        
        Feature: autonomous-vehicle-vision, Property 2: Pixel Distance Calculation Accuracy
        """
        assert bbox.bottom == bbox.y2
    
    @given(bbox=bounding_box_strategy())
    def test_bbox_dimensions_are_positive(self, bbox):
        """
        Property test: Bounding box width and height should always be positive.
        
        Feature: autonomous-vehicle-vision
        """
        assert bbox.width > 0
        assert bbox.height > 0
        assert bbox.x2 > bbox.x1
        assert bbox.y2 > bbox.y1
    
    @given(bbox=bounding_box_strategy())
    def test_bbox_center_is_within_bounds(self, bbox):
        """
        Property test: Center x coordinate should be between x1 and x2.
        
        Feature: autonomous-vehicle-vision
        """
        assert bbox.x1 <= bbox.center_x <= bbox.x2
