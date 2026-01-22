"""
YOLO Detector Module for AI Autonomous Vehicle Vision System.

This module implements the YOLODetector class which provides local real-time
object detection using YOLOv8/v11 models from ultralytics. It processes every
frame for immediate hazard detection and safety monitoring.

Requirements: 2.1, 2.2, 2.3, 2.4
"""

import logging
import time
from typing import List, Optional

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore

from src.models import Detection, BoundingBox, Frame

logger = logging.getLogger(__name__)


class YOLODetector:
    """Local real-time object detection using YOLO.
    
    This class handles:
    - Loading YOLO models (YOLOv8/v11)
    - Running inference on camera frames
    - Parsing detections into structured Detection objects
    - Filtering by confidence threshold
    - Calculating pixel distances for safety checks
    
    Attributes:
        model: Loaded YOLO model instance
        safety_buffer: Minimum safe distance in pixels
        confidence_threshold: Minimum confidence for valid detections
    """
    
    # Target object classes for autonomous vehicle navigation
    TARGET_CLASSES = {
        'car', 'person', 'truck', 'bicycle', 'motorcycle', 
        'traffic light', 'stop sign', 'bus'
    }
    
    def __init__(
        self, 
        model_path: str, 
        safety_buffer: int, 
        confidence_threshold: float = 0.5
    ):
        """Initialize YOLO detector with model and safety parameters.
        
        Args:
            model_path: Path to YOLO model file (e.g., 'yolov8n.pt')
            safety_buffer: Minimum safe distance in pixels
            confidence_threshold: Minimum confidence score (0.0 to 1.0)
            
        Raises:
            RuntimeError: If YOLO model fails to load
            ImportError: If ultralytics package is not installed
        """
        if YOLO is None:
            raise ImportError(
                "ultralytics package is required for YOLODetector. "
                "Install with: pip install ultralytics"
            )
        
        self.safety_buffer = safety_buffer
        self.confidence_threshold = confidence_threshold
        
        try:
            logger.info(f"Loading YOLO model from {model_path}")
            self.model = YOLO(model_path)
            logger.info(f"YOLO model loaded successfully: {model_path}")
        except Exception as e:
            logger.critical(f"Failed to load YOLO model from {model_path}: {e}")
            raise RuntimeError(f"Failed to load YOLO model: {e}") from e
    
    def detect(self, frame: Frame) -> List[Detection]:
        """Run object detection on a frame and return filtered detections.
        
        This method:
        1. Runs YOLO inference on the frame
        2. Filters detections by confidence threshold
        3. Filters for target object classes
        4. Calculates pixel distance for each detection
        5. Returns structured Detection objects
        
        Args:
            frame: Frame object containing image and metadata
            
        Returns:
            List of Detection objects with bounding boxes and distances
            
        Requirements: 2.1, 2.2
        """
        try:
            # Run YOLO inference
            # verbose=False to suppress per-frame output
            results = self.model(frame.image, verbose=False)
            
            detections = []
            frame_height = frame.image.shape[0]
            
            # Parse results from first image (we only process one frame at a time)
            if len(results) > 0:
                result = results[0]
                
                # Extract boxes, confidences, and class names
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy()
                    
                    # Get class names from model
                    names = result.names
                    
                    for box, conf, cls_id in zip(boxes, confidences, class_ids):
                        # Filter by confidence threshold
                        if conf < self.confidence_threshold:
                            continue
                        
                        # Get class name
                        class_name = names[int(cls_id)]
                        
                        # Filter for target classes (relevant for autonomous driving)
                        if class_name not in self.TARGET_CLASSES:
                            continue
                        
                        # Create bounding box
                        bbox = BoundingBox(
                            x1=int(box[0]),
                            y1=int(box[1]),
                            x2=int(box[2]),
                            y2=int(box[3])
                        )
                        
                        # Calculate pixel distance
                        pixel_distance = self.calculate_pixel_distance(
                            bbox, frame_height
                        )
                        
                        # Create detection object
                        detection = Detection(
                            class_name=class_name,
                            confidence=float(conf),
                            bbox=bbox,
                            pixel_distance=pixel_distance,
                            timestamp=frame.timestamp
                        )
                        
                        detections.append(detection)
            
            logger.debug(
                f"Frame {frame.frame_id}: Detected {len(detections)} objects"
            )
            return detections
            
        except Exception as e:
            logger.error(f"Error during YOLO detection: {e}", exc_info=True)
            return []
    
    def calculate_pixel_distance(
        self, 
        bbox: BoundingBox, 
        frame_height: int
    ) -> int:
        """Calculate pixel distance from vehicle to detected object.
        
        The distance is calculated as the vertical distance from the bottom
        of the frame (where the vehicle is assumed to be) to the bottom of
        the detected object's bounding box.
        
        Formula: pixel_distance = frame_height - bbox.bottom
        
        Args:
            bbox: Bounding box of the detected object
            frame_height: Height of the frame in pixels
            
        Returns:
            Pixel distance from vehicle to object
            
        Requirements: 2.3
        """
        return frame_height - bbox.bottom
    
    def check_safety_buffer(
        self, 
        detections: List[Detection]
    ) -> bool:
        """Check if any detection violates the safety buffer.
        
        Returns True if all detections are at a safe distance (no violations).
        Returns False if any detection is closer than the safety buffer.
        
        Args:
            detections: List of Detection objects to check
            
        Returns:
            True if safe (no violations), False if any object too close
            
        Requirements: 2.4
        """
        for detection in detections:
            if detection.pixel_distance < self.safety_buffer:
                logger.warning(
                    f"Safety buffer violation: {detection.class_name} at "
                    f"{detection.pixel_distance}px (threshold: {self.safety_buffer}px)"
                )
                return False
        
        return True
