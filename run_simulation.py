#!/usr/bin/env python3
"""
Simulation mode for AI Autonomous Vehicle Vision System.

This script simulates the system operation without requiring actual hardware.
It demonstrates the complete workflow with synthetic data.
"""

import logging
import time
import numpy as np
import signal
import sys
from pathlib import Path

from src.config_manager import ConfigManager
from src.yolo_detector import YOLODetector
from src.phi4_reasoner import Phi4Reasoner
from src.command_prioritizer import CommandPrioritizer
from src.models import Frame, NavigationCommand
from src.logging_config import setup_logging

# Set up logging
setup_logging(log_level=logging.INFO)
logger = logging.getLogger(__name__)

# Global flag for graceful shutdown
running = True


def signal_handler(signum, frame):
    """Handle shutdown signals."""
    global running
    logger.info("Shutdown signal received")
    running = False


def simulate_camera_frames():
    """Generate simulated camera frames."""
    frame_id = 0
    while True:
        # Create synthetic frame (black image with some noise)
        image = np.random.randint(0, 50, (480, 640, 3), dtype=np.uint8)
        
        # Occasionally add a "car" (white rectangle) to trigger detection
        if frame_id % 30 == 0:  # Every 30 frames
            # Add a white rectangle to simulate a car
            image[200:300, 250:400] = 255
        
        frame = Frame(
            image=image,
            timestamp=time.time(),
            frame_id=frame_id
        )
        
        frame_id += 1
        yield frame


def main():
    """Run simulation."""
    global running
    
    print("\n" + "=" * 70)
    print("AI AUTONOMOUS VEHICLE VISION SYSTEM - SIMULATION MODE")
    print("=" * 70)
    print()
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Load configuration
        logger.info("Loading configuration...")
        config = ConfigManager.load_config("config/default_config.yaml")
        ConfigManager.validate_config(config)
        logger.info("Configuration loaded successfully")
        
        # Initialize components
        logger.info("Initializing components...")
        
        yolo = YOLODetector(
            model_path=config.yolo.model_path,
            safety_buffer=config.yolo.safety_buffer_pixels,
            confidence_threshold=config.yolo.confidence_threshold
        )
        logger.info("✓ YOLO Detector initialized")
        
        prioritizer = CommandPrioritizer()
        logger.info("✓ Command Prioritizer initialized")
        
        # Note: We skip Phi4Reasoner and HardwareController in simulation
        logger.info("✓ All components initialized (simulation mode)")
        
        print()
        print("=" * 70)
        print("SIMULATION RUNNING")
        print("=" * 70)
        print("Press Ctrl+C to stop")
        print("=" * 70)
        print()
        
        # Simulation loop
        frame_generator = simulate_camera_frames()
        frame_count = 0
        detection_count = 0
        
        start_time = time.time()
        last_status_time = start_time
        
        while running:
            # Get next frame
            frame = next(frame_generator)
            frame_count += 1
            
            # Fast Stream: YOLO detection
            detections = yolo.detect(frame)
            
            if detections:
                detection_count += 1
                logger.info(f"Frame {frame.frame_id}: Detected {len(detections)} objects")
                
                for det in detections:
                    logger.info(
                        f"  - {det.class_name}: confidence={det.confidence:.2f}, "
                        f"distance={det.pixel_distance}px"
                    )
                
                # Check safety buffer
                is_safe = yolo.check_safety_buffer(detections)
                
                if not is_safe:
                    logger.warning("⚠️  SAFETY BUFFER VIOLATION - EMERGENCY_STOP")
                    prioritizer.add_yolo_command(NavigationCommand.EMERGENCY_STOP)
                else:
                    prioritizer.add_yolo_command(NavigationCommand.MOVE_FORWARD)
            else:
                # No detections - safe to proceed
                prioritizer.add_yolo_command(NavigationCommand.MOVE_FORWARD)
            
            # Smart Stream: Simulate Phi-4 reasoning (every 10th frame)
            if frame.frame_id % 10 == 0:
                # Simulate Phi-4 decision
                phi4_commands = [
                    NavigationCommand.MOVE_FORWARD,
                    NavigationCommand.TURN_LEFT,
                    NavigationCommand.TURN_RIGHT
                ]
                phi4_cmd = phi4_commands[frame.frame_id % 3]
                prioritizer.add_phi4_command(phi4_cmd)
                logger.info(f"Frame {frame.frame_id}: Phi-4 decision = {phi4_cmd.value}")
            
            # Command Execution: Get priority command
            priority_cmd = prioritizer.get_priority_command()
            
            # Simulate sending to hardware
            if frame_count % 10 == 0:  # Log every 10 frames
                logger.info(f"→ Sending command to hardware: {priority_cmd.value}")
            
            # Status update every 5 seconds
            current_time = time.time()
            if current_time - last_status_time >= 5.0:
                elapsed = current_time - start_time
                fps = frame_count / elapsed
                
                print()
                print("-" * 70)
                print(f"STATUS UPDATE:")
                print(f"  Runtime: {elapsed:.1f}s")
                print(f"  Frames processed: {frame_count}")
                print(f"  FPS: {fps:.1f}")
                print(f"  Detections: {detection_count}")
                print(f"  Current command: {priority_cmd.value}")
                print("-" * 70)
                print()
                
                last_status_time = current_time
            
            # Simulate frame rate (~30 FPS)
            time.sleep(0.033)
        
        # Final statistics
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        
        print()
        print("=" * 70)
        print("SIMULATION COMPLETE")
        print("=" * 70)
        print(f"Total runtime: {elapsed:.1f}s")
        print(f"Total frames: {frame_count}")
        print(f"Average FPS: {fps:.1f}")
        print(f"Total detections: {detection_count}")
        print("=" * 70)
        
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.error(f"Simulation error: {e}", exc_info=True)
        return 1
    
    logger.info("Simulation ended")
    return 0


if __name__ == '__main__':
    sys.exit(main())
