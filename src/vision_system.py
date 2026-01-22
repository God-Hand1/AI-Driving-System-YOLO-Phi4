"""
Main Vision System Module for AI Autonomous Vehicle Vision System.

This module implements the VisionSystem class which integrates all components
and manages the three processing threads: Fast Stream (YOLO), Smart Stream (Phi-4),
and Command Execution.

Requirements: 2.1, 2.4, 3.1, 3.2, 3.3, 5.1, 5.2, 5.3, 7.3, 7.4, 8.1, 8.2, 8.3
"""

import logging
import threading
import time
from typing import Optional

from src.camera_capture import CameraCapture
from src.yolo_detector import YOLODetector
from src.phi4_reasoner import Phi4Reasoner
from src.command_prioritizer import CommandPrioritizer
from src.hardware_controller import HardwareController
from src.models import Config, NavigationCommand

logger = logging.getLogger(__name__)


class VisionSystem:
    """Main vision system integrating all components.
    
    This class manages three processing threads:
    1. Fast Stream: YOLO detection on every frame
    2. Smart Stream: Phi-4 reasoning on every Nth frame
    3. Command Execution: Send priority commands to hardware
    
    Attributes:
        config: System configuration
        camera: Camera capture instance
        yolo: YOLO detector instance
        phi4: Phi-4 reasoner instance
        prioritizer: Command prioritizer instance
        hardware: Hardware controller instance
    """
    
    COMMAND_EXECUTION_RATE = 10  # Hz
    
    def __init__(self, config: Config):
        """Initialize vision system with all components.
        
        Args:
            config: Complete system configuration
            
        Requirements: 7.3
        """
        self.config = config
        
        logger.info("Initializing Vision System...")
        
        # Initialize components
        try:
            self.camera = CameraCapture(
                camera_id=config.camera.device_id,
                buffer_size=config.camera.buffer_size
            )
            
            self.yolo = YOLODetector(
                model_path=config.yolo.model_path,
                safety_buffer=config.yolo.safety_buffer_pixels,
                confidence_threshold=config.yolo.confidence_threshold
            )
            
            self.phi4 = Phi4Reasoner(
                api_key=config.phi4.api_key,
                api_endpoint=config.phi4.api_endpoint,
                timeout=config.phi4.timeout_seconds,
                frame_interval=config.phi4.frame_interval
            )
            
            self.prioritizer = CommandPrioritizer()
            
            self.hardware = HardwareController(
                serial_port=config.hardware.serial_port,
                baud_rate=config.hardware.baud_rate,
                command_timeout=config.hardware.command_timeout,
                test_mode=config.hardware.test_mode
            )
            
            logger.info("All components initialized successfully")
            
        except Exception as e:
            logger.critical(f"Failed to initialize components: {e}", exc_info=True)
            raise
        
        # Thread management
        self._stop_event = threading.Event()
        self._fast_stream_thread: Optional[threading.Thread] = None
        self._smart_stream_thread: Optional[threading.Thread] = None
        self._command_thread: Optional[threading.Thread] = None
        
        self._running = False
    
    def start(self) -> None:
        """Start all processing threads.
        
        Launches:
        1. Camera capture thread
        2. Fast Stream (YOLO) thread
        3. Smart Stream (Phi-4) thread
        4. Command Execution thread
        
        Requirements: 7.4
        """
        if self._running:
            logger.warning("Vision system is already running")
            return
        
        logger.info("Starting Vision System...")
        
        self._stop_event.clear()
        self._running = True
        
        # Start camera
        self.camera.start()
        
        # Start processing threads
        self._fast_stream_thread = threading.Thread(
            target=self._fast_stream_loop,
            name="FastStream",
            daemon=True
        )
        self._fast_stream_thread.start()
        
        self._smart_stream_thread = threading.Thread(
            target=self._smart_stream_loop,
            name="SmartStream",
            daemon=True
        )
        self._smart_stream_thread.start()
        
        self._command_thread = threading.Thread(
            target=self._command_execution_loop,
            name="CommandExecution",
            daemon=True
        )
        self._command_thread.start()
        
        logger.info("Vision System started successfully")
    
    def stop(self) -> None:
        """Stop all processing threads and release resources.
        
        Performs graceful shutdown of all components.
        
        Requirements: 7.4
        """
        if not self._running:
            logger.warning("Vision system is not running")
            return
        
        logger.info("Stopping Vision System...")
        
        self._stop_event.set()
        self._running = False
        
        # Stop camera
        self.camera.stop()
        
        # Wait for threads to finish
        threads = [
            self._fast_stream_thread,
            self._smart_stream_thread,
            self._command_thread
        ]
        
        for thread in threads:
            if thread and thread.is_alive():
                thread.join(timeout=2.0)
                if thread.is_alive():
                    logger.warning(f"Thread {thread.name} did not stop within timeout")
        
        # Close hardware connection
        self.hardware.close()
        
        logger.info("Vision System stopped")
    
    def _fast_stream_loop(self) -> None:
        """Fast Stream: YOLO detection on every frame.
        
        This loop:
        1. Gets latest frame from camera
        2. Runs YOLO detection
        3. Checks safety buffer
        4. Sends EMERGENCY_STOP if violation detected
        5. Logs all detections
        
        Requirements: 2.1, 2.4, 8.1
        """
        logger.info("Fast Stream started")
        
        frame_count = 0
        
        while not self._stop_event.is_set():
            try:
                # Get latest frame
                frame = self.camera.get_latest_frame()
                
                if frame is None:
                    time.sleep(0.01)  # Wait for frames
                    continue
                
                frame_count += 1
                
                # Run YOLO detection
                detections = self.yolo.detect(frame)
                
                # Log detections
                if detections:
                    logger.debug(f"Fast Stream: {len(detections)} objects detected")
                    for det in detections:
                        logger.debug(
                            f"  {det.class_name}: conf={det.confidence:.2f}, "
                            f"distance={det.pixel_distance}px"
                        )
                
                # Check safety buffer
                is_safe = self.yolo.check_safety_buffer(detections)
                
                if not is_safe:
                    # Safety violation - send EMERGENCY_STOP
                    logger.warning("Safety buffer violation detected - EMERGENCY_STOP")
                    self.prioritizer.add_yolo_command(NavigationCommand.EMERGENCY_STOP)
                else:
                    # No violation - send MOVE_FORWARD or STOP based on detections
                    if detections:
                        # Objects detected but safe - proceed cautiously
                        self.prioritizer.add_yolo_command(NavigationCommand.MOVE_FORWARD)
                    else:
                        # No objects - safe to proceed
                        self.prioritizer.add_yolo_command(NavigationCommand.MOVE_FORWARD)
                
                # Log every 100 frames
                if frame_count % 100 == 0:
                    logger.info(f"Fast Stream: Processed {frame_count} frames")
                
            except Exception as e:
                logger.error(f"Error in Fast Stream: {e}", exc_info=True)
                # On error, send STOP for safety
                self.prioritizer.add_yolo_command(NavigationCommand.STOP)
                time.sleep(0.1)
        
        logger.info("Fast Stream stopped")
    
    def _smart_stream_loop(self) -> None:
        """Smart Stream: Phi-4 reasoning on every Nth frame.
        
        This loop:
        1. Checks if frame should be processed (every Nth frame)
        2. Sends frame to Phi-4 API
        3. Gets navigation command
        4. Sends command to prioritizer
        5. Logs API interactions
        
        Requirements: 3.1, 3.2, 3.3, 8.2
        """
        logger.info("Smart Stream started")
        
        frame_count = 0
        
        while not self._stop_event.is_set():
            try:
                # Get latest frame
                frame = self.camera.get_latest_frame()
                
                if frame is None:
                    time.sleep(0.1)  # Wait for frames
                    continue
                
                frame_count += 1
                
                # Check if this frame should be processed
                if not self.phi4.should_process_frame(frame.frame_id):
                    time.sleep(0.01)
                    continue
                
                logger.info(f"Smart Stream: Processing frame {frame.frame_id}")
                
                # Analyze frame with Phi-4
                command = self.phi4.analyze_frame(frame)
                
                # Send command to prioritizer
                self.prioritizer.add_phi4_command(command)
                
                logger.info(f"Smart Stream: Phi-4 command = {command.value}")
                
            except Exception as e:
                logger.error(f"Error in Smart Stream: {e}", exc_info=True)
                # On error, send STOP for safety
                self.prioritizer.add_phi4_command(NavigationCommand.STOP)
                time.sleep(1.0)
        
        logger.info("Smart Stream stopped")
    
    def _command_execution_loop(self) -> None:
        """Command Execution: Send priority commands to hardware.
        
        This loop:
        1. Gets priority command from prioritizer
        2. Sends to hardware controller
        3. Logs all commands
        4. Runs at 10Hz
        
        Requirements: 5.1, 5.2, 5.3, 8.3
        """
        logger.info("Command Execution started")
        
        loop_interval = 1.0 / self.COMMAND_EXECUTION_RATE
        command_count = 0
        
        while not self._stop_event.is_set():
            try:
                # Get priority command
                command = self.prioritizer.get_priority_command()
                
                # Send to hardware
                success = self.hardware.send_command(command)
                
                if success:
                    command_count += 1
                    logger.debug(f"Command sent: {command.value}")
                else:
                    logger.warning(f"Failed to send command: {command.value}")
                
                # Log every 100 commands
                if command_count % 100 == 0:
                    logger.info(f"Command Execution: Sent {command_count} commands")
                
                # Wait for next cycle
                time.sleep(loop_interval)
                
            except Exception as e:
                logger.error(f"Error in Command Execution: {e}", exc_info=True)
                # Try to send STOP on error
                try:
                    self.hardware.send_command(NavigationCommand.STOP)
                except Exception:
                    pass
                time.sleep(loop_interval)
        
        # Send final STOP command
        try:
            logger.info("Sending final STOP command")
            self.hardware.send_command(NavigationCommand.STOP)
        except Exception as e:
            logger.error(f"Failed to send final STOP: {e}")
        
        logger.info("Command Execution stopped")
    
    def is_running(self) -> bool:
        """Check if vision system is running.
        
        Returns:
            True if system is running, False otherwise
        """
        return self._running
    
    def get_status(self) -> dict:
        """Get current system status for monitoring.
        
        Returns:
            Dictionary with system status information
        """
        return {
            'running': self._running,
            'camera_running': self.camera.is_running(),
            'command_status': self.prioritizer.get_command_status(),
            'threads_alive': {
                'fast_stream': self._fast_stream_thread.is_alive() if self._fast_stream_thread else False,
                'smart_stream': self._smart_stream_thread.is_alive() if self._smart_stream_thread else False,
                'command_execution': self._command_thread.is_alive() if self._command_thread else False
            }
        }
