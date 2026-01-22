"""
Command Prioritizer Module for AI Autonomous Vehicle Vision System.

This module implements the CommandPrioritizer class which manages command
priority logic between YOLO (Fast Stream) and Phi-4 (Smart Stream) decisions.
Safety-critical YOLO commands always take precedence.

Requirements: 5.1, 5.2, 5.3, 5.4, 5.5
"""

import logging
import threading
import time
from typing import Optional, Tuple

from src.models import NavigationCommand

logger = logging.getLogger(__name__)


class CommandPrioritizer:
    """Thread-safe command prioritization logic.
    
    This class implements the priority rules:
    1. YOLO EMERGENCY_STOP always wins (highest priority)
    2. Most recent YOLO command if < 0.5s old
    3. Most recent Phi4 command if < 2.0s old
    4. Default to STOP if all commands are stale
    
    Attributes:
        yolo_timeout: Timeout for YOLO commands (0.5s)
        phi4_timeout: Timeout for Phi-4 commands (2.0s)
    """
    
    YOLO_TIMEOUT = 0.5  # seconds
    PHI4_TIMEOUT = 2.0  # seconds
    
    def __init__(self):
        """Initialize command prioritizer with thread-safe storage.
        
        Requirements: 5.4
        """
        self._lock = threading.Lock()
        
        # Command storage with timestamps
        self._yolo_command: Optional[NavigationCommand] = None
        self._yolo_timestamp: float = 0.0
        
        self._phi4_command: Optional[NavigationCommand] = None
        self._phi4_timestamp: float = 0.0
        
        logger.info("CommandPrioritizer initialized")
    
    def add_yolo_command(self, command: NavigationCommand) -> None:
        """Register a command from YOLO detector.
        
        Args:
            command: NavigationCommand from YOLO
            
        Requirements: 5.4
        """
        with self._lock:
            self._yolo_command = command
            self._yolo_timestamp = time.time()
            logger.debug(f"YOLO command registered: {command.value}")
    
    def add_phi4_command(self, command: NavigationCommand) -> None:
        """Register a command from Phi-4 reasoner.
        
        Args:
            command: NavigationCommand from Phi-4
            
        Requirements: 5.4
        """
        with self._lock:
            self._phi4_command = command
            self._phi4_timestamp = time.time()
            logger.debug(f"Phi-4 command registered: {command.value}")
    
    def get_priority_command(self) -> NavigationCommand:
        """Get the highest priority command based on priority rules.
        
        Priority rules:
        1. YOLO EMERGENCY_STOP always wins
        2. Most recent YOLO command if < 0.5s old
        3. Most recent Phi4 command if < 2.0s old
        4. Default to STOP if all commands stale
        
        Returns:
            NavigationCommand with highest priority
            
        Requirements: 5.1, 5.2, 5.3, 5.5
        """
        with self._lock:
            current_time = time.time()
            
            # Rule 1: YOLO EMERGENCY_STOP always wins
            if (self._yolo_command == NavigationCommand.EMERGENCY_STOP and
                current_time - self._yolo_timestamp < self.YOLO_TIMEOUT):
                logger.info("Priority: YOLO EMERGENCY_STOP (Rule 1)")
                return NavigationCommand.EMERGENCY_STOP
            
            # Rule 2: Most recent YOLO command if < 0.5s old
            yolo_age = current_time - self._yolo_timestamp
            if self._yolo_command is not None and yolo_age < self.YOLO_TIMEOUT:
                logger.debug(f"Priority: YOLO {self._yolo_command.value} (Rule 2, age={yolo_age:.3f}s)")
                return self._yolo_command
            
            # Rule 3: Most recent Phi4 command if < 2.0s old
            phi4_age = current_time - self._phi4_timestamp
            if self._phi4_command is not None and phi4_age < self.PHI4_TIMEOUT:
                logger.debug(f"Priority: Phi-4 {self._phi4_command.value} (Rule 3, age={phi4_age:.3f}s)")
                return self._phi4_command
            
            # Rule 4: Default to STOP if all commands stale
            logger.warning("All commands stale, defaulting to STOP (Rule 4)")
            return NavigationCommand.STOP
    
    def get_command_status(self) -> dict:
        """Get current status of all commands for debugging.
        
        Returns:
            Dictionary with command status information
        """
        with self._lock:
            current_time = time.time()
            return {
                'yolo_command': self._yolo_command.value if self._yolo_command else None,
                'yolo_age': current_time - self._yolo_timestamp if self._yolo_timestamp > 0 else None,
                'phi4_command': self._phi4_command.value if self._phi4_command else None,
                'phi4_age': current_time - self._phi4_timestamp if self._phi4_timestamp > 0 else None,
                'priority_command': self.get_priority_command().value
            }
