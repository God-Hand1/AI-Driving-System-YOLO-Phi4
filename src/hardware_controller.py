"""
Hardware Controller Module for AI Autonomous Vehicle Vision System.

This module implements the HardwareController class which manages serial
communication with the Arduino motor controller. It handles command encoding,
acknowledgment protocol, retry logic, and error recovery.

Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 12.1, 12.2, 12.4, 12.5
"""

import logging
import time
from typing import Optional
import serial

from src.models import NavigationCommand

logger = logging.getLogger(__name__)


class HardwareController:
    """Serial communication with Arduino motor controller.
    
    This class handles:
    - Serial port initialization and configuration
    - Command encoding to protocol format
    - Acknowledgment protocol with timeout
    - Retry logic for failed commands
    - Error handling and reconnection
    
    Attributes:
        serial_port: Serial port name (e.g., '/dev/ttyUSB0')
        baud_rate: Serial communication baud rate
        command_timeout: Timeout for acknowledgment
    """
    
    # Command encoding map
    COMMAND_MAP = {
        NavigationCommand.MOVE_FORWARD: 'F',
        NavigationCommand.TURN_LEFT: 'L',
        NavigationCommand.TURN_RIGHT: 'R',
        NavigationCommand.STOP: 'S',
        NavigationCommand.EMERGENCY_STOP: 'E'
    }
    
    MAX_RETRIES = 3
    RETRY_DELAY = 0.1  # 100ms
    ACK_TIMEOUT = 0.5  # 500ms
    RECONNECT_INTERVAL = 5.0  # 5 seconds
    
    def __init__(
        self,
        serial_port: str,
        baud_rate: int,
        command_timeout: float,
        test_mode: bool = False
    ):
        """Initialize hardware controller with serial configuration.
        
        Args:
            serial_port: Serial port name (e.g., '/dev/ttyUSB0' or 'COM3')
            baud_rate: Serial communication baud rate (default 9600)
            command_timeout: Timeout for command acknowledgment
            test_mode: If True, run in simulation mode without hardware
            
        Requirements: 6.1
        """
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.command_timeout = command_timeout
        self.test_mode = test_mode
        
        self._serial: Optional[serial.Serial] = None
        self._last_reconnect_attempt = 0.0
        
        # Try initial connection (skip in test mode)
        if not self.test_mode:
            self._connect()
        else:
            logger.info("HardwareController running in TEST MODE (no hardware)")
        
        logger.info(f"HardwareController initialized: {serial_port} @ {baud_rate} baud")
    
    def _connect(self) -> bool:
        """Establish serial connection to Arduino.
        
        Returns:
            True if connection successful, False otherwise
            
        Requirements: 6.1
        """
        try:
            self._serial = serial.Serial(
                port=self.serial_port,
                baudrate=self.baud_rate,
                timeout=self.ACK_TIMEOUT,
                write_timeout=1.0
            )
            
            # Wait for Arduino to reset
            time.sleep(2.0)
            
            # Clear any pending data
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()
            
            logger.info(f"Serial connection established: {self.serial_port}")
            return True
            
        except serial.SerialException as e:
            logger.error(f"Failed to open serial port {self.serial_port}: {e}")
            self._serial = None
            return False
        except Exception as e:
            logger.error(f"Unexpected error connecting to serial port: {e}", exc_info=True)
            self._serial = None
            return False
    
    def reconnect(self) -> bool:
        """Attempt to reconnect to Arduino.
        
        Returns:
            True if reconnection successful, False otherwise
            
        Requirements: 6.4
        """
        current_time = time.time()
        
        # Rate limit reconnection attempts
        if current_time - self._last_reconnect_attempt < self.RECONNECT_INTERVAL:
            return False
        
        self._last_reconnect_attempt = current_time
        
        logger.info("Attempting to reconnect to Arduino...")
        
        # Close existing connection if any
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        
        # Try to reconnect
        return self._connect()
    
    def send_command(self, command: NavigationCommand) -> bool:
        """Send navigation command to Arduino with retry logic.
        
        This method:
        1. Encodes command to protocol format
        2. Sends via serial port
        3. Waits for acknowledgment
        4. Retries up to MAX_RETRIES times on failure
        
        Args:
            command: NavigationCommand to send
            
        Returns:
            True if command sent and acknowledged, False otherwise
            
        Requirements: 6.2, 6.3, 12.5
        """
        # Test mode: simulate successful command
        if self.test_mode:
            logger.debug(f"[TEST MODE] Simulated command: {command.value}")
            return True
        
        # Check if serial port is available
        if self._serial is None or not self._serial.is_open:
            logger.warning("Serial port not available, attempting reconnection")
            if not self.reconnect():
                logger.error("Failed to reconnect, command not sent")
                return False
        
        # Encode command
        encoded_cmd = self._encode_command(command)
        
        # Try sending with retries
        for attempt in range(self.MAX_RETRIES):
            try:
                # Send command
                self._serial.write(encoded_cmd.encode('utf-8'))
                self._serial.flush()
                
                logger.debug(f"Sent command: {encoded_cmd.strip()} (attempt {attempt + 1})")
                
                # Wait for acknowledgment
                if self._wait_for_ack(encoded_cmd[0]):  # First character is the command
                    logger.info(f"Command acknowledged: {command.value}")
                    return True
                else:
                    logger.warning(f"No acknowledgment for {command.value} (attempt {attempt + 1})")
                    
                    # Wait before retry
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.RETRY_DELAY)
                
            except serial.SerialException as e:
                logger.error(f"Serial error sending command: {e}")
                self._serial = None
                
                # Try to reconnect for next attempt
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY)
                    self.reconnect()
                
            except Exception as e:
                logger.error(f"Unexpected error sending command: {e}", exc_info=True)
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.RETRY_DELAY)
        
        logger.error(f"Failed to send command {command.value} after {self.MAX_RETRIES} attempts")
        return False
    
    def _encode_command(self, command: NavigationCommand) -> str:
        """Encode NavigationCommand to protocol format.
        
        Protocol format:
        - MOVE_FORWARD → 'F\\n'
        - TURN_LEFT → 'L\\n'
        - TURN_RIGHT → 'R\\n'
        - STOP → 'S\\n'
        - EMERGENCY_STOP → 'E\\n'
        
        Args:
            command: NavigationCommand to encode
            
        Returns:
            Encoded command string with newline
            
        Requirements: 6.2, 12.1, 12.2
        """
        cmd_char = self.COMMAND_MAP.get(command)
        if cmd_char is None:
            logger.error(f"Unknown command: {command}")
            return 'S\n'  # Default to STOP
        return f"{cmd_char}\n"
    
    def _wait_for_ack(self, expected_cmd: str) -> bool:
        """Wait for acknowledgment from Arduino.
        
        Expected ACK format: 'ACK:<COMMAND>\\n'
        Example: 'ACK:F\\n' for MOVE_FORWARD
        
        Args:
            expected_cmd: Expected command character in ACK
            
        Returns:
            True if valid ACK received, False on timeout or mismatch
            
        Requirements: 6.5, 12.4
        """
        try:
            # Read line with timeout
            ack_line = self._serial.readline().decode('utf-8').strip()
            
            if not ack_line:
                logger.debug("No ACK received (timeout)")
                return False
            
            # Parse ACK format: ACK:<COMMAND>
            if ack_line.startswith('ACK:'):
                ack_cmd = ack_line[4:]  # Extract command after 'ACK:'
                
                if ack_cmd == expected_cmd:
                    logger.debug(f"Valid ACK received: {ack_line}")
                    return True
                else:
                    logger.warning(f"ACK mismatch: expected {expected_cmd}, got {ack_cmd}")
                    return False
            else:
                logger.warning(f"Invalid ACK format: {ack_line}")
                return False
                
        except serial.SerialTimeoutException:
            logger.debug("ACK timeout")
            return False
        except Exception as e:
            logger.error(f"Error reading ACK: {e}")
            return False
    
    def close(self) -> None:
        """Close serial connection and release resources."""
        if self._serial is not None:
            try:
                self._serial.close()
                logger.info("Serial connection closed")
            except Exception as e:
                logger.error(f"Error closing serial port: {e}")
            finally:
                self._serial = None
