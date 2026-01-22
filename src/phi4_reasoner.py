"""
Phi-4 Reasoner Module for AI Autonomous Vehicle Vision System.

This module implements the Phi4Reasoner class which provides high-level visual
reasoning using Microsoft's Phi-4 Multimodal model via NVIDIA NIM API. It processes
frames at a configurable interval for strategic navigation decisions.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 4.1, 4.2, 4.3, 4.4, 4.5, 9.1, 9.2, 9.3, 9.4, 9.5
"""

import base64
import io
import logging
import requests
from typing import Optional, Tuple
from PIL import Image
import numpy as np

from src.models import Frame, NavigationCommand

logger = logging.getLogger(__name__)


class Phi4Reasoner:
    """Cloud-based visual reasoning using Phi-4 Multimodal model.
    
    This class handles:
    - Image preparation and compression
    - Base64 encoding for API transmission
    - API requests to NVIDIA NIM endpoint
    - Response parsing and command extraction
    - Error handling with fallback logic
    
    Attributes:
        api_key: NVIDIA NIM API key
        api_endpoint: API endpoint URL
        timeout: Request timeout in seconds
        frame_interval: Process every Nth frame
    """
    
    MAX_IMAGE_SIZE = (640, 480)  # Maximum image dimensions
    MAX_PAYLOAD_SIZE = 1024 * 1024  # 1MB
    INITIAL_QUALITY = 85
    
    def __init__(
        self,
        api_key: str,
        api_endpoint: str,
        timeout: int,
        frame_interval: int
    ):
        """Initialize Phi-4 reasoner with API configuration.
        
        Args:
            api_key: NVIDIA NIM API key
            api_endpoint: API endpoint URL
            timeout: Request timeout in seconds
            frame_interval: Process every Nth frame
            
        Requirements: 4.1, 4.2
        """
        self.api_key = api_key
        self.api_endpoint = api_endpoint
        self.timeout = timeout
        self.frame_interval = frame_interval
        
        # Set up requests session with headers
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        })
        
        # Cache for fallback
        self._last_valid_command: Optional[NavigationCommand] = None
        self._frame_counter = 0
        
        logger.info(f"Phi4Reasoner initialized with endpoint: {api_endpoint}")
    
    def should_process_frame(self, frame_id: int) -> bool:
        """Check if this frame should be processed based on interval.
        
        Args:
            frame_id: Frame ID to check
            
        Returns:
            True if frame should be processed, False otherwise
            
        Requirements: 3.1
        """
        return frame_id % self.frame_interval == 0
    
    def analyze_frame(self, frame: Frame) -> NavigationCommand:
        """Analyze frame and return navigation command.
        
        This method:
        1. Prepares and compresses the image
        2. Encodes to Base64
        3. Sends to NVIDIA NIM API
        4. Parses response for navigation command
        5. Handles errors with fallback logic
        
        Args:
            frame: Frame object to analyze
            
        Returns:
            NavigationCommand enum value
            
        Requirements: 3.2, 3.3, 4.3, 4.4
        """
        try:
            # Prepare image (resize, compress, encode)
            base64_image, payload_size = self._prepare_image(frame.image)
            
            logger.debug(f"Image prepared: payload size = {payload_size} bytes")
            
            # Build prompt
            prompt = self._build_prompt()
            
            # Build request payload
            payload = {
                "model": "microsoft/phi-4-multimodal-instruct",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 100,
                "temperature": 0.1
            }
            
            # Send API request
            response = self.session.post(
                self.api_endpoint,
                json=payload,
                timeout=self.timeout
            )
            
            # Check for rate limiting
            if response.status_code == 429:
                logger.warning("API rate limit exceeded, using cached command")
                return self._get_fallback_command()
            
            # Check for other errors
            response.raise_for_status()
            
            # Parse response
            command = self._parse_response(response.json())
            
            # Cache valid command
            self._last_valid_command = command
            
            logger.info(f"Phi-4 analysis complete: {command.value}")
            return command
            
        except requests.Timeout:
            logger.error("API request timeout, returning STOP")
            return NavigationCommand.STOP
            
        except requests.RequestException as e:
            logger.error(f"API request failed: {e}, using fallback")
            return self._get_fallback_command()
            
        except Exception as e:
            logger.error(f"Unexpected error in analyze_frame: {e}", exc_info=True)
            return NavigationCommand.STOP
    
    def _prepare_image(self, image: np.ndarray) -> Tuple[str, int]:
        """Prepare image for API transmission.
        
        Steps:
        1. Resize to max dimensions
        2. Apply JPEG compression
        3. Encode to Base64
        4. Check payload size and adapt if needed
        
        Args:
            image: OpenCV image (numpy array)
            
        Returns:
            Tuple of (base64_string, payload_size_bytes)
            
        Requirements: 9.1, 9.2, 9.3, 9.4, 9.5
        """
        # Convert BGR to RGB
        image_rgb = image[:, :, ::-1]
        
        # Resize if needed
        pil_image = Image.fromarray(image_rgb)
        if pil_image.size[0] > self.MAX_IMAGE_SIZE[0] or pil_image.size[1] > self.MAX_IMAGE_SIZE[1]:
            pil_image.thumbnail(self.MAX_IMAGE_SIZE, Image.Resampling.LANCZOS)
            logger.debug(f"Image resized to {pil_image.size}")
        
        # Try compression with adaptive quality
        quality = self.INITIAL_QUALITY
        base64_str = None
        payload_size = 0
        
        while quality >= 50:
            # Compress to JPEG
            buffer = io.BytesIO()
            pil_image.save(buffer, format='JPEG', quality=quality)
            buffer.seek(0)
            
            # Encode to Base64
            base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
            payload_size = len(base64_str)
            
            # Check size
            if payload_size < self.MAX_PAYLOAD_SIZE:
                break
            
            # Reduce quality for next iteration
            logger.debug(f"Payload too large ({payload_size} bytes), reducing quality to {quality - 10}")
            quality -= 10
        
        # If still too large, reduce resolution
        if payload_size >= self.MAX_PAYLOAD_SIZE:
            logger.warning("Payload still too large, reducing resolution by 20%")
            new_size = (int(pil_image.size[0] * 0.8), int(pil_image.size[1] * 0.8))
            pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            buffer = io.BytesIO()
            pil_image.save(buffer, format='JPEG', quality=50)
            buffer.seek(0)
            base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
            payload_size = len(base64_str)
        
        return base64_str, payload_size
    
    def _build_prompt(self) -> str:
        """Build structured prompt for navigation analysis.
        
        Returns:
            Prompt string for API request
            
        Requirements: 3.2
        """
        return (
            "You are an autonomous vehicle vision system. Analyze this road view image "
            "and provide a navigation decision. Consider:\n"
            "- Road conditions and obstacles\n"
            "- Traffic signs and signals\n"
            "- Pedestrians and vehicles\n"
            "- Safe navigation paths\n\n"
            "Respond with EXACTLY ONE of these commands:\n"
            "- MOVE_FORWARD: Safe to proceed straight\n"
            "- TURN_LEFT: Turn left is recommended\n"
            "- TURN_RIGHT: Turn right is recommended\n"
            "- STOP: Stop due to hazard or uncertainty\n"
            "- EMERGENCY_STOP: Immediate danger detected\n\n"
            "Provide only the command name, nothing else."
        )
    
    def _parse_response(self, response_data: dict) -> NavigationCommand:
        """Parse API response and extract navigation command.
        
        Args:
            response_data: JSON response from API
            
        Returns:
            NavigationCommand enum value
            
        Raises:
            ValueError: If response format is invalid
            
        Requirements: 3.4, 3.5
        """
        try:
            # Extract content from response
            content = response_data['choices'][0]['message']['content']
            content = content.strip().upper()
            
            # Map to NavigationCommand
            command_map = {
                'MOVE_FORWARD': NavigationCommand.MOVE_FORWARD,
                'TURN_LEFT': NavigationCommand.TURN_LEFT,
                'TURN_RIGHT': NavigationCommand.TURN_RIGHT,
                'STOP': NavigationCommand.STOP,
                'EMERGENCY_STOP': NavigationCommand.EMERGENCY_STOP
            }
            
            # Try to find command in response
            for cmd_str, cmd_enum in command_map.items():
                if cmd_str in content:
                    return cmd_enum
            
            # If no valid command found, default to STOP
            logger.warning(f"No valid command in response: {content}, defaulting to STOP")
            return NavigationCommand.STOP
            
        except (KeyError, IndexError) as e:
            logger.error(f"Failed to parse API response: {e}")
            raise ValueError(f"Invalid API response format: {e}")
    
    def _get_fallback_command(self) -> NavigationCommand:
        """Get fallback command when API fails.
        
        Returns cached last valid command, or STOP if no cache.
        
        Returns:
            NavigationCommand enum value
            
        Requirements: 4.5, 7.1, 7.2
        """
        if self._last_valid_command is not None:
            logger.info(f"Using cached command: {self._last_valid_command.value}")
            return self._last_valid_command
        else:
            logger.warning("No cached command available, returning STOP")
            return NavigationCommand.STOP
