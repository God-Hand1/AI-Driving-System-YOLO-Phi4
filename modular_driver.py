#!/usr/bin/env python3
"""
Main execution script for AI Autonomous Vehicle Vision System.

This script:
- Parses command-line arguments
- Loads configuration
- Initializes the vision system
- Handles graceful shutdown on signals

Requirements: 10.1
"""

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

from src.config_manager import ConfigManager, ConfigurationError
from src.vision_system import VisionSystem
from src.logging_config import setup_logging


# Global vision system instance for signal handlers
vision_system = None


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully.
    
    Args:
        signum: Signal number
        frame: Current stack frame
    """
    signal_name = signal.Signals(signum).name
    logger.info(f"Received signal {signal_name}, shutting down...")
    
    if vision_system is not None:
        vision_system.stop()
    
    logger.info("Shutdown complete")
    sys.exit(0)


def parse_arguments():
    """Parse command-line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='AI Autonomous Vehicle Vision System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Use default config
  %(prog)s --config custom_config.yaml       # Use custom config
  %(prog)s --config config.yaml --verbose    # Enable verbose logging
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/default_config.yaml',
        help='Path to configuration file (default: config/default_config.yaml)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose (DEBUG) logging'
    )
    
    parser.add_argument(
        '--test-mode',
        action='store_true',
        help='Run in test mode (no hardware required)'
    )
    
    return parser.parse_args()


def main():
    """Main entry point for the vision system."""
    global vision_system, logger
    
    # Parse arguments
    args = parse_arguments()
    
    # Set up logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level=log_level)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 70)
    logger.info("AI Autonomous Vehicle Vision System")
    logger.info("=" * 70)
    logger.info(f"Configuration file: {args.config}")
    logger.info(f"Log level: {logging.getLevelName(log_level)}")
    logger.info(f"Test mode: {args.test_mode}")
    logger.info("=" * 70)
    
    try:
        # Load configuration
        logger.info("Loading configuration...")
        config = ConfigManager.load_config(args.config)
        
        # Validate configuration
        logger.info("Validating configuration...")
        ConfigManager.validate_config(config)
        
        logger.info("Configuration loaded and validated successfully")
        logger.info(f"  Camera: device_id={config.camera.device_id}")
        logger.info(f"  YOLO: model={config.yolo.model_path}, safety_buffer={config.yolo.safety_buffer_pixels}px")
        logger.info(f"  Phi-4: frame_interval={config.phi4.frame_interval}")
        logger.info(f"  Hardware: port={config.hardware.serial_port}, baud={config.hardware.baud_rate}")
        
    except FileNotFoundError as e:
        logger.critical(f"Configuration file not found: {e}")
        sys.exit(1)
    except ConfigurationError as e:
        logger.critical(f"Configuration error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.critical(f"Failed to load configuration: {e}", exc_info=True)
        sys.exit(1)
    
    try:
        # Initialize vision system
        logger.info("Initializing Vision System...")
        vision_system = VisionSystem(config)
        
        # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        logger.info("Signal handlers registered (SIGINT, SIGTERM)")
        
        # Start vision system
        logger.info("Starting Vision System...")
        vision_system.start()
        
        logger.info("=" * 70)
        logger.info("Vision System is running")
        logger.info("Press Ctrl+C to stop")
        logger.info("=" * 70)
        
        # Main loop - monitor system status
        status_interval = 10.0  # Log status every 10 seconds
        last_status_time = time.time()
        
        while vision_system.is_running():
            time.sleep(1.0)
            
            # Log status periodically
            current_time = time.time()
            if current_time - last_status_time >= status_interval:
                status = vision_system.get_status()
                logger.info(f"System Status: {status}")
                last_status_time = current_time
        
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        # Ensure cleanup
        if vision_system is not None:
            logger.info("Stopping Vision System...")
            vision_system.stop()
        
        logger.info("Vision System shutdown complete")


if __name__ == '__main__':
    main()
