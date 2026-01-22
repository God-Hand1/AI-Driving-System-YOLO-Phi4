#!/usr/bin/env python3
"""
Run the AI Autonomous Vehicle Vision System in TEST MODE.

This script runs the system without requiring hardware (Arduino, camera).
Perfect for testing the software logic and integration.
"""

import sys
import signal
import logging
from pathlib import Path

from src.config_manager import ConfigManager
from src.vision_system import VisionSystem
from src.logging_config import setup_logging

# Global vision system instance
vision_system = None


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    print("\n\n🛑 Shutdown signal received...")
    if vision_system:
        vision_system.stop()
    print("✅ System stopped cleanly")
    sys.exit(0)


def main():
    """Main entry point for test mode."""
    global vision_system
    
    print("=" * 70)
    print("AI AUTONOMOUS VEHICLE VISION SYSTEM - TEST MODE")
    print("=" * 70)
    print()
    print("Running in TEST MODE:")
    print("  • No hardware required (Arduino, camera)")
    print("  • Simulated commands and detections")
    print("  • Perfect for testing software logic")
    print()
    print("Press Ctrl+C to stop")
    print("=" * 70)
    print()
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Load configuration
        config_path = "config/default_config.yaml"
        print(f"📋 Loading configuration: {config_path}")
        config = ConfigManager.load_config(config_path)
        
        # Ensure test mode is enabled
        config.hardware.test_mode = True
        config.system.test_mode = True
        
        print(f"✅ Configuration loaded")
        print()
        
        # Set up logging with reduced verbosity
        setup_logging(
            log_file=config.system.log_file,
            log_level=logging.INFO,  # Reduce to INFO to hide warnings
            max_bytes=config.system.log_max_bytes,
            backup_count=config.system.log_backup_count
        )
        
        # Initialize vision system
        print(f"🚀 Initializing Vision System...")
        vision_system = VisionSystem(config)
        print(f"✅ Vision System initialized")
        print()
        
        # Start the system
        print(f"▶️  Starting Vision System...")
        vision_system.start()
        print(f"✅ Vision System running")
        print()
        
        print("=" * 70)
        print("SYSTEM STATUS: RUNNING")
        print("=" * 70)
        print()
        print("📊 Monitor the system:")
        print(f"   • Log file: {config.system.log_file}")
        print(f"   • Fast Stream: YOLO detection on every frame")
        print(f"   • Smart Stream: Phi-4 reasoning every {config.phi4.frame_interval} frames")
        print(f"   • Command Execution: Hardware updates at 10 Hz")
        print()
        print("Press Ctrl+C to stop gracefully")
        print()
        
        # Keep running until interrupted
        signal.pause()
        
    except KeyboardInterrupt:
        print("\n\n🛑 Keyboard interrupt received...")
        if vision_system:
            vision_system.stop()
        print("✅ System stopped cleanly")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        if vision_system:
            vision_system.stop()
        sys.exit(1)


if __name__ == '__main__':
    main()
