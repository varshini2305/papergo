#!/usr/bin/env python3
"""
Simple test script for TTS functionality.
"""

import asyncio
import sys
import os

# Add the backend directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from app.tts import synthesize_speech, TTSOptions

async def test_tts():
    """Test TTS functionality."""
    print("Testing TTS functionality...")
    
    test_text = "Hello, this is a test of the text-to-speech system."
    
    # Test pyttsx3 first (should work offline)
    print("\n1. Testing pyttsx3 engine...")
    try:
        opts = TTSOptions(engine="pyttsx3", language="en")
        result = await synthesize_speech(test_text, opts)
        print(f"✓ pyttsx3 success: {result}")
        print(f"  File size: {os.path.getsize(result)} bytes")
    except Exception as e:
        print(f"✗ pyttsx3 failed: {e}")
    
    # Test VibeVoice
    print("\n2. Testing vibevoice_large engine...")
    try:
        opts = TTSOptions(engine="vibevoice_large", language="en")
        result = await synthesize_speech(test_text, opts)
        print(f"✓ vibevoice_large success: {result}")
        print(f"  File size: {os.path.getsize(result)} bytes")
    except Exception as e:
        print(f"✗ vibevoice_large failed: {e}")
    
    print("\nTest completed!")

if __name__ == "__main__":
    asyncio.run(test_tts())

