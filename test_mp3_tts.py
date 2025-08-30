#!/usr/bin/env python3
"""
Test script for MP3 TTS functionality.
"""

import asyncio
import sys
import os

# Add the backend directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from app.tts import synthesize_speech, TTSOptions

async def test_mp3_tts():
    """Test MP3 TTS functionality."""
    print("Testing MP3 TTS functionality...")
    
    test_text = "Hello, this is a test of the MP3 text-to-speech system. The audio should be saved in MP3 format."
    
    # Test pyttsx3 with MP3 output
    print("\n1. Testing pyttsx3 engine with MP3 output...")
    try:
        opts = TTSOptions(engine="pyttsx3", language="en", output_format="mp3")
        result = await synthesize_speech(test_text, opts)
        print(f"✓ pyttsx3 MP3 success: {result}")
        if os.path.exists(result):
            print(f"  File size: {os.path.getsize(result)} bytes")
            print(f"  File format: {result.split('.')[-1]}")
        else:
            print("  ✗ File not found!")
    except Exception as e:
        print(f"✗ pyttsx3 MP3 failed: {e}")
    
    # Test pyttsx3 with WAV output (fallback)
    print("\n2. Testing pyttsx3 engine with WAV output...")
    try:
        opts = TTSOptions(engine="pyttsx3", language="en", output_format="wav")
        result = await synthesize_speech(test_text, opts)
        print(f"✓ pyttsx3 WAV success: {result}")
        if os.path.exists(result):
            print(f"  File size: {os.path.getsize(result)} bytes")
            print(f"  File format: {result.split('.')[-1]}")
        else:
            print("  ✗ File not found!")
    except Exception as e:
        print(f"✗ pyttsx3 WAV failed: {e}")
    
    print("\nTest completed!")

if __name__ == "__main__":
    asyncio.run(test_mp3_tts())

