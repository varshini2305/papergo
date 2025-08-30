#!/usr/bin/env python3
"""
Demo script for VibeVoice TTS with PDF processing
"""

import asyncio
import os
import sys
import tempfile
import requests

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from vibevoice_tts import get_vibevoice_tts, VibeVoiceOptions


def create_sample_pdf():
    """Create a sample PDF for testing"""
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
        
        # Create a temporary PDF file
        temp_pdf = tempfile.NamedTemporaryFile(suffix='.pdf', delete=False)
        
        # Create PDF content
        c = canvas.Canvas(temp_pdf.name, pagesize=letter)
        c.drawString(100, 750, "Sample Document for VibeVoice TTS")
        c.drawString(100, 720, "=" * 50)
        
        # Add some sample text
        text_content = [
            "This is a sample document to demonstrate the VibeVoice text-to-speech system.",
            "The system can process PDF documents and convert them to high-quality audio.",
            "You can choose from multiple voice personas including male and female voices.",
            "The audio output supports both MP3 and WAV formats for maximum compatibility.",
            "This technology makes documents accessible to people with visual impairments.",
            "It also enables multitasking while consuming written content."
        ]
        
        y_position = 680
        for line in text_content:
            c.drawString(100, y_position, line)
            y_position -= 20
        
        c.save()
        temp_pdf.close()
        
        print(f"Sample PDF created: {temp_pdf.name}")
        return temp_pdf.name
        
    except ImportError:
        print("⚠️  reportlab not available, using text file instead")
        # Fallback to text file
        temp_txt = tempfile.NamedTemporaryFile(suffix='.txt', delete=False)
        sample_text = """
Sample Document for VibeVoice TTS
================================

This is a sample document to demonstrate the VibeVoice text-to-speech system.

The system can process PDF documents and convert them to high-quality audio.

You can choose from multiple voice personas including male and female voices.

The audio output supports both MP3 and WAV formats for maximum compatibility.

This technology makes documents accessible to people with visual impairments.

It also enables multitasking while consuming written content.
        """.strip()
        
        temp_txt.write(sample_text.encode('utf-8'))
        temp_txt.close()
        
        print(f"Sample text file created: {temp_txt.name}")
        return temp_txt.name


async def demo_vibevoice_tts():
    """Demonstrate VibeVoice TTS functionality"""
    
    print("VibeVoice TTS Demo")
    print("=" * 50)
    
    try:
        # Get VibeVoice TTS instance
        print("Initializing VibeVoice TTS...")
        vibevoice_tts = get_vibevoice_tts()
        
        # List available voices
        print("\nAvailable voices:")
        voices = vibevoice_tts.get_available_voices()
        for name, path in voices.items():
            print(f"  - {name}: {os.path.basename(path)}")
        
        if not voices:
            print("No voices found. Make sure the VibeVoice demo/voices directory exists.")
            return
        
        # Create sample content
        print("\nCreating sample content...")
        sample_file = create_sample_pdf()
        
        # Sample text (you can also read from the PDF file)
        sample_text = """
Welcome to the VibeVoice text-to-speech demonstration!

This system showcases the power of advanced AI-driven speech synthesis. 
VibeVoice can transform any text into natural-sounding speech with remarkable clarity and expressiveness.

The technology behind this system uses state-of-the-art neural networks trained on high-quality audio data. 
It can handle various languages, accents, and speaking styles, making it perfect for creating audiobooks, 
podcasts, educational content, and accessibility applications.

Key features include:
- Multiple voice personas to choose from
- High-quality audio output in MP3 and WAV formats
- Intelligent text processing and chunking
- Professional-grade speech synthesis
- Support for multiple languages

Experience the future of text-to-speech technology with VibeVoice!
        """.strip()
        
        print(f"Sample text length: {len(sample_text)} characters")
        
        # Test with different voices
        test_voices = list(voices.keys())[:3]  # Test first 3 voices
        
        for i, voice_name in enumerate(test_voices):
            print(f"\nTesting voice {i+1}/{len(test_voices)}: {voice_name}")
            
            # Create options for this voice
            options = VibeVoiceOptions(
                voice_persona=voice_name,
                cfg_scale=1.3,
                ddpm_steps=10,
                output_format="mp3",
                chunk_size=500
            )
            
            # Generate speech
            print("Generating speech...")
            start_time = asyncio.get_event_loop().time()
            
            output_path = vibevoice_tts.synthesize_speech(sample_text, options)
            
            end_time = asyncio.get_event_loop().time()
            generation_time = end_time - start_time
            
            print(f"Voice '{voice_name}' generated successfully!")
            print(f"   Output: {output_path}")
            print(f"   Generation time: {generation_time:.2f} seconds")
            
            # Get file size
            if os.path.exists(output_path):
                file_size = os.path.getsize(output_path)
                file_size_mb = file_size / (1024 * 1024)
                print(f"   File size: {file_size_mb:.2f} MB")
        
        print(f"\nDemo completed successfully!")
        print(f"Sample file: {sample_file}")
        print(f"Audio files saved to: responses/ directory")
        
        # Clean up sample file
        try:
            os.unlink(sample_file)
            print(f"Cleaned up sample file")
        except:
            pass
        
    except Exception as e:
        print(f"Demo failed: {e}")
        import traceback
        traceback.print_exc()


def demo_api_endpoints():
    """Demonstrate the API endpoints"""
    
    print("\nAPI Endpoints Demo")
    print("=" * 50)
    
    base_url = "http://localhost:8000"
    
    try:
        # Test health endpoint
        print("Testing health endpoint...")
        response = requests.get(f"{base_url}/api/health")
        if response.status_code == 200:
            print("Health check passed")
            print(f"   Available engines: {response.json().get('engines', [])}")
        else:
            print(f"Health check failed: {response.status_code}")
        
        # Test voices endpoint
        print("\nTesting voices endpoint...")
        response = requests.get(f"{base_url}/api/voices")
        if response.status_code == 200:
            voices_data = response.json()
            print("Voices endpoint working")
            print(f"   Available voices: {list(voices_data.get('voices', {}).keys())}")
        else:
            print(f"Voices endpoint failed: {response.status_code}")
        
        # Test files endpoint
        print("\nTesting files endpoint...")
        response = requests.get(f"{base_url}/api/files")
        if response.status_code == 200:
            files_data = response.json()
            print("Files endpoint working")
            print(f"   Total files: {files_data.get('total_files', 0)}")
        else:
            print(f"Files endpoint failed: {response.status_code}")
        
    except requests.exceptions.ConnectionError:
        print("Cannot connect to API server. Make sure the server is running on localhost:8000")
        print("   Start the server with: uvicorn app.main:app --reload")
    except Exception as e:
        print(f"API demo failed: {e}")


if __name__ == "__main__":
    print("VibeVoice TTS Demo Suite")
    print("=" * 60)
    
    # Run the TTS demo
    asyncio.run(demo_vibevoice_tts())
    
    # Run the API demo
    demo_api_endpoints()
    
    print("\n" + "=" * 60)
            print("Demo completed! Check the responses/ directory for generated audio files.")
            print("For more information, see README_VIBEVOICE.md")

