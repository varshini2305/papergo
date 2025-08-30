import asyncio
import os
import tempfile
from dataclasses import dataclass
import uuid
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import soundfile as sf
import numpy as np

# Add pydub for MP3 support
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("Warning: pydub not available. MP3 output will not work. Install with: pip install pydub")

TTS_ENGINE_CHOICES = ["pyttsx3", "vibevoice_large", "vibevoice_direct"]

# Global variable to store the VibeVoice model and pipeline
_VIBEVOICE_MODEL = None
_VIBEVOICE_PIPELINE = None

# Global counter for file numbering
_FILE_COUNTER = 0

def get_vibevoice_large():
    """Initialize and return the VibeVoice model pipeline."""
    global _VIBEVOICE_MODEL, _VIBEVOICE_PIPELINE
    
    if _VIBEVOICE_PIPELINE is None:
        # Use the working VibeVoice model from Microsoft
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        
        print(f"Loading VibeVoice model on {device}...")
        
        try:
            # Use the correct, existing VibeVoice model
            print("Trying VibeVoice 1.5B model...")
            _VIBEVOICE_PIPELINE = pipeline(
                "text-to-speech",
                model="microsoft/VibeVoice-1.5B",
                device=device
            )
            print("✓ VibeVoice 1.5B model loaded successfully!")
        except Exception as e:
            print(f"VibeVoice 1.5B failed: {e}")
            try:
                # Fallback to a working TTS model
                print("Trying VITS TTS fallback...")
                _VIBEVOICE_PIPELINE = pipeline(
                    "text-to-speech",
                    model="facebook/mms-tts-eng",
                    device=device
                )
                print("✓ VITS TTS fallback loaded successfully!")
            except Exception as e2:
                print(f"VITS TTS fallback failed: {e2}")
                try:
                    # Final fallback to a basic TTS model
                    print("Trying basic TTS fallback...")
                    _VIBEVOICE_PIPELINE = pipeline(
                        "text-to-speech",
                        model="facebook/fastspeech2-en-ljspeech",
                        device=device
                    )
                    print("✓ Basic TTS fallback loaded successfully!")
                except Exception as e3:
                    print(f"All TTS models failed: {e3}")
                    raise Exception("Failed to load any TTS model")
    
    return _VIBEVOICE_PIPELINE

@dataclass
class TTSOptions:
    engine: str = "pyttsx3"
    language: str | None = "en"
    voice: str | None = None
    rate: float = 1.0  # logical scale, engine-specific mapping
    volume: float = 1.0
    output_format: str = "mp3"  # "mp3" or "wav"


def _get_next_file_number(output_format: str = "mp3"):
    """Get the next available file number by checking existing files."""
    global _FILE_COUNTER
    
    responses_dir = os.path.join(os.getcwd(), "responses")
    if not os.path.exists(responses_dir):
        return 1
    
    # Find the highest existing number for the specified format
    max_num = 0
    extension = f".{output_format}"
    for filename in os.listdir(responses_dir):
        if filename.endswith(extension):
            # Extract number from filename like "pyttsx3_001.mp3" or "vibevoice_001.mp3"
            parts = filename.split('_')
            if len(parts) >= 2:
                try:
                    num_part = parts[1].split('.')[0]  # Remove extension
                    num = int(num_part)
                    max_num = max(max_num, num)
                except ValueError:
                    continue
    
    return max_num + 1


async def synthesize_speech(text: str, opts: TTSOptions) -> str:
    engine = (opts.engine or "pyttsx3").lower()
    if engine == "vibevoice_large":
        return await _synth_vibevoice_large(text, opts)
    elif engine == "vibevoice_direct":
        return await _synth_vibevoice_direct(text, opts)
    return await _synth_pyttsx3(text, opts)


async def _synth_pyttsx3(text: str, opts: TTSOptions) -> str:
    import pyttsx3

    engine = pyttsx3.init()
    
    # Optimize audio quality settings
    # Set a higher quality voice and better audio properties
    engine.setProperty("rate", 150)  # Slower, clearer speech (default is usually 200)
    engine.setProperty("volume", 0.9)  # Slightly lower volume to reduce distortion
    
    # Voice selection (best effort) - prioritize higher quality voices
    voices = engine.getProperty("voices")
    
    if opts.voice:
        # User specified voice
        for v in voices:
            if opts.voice.lower() in (v.id or "").lower() or opts.voice.lower() in (v.name or "").lower():
                engine.setProperty("voice", v.id)
                break
    elif opts.language:
        # Pick the best voice for the language
        lang = opts.language.lower().split("-")[0]
        best_voice = None
        
        # Look for high-quality voices first
        for v in voices:
            voice_name = (v.name or "").lower()
            voice_id = (v.id or "").lower()
            
            # Prioritize voices that sound more natural
            if any(quality in voice_name for quality in ["premium", "enhanced", "natural", "clear", "hd"]):
                if lang in voice_id or any(lang in str(l).lower() for l in getattr(v, "languages", [])):
                    best_voice = v.id
                    break
            
            # Fallback to any matching language
            if lang in voice_id or any(lang in str(l).lower() for l in getattr(v, "languages", [])):
                if not best_voice:
                    best_voice = v.id
        
        if best_voice:
            engine.setProperty("voice", best_voice)
    
    # Apply rate adjustment if specified
    if opts.rate != 1.0:
        base_rate = engine.getProperty("rate") or 150
        new_rate = int(base_rate * max(0.5, min(2.0, opts.rate)))
        engine.setProperty("rate", new_rate)
    
    # Apply volume adjustment
    if opts.volume != 1.0:
        engine.setProperty("volume", max(0.1, min(1.0, opts.volume)))

    # Save to responses folder with incremental filename
    responses_dir = os.path.join(os.getcwd(), "responses")
    os.makedirs(responses_dir, exist_ok=True)
    
    # Get next available file number
    file_num = _get_next_file_number(opts.output_format)
    extension = opts.output_format
    filename = f"pyttsx3_{file_num:03d}.{extension}"  # Format as 001, 002, etc.
    out_path = os.path.join(responses_dir, filename)
    
    # Use a higher sample rate for better quality
    try:
        # Try to set higher quality audio properties if available
        if hasattr(engine, 'setProperty'):
            # Some engines support additional quality properties
            try:
                engine.setProperty("quality", "high")
            except:
                pass
            
            try:
                engine.setProperty("bitrate", "320k")
            except:
                pass
    except:
        pass
    
    if opts.output_format == "mp3" and PYDUB_AVAILABLE:
        # Save as WAV first, then convert to MP3
        temp_wav_path = out_path.replace('.mp3', '_temp.wav')
        engine.save_to_file(text, temp_wav_path)
        engine.runAndWait()
        
        # Convert WAV to MP3 using pydub
        try:
            audio = AudioSegment.from_wav(temp_wav_path)
            audio.export(out_path, format="mp3", bitrate="192k")
            os.remove(temp_wav_path)  # Clean up temp file
            print(f"✓ Converted WAV to MP3: {out_path}")
        except Exception as e:
            print(f"MP3 conversion failed: {e}, keeping WAV file")
            os.rename(temp_wav_path, out_path.replace('.mp3', '.wav'))
            out_path = out_path.replace('.mp3', '.wav')
    else:
        # Save directly as WAV
        if opts.output_format != "wav":
            print(f"Warning: {opts.output_format} not supported, saving as WAV")
            out_path = out_path.replace(f'.{opts.output_format}', '.wav')
            filename = os.path.basename(out_path)
        
        engine.save_to_file(text, out_path)
        engine.runAndWait()
    
    return out_path


async def _synth_vibevoice_large(text: str, opts: TTSOptions) -> str:
    """High-quality TTS using VibeVoice model."""
    try:
        vibevoice_pipeline = get_vibevoice_large()
        
        # Save to responses folder with incremental filename
        responses_dir = os.path.join(os.getcwd(), "responses")
        os.makedirs(responses_dir, exist_ok=True)
        
        # Get next available file number
        file_num = _get_next_file_number(opts.output_format)
        extension = opts.output_format
        filename = f"vibevoice_{file_num:03d}.{extension}"  # Format as 001, 002, etc.
        out_path = os.path.join(responses_dir, filename)
        
        # Simple chunking to avoid OOM on long papers
        chunks = _split_text(text, max_chars=200)  # VibeVoice works well with smaller chunks
        
        # Process chunks and concatenate
        audio_segments = []
        
        for chunk in chunks:
            try:
                print(f"Processing chunk: {chunk[:50]}...")
                
                # Generate speech using the VibeVoice pipeline
                audio = vibevoice_pipeline(chunk)
                
                # Convert to numpy array if needed
                if hasattr(audio, 'cpu'):
                    audio = audio.cpu()
                
                if hasattr(audio, 'numpy'):
                    audio = audio.numpy()
                
                # Handle different audio formats
                if isinstance(audio, dict) and 'audio' in audio:
                    audio = audio['audio']
                elif isinstance(audio, (list, tuple)) and len(audio) > 0:
                    audio = audio[0]
                
                # Validate audio data
                if audio is None or len(audio) == 0:
                    print(f"Warning: Empty audio generated for chunk: {chunk[:30]}")
                    continue
                
                # Ensure audio is in the right format
                if audio.dtype != np.float32:
                    audio = audio.astype(np.float32)
                
                # Normalize audio to [-1, 1] range if needed
                if np.max(np.abs(audio)) > 1.0:
                    audio = audio / np.max(np.abs(audio))
                
                # Apply audio enhancement for better quality
                audio = _enhance_audio_quality(audio)
                
                # Apply rate adjustment if needed
                if opts.rate != 1.0:
                    audio = _adjust_speech_rate(audio, opts.rate)
                
                # Apply volume adjustment
                if opts.volume != 1.0:
                    audio = audio * opts.volume
                
                audio_segments.append(audio)
                print(f"✓ Chunk processed successfully, audio length: {len(audio)}")
                
            except Exception as e:
                print(f"Error processing chunk: {e}")
                continue
        
        if not audio_segments:
            raise Exception("Failed to generate any audio from text")
        
        # Concatenate all audio segments
        if len(audio_segments) == 1:
            final_audio = audio_segments[0]
        else:
            final_audio = np.concatenate(audio_segments)
        
        # Final audio enhancement
        final_audio = _enhance_audio_quality(final_audio)
        
        # Validate final audio
        if final_audio is None or len(final_audio) == 0:
            raise Exception("Final audio is empty or invalid")
        
        print(f"Final audio length: {len(final_audio)}, saving to {out_path}")
        
        if opts.output_format == "mp3" and PYDUB_AVAILABLE:
            # Save as WAV first, then convert to MP3
            temp_wav_path = out_path.replace('.mp3', '_temp.wav')
            sf.write(temp_wav_path, final_audio, samplerate=24000, subtype='PCM_16')
            
            # Convert WAV to MP3 using pydub
            try:
                audio = AudioSegment.from_wav(temp_wav_path)
                audio.export(out_path, format="mp3", bitrate="192k")
                os.remove(temp_wav_path)  # Clean up temp file
                print(f"✓ Converted WAV to MP3: {out_path}")
            except Exception as e:
                print(f"MP3 conversion failed: {e}, keeping WAV file")
                os.rename(temp_wav_path, out_path.replace('.mp3', '.wav'))
                out_path = out_path.replace('.mp3', '.wav')
        else:
            # Save directly as WAV
            if opts.output_format != "wav":
                print(f"Warning: {opts.output_format} not supported, saving as WAV")
                out_path = out_path.replace(f'.{opts.output_format}', '.wav')
                filename = os.path.basename(out_path)
            
            sf.write(out_path, final_audio, samplerate=24000, subtype='PCM_16')
        
        # Verify file was created and has content
        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            raise Exception("Failed to save audio file or file is empty")
        
        print(f"✓ Audio file saved successfully: {out_path} ({os.path.getsize(out_path)} bytes)")
        return out_path
        
    except Exception as e:
        print(f"VibeVoice synthesis failed: {e}")
        # Clean up any partial files
        if 'out_path' in locals() and os.path.exists(out_path):
            try:
                os.remove(out_path)
                print(f"Cleaned up partial file: {out_path}")
            except:
                pass
        raise e


async def _synth_vibevoice_direct(text: str, opts: TTSOptions) -> str:
    """High-quality TTS using VibeVoice model directly with voice persona selection"""
    try:
        from .vibevoice_tts import get_vibevoice_tts, VibeVoiceOptions
        
        # Get VibeVoice TTS instance
        vibevoice_tts = get_vibevoice_tts()
        
        # Convert TTSOptions to VibeVoiceOptions
        vibevoice_opts = VibeVoiceOptions(
            voice_persona=opts.voice or "en-Maya_woman",
            cfg_scale=1.3,
            ddpm_steps=10,
            output_format=opts.output_format,
            chunk_size=500
        )
        
        # Generate speech
        output_path = vibevoice_tts.synthesize_speech(text, vibevoice_opts)
        
        print(f"✓ VibeVoice direct synthesis completed: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"VibeVoice direct synthesis failed: {e}")
        raise e


def _adjust_speech_rate(audio: np.ndarray, rate: float) -> np.ndarray:
    """Adjust speech rate using simple resampling."""
    if rate == 1.0:
        return audio
    
    # Simple approach: resample the audio
    target_length = int(len(audio) / rate)
    indices = np.linspace(0, len(audio) - 1, target_length, dtype=int)
    return audio[indices]


def _split_text(text: str, max_chars: int = 200) -> list[str]:
    """Split text into chunks for processing."""
    parts: list[str] = []
    buf = []
    count = 0
    
    for para in text.split("\n\n"):
        if count + len(para) > max_chars and buf:
            parts.append("\n\n".join(buf))
            buf = [para]
            count = len(para)
        else:
            buf.append(para)
            count += len(para)
    
    if buf:
        parts.append("\n\n".join(buf))
    
    return parts


def _enhance_audio_quality(audio: np.ndarray) -> np.ndarray:
    """Enhance audio quality with basic processing."""
    if len(audio) == 0:
        return audio
    
    # Remove DC offset
    audio = audio - np.mean(audio)
    
    # Apply gentle compression to reduce dynamic range
    threshold = 0.7
    ratio = 0.8
    audio_abs = np.abs(audio)
    mask = audio_abs > threshold
    if np.any(mask):
        audio[mask] = np.sign(audio[mask]) * (threshold + (audio_abs[mask] - threshold) * ratio)
    
    # Apply gentle high-pass filter to remove low-frequency noise
    # Simple implementation: remove very low frequencies
    if len(audio) > 100:
        # Simple moving average to smooth out very low frequencies
        window_size = min(50, len(audio) // 10)
        if window_size > 1:
            kernel = np.ones(window_size) / window_size
            smoothed = np.convolve(audio, kernel, mode='same')
            # Mix original and smoothed to preserve high frequencies
            audio = 0.8 * audio + 0.2 * smoothed
    
    # Normalize again after processing
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio)) * 0.95  # Leave some headroom
    
    return audio
