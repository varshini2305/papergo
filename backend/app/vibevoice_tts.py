import os
import time
import traceback
import torch
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import soundfile as sf

# Add pydub for MP3 support
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("Warning: pydub not available. MP3 output will not work. Install with: pip install pydub")

# Import VibeVoice components
try:
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
    VIBEVOICE_AVAILABLE = True
except ImportError:
    VIBEVOICE_AVAILABLE = False
    print("Warning: VibeVoice not available. Install from the VibeVoice directory.")


@dataclass
class VibeVoiceOptions:
    """Options for VibeVoice TTS generation"""
    voice_persona: str = "en-Maya_woman"  # Voice persona to use
    cfg_scale: float = 1.3  # CFG scale for generation
    ddpm_steps: int = 10  # Number of DDPM inference steps
    output_format: str = "mp3"  # Output format (mp3 or wav)
    chunk_size: int = 500  # Maximum characters per chunk for processing


class VibeVoiceTTS:
    """High-quality TTS using VibeVoice model with voice persona selection"""
    
    def __init__(self, model_path: str = "microsoft/VibeVoice-1.5b"):
        self.model_path = model_path
        self.model = None
        self.processor = None
        self.voice_mapper = VoiceMapper()
        self.device = self._get_device()
        
    def _get_device(self) -> str:
        """Get the best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    def load_model(self):
        """Load the VibeVoice model and processor"""
        if not VIBEVOICE_AVAILABLE:
            raise ImportError("VibeVoice components not available. Please install from the VibeVoice directory.")
        
        if self.model is not None and self.processor is not None:
            return  # Already loaded
        
        print(f"Loading VibeVoice model from {self.model_path} on {self.device}...")
        
        try:
            # Load processor
            self.processor = VibeVoiceProcessor.from_pretrained(self.model_path)
            print("✓ Processor loaded successfully")
            
            # Load model
            self.model = VibeVoiceForConditionalGenerationInference.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
                attn_implementation='flash_attention_2'
            )
            print("✓ Model loaded successfully")
            
            # Set model to evaluation mode
            self.model.eval()
            self.model.set_ddpm_inference_steps(num_steps=10)
            
            print(f"✓ VibeVoice model loaded and ready on {self.device}")
            
        except Exception as e:
            print(f"Error loading VibeVoice model: {e}")
            print(traceback.format_exc())
            
            # Fallback to SDPA if flash attention fails
            try:
                print("Trying with SDPA attention...")
                self.model = VibeVoiceForConditionalGenerationInference.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.bfloat16,
                    device_map=self.device,
                    attn_implementation='sdpa'
                )
                self.model.eval()
                self.model.set_ddpm_inference_steps(num_steps=10)
                print("✓ VibeVoice model loaded with SDPA")
            except Exception as e2:
                raise Exception(f"Failed to load VibeVoice model: {e2}")
    
    def get_available_voices(self) -> Dict[str, str]:
        """Get available voice personas"""
        return self.voice_mapper.voice_presets.copy()
    
    def synthesize_speech(self, text: str, options: VibeVoiceOptions) -> str:
        """Generate speech from text using VibeVoice"""
        if not self.model or not self.processor:
            self.load_model()
        
        # Get voice file path
        voice_path = self.voice_mapper.get_voice_path(options.voice_persona)
        if not os.path.exists(voice_path):
            raise FileNotFoundError(f"Voice file not found: {voice_path}")
        
        print(f"Using voice: {options.voice_persona} -> {os.path.basename(voice_path)}")
        
        # Split text into manageable chunks
        chunks = self._split_text(text, options.chunk_size)
        print(f"Processing {len(chunks)} text chunks...")
        
        # Process each chunk
        audio_segments = []
        for i, chunk in enumerate(chunks):
            try:
                print(f"Processing chunk {i+1}/{len(chunks)}: {chunk[:50]}...")
                
                # Generate audio for this chunk
                audio = self._generate_chunk_audio(chunk, voice_path, options)
                if audio is not None:
                    audio_segments.append(audio)
                    print(f"✓ Chunk {i+1} processed successfully")
                
            except Exception as e:
                print(f"Error processing chunk {i+1}: {e}")
                continue
        
        if not audio_segments:
            raise Exception("Failed to generate any audio from text")
        
        # Concatenate audio segments
        final_audio = self._concatenate_audio(audio_segments)
        
        # Save audio to file
        output_path = self._save_audio(final_audio, options.output_format)
        
        return output_path
    
    def _generate_chunk_audio(self, text: str, voice_path: str, options: VibeVoiceOptions) -> Optional[np.ndarray]:
        """Generate audio for a single text chunk"""
        try:
            # Format text for VibeVoice processor - it expects speaker annotations
            formatted_text = f"Speaker 1: {text}"
            
            # Prepare inputs for the model
            inputs = self.processor(
                text=[formatted_text],
                voice_samples=[[voice_path]],
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
            
            # Move inputs to device if needed
            if self.device != "cpu":
                for key, value in inputs.items():
                    if isinstance(value, torch.Tensor):
                        inputs[key] = value.to(self.device)
            
            # Generate audio
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=None,
                    cfg_scale=options.cfg_scale,
                    tokenizer=self.processor.tokenizer,
                    generation_config={'do_sample': False},
                    verbose=False,
                )
            
            # Extract audio from outputs
            if outputs.speech_outputs and outputs.speech_outputs[0] is not None:
                audio = outputs.speech_outputs[0]
                
                # Convert to numpy array
                if hasattr(audio, 'cpu'):
                    audio = audio.cpu()
                if hasattr(audio, 'numpy'):
                    audio = audio.numpy()
                
                # Handle different audio formats
                if isinstance(audio, dict) and 'audio' in audio:
                    audio = audio['audio']
                elif isinstance(audio, (list, tuple)) and len(audio) > 0:
                    audio = audio[0]
                
                # Validate and process audio
                if audio is not None and len(audio) > 0:
                    # Ensure correct data type
                    if audio.dtype != np.float32:
                        audio = audio.astype(np.float32)
                    
                    # Normalize audio
                    if np.max(np.abs(audio)) > 1.0:
                        audio = audio / np.max(np.abs(audio))
                    
                    return audio
                
        except Exception as e:
            print(f"Error generating audio for chunk: {e}")
            return None
        
        return None
    
    def _split_text(self, text: str, max_chars: int) -> List[str]:
        """Split text into chunks for processing"""
        if len(text) <= max_chars:
            return [text]
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed the limit
            if len(current_chunk) + len(paragraph) > max_chars and current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = paragraph
            else:
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        # If any chunk is still too long, split by sentences
        final_chunks = []
        for chunk in chunks:
            if len(chunk) <= max_chars:
                final_chunks.append(chunk)
            else:
                # Split by sentences
                sentences = chunk.split('. ')
                current_sentence_chunk = ""
                
                for sentence in sentences:
                    if len(current_sentence_chunk) + len(sentence) > max_chars and current_sentence_chunk:
                        final_chunks.append(current_sentence_chunk.strip() + ".")
                        current_sentence_chunk = sentence
                    else:
                        if current_sentence_chunk:
                            current_sentence_chunk += ". " + sentence
                        else:
                            current_sentence_chunk = sentence
                
                if current_sentence_chunk:
                    final_chunks.append(current_sentence_chunk.strip())
        
        return final_chunks
    
    def _concatenate_audio(self, audio_segments: List[np.ndarray]) -> np.ndarray:
        """Concatenate multiple audio segments"""
        if len(audio_segments) == 1:
            return audio_segments[0]
        
        # Add small silence between segments for better flow
        silence_samples = int(24000 * 0.1)  # 0.1 second silence
        silence = np.zeros(silence_samples, dtype=np.float32)
        
        concatenated = []
        for i, segment in enumerate(audio_segments):
            concatenated.append(segment)
            if i < len(audio_segments) - 1:  # Don't add silence after last segment
                concatenated.append(silence)
        
        return np.concatenate(concatenated)
    
    def _save_audio(self, audio: np.ndarray, output_format: str) -> str:
        """Save audio to file"""
        # Create output directory
        responses_dir = os.path.join(os.getcwd(), "responses")
        os.makedirs(responses_dir, exist_ok=True)
        
        # Generate filename
        timestamp = int(time.time())
        filename = f"vibevoice_{timestamp}.{output_format}"
        output_path = os.path.join(responses_dir, filename)
        
        if output_format == "mp3" and PYDUB_AVAILABLE:
            # Save as WAV first, then convert to MP3
            temp_wav_path = output_path.replace('.mp3', '_temp.wav')
            sf.write(temp_wav_path, audio, samplerate=24000, subtype='PCM_16')
            
            try:
                # Convert WAV to MP3
                audio_segment = AudioSegment.from_wav(temp_wav_path)
                audio_segment.export(output_path, format="mp3", bitrate="192k")
                os.remove(temp_wav_path)
                print(f"✓ Audio saved as MP3: {output_path}")
            except Exception as e:
                print(f"MP3 conversion failed: {e}, keeping WAV file")
                os.rename(temp_wav_path, output_path.replace('.mp3', '.wav'))
                output_path = output_path.replace('.mp3', '.wav')
        else:
            # Save as WAV
            sf.write(output_path, audio, samplerate=24000, subtype='PCM_16')
            print(f"✓ Audio saved as WAV: {output_path}")
        
        return output_path


class VoiceMapper:
    """Maps speaker names to voice file paths"""
    
    def __init__(self):
        self.setup_voice_presets()
    
    def setup_voice_presets(self):
        """Setup voice presets by scanning the voices directory"""
        # Look for voices in the VibeVoice demo directory
        voices_dir = os.path.join(os.path.dirname(__file__), "..", "..", "VibeVoice", "demo", "voices")
        
        # Fallback to current directory if not found
        if not os.path.exists(voices_dir):
            voices_dir = os.path.join(os.path.dirname(__file__), "..", "..", "VibeVoice", "demo", "voices")
        
        # Check if voices directory exists
        if not os.path.exists(voices_dir):
            print(f"Warning: Voices directory not found at {voices_dir}")
            self.voice_presets = {}
            return
        
        # Scan for all WAV files in the voices directory
        self.voice_presets = {}
        wav_files = [f for f in os.listdir(voices_dir) 
                    if f.lower().endswith('.wav') and os.path.isfile(os.path.join(voices_dir, f))]
        
        # Create dictionary with filename (without extension) as key
        for wav_file in wav_files:
            name = os.path.splitext(wav_file)[0]
            full_path = os.path.join(voices_dir, wav_file)
            self.voice_presets[name] = full_path
        
        # Sort the voice presets alphabetically
        self.voice_presets = dict(sorted(self.voice_presets.items()))
        
        print(f"Found {len(self.voice_presets)} voice files in {voices_dir}")
        print(f"Available voices: {', '.join(self.voice_presets.keys())}")
    
    def get_voice_path(self, speaker_name: str) -> str:
        """Get voice file path for a given speaker name"""
        # First try exact match
        if speaker_name in self.voice_presets:
            return self.voice_presets[speaker_name]
        
        # Try partial matching (case insensitive)
        speaker_lower = speaker_name.lower()
        for preset_name, path in self.voice_presets.items():
            if speaker_lower in preset_name.lower() or preset_name.lower() in speaker_lower:
                return path
        
        # Default to first voice if no match found
        if self.voice_presets:
            default_voice = list(self.voice_presets.values())[0]
            print(f"Warning: No voice preset found for '{speaker_name}', using default voice: {default_voice}")
            return default_voice
        else:
            raise FileNotFoundError("No voice presets available")


# Global instance for reuse
_vibevoice_tts_instance = None

def get_vibevoice_tts() -> VibeVoiceTTS:
    """Get or create a global VibeVoice TTS instance"""
    global _vibevoice_tts_instance
    if _vibevoice_tts_instance is None:
        _vibevoice_tts_instance = VibeVoiceTTS()
    return _vibevoice_tts_instance
