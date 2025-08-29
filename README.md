# PaperGo - PDF to Audiobook Converter

Convert academic papers and PDFs to high-quality audiobooks using advanced text-to-speech technology.

## Features

- **PDF Text Extraction**: Intelligent extraction with support for multi-column layouts, headers/footers removal
- **Multiple TTS Engines**: 
  - **VibeVoice 1.5B** (default): High-quality neural TTS using Microsoft's VibeVoice-1.5B model
  - **pyttsx3**: Lightweight offline TTS for quick testing
- **Audio Customization**: Adjustable speech rate, volume, and voice selection
- **Multiple Output Formats**: Support for both MP3 (default) and WAV formats
- **Batch Processing**: Handles long documents by chunking text intelligently
- **File Management**: Generated audio files are saved in the `responses/` folder with descriptive names

## Setup

### 1) Local Development

```bash
# Create virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt

# Start the server
uvicorn app.main:app --reload
```

### 2) Docker

```bash
docker build -t audiopaper .
docker run -p 8000:8000 audiopaper
```

## API Usage

### Health Check
```bash
curl http://localhost:8000/api/health
```

### Extract Text from PDF
```bash
# From URL
curl -X POST http://localhost:8000/api/extract \
  -F url=https://arxiv.org/pdf/1706.03762.pdf

# From local file
curl -X POST http://localhost:8000/api/extract \
  -F pdf_file=@/path/to/paper.pdf
```

### Generate Audiobook

#### Using VibeVoice 1.5B (Default - High Quality)
```bash
# From URL
curl -L -X POST http://localhost:8000/api/audiobook \
  -o paper.wav \
  -F url=https://arxiv.org/pdf/1706.03762.pdf \
  -F engine=vibevoice_large \
  -F language=en \
  -F rate=1.0 \
  -F volume=1.0

# From local file
curl -L -X POST http://localhost:8000/api/audiobook \
  -o paper.wav \
  -F pdf_file=@/path/to/paper.pdf \
  -F engine=vibevoice_large \
  -F language=en \
  -F rate=1.0 \
  -F volume=1.0
```

#### Using pyttsx3 (Lightweight - Offline)
```bash
curl -L -X POST http://localhost:8000/api/audiobook \
  -o paper.wav \
  -F url=https://arxiv.org/pdf/1706.03762.pdf \
  -F engine=pyttsx3 \
  -F language=en \
  -F rate=1.0
```

### Direct Text-to-Speech
```bash
curl -L -X POST http://localhost:8000/api/synthesize \
  -o speech.wav \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Hello, this is a test of the text-to-speech system.",
    "engine": "vibevoice_large",
    "language": "en",
    "rate": 1.0,
    "volume": 1.0
  }'
```

### List Generated Audio Files
```bash
curl http://localhost:8000/api/files
```

## File Management

All generated audio files are automatically saved in the `responses/` folder within your project directory. Files are named with descriptive prefixes and incremental counters:

- **pyttsx3_** - Files generated using the pyttsx3 engine
- **vibevoice_** - Files generated using VibeVoice Large model

Each filename includes:
- Engine type prefix
- Incremental counter (001, 002, 003, etc.)
- `.wav` extension

Examples:
- `pyttsx3_001.wav`
- `vibevoice_001.wav`
- `pyttsx3_002.wav`
- `vibevoice_002.wav`

The system automatically finds the next available number by checking existing files, ensuring no conflicts and maintaining a clean, organized file structure.

The `/api/files` endpoint provides a complete list of all generated files with metadata including file size, creation time, and modification time.

## TTS Engine Details

### VibeVoice 1.5B (Default)
- **Source**: Microsoft's VibeVoice-1.5B model from Hugging Face
- **Quality**: High-quality neural TTS with superior audio quality and natural-sounding speech
- **Features**: 
  - Automatic text chunking for long documents
  - GPU acceleration support (CUDA)
  - Configurable speech rate and volume
  - 24kHz sample rate output for high fidelity
  - Automatic fallback to other TTS models if needed
- **Requirements**: ~3-4GB RAM, downloads model on first use
- **Model Size**: 1.5B parameters for good quality and reasonable memory usage

### pyttsx3
- **Source**: System TTS engines (espeak-ng on Linux, SAPI on Windows, NSSpeechSynthesizer on macOS)
- **Quality**: Varies by system, generally lower than Hugging Face TTS
- **Features**: 
  - Offline operation
  - Lightweight
  - System voice selection
- **Requirements**: Minimal, uses system voices

## Notes

- **First Run**: TTS models (~1-2GB) will be downloaded automatically from Hugging Face
- **GPU Support**: Automatically detects and uses CUDA if available
- **Text Processing**: Long documents are automatically chunked to prevent memory issues
- **Scanned PDFs**: If PDF contains scanned images, run OCR (e.g., Tesseract) before processing
- **Memory Usage**: Hugging Face TTS requires ~2-3GB RAM; pyttsx3 uses minimal memory
- **Model Fallback**: Automatically tries SpeechT5 first, then falls back to FastSpeech2 if needed

## Troubleshooting

- **Model Download Issues**: Ensure stable internet connection for first-time model download
- **Memory Errors**: Reduce chunk size in `tts.py` or use pyttsx3 engine
- **Audio Quality**: Hugging Face TTS provides best quality; pyttsx3 quality depends on system voices
- **Performance**: GPU acceleration significantly improves TTS generation speed
- **Model Compatibility**: Uses well-supported, stable TTS models from Hugging Face
