import io
import os
import re
import tempfile
import uuid
from typing import Optional

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", message="GPT2InferenceModel has generative capabilities")

import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel

from .pdf_parser import extract_text_from_pdf
from .tts import synthesize_speech, TTSOptions, TTS_ENGINE_CHOICES, get_vibevoice_large
from .vibevoice_tts import get_vibevoice_tts, VibeVoiceOptions

APP_TITLE = "AudioPaper API"

app = FastAPI(title=APP_TITLE)

@app.on_event("startup")
async def warmup():
    # Ensure responses directory exists
    responses_dir = os.path.join(os.getcwd(), "responses")
    os.makedirs(responses_dir, exist_ok=True)
    print(f"Responses directory: {responses_dir}")
    
    try:
        get_vibevoice_large()  # load into memory once
    except Exception as e:
        print(f"[warmup] VibeVoice Large load failed: {e}")

# CORS (adjust for your app/hostnames)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractResponse(BaseModel):
    title: str
    pages: int
    chars: int
    preview: str


class SynthesizeRequest(BaseModel):
    text: str
    engine: str = "pyttsx3"  # or "vibevoice_large"
    language: Optional[str] = "en"
    voice: Optional[str] = None  # engine-specific voice id/name
    rate: Optional[float] = 1.0  # ~0.5..2.0 logical scaling
    volume: Optional[float] = 1.0  # 0..1
    output_format: Optional[str] = "mp3"  # "mp3" or "wav"


@app.get("/api/health")
def health():
    return {"status": "ok", "engines": TTS_ENGINE_CHOICES}


@app.get("/api/voices")
def list_voices():
    """List all available voice personas for VibeVoice"""
    try:
        vibevoice_tts = get_vibevoice_tts()
        voices = vibevoice_tts.get_available_voices()
        return {
            "voices": voices,
            "total": len(voices),
            "engine": "vibevoice_direct"
        }
    except Exception as e:
        return {"voices": {}, "total": 0, "error": str(e), "engine": "vibevoice_direct"}


@app.get("/api/files")
def list_files():
    """List all generated audio files in the responses folder."""
    responses_dir = os.path.join(os.getcwd(), "responses")
    if not os.path.exists(responses_dir):
        return {"files": [], "directory": responses_dir}
    
    files = []
    for filename in os.listdir(responses_dir):
        if filename.endswith(('.wav', '.mp3')):
            file_path = os.path.join(responses_dir, filename)
            file_stat = os.stat(file_path)
            files.append({
                "filename": filename,
                "size_bytes": file_stat.st_size,
                "size_mb": round(file_stat.st_size / (1024 * 1024), 2),
                "created": file_stat.st_ctime,
                "modified": file_stat.st_mtime,
                "format": filename.split('.')[-1].upper()
            })
    
    # Sort by creation time, newest first
    files.sort(key=lambda x: x["created"], reverse=True)
    
    return {
        "files": files,
        "directory": responses_dir,
        "total_files": len(files)
    }


@app.post("/api/extract", response_model=ExtractResponse)
async def api_extract(
    pdf_file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
    drop_headers_footers: bool = Form(default=True),
    two_column: bool = Form(default=True),
    drop_captions: bool = Form(default=True),
    min_body_font_size: float = Form(default=9.5),
):
    pdf_bytes = await _get_pdf_bytes(pdf_file, url)
    if pdf_bytes is None:
        raise HTTPException(400, detail="Provide either 'pdf_file' or 'url'.")

    text, meta = extract_text_from_pdf(
        pdf_bytes,
        drop_headers_footers=drop_headers_footers,
        two_column=two_column,
        drop_captions=drop_captions,
        min_body_font_size=min_body_font_size,
    )
    preview = text[:600] + ("…" if len(text) > 600 else "")
    return ExtractResponse(title=meta.get("title", ""), pages=meta.get("pages", 0), chars=len(text), preview=preview)


@app.post("/api/synthesize")
async def api_synthesize(req: SynthesizeRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(400, detail="'text' is required.")
    try:
        opts = TTSOptions(engine=req.engine, language=req.language, voice=req.voice, rate=req.rate, volume=req.volume, output_format=req.output_format)
        out_path = await synthesize_speech(req.text, opts)
        
        # Log where the file was saved
        print(f"Audio file saved to: {out_path}")
        
        filename = os.path.basename(out_path)
        # Set correct media type based on output format
        media_type = "audio/mpeg" if req.output_format == "mp3" else "audio/wav"
        return FileResponse(out_path, media_type=media_type, filename=filename)
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.post("/api/audiobook")
async def api_audiobook(
    pdf_file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
    engine: str = Form(default="vibevoice_large"),  # Changed default to vibevoice_large
    language: str = Form(default="en"),
    voice: str | None = Form(default=None),
    rate: float = Form(default=1.0),
    volume: float = Form(default=1.0),
    output_format: str = Form(default="mp3"),  # "mp3" or "wav"
    drop_headers_footers: bool = Form(default=True),
    two_column: bool = Form(default=True),
    drop_captions: bool = Form(default=True),
    min_body_font_size: float = Form(default=9.5),
):
    pdf_bytes = await _get_pdf_bytes(pdf_file, url)
    if pdf_bytes is None:
        raise HTTPException(400, detail="Provide either 'pdf_file' or 'url'.")

    # Extract text
    text, meta = extract_text_from_pdf(
        pdf_bytes,
        drop_headers_footers=drop_headers_footers,
        two_column=two_column,
        drop_captions=drop_captions,
        min_body_font_size=min_body_font_size,
    )
    if not text.strip():
        raise HTTPException(422, detail="No extractable text. If scanned, run OCR first.")

    # Synthesize
    opts = TTSOptions(engine=engine, language=language, voice=voice, rate=rate, volume=volume, output_format=output_format)
    out_path = await synthesize_speech(text, opts)
    
    # Log where the file was saved
    print(f"Audiobook file saved to: {out_path}")
    
    filename = _safe_filename(meta.get("title") or "audiobook") + (f".{output_format}" if out_path.endswith(f".{output_format}") else os.path.splitext(out_path)[1])
    # Set correct media type based on output format
    media_type = "audio/mpeg" if output_format == "mp3" else "audio/wav"
    return FileResponse(out_path, media_type=media_type, filename=filename)


@app.post("/api/audiobook/vibevoice")
async def api_audiobook_vibevoice(
    pdf_file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
    voice_persona: str = Form(default="en-Maya_woman"),
    cfg_scale: float = Form(default=1.3),
    ddpm_steps: int = Form(default=10),
    output_format: str = Form(default="mp3"),
    chunk_size: int = Form(default=500),
    drop_headers_footers: bool = Form(default=True),
    two_column: bool = Form(default=True),
    drop_captions: bool = Form(default=True),
    min_body_font_size: float = Form(default=9.5),
):
    """Generate audiobook using VibeVoice directly with voice persona selection"""
    pdf_bytes = await _get_pdf_bytes(pdf_file, url)
    if pdf_bytes is None:
        raise HTTPException(400, detail="Provide either 'pdf_file' or 'url'.")

    # Extract text
    text, meta = extract_text_from_pdf(
        pdf_bytes,
        drop_headers_footers=drop_headers_footers,
        two_column=two_column,
        drop_captions=drop_captions,
        min_body_font_size=min_body_font_size,
    )
    if not text.strip():
        raise HTTPException(422, detail="No extractable text. If scanned, run OCR first.")

    try:
        # Use VibeVoice directly
        vibevoice_tts = get_vibevoice_tts()
        
        # Create VibeVoice options
        vibevoice_opts = VibeVoiceOptions(
            voice_persona=voice_persona,
            cfg_scale=cfg_scale,
            ddpm_steps=ddpm_steps,
            output_format=output_format,
            chunk_size=chunk_size
        )
        
        # Generate speech
        out_path = vibevoice_tts.synthesize_speech(text, vibevoice_opts)
        
        # Log where the file was saved
        print(f"VibeVoice audiobook file saved to: {out_path}")
        
        filename = _safe_filename(meta.get("title") or "audiobook") + f".{output_format}"
        # Set correct media type based on output format
        media_type = "audio/mpeg" if output_format == "mp3" else "audio/wav"
        return FileResponse(out_path, media_type=media_type, filename=filename)
        
    except Exception as e:
        raise HTTPException(500, detail=f"VibeVoice synthesis failed: {str(e)}")


async def _get_pdf_bytes(pdf_file: UploadFile | None, url: str | None) -> bytes | None:
    if pdf_file is not None:
        return await pdf_file.read()
    if url:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
            r = await client.get(url)
            if r.status_code != 200:
                raise HTTPException(r.status_code, detail=f"Failed to fetch URL: {r.status_code}")
            ctype = r.headers.get("content-type", "").lower()
            if "pdf" not in ctype and not url.lower().endswith(".pdf"):
                # some sites serve pdf with octet-stream; allow that
                if "octet-stream" not in ctype:
                    raise HTTPException(415, detail=f"URL does not look like a PDF (content-type: {ctype})")
            return r.content
    return None


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:64]