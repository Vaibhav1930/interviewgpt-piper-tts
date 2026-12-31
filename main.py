
import asyncio
import io
import os
import secrets
import wave

from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from piper_tts import PiperVoice, SynthesisConfig


# Configuration
VOICE_MODEL_PATH = os.getenv(
    "PIPER_VOICE_PATH",
    "/app/voices/en_US-ljspeech-medium.onnx"
)

TTS_API_KEY = os.getenv("TTS_API_KEY")

MAX_TEXT_LENGTH = 1500
MAX_PENDING_REQUESTS = 5

# Experimental voice settings
SYNTHESIS_CONFIG = SynthesisConfig(
    length_scale=1.05,
    noise_scale=0.65,
    noise_w_scale=0.75,
    sentence_silence=0.3
)

# Shared service state
voice = None
pending_requests = 0

pending_lock = asyncio.Lock()
synthesis_lock = asyncio.Lock()


# Load Piper once when the service starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    global voice

    if not TTS_API_KEY:
        raise RuntimeError(
            "TTS_API_KEY environment variable is required"
        )

    if not os.path.isfile(VOICE_MODEL_PATH):
        raise RuntimeError(
            f"Voice model not found: {VOICE_MODEL_PATH}"
        )

    voice = PiperVoice.load(VOICE_MODEL_PATH)

    print("Piper voice loaded successfully")

    yield

    voice = None


app = FastAPI(
    title="InterviewGPT Piper TTS",
    description="Neural text-to-speech service for InterviewGPT",
    version="1.1.0",
    lifespan=lifespan
)


# Request schema
class SpeechRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=MAX_TEXT_LENGTH
    )


# Public health endpoint
@app.get("/health")
async def health():
    return {
        "status": "ok" if voice is not None else "starting",
        "voice_loaded": voice is not None,
        "queue_capacity": MAX_PENDING_REQUESTS
    }


# Protected speech synthesis endpoint
@app.post("/tts")
async def synthesize(
    request: SpeechRequest,
    x_api_key: str = Header(default="")
):
    global pending_requests

    # 1. Authenticate
    if not TTS_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Service is not configured"
        )

    if not secrets.compare_digest(
        x_api_key,
        TTS_API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    # 2. Check model readiness
    if voice is None:
        raise HTTPException(
            status_code=503,
            detail="Voice model is not ready"
        )

    # 3. Reserve a queue slot
    async with pending_lock:
        if pending_requests >= MAX_PENDING_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="TTS queue is full. Retry shortly."
            )

        pending_requests += 1

    try:
        output = io.BytesIO()

        # Generate WAV audio
        def generate_audio():
            with wave.open(output, "wb") as wav_file:
                voice.synthesize_wav(
                    request.text,
                    wav_file,
                    syn_config=SYNTHESIS_CONFIG
                )

        # 4. Run one synthesis at a time
        async with synthesis_lock:
            await asyncio.to_thread(generate_audio)

        output.seek(0)

        return StreamingResponse(
            output,
            media_type="audio/wav",
            headers={
                "Content-Disposition": (
                    'inline; filename="speech.wav"'
                ),
                "Cache-Control": "no-store"
            }
        )

    except HTTPException:
        raise

    except Exception as error:
        print(f"TTS synthesis error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Speech synthesis failed"
        )

    finally:
        # 5. Always release the queue slot
        async with pending_lock:
            pending_requests -= 1
