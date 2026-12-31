
import io
import os
import asyncio
import wave
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from piper_tts import PiperVoice


VOICE_MODEL_PATH = os.getenv(
    "PIPER_VOICE_PATH",
    "/app/voices/en_US-lessac-medium.onnx"
)

MAX_TEXT_LENGTH = 1500

voice = None
synthesis_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global voice

    if not os.path.isfile(VOICE_MODEL_PATH):
        raise RuntimeError(f"Voice model not found: {VOICE_MODEL_PATH}")

    voice = PiperVoice.load(VOICE_MODEL_PATH)
    yield
    voice = None


app = FastAPI(
    title="InterviewGPT Piper TTS",
    lifespan=lifespan
)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "voice_loaded": voice is not None
    }


@app.post("/tts")
async def synthesize(request: SpeechRequest):
    if voice is None:
        raise HTTPException(
            status_code=503,
            detail="Voice is not ready"
        )

    output = io.BytesIO()

    def generate_audio():
        with wave.open(output, "wb") as wav_file:
            voice.synthesize_wav(request.text, wav_file)

    try:
        async with synthesis_lock:
            await asyncio.to_thread(generate_audio)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Speech synthesis failed"
        )

    output.seek(0)

    return StreamingResponse(
        output,
        media_type="audio/wav",
        headers={
            "Content-Disposition": "inline; filename=speech.wav"
        }
    )
