
import io
import os
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from piper import PiperVoice


VOICE_MODEL = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
MAX_TEXT_LENGTH = 1500

voice = None
synthesis_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global voice
    voice = PiperVoice.load(VOICE_MODEL)
    yield
    voice = None


app = FastAPI(title="InterviewGPT Piper TTS", lifespan=lifespan)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


@app.get("/health")
async def health():
    return {"status": "ok", "voice_loaded": voice is not None}


@app.post("/tts")
async def synthesize(request: SpeechRequest):
    if voice is None:
        raise HTTPException(status_code=503, detail="Voice is not ready")

    output = io.BytesIO()

    try:
        async with synthesis_lock:
            await asyncio.to_thread(
                voice.synthesize_wav,
                request.text,
                output
            )
    except Exception:
        raise HTTPException(status_code=500, detail="Speech synthesis failed")

    output.seek(0)

    return StreamingResponse(
        output,
        media_type="audio/wav",
        headers={"Content-Disposition": "inline; filename=speech.wav"}
    )
