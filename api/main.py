import os
import io
import time
import uuid
import random
import traceback
import av
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from spoof_detector import VoceraUnifiedEngine

app = FastAPI(title="Vocera Voice Biometrics & Anti-Spoofing API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = None
ACTIVE_CHALLENGES = {}

WORD_BANK = [
    "amber", "falcon", "harbor", "silver", "summit",
    "velvet", "cedar", "marble", "cobalt", "zenith"
]


def load_audio_from_bytes(audio_bytes: bytes):
    """Decodes any audio format (.wav, WhatsApp .ogg, .mp3, .m4a) via PyAV into [channels, samples] float32 tensor."""
    container = av.open(io.BytesIO(audio_bytes))
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)

    chunks = []
    for frame in container.decode(stream):
        for resampled_frame in resampler.resample(frame):
            arr = resampled_frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr[np.newaxis, :]
            chunks.append(arr)

    audio_np = np.concatenate(chunks, axis=1).astype(np.float32)
    wf = torch.from_numpy(audio_np)
    return wf, 16000


@app.on_event("startup")
async def startup_event():
    global engine
    engine = VoceraUnifiedEngine(antispoof_ckpt_path="vocera_robust_musan_eer.pt")
    print("🚀 Vocera Engine loaded and ready for API requests.")


@app.get("/")
def health_check():
    return {"status": "online", "service": "Vocera Biometrics Core", "eer_target": "less than 5%"}


@app.post("/api/v1/verify-audio")
async def verify_audio_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        wf, sr = load_audio_from_bytes(contents)
        wf_padded = engine.preprocess_audio(wf, sr)
        prob, risk_score, is_real = engine.predict_spoof_risk(wf_padded)

        if risk_score > 75.0:
            action = "DENY_ACCESS_SPOOF_DETECTED"
            challenge_required = False
        elif risk_score > 30.0:
            action = "REQUIRE_VOICE_LIVENESS_CHALLENGE"
            challenge_required = True
        else:
            action = "AUTHENTICATE_SUCCESS"
            challenge_required = False

        return {
            "filename": file.filename,
            "is_real_human": is_real,
            "bonafide_probability": round(prob, 4),
            "deepfake_risk_score": f"{risk_score:.2f}%",
            "action_required": action,
            "liveness_challenge_required": challenge_required
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Audio processing error: {str(e)}")


@app.get("/api/v1/challenge/generate")
def generate_liveness_challenge():
    challenge_id = str(uuid.uuid4())
    words = random.sample(WORD_BANK, 2)
    digits = str(random.randint(10, 99))
    phrase = f"{words[0]} {words[1]} {digits}"

    ACTIVE_CHALLENGES[challenge_id] = {
        "phrase": phrase,
        "expires_at": time.time() + 300.0  # 5 minutes so you don't have to rush
    }

    return {
        "challenge_id": challenge_id,
        "prompt_phrase": phrase,
        "expires_in_seconds": 300
    }


@app.post("/api/v1/challenge/verify")
async def verify_liveness_challenge(
    challenge_id: str = Form(...),
    file: UploadFile = File(...)
):
    clean_id = challenge_id.strip().strip('"').strip("'")
    challenge = ACTIVE_CHALLENGES.pop(clean_id, None)

    if not challenge:
        raise HTTPException(status_code=400, detail="Invalid or already used challenge_id. Generate a new one first.")
    if time.time() > challenge["expires_at"]:
        raise HTTPException(status_code=400, detail="Challenge expired. Generate a new phrase.")

    try:
        contents = await file.read()
        wf, sr = load_audio_from_bytes(contents)

        # Pass 1D 16kHz float32 numpy array directly to Whisper STT (bypasses av.open metadata_errors bug)
        audio_16k_np = wf.squeeze(0).numpy()
        phrase_matched, transcribed = engine.verify_spoken_challenge(audio_16k_np, challenge["phrase"])

        # Run Anti-Spoofing check on the same standardized waveform
        wf_padded = engine.preprocess_audio(wf, sr)
        prob, risk_score, is_real = engine.predict_spoof_risk(wf_padded)

        authenticated = phrase_matched and is_real and (risk_score <= 50.0)

        return {
            "authenticated": authenticated,
            "expected_phrase": challenge["phrase"],
            "transcribed_speech": transcribed,
            "phrase_matched": phrase_matched,
            "bonafide_probability": round(prob, 4),
            "deepfake_risk_score": f"{risk_score:.2f}%",
            "action_required": "AUTHENTICATE_SUCCESS" if authenticated else "DENY_ACCESS_LIVENESS_FAILED"
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Challenge verification error: {str(e)}")

@app.websocket("/ws/stream-verify")
async def stream_verify(websocket: WebSocket):
    await websocket.accept()
    print("🔌 WebSocket Client Connected")
    try:
        while True:
            data = await websocket.receive_bytes()
            wf, sr = load_audio_from_bytes(data)
            wf_padded = engine.preprocess_audio(wf, sr)
            prob, risk_score, is_real = engine.predict_spoof_risk(wf_padded)

            await websocket.send_json({
                "is_real_human": is_real,
                "confidence": round(prob, 4),
                "deepfake_risk_score": round(risk_score, 2),
                "status": "PASS" if is_real else "ALERT_SPOOF_DETECTED"
            })
    except WebSocketDisconnect:
        print("❌ WebSocket Client Disconnected")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)