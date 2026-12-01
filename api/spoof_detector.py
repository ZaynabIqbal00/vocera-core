import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from faster_whisper import WhisperModel


class FrontEnd(nn.Module):
    def __init__(self, sample_rate=16000, n_fft=512, hop_length=160, n_mels=80):
        super().__init__()
        self.melspec = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        self.amplitude_to_db = T.AmplitudeToDB(top_db=80)

    def forward(self, waveform):
        mel = self.melspec(waveform)
        log_mel = self.amplitude_to_db(mel)
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True) + 1e-6
        return (log_mel - mean) / std


class AntiSpoofCNN(nn.Module):
    def __init__(self, n_mels=80):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(n_mels, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.classifier(self.conv_layers(x))


class VoceraUnifiedEngine:
    def __init__(self, antispoof_ckpt_path="vocera_robust_musan_eer.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load Anti-Spoofing Model
        self.frontend = FrontEnd().to(self.device)
        self.antispoof_model = AntiSpoofCNN().to(self.device)

        if os.path.exists(antispoof_ckpt_path):
            ckpt = torch.load(antispoof_ckpt_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "frontend_state" in ckpt:
                self.frontend.load_state_dict(ckpt["frontend_state"])
                self.antispoof_model.load_state_dict(ckpt["model_state"])
            elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                self.antispoof_model.load_state_dict(ckpt["model_state_dict"])
            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                self.antispoof_model.load_state_dict(ckpt["state_dict"])
            else:
                # Direct state_dict saved via torch.save(model.state_dict(), ...)
                clean_state = {k.replace("model.", ""): v for k, v in ckpt.items() if not k.startswith("frontend.")}
                self.antispoof_model.load_state_dict(clean_state, strict=False)
            print(f"✅ Loaded Anti-Spoofing Checkpoint: {antispoof_ckpt_path}")
        else:
            print(f"⚠️ Warning: {antispoof_ckpt_path} not found. Using uninitialized weights.")
        self.frontend.eval()
        self.antispoof_model.eval()

        # 2. Load Local Whisper STT Model for Spoken Liveness Challenges
        print("⏳ Loading local Whisper STT engine (base.en)...")
        self.stt_model = WhisperModel("base.en", device="cpu", compute_type="int8")
        print("✅ Whisper STT engine ready.")

    def preprocess_audio(self, waveform: torch.Tensor, sr: int, target_sr=16000, duration=3.0):
        """Standardizes uploaded audio into a [1, 48000] tensor on self.device."""
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        if sr != target_sr:
            resampler = T.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)

        max_val = torch.max(torch.abs(waveform))
        if max_val > 0:
            waveform = waveform / max_val

        target_len = int(target_sr * duration)
        curr_len = waveform.shape[1]
        if curr_len < target_len:
            waveform = F.pad(waveform, (0, target_len - curr_len))
        else:
            waveform = waveform[:, :target_len]

        return waveform.to(self.device)

    @torch.no_grad()
    def predict_spoof_risk(self, waveform_padded: torch.Tensor):
        """Returns (bonafide_probability, deepfake_risk_score, is_real_human)."""
        feats = self.frontend(waveform_padded)
        logits = self.antispoof_model(feats)
        bonafide_prob = torch.sigmoid(logits).item()
        risk_score = (1.0 - bonafide_prob) * 100.0
        is_real = bonafide_prob >= 0.50
        return bonafide_prob, risk_score, is_real

    def verify_spoken_challenge(self, audio_16k_np, expected_phrase: str) -> tuple[bool, str]:
        """Transcribes a 16kHz mono float32 numpy array and checks if all challenge words were spoken."""
        vocab_hint = (
            "Security passphrase with two words and a two-digit number: "
            "amber, falcon, harbor, silver, summit, velvet, cedar, marble, cobalt, zenith."
        )
        segments, _ = self.stt_model.transcribe(
            audio_16k_np,
            beam_size=5,
            language="en",
            initial_prompt=vocab_hint,
            vad_filter=True
        )
        transcribed_text = " ".join([seg.text for seg in segments]).lower().strip()

        # Normalize spoken number words into two-digit strings (e.g., "twenty one" -> "21")
        tens = {
            "twenty": "2", "thirty": "3", "forty": "4", "fifty": "5",
            "sixty": "6", "seventy": "7", "eighty": "8", "ninety": "9"
        }
        ones = {
            "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
        }
        teens = {
            "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
            "fourteen": "14", "fifteen": "15", "sixteen": "16",
            "seventeen": "17", "eighteen": "18", "nineteen": "19"
        }

        normalized = transcribed_text.replace("-", " ")
        for t_word, t_digit in tens.items():
            for o_word, o_digit in ones.items():
                normalized = normalized.replace(f"{t_word} {o_word}", f"{t_digit}{o_digit}")
            normalized = normalized.replace(f"{t_word}", f"{t_digit}0")
        for word, digit in teens.items():
            normalized = normalized.replace(word, digit)

        clean_transcript = "".join(ch for ch in normalized if ch.isalnum() or ch.isspace())
        clean_transcript = " ".join(clean_transcript.split())

        expected_words = expected_phrase.lower().split()
        passed = all(word in clean_transcript.split() for word in expected_words)
        return passed, clean_transcript