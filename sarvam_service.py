"""Sarvam AI REST API client for translation and Bulbul v4 Flash TTS."""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

from audio_utils import (
    combine_wav_bytes,
    decode_base64_audio,
    has_speakable_text,
    normalize_speech_text,
    split_text_chunks,
)

load_dotenv()

SARVAM_BASE_URL = "https://api.sarvam.ai"
TTS_MODEL = "bulbul:v4-flash"
TRANSLATE_MODEL = "mayura:v1"

# Display label -> Sarvam Mayura translation mode
TRANSLATION_MODES: dict[str, str] = {
    "Modern (Default)": "modern-colloquial",
    "Formal": "formal",
    "Classic Colloquial": "classic-colloquial",
    "Code-Mixed": "code-mixed",
}

# Language display name -> Sarvam BCP-47 code
LANGUAGES: dict[str, str] = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Kannada": "kn-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Malayalam": "ml-IN",
    "Bengali": "bn-IN",
    "Marathi": "mr-IN",
    "Gujarati": "gu-IN",
    "Punjabi": "pa-IN",
    "Odia": "od-IN",
}

# Language-compatible Bulbul v4 Flash persona voice IDs grouped by gender.
# Default speakers are selected from the official Bulbul v4 Flash catalog.
VOICE_CATALOG: dict[str, list[str]] = {
    "en-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "hi-IN": ["shubh_enhi_ads", "ishita_hi_devotional", "simran_en_customer"],
    "kn-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "ta-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "te-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "ml-IN": ["sreejith_ml_customer", "simran_en_customer"],
    "bn-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "mr-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "gu-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "pa-IN": ["simran_en_customer", "shubh_enhi_ads"],
    "od-IN": ["simran_en_customer", "shubh_enhi_ads"],
}

VOICE_BY_GENDER: dict[str, dict[str, list[str]]] = {
    "Female Voice": {
        "en-IN": ["simran_en_customer"],
        "hi-IN": ["ishita_hi_devotional", "simran_en_customer"],
        "kn-IN": ["simran_en_customer"],
        "ta-IN": ["simran_en_customer"],
        "te-IN": ["simran_en_customer"],
        "ml-IN": ["simran_en_customer"],
        "bn-IN": ["simran_en_customer"],
        "mr-IN": ["simran_en_customer"],
        "gu-IN": ["simran_en_customer"],
        "pa-IN": ["simran_en_customer"],
        "od-IN": ["simran_en_customer"],
    },
    "Male Voice": {
        "en-IN": ["shubh_enhi_ads"],
        "hi-IN": ["shubh_enhi_ads"],
        "kn-IN": ["shubh_enhi_ads"],
        "ta-IN": ["shubh_enhi_ads"],
        "te-IN": ["shubh_enhi_ads"],
        "ml-IN": ["sreejith_ml_customer"],
        "bn-IN": ["shubh_enhi_ads"],
        "mr-IN": ["shubh_enhi_ads"],
        "gu-IN": ["shubh_enhi_ads"],
        "pa-IN": ["shubh_enhi_ads"],
        "od-IN": ["shubh_enhi_ads"],
    },
}


def get_speakers_for_gender(language_code: str, voice_type: str) -> list[str]:
    """Return valid Bulbul v4 Flash speaker IDs for a language and gender selection."""
    gender_map = VOICE_BY_GENDER.get(voice_type, {})
    return gender_map.get(language_code) or VOICE_CATALOG.get(language_code, ["simran_en_customer"])


class SarvamAPIError(RuntimeError):
    """Raised when a Sarvam AI API request fails or returns an unexpected payload."""


class SarvamService:
    """Thin client for Sarvam AI translation and text-to-speech endpoints."""

    def __init__(self, api_key: str | None = None, timeout: int = 60) -> None:
        self.api_key = (api_key or os.getenv("SARVAM_API_KEY", "")).strip()
        self.timeout = timeout
        if not self.api_key:
            raise SarvamAPIError(
                "SARVAM_API_KEY is missing. Add it to your .env file before generating."
            )

    def _headers(self) -> dict[str, str]:
        return {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{SARVAM_BASE_URL}{path}"
        try:
            response = requests.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise SarvamAPIError(f"Network error calling Sarvam API ({path}): {exc}") from exc

        if response.status_code >= 400:
            detail = response.text.strip()
            try:
                body = response.json()
                detail = (
                    body.get("error", {}).get("message")
                    or body.get("message")
                    or body.get("detail")
                    or detail
                )
            except ValueError:
                pass
            raise SarvamAPIError(f"Sarvam API error ({response.status_code}): {detail}")

        try:
            return response.json()
        except ValueError as exc:
            raise SarvamAPIError("Sarvam API returned invalid JSON.") from exc

    def translate_script(
        self,
        text: str,
        target_language_code: str,
        source_language_code: str = "en-IN",
        mode: str = "modern-colloquial",
    ) -> str:
        """Translate a script into the target language while preserving tone."""
        cleaned = normalize_speech_text(text)
        if not has_speakable_text(cleaned):
            raise SarvamAPIError("Cannot translate empty or non-speech text.")
        if target_language_code == source_language_code:
            return cleaned

        chunks = split_text_chunks(cleaned, max_chars=900)
        translated_parts: list[str] = []

        for chunk in chunks:
            payload = {
                "input": chunk,
                "source_language_code": source_language_code,
                "target_language_code": target_language_code,
                "model": TRANSLATE_MODEL,
                "mode": mode,
            }
            data = self._post("/translate", payload)
            translated = normalize_speech_text(data.get("translated_text"))
            if not has_speakable_text(translated):
                raise SarvamAPIError(
                    f"Translation returned empty or non-speech text for {target_language_code}."
                )
            translated_parts.append(translated)

        return " ".join(translated_parts)

    def synthesize_speech(
        self,
        text: str,
        language_code: str,
        speaker: str,
        pace: float = 1.0,
        pitch: float = 0.0,
        sample_rate: int = 22050,
    ) -> bytes:
        """Generate a WAV voiceover using Sarvam Bulbul v4 Flash."""
        cleaned = normalize_speech_text(text)
        if not has_speakable_text(cleaned):
            raise SarvamAPIError(
                f"Skipped TTS for {language_code}: text has no speakable characters."
            )
        chunks = split_text_chunks(cleaned, max_chars=2200)
        wav_parts: list[bytes] = []

        for chunk in chunks:
            payload: dict[str, Any] = {
                "text": chunk,
                "language_code": language_code,
                "model": TTS_MODEL,
                "speaker": speaker,
                "pace": round(float(pace), 2),
                "speech_sample_rate": int(sample_rate),
                "enable_preprocessing": True,
            }
            # Include pitch only when adjusted from neutral default to stay compatible
            # with strict Bulbul v4 Flash schemas.
            if abs(float(pitch)) > 1e-6:
                payload["pitch"] = round(float(pitch), 2)

            data = self._post("/text-to-speech", payload)
            audios = data.get("audios")
            if not audios or not isinstance(audios, list):
                raise SarvamAPIError(
                    f"TTS response missing base64 audio for {language_code}."
                )
            wav_parts.append(decode_base64_audio(audios[0]))

        return combine_wav_bytes(wav_parts)
