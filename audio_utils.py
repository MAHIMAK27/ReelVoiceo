"""Audio and video helpers for chunking, WAV decoding/merging, FFmpeg sync, and ZIP packaging."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import shutil
import subprocess
import unicodedata
import wave
import zipfile
from pathlib import Path


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।|॥\n])\s+")
_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?\b")
_MARKER_RE = re.compile(r"\[(?:music|applause|laughter|silence|noise|sfx)[^\]]*\]|\((?:music|applause|laughter|silence|noise|sfx)[^)]*\)", re.IGNORECASE)


def normalize_speech_text(value: object) -> str:
    """Normalize text for TTS/translation, rejecting None, NaN, timestamps, and non-speech markers."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null"}:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _TIMESTAMP_RE.sub(" ", text)
    text = _MARKER_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def has_speakable_text(text: str) -> bool:
    """Return True if text contains at least one Unicode letter."""
    return any(ch.isalpha() for ch in text)


def split_sentences(text: str) -> list[str]:
    """Split a script into ordered sentence-level segments containing speakable text."""
    cleaned = text.strip()
    if not cleaned:
        return []
    segments: list[str] = []
    for part in _SENTENCE_SPLIT_RE.split(cleaned):
        norm = normalize_speech_text(part)
        if has_speakable_text(norm):
            segments.append(norm)
    return segments


def estimate_segment_timings(
    sentences: list[str], total_duration: float
) -> list[dict]:
    """Assign initial proportional start/end timestamps across total_duration."""
    if not sentences or total_duration <= 0:
        return []
    weights = [max(len(s), 1) for s in sentences]
    total_weight = sum(weights)
    cursor = 0.0
    rows: list[dict] = []
    for idx, (sentence, weight) in enumerate(zip(sentences, weights), start=1):
        span = (weight / total_weight) * total_duration
        end = total_duration if idx == len(sentences) else min(total_duration, cursor + span)
        rows.append(
            {
                "segment": idx,
                "start": round(cursor, 2),
                "end": round(end, 2),
                "text": sentence,
            }
        )
        cursor = end
    return rows


def get_ffmpeg_path() -> str | None:
    """Locate the ffmpeg executable on Windows or Linux (Streamlit Cloud)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    return None


def get_ffprobe_path() -> str | None:
    """Locate the ffprobe executable on Windows or Linux (Streamlit Cloud)."""
    found = shutil.which("ffprobe")
    if found:
        return found
    for candidate in ("/usr/bin/ffprobe", "/usr/local/bin/ffprobe"):
        if Path(candidate).is_file():
            return candidate
    return None


def is_ffmpeg_available() -> bool:
    """Return True if both ffmpeg and ffprobe are available."""
    return get_ffmpeg_path() is not None and get_ffprobe_path() is not None


def get_ffmpeg_diagnostics() -> dict[str, dict[str, str | bool | None]]:
    """Check ffmpeg and ffprobe availability, paths, and versions without exposing secrets."""
    report: dict[str, dict[str, str | bool | None]] = {}
    for name, path in (("ffmpeg", get_ffmpeg_path()), ("ffprobe", get_ffprobe_path())):
        if not path:
            report[name] = {"available": False, "path": None, "version": None, "error": "Not found on PATH"}
            continue
        try:
            proc = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=10, check=False)
            if proc.returncode == 0:
                first_line = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else "OK"
                report[name] = {"available": True, "path": path, "version": first_line, "error": None}
            else:
                report[name] = {
                    "available": False,
                    "path": path,
                    "version": None,
                    "error": (proc.stderr or "Exited with non-zero status").strip(),
                }
        except Exception as exc:
            report[name] = {"available": False, "path": path, "version": None, "error": str(exc)}
    return report


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def probe_video(video_path: Path) -> dict:
    """Inspect duration, FPS, resolution, and audio presence using ffprobe."""
    ffprobe_bin = get_ffprobe_path()
    if not ffprobe_bin:
        raise RuntimeError("ffprobe executable not found. Ensure FFmpeg is installed (packages.txt on Streamlit Cloud).")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise RuntimeError("Uploaded file does not contain a video stream.")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    fps_raw = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
    try:
        num, den = fps_raw.split("/")
        fps = round(float(num) / float(den), 3) if float(den) else 0.0
    except ValueError:
        fps = 0.0

    return {
        "duration": duration,
        "fps": fps,
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "has_audio": has_audio,
    }


def get_audio_duration(audio_path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    ffprobe_bin = get_ffprobe_path()
    if not ffprobe_bin:
        raise RuntimeError("ffprobe executable not found.")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe audio failed: {proc.stderr.strip()}")
    return float(proc.stdout.strip() or 0.0)


def fit_audio_segment(
    in_wav: Path,
    out_wav: Path,
    slot_duration: float,
    sample_rate: int = 22050,
    max_tempo: float = 1.22,
    min_tempo: float = 0.90,
) -> tuple[Path, str | None]:
    """Conservatively fit a WAV segment into slot_duration without cutting words.

    Returns (out_wav, warning_message_or_none).
    """
    src_dur = get_audio_duration(in_wav)
    warning: str | None = None
    filters: list[str] = []

    if slot_duration > 0 and src_dur > slot_duration * 1.03:
        needed_tempo = src_dur / slot_duration
        applied_tempo = min(needed_tempo, max_tempo)
        filters.append(f"atempo={applied_tempo:.3f}")
        if needed_tempo > max_tempo:
            warning = (
                f"Audio ({src_dur:.2f}s) exceeds slot ({slot_duration:.2f}s) even at "
                f"{max_tempo:.2f}x conservative stretch. Words were preserved without clipping."
            )
    elif slot_duration > 0 and src_dur < slot_duration * 0.70 and src_dur > 0.2:
        needed_tempo = max(src_dur / slot_duration, min_tempo)
        if needed_tempo < 0.98:
            filters.append(f"atempo={needed_tempo:.3f}")

    ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found.")
    cmd = [ffmpeg_bin, "-y", "-i", str(in_wav)]
    if filters:
        cmd += ["-filter:a", ",".join(filters)]
    cmd += [
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg segment fit failed: {proc.stderr.strip()}")
    return out_wav, warning


def build_dubbed_track(
    segments: list[tuple[float, Path]],
    total_duration: float,
    out_wav: Path,
    sample_rate: int = 22050,
) -> Path:
    """Place ordered mono 16-bit PCM WAV segments onto a silent timeline of exact total_duration."""
    total_samples = max(int(round(total_duration * sample_rate)), 1)
    mix = bytearray(total_samples * 2)  # 16-bit signed LE silence

    for start_sec, seg_path in segments:
        start_sample = max(int(round(start_sec * sample_rate)), 0)
        with wave.open(str(seg_path), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != sample_rate:
                raise ValueError(f"Segment {seg_path.name} is not {sample_rate}Hz mono 16-bit PCM.")
            frames = w.readframes(w.getnframes())
        seg_samples = len(frames) // 2
        if start_sample >= total_samples:
            continue
        end_sample = min(start_sample + seg_samples, total_samples)
        count = end_sample - start_sample
        byte_start = start_sample * 2
        # Simple saturating add for overlapping segments
        for i in range(count):
            existing = int.from_bytes(mix[byte_start + i * 2 : byte_start + i * 2 + 2], "little", signed=True)
            incoming = int.from_bytes(frames[i * 2 : i * 2 + 2], "little", signed=True)
            summed = max(-32768, min(32767, existing + incoming))
            mix[byte_start + i * 2 : byte_start + i * 2 + 2] = summed.to_bytes(2, "little", signed=True)

    with wave.open(str(out_wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(mix)
    return out_wav


def mux_dubbed_video(
    original_video: Path,
    dubbed_wav: Path,
    out_mp4: Path,
    total_duration: float,
    bg_volume: float = 0.0,
    has_original_audio: bool = False,
) -> Path:
    """Replace original audio with dubbed track (and optional mixed background) at exact duration."""
    ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found.")
    cmd = [ffmpeg_bin, "-y", "-i", str(original_video), "-i", str(dubbed_wav)]
    dur_str = f"{total_duration:.6f}"

    if has_original_audio and bg_volume > 0.0:
        filter_complex = (
            f"[0:a]volume={bg_volume:.3f},apad=whole_dur={dur_str},atrim=0:{dur_str}[bg];"
            f"[1:a]apad=whole_dur={dur_str},atrim=0:{dur_str}[dub];"
            f"[bg][dub]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        cmd += ["-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]"]
    else:
        cmd += [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            f"apad=whole_dur={dur_str},atrim=0:{dur_str}",
        ]

    cmd += [
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        dur_str,
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = _run_cmd(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg video export failed: {proc.stderr.strip()}")
    return out_mp4


def split_text_chunks(text: str, max_chars: int = 900) -> list[str]:
    """Split text into ordered chunks respecting sentence boundaries and max_chars."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    current = ""

    for segment in _SENTENCE_SPLIT_RE.split(cleaned):
        segment = segment.strip()
        if not segment:
            continue

        if len(segment) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Fallback split on whitespace for very long single sentences
            words = segment.split()
            for word in words:
                if not current:
                    current = word
                elif len(current) + 1 + len(word) <= max_chars:
                    current = f"{current} {word}"
                else:
                    chunks.append(current)
                    current = word
            continue

        if not current:
            current = segment
        elif len(current) + 1 + len(segment) <= max_chars:
            current = f"{current} {segment}"
        else:
            chunks.append(current)
            current = segment

    if current:
        chunks.append(current)

    return chunks


def decode_base64_audio(audio_b64: str) -> bytes:
    """Decode a base64-encoded audio string (handling optional data URI prefix)."""
    payload = audio_b64.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


def combine_wav_bytes(wav_parts: list[bytes]) -> bytes:
    """Concatenate ordered WAV byte segments into a single WAV file."""
    if not wav_parts:
        raise ValueError("No audio segments provided to combine.")
    if len(wav_parts) == 1:
        return wav_parts[0]

    buffer = io.BytesIO()
    params = None

    with wave.open(buffer, "wb") as out_wav:
        for index, part in enumerate(wav_parts):
            with wave.open(io.BytesIO(part), "rb") as in_wav:
                part_params = in_wav.getparams()
                if index == 0:
                    params = part_params
                    out_wav.setparams(params)
                else:
                    if (
                        part_params.nchannels != params.nchannels
                        or part_params.sampwidth != params.sampwidth
                        or part_params.framerate != params.framerate
                    ):
                        raise ValueError(
                            "Incompatible WAV parameters across generated audio chunks."
                        )
                out_wav.writeframes(in_wav.readframes(in_wav.getnframes()))

    return buffer.getvalue()


def build_zip_bytes(results: dict[str, dict], session_dir: Path) -> bytes:
    """Package generated WAV files and translated scripts into an in-memory ZIP."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for lang_name, item in results.items():
            safe_slug = re.sub(r"[^a-z0-9]+", "_", lang_name.lower()).strip("_")
            audio_path = Path(item["audio_path"])
            if audio_path.exists() and audio_path.parent.resolve() == session_dir.resolve():
                zf.write(audio_path, arcname=f"{safe_slug}/voiceover.wav")
            zf.writestr(f"{safe_slug}/script.txt", item["translated_text"])
    return zip_buffer.getvalue()
