"""ReelVoice AI — Streamlit app for multilingual voiceovers & video dubbing via Sarvam AI."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import streamlit as st

from math import gcd

from audio_utils import (
    build_dubbed_track,
    build_zip_bytes,
    estimate_segment_timings,
    fit_audio_segment,
    get_ffmpeg_diagnostics,
    has_speakable_text,
    is_ffmpeg_available,
    mux_dubbed_video,
    normalize_speech_text,
    probe_video,
    split_sentences,
)
from sarvam_service import (
    LANGUAGES,
    TRANSLATION_MODES,
    TTS_MODEL,
    VOICE_CATALOG,
    SarvamAPIError,
    SarvamService,
    get_speakers_for_gender,
)

st.set_page_config(
    page_title="ReelVoice AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #2b1d52 0%, #111329 45%, #0a0b1a 100%);
        color: #f3f4ff;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(88, 63, 180, 0.28), rgba(20, 24, 54, 0.85));
        border: 1px solid rgba(167, 139, 250, 0.28);
        border-radius: 18px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, #ffffff, #c4b5fd);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin: 0.35rem 0 0 0;
    }
    .section-card {
        background: rgba(17, 20, 44, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .result-card {
        background: rgba(23, 27, 58, 0.88);
        border: 1px solid rgba(167, 139, 250, 0.25);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6d28d9, #4f46e5);
        border: none;
        border-radius: 12px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
    }
    .stDownloadButton > button {
        border-radius: 10px;
    }
    div[data-testid="stTextArea"] textarea {
        background-color: rgba(11, 14, 33, 0.92);
        color: #f8fafc;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _get_session_dir() -> Path:
    if "session_dir" not in st.session_state:
        st.session_state["session_dir"] = tempfile.mkdtemp(prefix="reelvoice_")
    return Path(st.session_state["session_dir"])


def _clear_results() -> None:
    session_dir = st.session_state.get("session_dir")
    if session_dir and Path(session_dir).exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    for key in ("session_dir", "results", "dub_results", "dub_video_meta", "dub_segments"):
        st.session_state.pop(key, None)


if "results" not in st.session_state:
    st.session_state["results"] = {}
if "dub_results" not in st.session_state:
    st.session_state["dub_results"] = {}

st.markdown(
    """
    <div class="hero-card">
        <h1 class="hero-title">ReelVoice AI</h1>
        <p class="hero-subtitle">One script. Every language. Natural voiceovers &amp; video dubbing.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_vo, tab_dub, tab_export = st.tabs(["🎙️ Voiceover Studio", "🎬 Video Dubbing", "📦 Export"])

# ---------------------------------------------------------------------------
# TAB 1: EXISTING VOICEOVER-ONLY STUDIO
# ---------------------------------------------------------------------------
with tab_vo:
    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("1. English Video Script")
        script_text = st.text_area(
            "Paste or write your English script",
            height=240,
            placeholder=(
                "Welcome back! In today's video, I'll show you how to turn one idea into "
                "natural-sounding voiceovers across India in just a few clicks."
            ),
            label_visibility="collapsed",
            key="vo_script",
        )
        st.caption(f"{len(script_text.strip())} characters • Model: `{TTS_MODEL}` • Output: WAV")
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("2. Target Languages & Delivery")
        selected_languages = st.multiselect(
            "Select languages",
            options=list(LANGUAGES.keys()),
            default=["Hindi", "Tamil"],
            key="vo_langs",
        )

        vo_style_label = st.selectbox(
            "Translation Style",
            options=list(TRANSLATION_MODES.keys()),
            index=0,
            key="vo_style",
        )
        vo_mode = TRANSLATION_MODES[vo_style_label]
        pace = st.slider("Pace", 0.75, 1.25, 1.0, 0.05, key="vo_pace")
        pitch = st.slider("Pitch", -0.5, 0.5, 0.0, 0.05, key="vo_pitch")
        sample_rate = st.selectbox("Sample Rate (Hz)", [22050, 24000, 16000], index=0, key="vo_sr")

        selected_voices: dict[str, str] = {}
        if selected_languages:
            with st.expander("Voice selection per language", expanded=True):
                for lang in selected_languages:
                    code = LANGUAGES[lang]
                    options = VOICE_CATALOG.get(code, ["simran_en_customer"])
                    selected_voices[lang] = st.selectbox(
                        f"{lang} ({code})",
                        options=options,
                        key=f"vo_voice_{code}",
                    )
        st.markdown("</div>", unsafe_allow_html=True)

    action_col1, action_col2, _ = st.columns([1.2, 0.8, 2.5])
    with action_col1:
        generate_clicked = st.button("Generate All", type="primary", use_container_width=True)
    with action_col2:
        if st.button("Clear Session", use_container_width=True, key="vo_clear"):
            _clear_results()
            st.rerun()

    if generate_clicked:
        cleaned_script = script_text.strip()
        if not cleaned_script:
            st.error("Please enter an English script before generating.")
        elif not selected_languages:
            st.error("Please select at least one target language.")
        else:
            try:
                service = SarvamService()
            except SarvamAPIError as exc:
                st.error(str(exc))
            else:
                session_dir = _get_session_dir()
                results: dict[str, dict] = {}
                progress = st.progress(0.0, text="Starting translation and voiceover generation...")
                total = len(selected_languages)

                for idx, lang in enumerate(selected_languages, start=1):
                    lang_code = LANGUAGES[lang]
                    speaker = selected_voices.get(lang, VOICE_CATALOG[lang_code][0])
                    progress.progress((idx - 1) / total, text=f"[{idx}/{total}] Translating to {lang}...")
                    try:
                        translated = service.translate_script(
                            text=cleaned_script,
                            target_language_code=lang_code,
                            source_language_code="en-IN",
                            mode=vo_mode,
                        )
                        progress.progress(
                            (idx - 0.5) / total,
                            text=f"[{idx}/{total}] Generating {lang} voiceover ({speaker})...",
                        )
                        audio_bytes = service.synthesize_speech(
                            text=translated,
                            language_code=lang_code,
                            speaker=speaker,
                            pace=pace,
                            pitch=pitch,
                            sample_rate=sample_rate,
                        )
                    except SarvamAPIError as exc:
                        st.error(f"{lang} failed: {exc}")
                        continue

                    out_file = session_dir / f"{lang_code.replace('-', '_')}.wav"
                    out_file.write_bytes(audio_bytes)
                    results[lang] = {
                        "language_code": lang_code,
                        "speaker": speaker,
                        "translated_text": translated,
                        "audio_path": str(out_file),
                        "audio_bytes": audio_bytes,
                    }

                progress.progress(1.0, text="Done.")
                st.session_state["results"] = results
                if results:
                    st.success(f"Generated {len(results)} of {total} voiceover(s).")

    results = st.session_state.get("results", {})
    if results:
        st.divider()
        header_col, zip_col = st.columns([2.5, 1])
        with header_col:
            st.subheader("3. Generated Translations & Audio")
        with zip_col:
            zip_bytes = build_zip_bytes(results, _get_session_dir())
            st.download_button(
                "Download All (ZIP)",
                data=zip_bytes,
                file_name="reelvoice_pack.zip",
                mime="application/zip",
                use_container_width=True,
            )

        for lang, item in results.items():
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f"#### {lang} · `{item['language_code']}` · Speaker: `{item['speaker']}`")
            st.write(item["translated_text"])
            st.audio(item["audio_bytes"], format="audio/wav")
            st.download_button(
                f"Download {lang} WAV",
                data=item["audio_bytes"],
                file_name=f"reelvoice_{item['language_code']}.wav",
                mime="audio/wav",
                key=f"dl_{item['language_code']}",
            )
            st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 2: MULTILINGUAL VIDEO DUBBING
# ---------------------------------------------------------------------------
with tab_dub:
    diag = get_ffmpeg_diagnostics()
    if not (diag["ffmpeg"]["available"] and diag["ffprobe"]["available"]):
        st.warning(
            "FFmpeg / ffprobe were not found on PATH. On Streamlit Cloud, ensure `packages.txt` "
            "contains `ffmpeg` and reboot the app. Locally, install FFmpeg (e.g. `winget install Gyan.FFmpeg`)."
        )
    with st.expander("System Diagnostics (FFmpeg / FFprobe)", expanded=False):
        for tool_name, info in diag.items():
            if info["available"]:
                st.success(f"**{tool_name}**: `{info['version']}` (`{info['path']}`)")
            else:
                st.error(f"**{tool_name}**: unavailable — {info['error']}")

    dub_left, dub_right = st.columns([1.25, 1], gap="large")

    with dub_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("1. Upload Video & English Script")
        uploaded_video = st.file_uploader(
            "Upload video (MP4 or MOV)",
            type=["mp4", "mov"],
            key="dub_video_upload",
        )

        video_meta: dict | None = None
        source_video_path: Path | None = None
        if uploaded_video is not None:
            session_dir = _get_session_dir()
            ext = Path(uploaded_video.name).suffix.lower() or ".mp4"
            source_video_path = session_dir / f"source_video{ext}"
            source_video_path.write_bytes(uploaded_video.getvalue())
            if is_ffmpeg_available():
                try:
                    video_meta = probe_video(source_video_path)
                    st.session_state["dub_video_meta"] = video_meta
                except Exception as exc:
                    st.error(f"Could not read video metadata: {exc}")
            if video_meta:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Duration", f"{video_meta['duration']:.2f}s")
                m2.metric("FPS", f"{video_meta['fps']}")
                m3.metric("Resolution", f"{video_meta['width']}x{video_meta['height']}")
                m4.metric("Audio", "Yes" if video_meta["has_audio"] else "No")

        uploaded_txt = st.file_uploader(
            "Optional: upload English script (.txt)",
            type=["txt"],
            key="dub_txt_upload",
        )
        default_script = ""
        if uploaded_txt is not None:
            default_script = uploaded_txt.getvalue().decode("utf-8", errors="replace")

        dub_script = st.text_area(
            "English script for dubbing",
            value=default_script,
            height=160,
            placeholder="Paste the English transcript matching the video...",
            key="dub_script_text",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with dub_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("2. Dubbing Settings")
        dub_languages = st.multiselect(
            "Target languages",
            options=list(LANGUAGES.keys()),
            default=["Hindi"],
            key="dub_langs",
        )
        dub_style_label = st.selectbox(
            "Translation Style",
            options=list(TRANSLATION_MODES.keys()),
            index=0,
            key="dub_style",
        )
        dub_mode = TRANSLATION_MODES[dub_style_label]
        dub_pace = st.slider("Base Pace", 0.85, 1.15, 1.0, 0.05, key="dub_pace")
        dub_pitch = st.slider("Pitch", -0.5, 0.5, 0.0, 0.05, key="dub_pitch")
        bg_volume = st.slider(
            "Original Audio / Background Mix Volume",
            0.0,
            0.5,
            0.0,
            0.05,
            help="0.0 replaces original audio completely. Increase to keep background music/ambience.",
            key="dub_bg_vol",
        )

        dub_voice_type = st.radio(
            "Select Voice Type",
            options=["Female Voice", "Male Voice"],
            index=0,
            horizontal=True,
            key="dub_voice_type",
        )
        dub_voices: dict[str, str] = {}
        if dub_languages:
            with st.expander("Voice selection per language", expanded=True):
                for lang in dub_languages:
                    code = LANGUAGES[lang]
                    options = get_speakers_for_gender(code, dub_voice_type)
                    dub_voices[lang] = st.selectbox(
                        f"{lang} ({code})",
                        options=options,
                        key=f"dub_voice_{code}_{dub_voice_type}",
                    )
        st.markdown("</div>", unsafe_allow_html=True)

    # Segment timing editor
    sentences = split_sentences(dub_script)
    total_dur = video_meta["duration"] if video_meta else max(len(sentences) * 3.0, 1.0)
    edited_segments = []
    if sentences:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("3. Segment Timing Editor")
        st.caption(
            "Proportional timestamps are assigned automatically as a starting point. "
            "Adjust Start / End (seconds) to match speech timing before dubbing."
        )
        initial_rows = estimate_segment_timings(sentences, total_dur)
        edited_segments = st.data_editor(
            initial_rows,
            num_rows="fixed",
            use_container_width=True,
            disabled=["segment"],
            column_config={
                "segment": st.column_config.NumberColumn("#", width="small"),
                "start": st.column_config.NumberColumn("Start (s)", min_value=0.0, step=0.1, format="%.2f"),
                "end": st.column_config.NumberColumn("End (s)", min_value=0.1, step=0.1, format="%.2f"),
                "text": st.column_config.TextColumn("English Segment", width="large"),
            },
            key="dub_segment_editor",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    dub_btn = st.button("Generate Dubbed Videos", type="primary", use_container_width=False, key="dub_go")

    if dub_btn:
        if not is_ffmpeg_available():
            st.error("FFmpeg and ffprobe are required for video dubbing.")
        elif source_video_path is None or not video_meta:
            st.error("Please upload a valid MP4 or MOV video first.")
        elif not edited_segments:
            st.error("Please provide an English script to divide into segments.")
        elif not dub_languages:
            st.error("Please select at least one target language.")
        else:
            try:
                service = SarvamService()
            except SarvamAPIError as exc:
                st.error(str(exc))
            else:
                session_dir = _get_session_dir()
                sample_rate = 22050
                dub_results: dict[str, dict] = {}
                total_steps = len(dub_languages) * len(edited_segments)
                done_steps = 0
                progress = st.progress(0.0, text="Starting multilingual video dubbing...")

                for lang in dub_languages:
                    lang_code = LANGUAGES[lang]
                    speaker = dub_voices.get(lang) or get_speakers_for_gender(lang_code, dub_voice_type)[0]
                    lang_dir = session_dir / f"dub_{lang_code.replace('-', '_')}"
                    lang_dir.mkdir(parents=True, exist_ok=True)
                    fitted_segments: list[tuple[float, Path]] = []
                    warnings: list[str] = []
                    translated_lines: list[str] = []
                    debug_logs: list[dict] = []

                    for seg in edited_segments:
                        seg_idx = int(seg["segment"])
                        start_s = float(seg["start"])
                        end_s = float(seg["end"])
                        slot_dur = max(end_s - start_s, 0.2)
                        raw_seg_text = seg.get("text")
                        seg_text = normalize_speech_text(raw_seg_text)
                        if not has_speakable_text(seg_text):
                            reason = "Skipped: empty, NaN, punctuation-only, or non-speech marker."
                            warnings.append(f"Segment {seg_idx}: {reason}")
                            debug_logs.append(
                                {
                                    "segment": seg_idx,
                                    "language": lang_code,
                                    "original": str(raw_seg_text),
                                    "translated": "",
                                    "status": "SKIPPED",
                                    "reason": reason,
                                }
                            )
                            done_steps += 1
                            continue

                        progress.progress(
                            min(done_steps / max(total_steps, 1), 0.99),
                            text=(
                                f"[{lang}] {dub_voice_type} ({speaker}) · "
                                f"Segment {seg_idx}/{len(edited_segments)}: translating & synthesizing..."
                            ),
                        )
                        translated = ""
                        try:
                            translated = service.translate_script(
                                text=seg_text,
                                target_language_code=lang_code,
                                source_language_code="en-IN",
                                mode=dub_mode,
                            )
                        except SarvamAPIError:
                            # Retry once with formal mode if initial translation returned invalid/empty text
                            try:
                                translated = service.translate_script(
                                    text=seg_text,
                                    target_language_code=lang_code,
                                    source_language_code="en-IN",
                                    mode="formal",
                                )
                            except SarvamAPIError as retry_exc:
                                reason = f"Translation failed after retry: {retry_exc}"
                                warnings.append(f"Segment {seg_idx}: {reason}")
                                debug_logs.append(
                                    {
                                        "segment": seg_idx,
                                        "language": lang_code,
                                        "original": seg_text,
                                        "translated": translated,
                                        "status": "FAILED",
                                        "reason": reason,
                                    }
                                )
                                done_steps += 1
                                continue

                        translated_clean = normalize_speech_text(translated)
                        if not has_speakable_text(translated_clean):
                            reason = "Skipped TTS: translated text contains no speakable characters."
                            warnings.append(f"Segment {seg_idx}: {reason}")
                            debug_logs.append(
                                {
                                    "segment": seg_idx,
                                    "language": lang_code,
                                    "original": seg_text,
                                    "translated": translated,
                                    "status": "SKIPPED",
                                    "reason": reason,
                                }
                            )
                            done_steps += 1
                            continue

                        try:
                            raw_bytes = service.synthesize_speech(
                                text=translated_clean,
                                language_code=lang_code,
                                speaker=speaker,
                                pace=dub_pace,
                                pitch=dub_pitch,
                                sample_rate=sample_rate,
                            )
                            raw_wav = lang_dir / f"seg_{seg_idx:03d}_raw.wav"
                            fit_wav = lang_dir / f"seg_{seg_idx:03d}_fit.wav"
                            raw_wav.write_bytes(raw_bytes)
                            _, warn = fit_audio_segment(
                                in_wav=raw_wav,
                                out_wav=fit_wav,
                                slot_duration=slot_dur,
                                sample_rate=sample_rate,
                            )
                            if warn:
                                warnings.append(f"Segment {seg_idx}: {warn}")
                            fitted_segments.append((start_s, fit_wav))
                            translated_lines.append(translated_clean)
                            debug_logs.append(
                                {
                                    "segment": seg_idx,
                                    "language": lang_code,
                                    "original": seg_text,
                                    "translated": translated_clean,
                                    "status": "OK",
                                    "reason": warn or "",
                                }
                            )
                        except (SarvamAPIError, RuntimeError, ValueError) as exc:
                            reason = f"TTS/sync failed: {exc}"
                            warnings.append(f"Segment {seg_idx}: {reason}")
                            debug_logs.append(
                                {
                                    "segment": seg_idx,
                                    "language": lang_code,
                                    "original": seg_text,
                                    "translated": translated_clean,
                                    "status": "FAILED",
                                    "reason": reason,
                                }
                            )
                        done_steps += 1

                    if not fitted_segments:
                        st.error(f"{lang}: no valid segments were generated.")
                        with st.expander(f"{lang} Segment Debug Logs"):
                            st.dataframe(debug_logs, use_container_width=True)
                        continue

                    try:
                        dubbed_wav = lang_dir / "dubbed_track.wav"
                        build_dubbed_track(
                            segments=fitted_segments,
                            total_duration=video_meta["duration"],
                            out_wav=dubbed_wav,
                            sample_rate=sample_rate,
                        )
                        out_mp4 = session_dir / f"dubbed_{lang_code.replace('-', '_')}.mp4"
                        mux_dubbed_video(
                            original_video=source_video_path,
                            dubbed_wav=dubbed_wav,
                            out_mp4=out_mp4,
                            total_duration=video_meta["duration"],
                            bg_volume=bg_volume,
                            has_original_audio=video_meta["has_audio"],
                        )
                        dub_results[lang] = {
                            "language_code": lang_code,
                            "speaker": speaker,
                            "translated_script": "\n".join(translated_lines),
                            "audio_bytes": dubbed_wav.read_bytes(),
                            "video_bytes": out_mp4.read_bytes(),
                            "warnings": warnings,
                            "debug_logs": debug_logs,
                        }
                    except Exception as exc:
                        st.error(f"{lang} video export failed: {exc}")

                progress.progress(1.0, text="Dubbing complete.")
                st.session_state["dub_results"] = dub_results
                if dub_results:
                    st.success(f"Exported {len(dub_results)} dubbed video(s).")

    dub_results = st.session_state.get("dub_results", {})
    if dub_results:
        st.divider()
        st.subheader("4. Dubbed Video Outputs")
        for lang, item in dub_results.items():
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f"#### {lang} · `{item['language_code']}` · Speaker: `{item['speaker']}`")
            for w in item["warnings"]:
                st.warning(w)
            with st.expander("Translated script"):
                st.text(item["translated_script"])
            if item.get("debug_logs"):
                with st.expander("Segment Debug Logs"):
                    st.dataframe(item["debug_logs"], use_container_width=True)
            st.caption("Dubbed audio preview")
            st.audio(item["audio_bytes"], format="audio/wav")
            st.caption("Final dubbed video")
            st.video(item["video_bytes"])
            st.download_button(
                f"Download {lang} Dubbed MP4",
                data=item["video_bytes"],
                file_name=f"reelvoice_dubbed_{item['language_code']}.mp4",
                mime="video/mp4",
                key=f"dl_mp4_{item['language_code']}",
            )
            st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 3: EXPORT (Preview -> Download Final Dubbed MP4)
# ---------------------------------------------------------------------------
with tab_export:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Export Dubbed Video")
    st.caption("Preview your dubbed video, check its specs, and download the final MP4.")
    st.markdown("</div>", unsafe_allow_html=True)

    dub_results = st.session_state.get("dub_results", {})
    export_video_bytes: bytes | None = None
    export_video_name = "reelvoice_dubbed.mp4"

    source_col, preview_col = st.columns([1, 1.25], gap="large")
    with source_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("1. Select Final Video")
        source_mode = st.radio(
            "Video source",
            options=["From Dubbing Session", "Upload MP4"],
            horizontal=True,
            key="export_source_mode",
        )
        if source_mode == "From Dubbing Session":
            if dub_results:
                chosen_lang = st.selectbox(
                    "Choose dubbed language",
                    options=list(dub_results.keys()),
                    key="export_chosen_lang",
                )
                chosen = dub_results[chosen_lang]
                export_video_bytes = chosen["video_bytes"]
                export_video_name = f"reelvoice_dubbed_{chosen['language_code']}.mp4"
            else:
                st.caption("No dubbed videos in this session yet. Dub a video in Tab 2 or upload an MP4.")
        else:
            export_upload = st.file_uploader("Upload MP4 video", type=["mp4"], key="export_mp4_upload")
            if export_upload is not None:
                export_video_bytes = export_upload.getvalue()
                export_video_name = export_upload.name

        if export_video_bytes:
            size_mb = len(export_video_bytes) / (1024 * 1024)
            meta = None
            if is_ffmpeg_available():
                session_dir = _get_session_dir()
                tmp_mp4 = session_dir / "export_preview.mp4"
                tmp_mp4.write_bytes(export_video_bytes)
                try:
                    meta = probe_video(tmp_mp4)
                except Exception:
                    meta = None

            m1, m2 = st.columns(2)
            m3, m4 = st.columns(2)
            m1.metric("File Size", f"{size_mb:.2f} MB")
            if meta:
                m2.metric("Duration", f"{meta['duration']:.2f}s")
                m3.metric("Resolution", f"{meta['width']}x{meta['height']}")
                if meta["width"] and meta["height"]:
                    divisor = gcd(meta["width"], meta["height"])
                    ratio = f"{meta['width'] // divisor}:{meta['height'] // divisor}"
                else:
                    ratio = "N/A"
                m4.metric("Aspect Ratio", ratio)
            else:
                m2.metric("Duration", "N/A")
                m3.metric("Resolution", "N/A")
                m4.metric("Aspect Ratio", "N/A")

            st.download_button(
                "Download Final Dubbed MP4",
                data=export_video_bytes,
                file_name=export_video_name,
                mime="video/mp4",
                type="primary",
                use_container_width=True,
                key="export_dl_mp4",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with preview_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("2. Video Preview")
        if export_video_bytes:
            st.video(export_video_bytes)
        else:
            st.caption("Select or upload an MP4 video to preview it here.")
        st.markdown("</div>", unsafe_allow_html=True)

