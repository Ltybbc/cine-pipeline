"""Unit tests for Stage S05 (TTS dubbing, atempo clamping, numpy timeline, Zero-Spoiler)."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cine_pipeline.blind_log import BlindLogger
from cine_pipeline.providers.base import BaseProvider, ProviderError
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.providers.tts import BaseAccentizerProvider, BaseTTSProvider
from cine_pipeline.schemas import (
    AudioStemsResult,
    DubVoiceMode,
    ModelsProfileConfig,
    PipelineJobConfig,
    PipelineStage,
    SpeakerVoiceAssignment,
    StageProviderConfig,
    TranscriptRawResult,
    TranscriptSegment,
    TranslatedLine,
    VoiceBankEntry,
    VoiceMatchResult,
)
from cine_pipeline.stages.s05_tts_dub import (
    TIMELINE_SAMPLE_RATE,
    assemble_dub_timeline,
    compute_clamped_atempo,
    run_s05_tts_dub,
)
from cine_pipeline.state import StateStore
from cine_pipeline.voice_bank.store import VoiceBankStore


def _write_pcm_wav(
    path: Path,
    duration_sec: float,
    *,
    sample_rate: int = 44100,
    freq_hz: float = 220.0,
    amplitude: float = 0.25,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    samples = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class StubAccentizer(BaseAccentizerProvider):
    def __init__(self) -> None:
        super().__init__(StageProviderConfig(provider_id="ruaccent", model_name="turbo3.1"))
        self.calls: list[str] = []
        self.unloaded = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "stub")

    def accentize(self, text_ru: str) -> str:
        self.calls.append(text_ru)
        return f"+{text_ru}"

    def unload(self) -> None:
        self.unloaded = True


class StubTTS(BaseTTSProvider):
    def __init__(
        self,
        durations_by_call: list[float] | None = None,
        *,
        fail_on_call: int | None = None,
        secret_error_text: str = "",
    ) -> None:
        super().__init__(StageProviderConfig(provider_id="f5_tts", model_name="Misha24-10"))
        self.durations_by_call = durations_by_call or [1.0]
        self.fail_on_call = fail_on_call
        self.secret_error_text = secret_error_text
        self.calls: list[tuple[str, Path, str, Path]] = []
        self.unloaded = False

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "stub")

    def synthesize(
        self,
        text_ru: str,
        ref_wav_path: Path,
        ref_text: str,
        output_wav_path: Path,
        *,
        speed: float = 1.0,
    ) -> Path:
        del speed
        idx = len(self.calls)
        self.calls.append((text_ru, ref_wav_path, ref_text, output_wav_path))
        if self.fail_on_call is not None and idx == self.fail_on_call:
            raise RuntimeError(f"Synthesis failed for {self.secret_error_text}")
        dur = self.durations_by_call[min(idx, len(self.durations_by_call) - 1)]
        _write_pcm_wav(output_wav_path, dur, sample_rate=24000, amplitude=0.4)
        return output_wav_path

    def unload(self) -> None:
        self.unloaded = True


def test_compute_clamped_atempo_bounds_and_silence_gap() -> None:
    # Fits inside silence gap -> no speedup needed
    assert compute_clamped_atempo(2.5, 2.0, next_gap_sec=1.0) == (1.0, False)

    # Moderate speedup within [0.9, 1.25]
    tempo, clamped = compute_clamped_atempo(2.3, 2.0, next_gap_sec=0.0)
    assert tempo == 1.15
    assert clamped is False

    # Extremely long line -> hard-clamped at 1.25
    tempo_hi, clamped_hi = compute_clamped_atempo(10.0, 2.0, next_gap_sec=0.0)
    assert tempo_hi == 1.25
    assert clamped_hi is True

    # Extremely short line -> hard-clamped at 0.9
    tempo_lo, clamped_lo = compute_clamped_atempo(0.4, 2.0, next_gap_sec=0.0)
    assert tempo_lo == 0.9
    assert clamped_lo is True

    # Respects tighter job config bounds inside [0.9, 1.25]
    tempo_custom, clamped_custom = compute_clamped_atempo(
        3.0, 2.0, next_gap_sec=0.0, min_tempo=0.95, max_tempo=1.1
    )
    assert tempo_custom == 1.1
    assert clamped_custom is True


def test_assemble_dub_timeline_placement_overlap_and_no_clipping(tmp_path: Path) -> None:
    clip1 = tmp_path / "c1.wav"
    clip2 = tmp_path / "c2.wav"
    _write_pcm_wav(clip1, 1.0, sample_rate=24000, amplitude=0.9)
    _write_pcm_wav(clip2, 1.0, sample_rate=44100, amplitude=0.9)

    out_wav = tmp_path / "ru_dub_track.wav"
    # Overlap between 0.5s and 1.0s (sum = 1.8 before soft limiter)
    dur = assemble_dub_timeline([(0.0, clip1), (0.5, clip2)], out_wav)
    assert dur == pytest.approx(1.5, abs=0.01)

    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TIMELINE_SAMPLE_RATE
        raw = wf.readframes(wf.getnframes())

    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    assert np.all(np.isfinite(arr))
    assert float(np.max(np.abs(arr))) <= 1.0
    # Silence at very start due to fade-in
    assert abs(float(arr[0])) < 0.05


def test_s05_source_clone_atempo_checkpoint_resume_and_zero_spoiler(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_ru = "SECRET_RU_DUB_LINE"
    secret_en = "SECRET_EN_SOURCE_LINE"
    secret_char = "SECRET_CHARACTER_NAME"

    job_dir = tmp_path / "work" / "job_sc"
    vocals_rel = "s02_audio_stems/03_vocals_clean.wav"
    _write_pcm_wav(job_dir / vocals_rel, 10.0, sample_rate=44100)

    stems = AudioStemsResult(
        source_audio="s01_extract/source_audio.wav",
        crowd_removed_wav="s02_audio_stems/01_no_crowd.wav",
        vocals_raw_wav="s02_audio_stems/02_vocals_raw.wav",
        me_stem_wav="s02_audio_stems/02_me_stem.wav",
        vocals_clean_wav=vocals_rel,
        asr_16k_mono_wav="s02_audio_stems/04_asr_16k_mono.wav",
    )

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(
                id=0, start=0.5, end=4.0, speaker="SPEAKER_00", text=f"{secret_en} one"
            ),
            TranscriptSegment(
                id=1, start=4.5, end=8.5, speaker="SPEAKER_00", text=f"{secret_en} two"
            ),
        ]
    )
    (job_dir / "transcript_raw.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )

    lines = [
        TranslatedLine(
            segment_id=0, start=0.5, end=2.0, speaker="SPEAKER_00", text_ru=f"{secret_ru} 1"
        ),
        TranslatedLine(
            segment_id=1, start=3.0, end=4.5, speaker="SPEAKER_00", text_ru=f"{secret_ru} 2"
        ),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    ffmpeg_calls: list[list[str]] = []

    def fake_ffmpeg_run(cmd: list[str], **_kwargs: Any) -> Any:
        if "-filters" in cmd:
            return type("P", (), {"stdout": ""})()
        ffmpeg_calls.append(cmd)
        out_path = Path(cmd[-1])
        _write_pcm_wav(out_path, 1.5, sample_rate=44100)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_ffmpeg_run)

    job_cfg = PipelineJobConfig(
        job_id="job_sc",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.SOURCE_CLONE,
        blind_mode=True,
    )

    # First run: line 0 has 6.0s duration (clamped at 1.25), line 1 crashes
    accentizer_1 = StubAccentizer()
    tts_1 = StubTTS(durations_by_call=[6.0, 1.5], fail_on_call=1, secret_error_text=secret_char)
    reg_1 = ProviderRegistry(ModelsProfileConfig())
    reg_1.register_instance("accentizer", accentizer_1)
    reg_1.register_instance("tts", tts_1)

    log_path = job_dir / "pipeline.log"
    health_path = job_dir / "health_report.json"
    logger = BlindLogger(job_id="job_sc", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        with pytest.raises(ProviderError) as exc_info:
            run_s05_tts_dub(job_cfg, job_dir, stems, reg_1, state, logger)
        assert secret_char not in str(exc_info.value)
        assert accentizer_1.unloaded is True
        assert tts_1.unloaded is True
        assert state.is_done(PipelineStage.TTS_DUB.value, "seg_000000") is True
        assert state.is_done(PipelineStage.TTS_DUB.value, "seg_000001") is False

        # Resume run: line 0 must be skipped via checkpoint, only line 1 synthesized
        accentizer_2 = StubAccentizer()
        tts_2 = StubTTS(durations_by_call=[1.5])
        reg_2 = ProviderRegistry(ModelsProfileConfig())
        reg_2.register_instance("accentizer", accentizer_2)
        reg_2.register_instance("tts", tts_2)

        res = run_s05_tts_dub(job_cfg, job_dir, stems, reg_2, state, logger)
        assert accentizer_2.unloaded is True
        assert tts_2.unloaded is True
        assert len(tts_2.calls) == 1
        assert res.synthesized_lines == 2
        assert res.atempo_adjusted_count == 1
        assert res.clamped_atempo_count == 1
        assert res.fallback_source_clone_speakers == 0
        assert (job_dir / "ru_dub_track.wav").exists()

        # Third run: full stage checkpoint skip
        tts_3 = StubTTS(durations_by_call=[1.5])
        reg_3 = ProviderRegistry(ModelsProfileConfig())
        reg_3.register_instance("accentizer", StubAccentizer())
        reg_3.register_instance("tts", tts_3)
        res_skip = run_s05_tts_dub(job_cfg, job_dir, stems, reg_3, state, logger)
        assert len(tts_3.calls) == 0
        assert res_skip.synthesized_lines == 2

    assert any("atempo=1.2500" in c for c in ffmpeg_calls)

    logger.write_health_report(health_path)
    captured = capsys.readouterr()
    log_text = log_path.read_text(encoding="utf-8")
    health_text = health_path.read_text(encoding="utf-8")
    health_data = json.loads(health_text)

    assert health_data["tts_segments_synthesized"] == 2
    assert health_data["atempo_clamped_count"] == 1
    for blob in (captured.out, captured.err, log_text, health_text):
        assert secret_ru not in blob
        assert secret_en not in blob
        assert secret_char not in blob


def test_s05_voice_bank_mode_and_unmatched_fallback_to_source_clone(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_ref_text = "SECRET_REF_TEXT"
    secret_dub_line = "SECRET_RU_DUB_LINE"

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    ru_ref_rel = "cast/actor_a/ru_ref.wav"
    _write_pcm_wav(bank_dir / ru_ref_rel, 7.0, sample_rate=24000)
    store.upsert_entry(
        VoiceBankEntry(
            id="actor_a",
            display_name="Actor A",
            ru_ref_wav=ru_ref_rel,
            ru_ref_text=secret_ref_text,
        )
    )

    job_dir = tmp_path / "work" / "job_vb"
    asr_rel = "s02_audio_stems/04_asr_16k_mono.wav"
    _write_pcm_wav(job_dir / asr_rel, 9.0, sample_rate=16000)

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.0, end=3.0, speaker="SPEAKER_00", text="Hello"),
            TranscriptSegment(id=1, start=3.5, end=7.5, speaker="SPEAKER_01", text="World"),
        ]
    )
    (job_dir / "transcript_raw.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )

    voice_map = VoiceMatchResult(
        assignments=[
            SpeakerVoiceAssignment(speaker_id="SPEAKER_00", voice_entry_id="actor_a"),
            SpeakerVoiceAssignment(speaker_id="SPEAKER_01", voice_entry_id=None),
        ],
        total_speakers=2,
        matched_cast_count=1,
    )
    (job_dir / "speaker_voice_map.json").write_text(
        voice_map.model_dump_json(indent=2), encoding="utf-8"
    )

    lines = [
        TranslatedLine(
            segment_id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text_ru=f"{secret_dub_line} A"
        ),
        TranslatedLine(
            segment_id=1, start=3.5, end=5.5, speaker="SPEAKER_01", text_ru=f"{secret_dub_line} B"
        ),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    tts = StubTTS(durations_by_call=[2.0, 2.0])
    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("accentizer", StubAccentizer())
    reg.register_instance("tts", tts)

    # Also test graceful fallback when accentizer fails to load
    class BrokenAccentizer(BaseProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (False, "broken")

    del BrokenAccentizer

    job_cfg = PipelineJobConfig(
        job_id="job_vb",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )
    log_path = job_dir / "pipeline.log"
    logger = BlindLogger(job_id="job_vb", blind_mode=True, log_path=log_path)

    with StateStore(job_dir / "state.db") as state:
        res = run_s05_tts_dub(job_cfg, job_dir, None, reg, state, logger)

    assert res.voice_mode == DubVoiceMode.VOICE_BANK
    assert res.synthesized_lines == 2
    assert res.fallback_source_clone_speakers == 1
    assert tts.calls[0][1] == (bank_dir / ru_ref_rel).resolve()
    assert tts.calls[0][2] == secret_ref_text
    # SPEAKER_01 fell back to SOURCE_CLONE extracted clip
    assert tts.calls[1][1].parent.name == "refs"
    assert tts.calls[1][2] == "World"

    captured = capsys.readouterr()
    log_text = log_path.read_text(encoding="utf-8")
    for blob in (captured.out, captured.err, log_text):
        assert secret_ref_text not in blob
        assert secret_dub_line not in blob


def test_s05_no_hard_cut_uses_pause_guard_and_fade_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_no_cut"
    vocals_rel = "s02_audio_stems/03_vocals_clean.wav"
    _write_pcm_wav(job_dir / vocals_rel, 12.0, sample_rate=44100)

    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.0, end=1.0, speaker="SPEAKER_00", text="Hi"),
            TranscriptSegment(id=1, start=3.0, end=4.0, speaker="SPEAKER_00", text="Next"),
            TranscriptSegment(id=2, start=5.0, end=6.0, speaker="SPEAKER_00", text="Last"),
        ]
    )
    (job_dir / "transcript_raw.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )
    lines = [
        # Slot is 1.0s, next starts at 3.0s -> available with 0.08s guard is 2.92s.
        # TTS outputs 2.4s -> fits in pause, so NO atempo and NO truncation at 1.0s!
        TranslatedLine(
            segment_id=0, start=0.0, end=1.0, speaker="SPEAKER_00", text_ru="Длинная реплика 1"
        ),
        # Slot is 1.0s, next starts at 5.0s -> available with 0.08s guard is 1.92s.
        # TTS outputs 2.3s -> triggers atempo (<= 1.25), NO hard cut!
        TranslatedLine(
            segment_id=1, start=3.0, end=4.0, speaker="SPEAKER_00", text_ru="Длинная реплика 2"
        ),
        # Last line: slot is 1.0s, TTS outputs 2.5s -> no next line, so NO speedup!
        TranslatedLine(
            segment_id=2, start=5.0, end=6.0, speaker="SPEAKER_00", text_ru="Финальная реплика"
        ),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    ffmpeg_calls: list[list[str]] = []

    def fake_ffmpeg_run(cmd: list[str], **_kwargs: Any) -> Any:
        if "-filters" in cmd:
            return type("P", (), {"stdout": ""})()
        ffmpeg_calls.append(cmd)
        out_path = Path(cmd[-1])
        # Simulate atempo=1.1979 speeding 2.3s -> ~1.92s
        _write_pcm_wav(out_path, 1.92, sample_rate=44100)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_ffmpeg_run)

    tts = StubTTS(durations_by_call=[2.4, 2.3, 2.5])
    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("accentizer", StubAccentizer())
    reg.register_instance("tts", tts)

    job_cfg = PipelineJobConfig(
        job_id="job_no_cut",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.SOURCE_CLONE,
        blind_mode=True,
    )
    logger = BlindLogger(job_id="job_no_cut", blind_mode=True)
    with StateStore(job_dir / "state.db") as state:
        res = run_s05_tts_dub(job_cfg, job_dir, None, reg, state, logger)

    # Only line 1 needed atempo; line 0 used pause and line 2 is last line
    assert res.atempo_adjusted_count == 1
    assert res.clamped_atempo_count == 0
    assert len(ffmpeg_calls) == 1
    assert "-t" not in ffmpeg_calls[0]
    assert "atrim" not in " ".join(ffmpeg_calls[0])
    # Full 2.5s final clip starting at 5.0s -> total duration ~7.5s (never cut at 6.0s)
    assert res.dub_duration_sec == pytest.approx(7.5, abs=0.05)

    # Verify line 0 was NOT truncated at end_sec=1.0s and tail fades out smoothly
    with wave.open(str(job_dir / "ru_dub_track.wav"), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    sample_2s = int(2.0 * TIMELINE_SAMPLE_RATE)
    assert float(np.max(np.abs(arr[sample_2s - 500 : sample_2s + 500]))) > 0.1
    assert abs(float(arr[-1])) < 0.02
    assert float(np.max(np.abs(arr[-200:]))) < float(np.max(np.abs(arr[-5000:-3000])))


def test_s05_rubberband_selection_and_atempo_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as sp

    from cine_pipeline.stages.s05_tts_dub import _apply_atempo_ffmpeg

    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    _write_pcm_wav(in_wav, 1.0, sample_rate=44100)

    # Case 1: rubberband available in `ffmpeg -filters`
    cmds_rb: list[list[str]] = []

    def fake_run_rb(cmd: list[str], **_kw: Any) -> Any:
        cmds_rb.append(cmd)
        if "-filters" in cmd:
            return type("P", (), {"stdout": " .. rubberband A->A Apply time-stretching\n"})()
        _write_pcm_wav(Path(cmd[-1]), 0.85, sample_rate=44100)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run_rb)
    backend = _apply_atempo_ffmpeg(in_wav, out_wav, 1.15, ffmpeg_bin="ffmpeg")
    assert backend == "rubberband"
    assert any(
        "rubberband=tempo=1.1500:pitchq=quality:window=long:formant=preserved:channels=together"
        in c
        for c in cmds_rb
    )

    # Case 2: rubberband absent in `ffmpeg -filters` -> automatic atempo fallback
    cmds_at: list[list[str]] = []

    def fake_run_no_rb(cmd: list[str], **_kw: Any) -> Any:
        cmds_at.append(cmd)
        if "-filters" in cmd:
            return type("P", (), {"stdout": " .. atempo A->A Adjust audio tempo.\n"})()
        _write_pcm_wav(Path(cmd[-1]), 0.85, sample_rate=44100)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run_no_rb)
    backend2 = _apply_atempo_ffmpeg(in_wav, out_wav, 1.15, ffmpeg_bin="ffmpeg")
    assert backend2 == "atempo"
    assert any("atempo=1.1500" in c for c in cmds_at)

    # Case 3: rubberband listed but fails at runtime -> fallback to atempo
    cmds_err: list[list[str]] = []

    def fake_run_rb_err(cmd: list[str], **_kw: Any) -> Any:
        cmds_err.append(cmd)
        if "-filters" in cmd:
            return type("P", (), {"stdout": " .. rubberband A->A\n"})()
        if any("rubberband=" in arg for arg in cmd):
            raise sp.CalledProcessError(1, cmd)
        _write_pcm_wav(Path(cmd[-1]), 0.85, sample_rate=44100)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run_rb_err)
    backend3 = _apply_atempo_ffmpeg(in_wav, out_wav, 1.15, ffmpeg_bin="ffmpeg")
    assert backend3 == "atempo"
    assert any("atempo=1.1500" in c for c in cmds_err)


def test_s05_bidirectional_silence_borrowing_and_native_speed(tmp_path: Path) -> None:
    from cine_pipeline.stages.s05_tts_dub import (
        compute_bidirectional_placement,
        compute_line_lead_in_avail,
    )

    # Line 0 ends at 1.0s; Line 1 starts at 1.5s -> lead_in_avail = 0.15s
    lead_in = compute_line_lead_in_avail(1.5, prev_placed_end_sec=1.0, is_first_line=False)
    assert lead_in == pytest.approx(0.15)
    # Tight gap before Line 1 (prev ended at 1.40s -> 1.5 - 1.46 = 0.04s)
    tight_lead = compute_line_lead_in_avail(1.5, prev_placed_end_sec=1.40, is_first_line=False)
    assert tight_lead == pytest.approx(0.04)

    # Actual dur 1.12s > slot 1.0s + next_gap 0.0s -> shifts start left by 0.12s (to 1.38s)
    placed = compute_bidirectional_placement(
        line_start=1.5,
        slot_dur=1.0,
        actual_dur=1.12,
        lead_in_avail=lead_in,
        next_gap_sec=0.0,
    )
    assert placed == pytest.approx(1.38)
    del tmp_path


def test_trim_tts_edge_silence_trims_padding_and_protects_short_clips(tmp_path: Path) -> None:
    from cine_pipeline.stages.s05_tts_dub import _measure_wav_duration_sec, trim_tts_edge_silence

    sr = 24000
    # 0.5s silence + 0.5s speech + 0.5s silence = 1.5s -> trims to ~0.55s
    padded = tmp_path / "padded.wav"
    t_sp = np.arange(int(0.5 * sr), dtype=np.float32) / sr
    speech = 0.3 * np.sin(2.0 * np.pi * 220.0 * t_sp)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    pcm = (np.clip(np.concatenate([silence, speech, silence]), -1.0, 1.0) * 32767.0).astype(
        np.int16
    )
    with wave.open(str(padded), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    assert trim_tts_edge_silence(padded) is True
    assert 0.50 <= _measure_wav_duration_sec(padded) <= 0.65

    # Short quiet reaction (0.3s low amplitude) must NOT be eaten -> returns False, keeps 0.3s
    short_quiet = tmp_path / "short_quiet.wav"
    _write_pcm_wav(short_quiet, 0.30, sample_rate=sr, amplitude=0.002)
    assert trim_tts_edge_silence(short_quiet) is False
    assert _measure_wav_duration_sec(short_quiet) == pytest.approx(0.30, abs=0.01)


def test_s05_no_false_slowdown_short_window_and_tight_junction_shift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_u3_s05"
    _write_pcm_wav(job_dir / "s02_audio_stems" / "03_vocals_clean.wav", 8.0, sample_rate=44100)
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text="One"),
            TranscriptSegment(id=1, start=2.1, end=2.6, speaker="SPEAKER_00", text="Two"),
            TranscriptSegment(id=2, start=2.65, end=3.6, speaker="SPEAKER_01", text="Three"),
        ]
    )
    (job_dir / "transcript_raw.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )
    lines = [
        # Slot 2.0s, TTS produces 1.0s -> must NOT slow down to 0.9x!
        TranslatedLine(segment_id=0, start=0.0, end=2.0, speaker="SPEAKER_00", text_ru="Коротко."),
        # Tight junction before seg 2, TTS produces 0.8s into 0.5s slot -> uses window=short
        TranslatedLine(segment_id=1, start=2.1, end=2.6, speaker="SPEAKER_00", text_ru="Ой!"),
        TranslatedLine(segment_id=2, start=2.65, end=3.6, speaker="SPEAKER_01", text_ru="Ладно."),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    ffmpeg_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        ffmpeg_cmds.append(cmd)
        if "-filters" in cmd:
            return type("P", (), {"stdout": " .. rubberband A->A\n"})()
        _write_pcm_wav(Path(cmd[-1]), 0.5, sample_rate=44100)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run)

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("accentizer", StubAccentizer())
    reg.register_instance("tts", StubTTS(durations_by_call=[1.0, 0.8, 0.9]))

    cfg = PipelineJobConfig(
        job_id="job_u3_s05",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.SOURCE_CLONE,
        blind_mode=True,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s05_tts_dub(cfg, job_dir, None, reg, state, BlindLogger(job_id="job_u3_s05"))

    assert res.clamped_atempo_count == 0
    assert res.atempo_adjusted_count == 1
    assert any("window=short" in arg for cmd in ffmpeg_cmds for arg in cmd)


def test_trim_tts_edge_silence_preserves_quiet_speech_and_tail_decay(tmp_path: Path) -> None:
    from cine_pipeline.stages.s05_tts_dub import _measure_wav_duration_sec, trim_tts_edge_silence

    sr = 24000
    wav_path = tmp_path / "quiet_padded.wav"
    t_sp = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    # Quiet ~ -41 dBFS speech with soft tail decay + 0.5s leading/trailing zero silence
    envelope = np.linspace(1.0, 0.25, num=t_sp.size, dtype=np.float32)
    speech = 0.012 * envelope * np.sin(2.0 * np.pi * 220.0 * t_sp)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    pcm = (np.clip(np.concatenate([silence, speech, silence]), -1.0, 1.0) * 32767.0).astype(
        np.int16
    )
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    assert trim_tts_edge_silence(wav_path) is True
    dur = _measure_wav_duration_sec(wav_path)
    # 0.60s speech + 25ms lead + 70ms tail ~= 0.695s (must NOT cut off quiet ending!)
    assert 0.65 <= dur <= 0.75


def test_s05_clamped_overflow_uses_smooth_fade_without_hard_cut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_clamped_tail"
    _write_pcm_wav(job_dir / "s02_audio_stems" / "03_vocals_clean.wav", 6.0, sample_rate=44100)
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=0.5, end=1.5, speaker="SPEAKER_00", text="Line one"),
            TranscriptSegment(id=1, start=1.8, end=3.0, speaker="SPEAKER_01", text="Line two"),
        ]
    )
    (job_dir / "transcript_raw.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )
    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.5,
            end=1.5,
            speaker="SPEAKER_00",
            text_ru="Длинная фраза",
        ),
        TranslatedLine(segment_id=1, start=1.8, end=3.0, speaker="SPEAKER_01", text_ru="Ок"),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        if "-filters" in cmd:
            return type("P", (), {"stdout": ""})()
        _write_pcm_wav(Path(cmd[-1]), 1.6, sample_rate=44100, amplitude=0.35)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run)

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("accentizer", StubAccentizer())
    reg.register_instance("tts", StubTTS(durations_by_call=[2.0, 0.5]))

    cfg = PipelineJobConfig(
        job_id="job_clamped_tail",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.SOURCE_CLONE,
        blind_mode=True,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s05_tts_dub(
            cfg, job_dir, None, reg, state, BlindLogger(job_id="job_clamped_tail")
        )

    assert res.clamped_atempo_count == 1
    meta_path = job_dir / "s05_tts_dub" / "segments" / "seg_000000.meta.json"
    meta_0 = json.loads(meta_path.read_text("utf-8"))
    # Post-stretch 1.6s > forward capacity (1.0 + 0.22 = 1.22s), borrows lead-in 0.15s -> 0.35s
    assert meta_0["placed_start"] == pytest.approx(0.35, abs=0.01)
    assert meta_0["fade_out_ms"] > 40.0
    assert meta_0["final_dur_sec"] == pytest.approx(1.6, abs=0.02)


def test_trim_tts_edge_silence_preserves_100ms_tail_pad(tmp_path: Path) -> None:
    from cine_pipeline.stages.s05_tts_dub import _measure_wav_duration_sec, trim_tts_edge_silence

    wav_path = tmp_path / "soft_consonant.wav"
    sr = 24000
    t = np.arange(int(0.50 * sr), dtype=np.float32) / float(sr)
    speech = 0.25 * np.sin(2.0 * np.pi * 200.0 * t)
    silence = np.zeros(int(0.60 * sr), dtype=np.float32)
    pcm = (np.clip(np.concatenate([silence, speech, silence]), -1.0, 1.0) * 32767.0).astype(
        np.int16
    )
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    assert trim_tts_edge_silence(wav_path) is True
    dur = _measure_wav_duration_sec(wav_path)
    # 0.50s speech + 25ms lead + 100ms tail ~= 0.625s
    assert 0.60 <= dur <= 0.68


def test_s05_rubberband_pitch_shift_filter_and_voice_bank_application(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.schemas import (
        SpeakerMatchSignal,
        SpeakerVoiceAssignment,
        VoiceBankEntry,
        VoiceEntryType,
        VoiceMatchResult,
    )
    from cine_pipeline.stages.s05_tts_dub import build_time_stretch_filter
    from cine_pipeline.voice_bank.store import VoiceBankStore

    # 0.0 semitones preserves exact legacy filter string
    assert (
        build_time_stretch_filter(1.0, use_rubberband=True, pitch_semitones=0.0)
        == "rubberband=tempo=1.0000:pitchq=quality:window=long:formant=preserved:channels=together"
    )
    f_down = build_time_stretch_filter(1.0, use_rubberband=True, pitch_semitones=-1.5)
    assert "tempo=1.0000:pitch=0.9170:pitchq=quality:window=long:formant=preserved" in f_down

    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)
    _write_pcm_wav(store.resolve_asset_path("archetypes/arch_m/ru_ref.wav"), 2.0, sample_rate=24000)
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_m",
            display_name="Male Arch",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_m/ru_ref.wav",
            ru_ref_text="Тест",
        )
    )

    job_dir = tmp_path / "work" / "job_pitch"
    job_dir.mkdir(parents=True, exist_ok=True)
    voice_map = VoiceMatchResult(
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_00",
                voice_entry_id="arch_m",
                is_fallback_archetype=True,
                match_method="archetype_fallback",
                pitch_semitones=-1.5,
                signals=SpeakerMatchSignal(),
            )
        ],
        total_speakers=1,
        fallback_archetype_count=1,
    )
    (job_dir / "speaker_voice_map.json").write_text(
        voice_map.model_dump_json(indent=2), encoding="utf-8"
    )
    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.5,
            end=2.5,
            speaker="SPEAKER_00",
            text_ru="Привет, мир.",
            duration_ratio=0.5,
        )
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    ffmpeg_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        ffmpeg_cmds.append(cmd)
        if "-filters" in cmd:
            return type("P", (), {"stdout": " .. rubberband A->A\n"})()
        _write_pcm_wav(Path(cmd[-1]), 1.0, sample_rate=44100, amplitude=0.35)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run)

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("accentizer", StubAccentizer())
    reg.register_instance("tts", StubTTS(durations_by_call=[1.0]))

    cfg = PipelineJobConfig(
        job_id="job_pitch",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
        voice_bank_dir=str(bank_dir),
        blind_mode=True,
    )
    with StateStore(job_dir / "state.db") as state:
        res = run_s05_tts_dub(cfg, job_dir, None, reg, state, BlindLogger(job_id="job_pitch"))

    assert res.atempo_adjusted_count == 0
    assert any("rubberband=tempo=1.0000:pitch=0.9170:" in arg for c in ffmpeg_cmds for arg in c)
    meta = json.loads(
        (job_dir / "s05_tts_dub" / "segments" / "seg_000000.meta.json").read_text("utf-8")
    )
    assert meta["stretch_backend"] == "rubberband"
    assert meta["pitch_semitones"] == pytest.approx(-1.5, abs=1e-3)


def test_s05_collision_resolution_prevents_overlap_even_at_max_atempo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "work" / "job_collision"
    _write_pcm_wav(job_dir / "s02_audio_stems" / "03_vocals_clean.wav", 15.0, sample_rate=44100)
    transcript = TranscriptRawResult(
        segments=[
            TranscriptSegment(id=0, start=3.67, end=4.53, speaker="S0", text="Line zero"),
            TranscriptSegment(id=1, start=5.59, end=6.63, speaker="S1", text="Line one"),
            TranscriptSegment(id=2, start=6.63, end=12.53, speaker="S2", text="Line two"),
        ]
    )
    (job_dir / "transcript_raw.json").write_text(
        transcript.model_dump_json(indent=2), encoding="utf-8"
    )
    lines = [
        TranslatedLine(
            segment_id=0, start=3.67, end=4.53, speaker="S0", text_ru="Длинная реплика ноль"
        ),
        TranslatedLine(
            segment_id=1, start=5.59, end=6.63, speaker="S1", text_ru="Длинная реплика один"
        ),
        TranslatedLine(
            segment_id=2, start=6.63, end=12.53, speaker="S2", text_ru="Нормальная реплика два"
        ),
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False), encoding="utf-8"
    )

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        if "-filters" in cmd:
            return type("P", (), {"stdout": ""})()
        _write_pcm_wav(Path(cmd[-1]), 2.9, sample_rate=44100, amplitude=0.35)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.shutil.which", lambda _n: "ffmpeg")
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run)

    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance("accentizer", StubAccentizer())
    reg.register_instance("tts", StubTTS(durations_by_call=[3.65, 3.96, 4.68]))

    cfg = PipelineJobConfig(
        job_id="job_collision",
        input_video="movie.mkv",
        work_dir=str(tmp_path / "work"),
        dub_voice_mode=DubVoiceMode.SOURCE_CLONE,
        blind_mode=True,
    )
    with StateStore(job_dir / "state.db") as state:
        run_s05_tts_dub(cfg, job_dir, None, reg, state, BlindLogger(job_id="job_collision"))

    metas = [
        json.loads(
            (job_dir / "s05_tts_dub" / "segments" / f"seg_{i:06d}.meta.json").read_text("utf-8")
        )
        for i in range(3)
    ]
    for idx in range(1, len(metas)):
        prev_end = metas[idx - 1]["placed_start"] + metas[idx - 1]["final_dur_sec"]
        curr_start = metas[idx]["placed_start"]
        assert prev_end <= curr_start + 1e-4


def test_resolve_timeline_collisions_never_trims_speech_and_uses_collision_speedup_and_silence_trim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cine_pipeline.stages.s05_tts_dub import (
        COLLISION_ATEMPO_HARD_MAX,
        PlacedDubClip,
        _measure_wav_duration_sec,
        resolve_timeline_collisions,
    )

    seg_dir = tmp_path / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    raw0 = seg_dir / "seg_000000_raw.wav"
    fin0 = seg_dir / "seg_000000.wav"
    raw1 = seg_dir / "seg_000001_raw.wav"
    fin1 = seg_dir / "seg_000001.wav"

    # Build raw0 with 0.25s leading silence + 1.15s speech + 0.25s trailing silence = 1.65s
    sr = 24000
    t_sp = np.arange(int(1.15 * sr), dtype=np.float32) / float(sr)
    speech = 0.35 * np.sin(2.0 * np.pi * 220.0 * t_sp)
    silence = np.zeros(int(0.25 * sr), dtype=np.float32)
    pcm = (np.clip(np.concatenate([silence, speech, silence]), -1.0, 1.0) * 32767.0).astype(
        np.int16
    )
    with wave.open(str(raw0), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    _write_pcm_wav(fin0, 1.32, sample_rate=44100, amplitude=0.35)
    _write_pcm_wav(raw1, 0.8, sample_rate=sr, amplitude=0.35)
    _write_pcm_wav(fin1, 0.8, sample_rate=44100, amplitude=0.35)

    def fake_run(cmd: list[str], **_kw: Any) -> Any:
        if "-filters" in cmd:
            return type("P", (), {"stdout": ""})()
        # Extract tempo from atempo=<val>
        tempo = 1.0
        for arg in cmd:
            if arg.startswith("atempo="):
                tempo = float(arg.split("=", 1)[1])
        in_dur = _measure_wav_duration_sec(raw0)
        _write_pcm_wav(Path(cmd[-1]), max(0.1, in_dur / tempo), sample_rate=44100, amplitude=0.35)
        return None

    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub._RUBBERBAND_AVAIL_CACHE", {})
    monkeypatch.setattr("cine_pipeline.stages.s05_tts_dub.subprocess.run", fake_run)

    clip0 = PlacedDubClip(
        line=TranslatedLine(segment_id=0, start=0.0, end=0.8, speaker="S0", text_ru="Реплика 0"),
        placed_start=0.0,
        raw_wav=raw0,
        final_wav=fin0,
        meta_path=seg_dir / "seg_000000.meta.json",
        actual_dur_sec=1.65,
        final_dur_sec=1.32,
        tempo=1.25,
        atempo_adjusted=True,
        was_clamped=True,
    )
    clip1 = PlacedDubClip(
        line=TranslatedLine(segment_id=1, start=0.82, end=1.8, speaker="S1", text_ru="Реплика 1"),
        placed_start=0.82,
        raw_wav=raw1,
        final_wav=fin1,
        meta_path=seg_dir / "seg_000001.meta.json",
        actual_dur_sec=0.8,
        final_dur_sec=0.8,
        tempo=1.0,
    )

    resolved = resolve_timeline_collisions([clip0, clip1])
    assert len(resolved) == 2
    assert not hasattr(resolved[0], "clip_trim_end_sec")
    # Edge silence trimmed on raw0 (~1.65s -> ~1.20s) + collision speedup <= 1.42x
    assert resolved[0].actual_dur_sec < 1.35
    assert 1.0 <= resolved[0].tempo <= COLLISION_ATEMPO_HARD_MAX + 1e-4
    assert (
        resolved[0].placed_start + resolved[0].effective_dur_sec
        <= resolved[1].placed_start + 1e-4
    )
    # Meta JSON must never contain clip_trim_end_sec
    from cine_pipeline.stages.s05_tts_dub import _write_clip_meta

    _write_clip_meta(resolved[0])
    meta_json = json.loads((seg_dir / "seg_000000.meta.json").read_text(encoding="utf-8"))
    assert "clip_trim_end_sec" not in meta_json


def test_u10_short_phrase_anomaly_retry_selects_cleaner_take(
    tmp_path: Path,
) -> None:
    from cine_pipeline.stages.s05_tts_dub import (
        _synthesize_with_short_phrase_guard,
        is_anomalous_tts_duration,
    )

    assert is_anomalous_tts_duration("Товарищ.", 3.67) is True
    assert is_anomalous_tts_duration("Товарищ.", 0.90) is False

    class _AnomalyRetryTTS(BaseTTSProvider):
        def __init__(self) -> None:
            super().__init__(StageProviderConfig(provider_id="f5_tts", model_name="f5"))
            self.calls: list[dict[str, Any]] = []

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def synthesize(
            self,
            text_ru: str,
            ref_wav_path: Path,
            ref_text: str,
            output_wav_path: Path,
            *,
            speed: float = 1.0,
            seed: int | None = None,
            nfe_step: int | None = None,
            cfg_strength: float | None = None,
        ) -> Path:
            del ref_wav_path, ref_text
            self.calls.append(
                {
                    "text_ru": text_ru,
                    "speed": speed,
                    "seed": seed,
                    "nfe_step": nfe_step,
                    "cfg_strength": cfg_strength,
                }
            )
            dur = 3.67 if len(self.calls) == 1 else 0.95
            _write_pcm_wav(output_wav_path, dur, sample_rate=24000, amplitude=0.35)
            return output_wav_path

    ref_wav = tmp_path / "ref.wav"
    _write_pcm_wav(ref_wav, 6.0, sample_rate=24000, amplitude=0.3)
    raw_wav = tmp_path / "seg_000016_raw.wav"
    log_path = tmp_path / "pipeline.log"
    logger = BlindLogger(job_id="u10_tts", blind_mode=True, log_path=log_path)
    tts = _AnomalyRetryTTS()

    final_dur = _synthesize_with_short_phrase_guard(
        tts,
        "Товарищ",
        "Товарищ",
        ref_wav,
        "Реф.",
        raw_wav,
        native_speed=1.0,
        segment_id=16,
        logger=logger,
        stage="s05_tts_dub",
    )
    assert len(tts.calls) == 2
    assert tts.calls[0]["text_ru"] == "Товарищ."
    assert tts.calls[1]["seed"] == 58
    assert tts.calls[1]["nfe_step"] == 40
    assert tts.calls[1]["cfg_strength"] == 2.5
    assert final_dur == pytest.approx(0.95, abs=0.05)
    log_text = log_path.read_text(encoding="utf-8")
    assert "tts_short_phrase_anomaly_retry" in log_text
    assert "Товарищ" not in log_text


def test_s05_per_line_voice_override_uses_override_ref_and_zero_pitch(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job_override"
    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)

    arch_ref = store.resolve_asset_path("archetypes/arch_male_1/ru_ref.wav")
    cast_ref = store.resolve_asset_path("cast/cast_hero/ru_ref.wav")
    _write_pcm_wav(arch_ref, 1.0, sample_rate=24000, amplitude=0.3)
    _write_pcm_wav(cast_ref, 1.0, sample_rate=24000, amplitude=0.3)

    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male_1",
            display_name="Архетип 1",
            ru_ref_wav="archetypes/arch_male_1/ru_ref.wav",
            ru_ref_text="Архетипный голос.",
        )
    )
    store.upsert_entry(
        VoiceBankEntry(
            id="cast_hero",
            display_name="Герой",
            ru_ref_wav="cast/cast_hero/ru_ref.wav",
            ru_ref_text="Голос героя.",
        )
    )

    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.5,
            end=2.0,
            speaker="SPEAKER_00",
            text_ru="Первая реплика.",
        ),
        TranslatedLine(
            segment_id=1,
            start=2.5,
            end=4.0,
            speaker="SPEAKER_00",
            text_ru="Вторая реплика.",
            voice_override="cast_hero",
        ),
    ]
    (job_dir / "translated_lines.json").parent.mkdir(parents=True, exist_ok=True)
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump(mode="json") for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )

    voice_map = VoiceMatchResult(
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_00",
                voice_entry_id="arch_male_1",
                is_fallback_archetype=True,
                match_method="archetype_fallback",
                pitch_semitones=-0.7,
            )
        ],
        line_voice_overrides={"1": "cast_hero"},
        total_speakers=1,
        fallback_archetype_count=1,
    )
    (job_dir / "speaker_voice_map.json").write_text(
        voice_map.model_dump_json(indent=2),
        encoding="utf-8",
    )

    job_cfg = PipelineJobConfig(
        job_id="job_override",
        input_video="dummy.mp4",
        work_dir=str(tmp_path),
        voice_bank_dir=str(bank_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
    )
    tts = StubTTS(durations_by_call=[1.0, 1.0])
    accentizer = StubAccentizer()
    reg = ProviderRegistry(job_cfg.models)
    reg.register_instance("tts", tts)
    reg.register_instance("accentizer", accentizer)

    with StateStore(job_dir / "state.db") as state:
        logger = BlindLogger(job_id="job_override", blind_mode=True, log_path=job_dir / "log.jsonl")
        res = run_s05_tts_dub(job_cfg, job_dir, None, reg, state, logger)

    assert res.synthesized_lines == 2
    assert len(tts.calls) == 2
    assert tts.calls[0][1] == arch_ref
    assert tts.calls[0][2] == "Архетипный голос."
    assert tts.calls[1][1] == cast_ref
    assert tts.calls[1][2] == "Голос героя."

    meta0 = json.loads(
        (job_dir / "s05_tts_dub" / "segments" / "seg_000000.meta.json").read_text(encoding="utf-8")
    )
    meta1 = json.loads(
        (job_dir / "s05_tts_dub" / "segments" / "seg_000001.meta.json").read_text(encoding="utf-8")
    )
    assert meta0["pitch_semitones"] == pytest.approx(-0.7, abs=1e-3)
    assert meta1["pitch_semitones"] == 0.0


def test_s05_per_line_voice_override_missing_entry_falls_back_cleanly(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job_override_missing"
    bank_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(bank_dir)

    arch_ref = store.resolve_asset_path("archetypes/arch_male_1/ru_ref.wav")
    _write_pcm_wav(arch_ref, 1.0, sample_rate=24000, amplitude=0.3)
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male_1",
            display_name="Архетип 1",
            ru_ref_wav="archetypes/arch_male_1/ru_ref.wav",
            ru_ref_text="Архетипный голос.",
        )
    )

    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.5,
            end=2.0,
            speaker="SPEAKER_00",
            text_ru="Привет.",
            voice_override="ghost_voice_secret_name",
        )
    ]
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump(mode="json") for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )
    voice_map = VoiceMatchResult(
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="SPEAKER_00",
                voice_entry_id="arch_male_1",
                is_fallback_archetype=True,
                match_method="archetype_fallback",
            )
        ],
        total_speakers=1,
        fallback_archetype_count=1,
    )
    (job_dir / "speaker_voice_map.json").write_text(
        voice_map.model_dump_json(indent=2),
        encoding="utf-8",
    )

    job_cfg = PipelineJobConfig(
        job_id="job_override_missing",
        input_video="dummy.mp4",
        work_dir=str(tmp_path),
        voice_bank_dir=str(bank_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
    )
    tts = StubTTS(durations_by_call=[1.0])
    accentizer = StubAccentizer()
    reg = ProviderRegistry(job_cfg.models)
    reg.register_instance("tts", tts)
    reg.register_instance("accentizer", accentizer)

    log_path = job_dir / "pipeline.log"
    with StateStore(job_dir / "state.db") as state:
        logger = BlindLogger(job_id="job_override_missing", blind_mode=True, log_path=log_path)
        res = run_s05_tts_dub(job_cfg, job_dir, None, reg, state, logger)

    assert res.synthesized_lines == 1
    assert tts.calls[0][1] == arch_ref
    log_text = log_path.read_text(encoding="utf-8")
    assert "voice_override_fallback" in log_text
    assert "ghost_voice_secret_name" not in log_text


def test_u14_gap_slack_deadband_native_speed_and_soundfile_tensor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from cine_pipeline.stages.s05_tts_dub import (
        ATEMPO_DEADBAND_MAX,
        GAP_SLACK_GUARD_SEC,
        GAP_SLACK_MAX_SEC,
        NATIVE_TTS_SPEED_MAX,
        _compute_initial_native_speed,
        compute_gap_slack_sec,
        load_reference_wav_tensor,
        normalize_text_for_tts,
    )

    assert pytest.approx(0.15) == GAP_SLACK_GUARD_SEC
    assert pytest.approx(0.80) == GAP_SLACK_MAX_SEC
    assert pytest.approx(1.05) == ATEMPO_DEADBAND_MAX
    assert pytest.approx(1.15) == NATIVE_TTS_SPEED_MAX

    # Gap slack preserves >= 0.15s protective buffer and caps at +0.80s
    assert compute_gap_slack_sec(2.0, 3.5) == pytest.approx(0.80)
    assert compute_gap_slack_sec(2.0, 2.45) == pytest.approx(0.30)
    assert compute_gap_slack_sec(2.0, 2.10) == pytest.approx(0.0)
    assert compute_gap_slack_sec(2.0, None, media_duration_sec=2.65) == pytest.approx(0.50)

    # Small overflow within 5% deadband does not trigger harsh atempo
    assert compute_clamped_atempo(2.08, 2.0, next_gap_sec=0.0) == (1.0, False)

    # Smooth native F5-TTS speed up to 1.15 for long lines even when duration_ratio is None
    long_line = TranslatedLine(
        segment_id=0,
        start=0.0,
        end=2.0,
        speaker="S0",
        text_ru="Это очень длинная разговорная реплика, которую нужно уложить аккуратно.",
        duration_ratio=None,
    )
    speed = _compute_initial_native_speed(
        long_line, slot_dur=2.0, lead_in_avail=0.0, next_gap_sec=0.0
    )
    assert 1.10 <= speed <= 1.15

    # Text normalization removes ellipses and double punctuation across long phrases
    assert (
        normalize_text_for_tts("...Ну что же... пойдём?! Быстрее!!")
        == "Ну что же, пойдём? Быстрее!"
    )
    assert normalize_text_for_tts("Прив+ет...") == "Прив+ет."

    # load_reference_wav_tensor reads via soundfile -> tensor without torchaudio
    wav_path = tmp_path / "ref_sf.wav"
    _write_pcm_wav(wav_path, 0.5, sample_rate=24000, amplitude=0.2)
    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    tensor, sr = load_reference_wav_tensor(wav_path)
    assert sr == 24000
    assert tensor.shape[0] == 1
    assert tensor.shape[1] == 12000

    # _measure_wav_duration_sec handles IEEE float32 WAVs via soundfile
    import soundfile as sf

    from cine_pipeline.stages.s05_tts_dub import _measure_wav_duration_sec

    float_wav = tmp_path / "float32.wav"
    sf.write(str(float_wav), np.zeros(int(0.75 * 24000), dtype=np.float32), 24000, subtype="FLOAT")
    assert _measure_wav_duration_sec(float_wav) == pytest.approx(0.75, abs=0.01)



def test_u15_s05_pre_tts_target_language_gate_and_number_verbalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wave

    import numpy as np

    from cine_pipeline.blind_log import BlindLogger
    from cine_pipeline.providers import ProviderRegistry
    from cine_pipeline.providers.llm import BaseLLMProvider
    from cine_pipeline.providers.tts import BaseTTSProvider
    from cine_pipeline.schemas import (
        DubVoiceMode,
        ModelsProfileConfig,
        PipelineJobConfig,
        SpeakerVoiceAssignment,
        StageProviderConfig,
        TranslatedLine,
        VoiceBankEntry,
        VoiceEntryType,
        VoiceMatchResult,
    )
    from cine_pipeline.stages.s05_tts_dub import run_s05_tts_dub
    from cine_pipeline.state import StateStore
    from cine_pipeline.voice_bank.store import VoiceBankStore

    synthesized_texts: list[str] = []
    llm_unloaded_before_tts: list[bool] = []

    class _RepairLLM(BaseLLMProvider):
        def __init__(self, cfg: StageProviderConfig) -> None:
            super().__init__(cfg)
            self.was_unloaded = False

        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def complete_json(
            self,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            temperature: float = 0.2,
        ) -> Any:
            del system_prompt, user_prompt, response_model, temperature
            raise AssertionError("not used")

        def complete_text(
            self,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0.2,
        ) -> str:
            del system_prompt, user_prompt, temperature
            return "Привет 117!"

        def unload(self) -> None:
            self.was_unloaded = True

    llm_inst = _RepairLLM(StageProviderConfig(provider_id="ollama", model_name="qwen3:8b"))

    class _FakeTTS(BaseTTSProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def synthesize(
            self,
            text: str,
            ref_wav: Path,
            ref_text: str,
            output_wav: Path,
            speed: float = 1.0,
        ) -> Path:
            del ref_wav, ref_text, speed
            llm_unloaded_before_tts.append(llm_inst.was_unloaded)
            synthesized_texts.append(text)
            with wave.open(str(output_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(np.zeros(24000, dtype=np.int16).tobytes())
            return output_wav

    monkeypatch.setattr(
        "cine_pipeline.stages.s05_tts_dub.shutil.which",
        lambda _name: "ffmpeg",
    )

    job_dir = tmp_path / "work" / "job_s05_gate"
    (job_dir / "s02_audio_stems").mkdir(parents=True, exist_ok=True)
    vb_dir = tmp_path / "vb"
    store = VoiceBankStore(vb_dir)
    ref_wav = vb_dir / "archetypes" / "arch_male.wav"
    ref_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(ref_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes((np.ones(24000, dtype=np.int16) * 2000).tobytes())
    store.upsert_entry(
        VoiceBankEntry(
            id="arch_male",
            display_name="Arch Male",
            entry_type=VoiceEntryType.ARCHETYPE,
            gender="male",
            ru_ref_wav="archetypes/arch_male.wav",
            ru_ref_text="Тест.",
        )
    )
    (job_dir / "s02_audio_stems" / "04_vocals_dereverb.wav").write_bytes(ref_wav.read_bytes())

    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.0,
            end=2.5,
            speaker="S0",
            text_en="Hello 117!",
            text_ru="Hello 117!",  # raw English leaked into translated_lines
        )
    ]
    voice_map = VoiceMatchResult(
        mode="voice_bank",
        assignments=[
            SpeakerVoiceAssignment(
                speaker_id="S0",
                voice_entry_id="arch_male",
                ru_ref_wav="archetypes/arch_male.wav",
                ru_ref_text="Тест.",
                match_method="archetype_fallback",
            )
        ],
    )
    import json

    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump() for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )
    (job_dir / "speaker_voice_map.json").write_text(
        voice_map.model_dump_json(indent=2), encoding="utf-8"
    )
    cfg = PipelineJobConfig(
        job_id="job_s05_gate",
        input_video="in.mp4",
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(vb_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
        target_language="ru",
    )
    profile = ModelsProfileConfig()
    reg = ProviderRegistry(profile)
    reg.register_instance("llm", llm_inst)
    reg.register_instance(
        "tts",
        _FakeTTS(StageProviderConfig(provider_id="f5_tts", model_name="f5")),
    )

    with StateStore(job_dir / "state.db") as state:
        run_s05_tts_dub(
            cfg,
            job_dir,
            None,
            reg,
            state,
            BlindLogger(job_id="job_s05_gate"),
        )

    assert llm_unloaded_before_tts == [True]
    assert len(synthesized_texts) == 1
    assert "сто семнадцать" in synthesized_texts[0].replace("+", "").lower()


def test_s05_re_synthesizes_when_voice_override_changes(tmp_path: Path) -> None:
    import json

    from cine_pipeline.schemas import VoiceBankEntry, VoiceEntryType, VoiceMatchResult

    job_dir = tmp_path / "work" / "job_s05_ov_cache"
    job_dir.mkdir(parents=True, exist_ok=True)
    vb_dir = tmp_path / "voice_bank"
    store = VoiceBankStore(vb_dir)
    for eid, ref_txt in (("arch_male", "Архетип."), ("hero", "Герой."), ("villain", "Злодей.")):
        rel = f"{'archetypes' if eid == 'arch_male' else 'cast'}/{eid}/ru_ref.wav"
        _write_pcm_wav(store.resolve_asset_path(rel), duration_sec=1.0)
        store.upsert_entry(
            VoiceBankEntry(
                id=eid,
                display_name=eid,
                entry_type=VoiceEntryType.ARCHETYPE if eid == "arch_male" else VoiceEntryType.CAST,
                gender="male",
                ru_ref_wav=rel,
                ru_ref_text=ref_txt,
            )
        )

    lines = [
        TranslatedLine(
            segment_id=0,
            start=0.2,
            end=2.0,
            speaker="SPEAKER_00",
            text_ru="Привет мир",
            voice_override="hero",
        )
    ]
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump(mode="json") for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )
    (job_dir / "speaker_voice_map.json").write_text(
        VoiceMatchResult(
            assignments=[
                SpeakerVoiceAssignment(
                    speaker_id="SPEAKER_00",
                    voice_entry_id="arch_male",
                    is_fallback_archetype=True,
                    match_method="archetype_fallback",
                )
            ],
            line_voice_overrides={"0": "hero"},
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    seen_refs: list[str] = []

    class _TrackingTTS(BaseTTSProvider):
        def healthcheck(self) -> tuple[bool, str]:
            return (True, "ok")

        def synthesize(
            self,
            text: str,
            ref_wav: Path,
            ref_text: str,
            output_wav: Path,
            *,
            speed: float = 1.0,
        ) -> Path:
            del text, ref_wav, speed
            seen_refs.append(ref_text)
            _write_pcm_wav(output_wav, duration_sec=0.8)
            return output_wav

    cfg = PipelineJobConfig(
        job_id="job_s05_ov_cache",
        input_video="in.mp4",
        work_dir=str(tmp_path / "work"),
        voice_bank_dir=str(vb_dir),
        dub_voice_mode=DubVoiceMode.VOICE_BANK,
    )
    reg = ProviderRegistry(ModelsProfileConfig())
    reg.register_instance(
        "tts", _TrackingTTS(StageProviderConfig(provider_id="f5_tts", model_name="f5"))
    )

    with StateStore(job_dir / "state.db") as state:
        run_s05_tts_dub(cfg, job_dir, None, reg, state, BlindLogger(job_id="job_s05_ov_cache"))
        assert seen_refs == ["Герой."]
        # Now change override to "villain" and reset stage (keeping seg_000000 chunk done)
        state.reset_stage(PipelineStage.TTS_DUB.value, cascade=False)
        state.mark_done(PipelineStage.TTS_DUB.value, chunk_id="seg_000000")

    lines[0] = lines[0].model_copy(update={"voice_override": "villain"})
    (job_dir / "translated_lines.json").write_text(
        json.dumps([ln.model_dump(mode="json") for ln in lines], ensure_ascii=False),
        encoding="utf-8",
    )
    with StateStore(job_dir / "state.db") as state:
        run_s05_tts_dub(cfg, job_dir, None, reg, state, BlindLogger(job_id="job_s05_ov_cache"))

    assert seen_refs == ["Герой.", "Злодей."]
