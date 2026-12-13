"""Shared fixtures, real FFmpeg helpers, and mock ML providers for integration tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from cine_pipeline.providers.asr import (
    BaseASRArbiterProvider,
    BaseASRProvider,
    BaseDiarizationProvider,
)
from cine_pipeline.providers.audio_separator import BaseAudioSeparatorProvider, PassKind
from cine_pipeline.providers.embeddings import BaseFaceProvider, BaseVoiceprintProvider
from cine_pipeline.providers.llm import BaseLLMProvider
from cine_pipeline.providers.registry import ProviderRegistry
from cine_pipeline.providers.tts import BaseAccentizerProvider, BaseTTSProvider
from cine_pipeline.schemas import (
    ASRRepairBlockResponse,
    ChunkTranslationResponse,
    GlossaryBlockUpdateResponse,
    GlossaryEntry,
    LengthCompressionResponse,
    MissingLinesBackfillResponse,
    ModelsProfileConfig,
    SpeakerProfile,
    SpeakerTurn,
    StageProviderConfig,
    TranscriptSegment,
    TranslatedLine,
    TranslatedLinePatch,
)
from cine_pipeline.secrets_store import SecretsStore


def require_ffmpeg_and_ffprobe() -> tuple[str, str]:
    """Return `(ffmpeg_bin, ffprobe_bin)` or raise `RuntimeError` if missing."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        raise RuntimeError(
            "Real ffmpeg and ffprobe are required in PATH for integration tests "
            "(install via `winget install -e --id Gyan.FFmpeg`)."
        )
    return (ffmpeg_bin, ffprobe_bin)


def write_pcm_wav(
    path: Path,
    duration_sec: float = 1.0,
    *,
    freq: float = 440.0,
    sample_rate: int = 24000,
) -> Path:
    """Write a valid 16-bit mono PCM WAV file."""
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    samples = 0.35 * np.sin(2.0 * np.pi * freq * t)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def generate_test_video(output_path: Path, *, duration_sec: float = 5.0) -> Path:
    """Generate a real MP4 video with audio using `ffmpeg`."""
    ffmpeg_bin, _ = require_ffmpeg_and_ffprobe()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x180:rate=24:duration={duration_sec}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration_sec}",
            "-f",
            "lavfi",
            "-i",
            f"anoisesrc=color=pink:amplitude=0.1:sample_rate=48000:duration={duration_sec}",
            "-filter_complex",
            "[1:a]volume=0.4[v1];[2:a]volume=0.2[v2];[v1][v2]amix=inputs=2:duration=shortest[aout]",
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-metadata:s:a:0",
            "language=eng",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return output_path


def probe_mkv_streams(mkv_path: Path) -> dict[str, Any]:
    """Probe an MKV container via real `ffprobe` and return parsed JSON."""
    _, ffprobe_bin = require_ffmpeg_and_ffprobe()
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(mkv_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    return data


@dataclass
class MockPipelineControls:
    """Shared call counters and failure-injection hooks for integration mocks."""

    calls: dict[str, int] = field(default_factory=dict)
    crash_s04_chunk_index: int | None = None
    crash_s05_segment_id: int | None = None
    crash_s03_exception_msg: str | None = None
    asr_lines: list[tuple[float, float, str, str]] = field(
        default_factory=lambda: [
            (0.2, 1.4, "SPEAKER_00", "Hello world from sector one."),
            (1.6, 2.8, "SPEAKER_01", "Copy that, moving to gate."),
            (3.0, 4.4, "SPEAKER_00", "Hold position until dawn."),
        ]
    )
    glossary_source_term: str = "Sector One"
    glossary_target_term: str = "Сектор Один"
    speaker0_name: str = "Alex"
    speaker1_name: str = "Elena"
    ru_translations: dict[int, str] = field(
        default_factory=lambda: {
            0: "Привет мир из первого сектора.",
            1: "Принято, двигаюсь к воротам.",
            2: "Удерживай позицию до рассвета.",
        }
    )
    tts_duration_by_id: dict[int, float] = field(default_factory=dict)

    def inc(self, key: str) -> None:
        self.calls[key] = self.calls.get(key, 0) + 1


class MockAudioSeparator(BaseAudioSeparatorProvider):
    def __init__(
        self,
        config: StageProviderConfig,
        controls: MockPipelineControls,
        pass_tag: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls
        self.pass_tag = pass_tag

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_audio_separator")

    def separate(
        self,
        input_audio: Path,
        output_dir: Path,
        *,
        pass_kind: PassKind,
    ) -> tuple[Path, Path]:
        del input_audio
        self.controls.inc(f"s02_{self.pass_tag}")
        output_dir.mkdir(parents=True, exist_ok=True)
        if pass_kind == "crowd":
            p1 = write_pcm_wav(output_dir / "stem_(no_crowd).wav", duration_sec=4.5, freq=330.0)
            p2 = write_pcm_wav(output_dir / "stem_(crowd).wav", duration_sec=4.5, freq=120.0)
            return (p1, p2)
        if pass_kind == "vocals":
            p1 = write_pcm_wav(output_dir / "stem_(vocals).wav", duration_sec=4.5, freq=440.0)
            p2 = write_pcm_wav(output_dir / "stem_(no_vocals).wav", duration_sec=4.5, freq=220.0)
            return (p1, p2)
        p1 = write_pcm_wav(output_dir / "stem_(noreverb).wav", duration_sec=4.5, freq=440.0)
        p2 = write_pcm_wav(output_dir / "stem_(reverb).wav", duration_sec=4.5, freq=180.0)
        return (p1, p2)


class MockASRPrimary(BaseASRProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_asr_primary")

    def transcribe(self, audio_path: Path, *, language: str = "en") -> list[TranscriptSegment]:
        del audio_path, language
        self.controls.inc("s03_asr_primary")
        if self.controls.crash_s03_exception_msg is not None:
            raise RuntimeError(self.controls.crash_s03_exception_msg)
        return [
            TranscriptSegment(
                id=idx,
                start=start,
                end=end,
                speaker=spk,
                text=txt,
                avg_logprob=-0.2,
                compression_ratio=1.1,
                no_speech_prob=0.05,
            )
            for idx, (start, end, spk, txt) in enumerate(self.controls.asr_lines)
        ]


class MockASRArbiter(BaseASRArbiterProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_asr_arbiter")

    def recognize(self, audio_path: Path) -> str:
        del audio_path
        self.controls.inc("s03_asr_arbiter")
        return "verified speech"


class MockDiarization(BaseDiarizationProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_diarization")

    def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
        del audio_path
        self.controls.inc("s03_diarization")
        return [
            SpeakerTurn(start=start, end=end, speaker=spk)
            for start, end, spk, _txt in self.controls.asr_lines
        ]


class MockLLM(BaseLLMProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls
        self._translate_calls = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_llm")

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[BaseModel],
    ) -> Any:
        del system_prompt
        self.controls.inc("s04_llm")
        if response_schema is ASRRepairBlockResponse:
            return ASRRepairBlockResponse(block_index=0, repairs=[])
        if response_schema is GlossaryBlockUpdateResponse:
            return GlossaryBlockUpdateResponse(
                entries=[
                    GlossaryEntry(
                        source_term=self.controls.glossary_source_term,
                        target_term=self.controls.glossary_target_term,
                    )
                ],
                speakers=[
                    SpeakerProfile(
                        speaker_id="SPEAKER_00",
                        character_name=self.controls.speaker0_name,
                        gender="male",
                        age_group="adult",
                    ),
                    SpeakerProfile(
                        speaker_id="SPEAKER_01",
                        character_name=self.controls.speaker1_name,
                        gender="female",
                        age_group="adult",
                    ),
                ],
            )
        if response_schema is ChunkTranslationResponse:
            req_payload = json.loads(user_prompt)
            chunk_idx = int(req_payload.get("chunk_index", 0))
            if (
                self.controls.crash_s04_chunk_index is not None
                and chunk_idx == self.controls.crash_s04_chunk_index
            ):
                raise RuntimeError(f"simulated_s04_crash_chunk_{chunk_idx}")
            self.controls.inc(f"s04_translate_chunk_{chunk_idx}")
            lines: list[TranslatedLine] = []
            for item in req_payload.get("target_lines", []):
                seg_id = int(item["segment_id"])
                lines.append(
                    TranslatedLine(
                        segment_id=seg_id,
                        start=float(item["start"]),
                        end=float(item["end"]),
                        speaker=str(item["speaker"]),
                        text_ru=self.controls.ru_translations.get(
                            seg_id, f"Реплика {seg_id}."
                        ),
                    )
                )
            return ChunkTranslationResponse(chunk_index=chunk_idx, lines=lines)
        if response_schema is MissingLinesBackfillResponse:
            return MissingLinesBackfillResponse(lines=[])
        if response_schema is LengthCompressionResponse:
            req_payload = json.loads(user_prompt)
            patches = [
                TranslatedLinePatch(
                    segment_id=int(item["segment_id"]),
                    text_ru="Кратко.",
                )
                for item in req_payload.get("lines", [])
            ]
            return LengthCompressionResponse(lines=patches)
        raise AssertionError(f"Unexpected schema requested in MockLLM: {response_schema}")


class MockVoiceprint(BaseVoiceprintProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls
        self._idx = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_voiceprint")

    def extract_voiceprint(self, audio_path: Path) -> npt.NDArray[np.float32]:
        del audio_path
        self.controls.inc("s04c_voiceprint")
        vec = (
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if self._idx % 2 == 0
            else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        self._idx += 1
        return vec


class MockFace(BaseFaceProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_face")

    def extract_face_embeddings(self, image_path: Path) -> list[npt.NDArray[np.float32]]:
        del image_path
        self.controls.inc("s04c_face")
        return [np.array([1.0, 0.0, 0.0], dtype=np.float32)]


class MockAccentizer(BaseAccentizerProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_accentizer")

    def accentize(self, text_ru: str) -> str:
        self.controls.inc("s05_accentize")
        return text_ru


class MockTTS(BaseTTSProvider):
    def __init__(
        self, config: StageProviderConfig, controls: MockPipelineControls, **kwargs: Any
    ) -> None:
        super().__init__(config, **kwargs)
        self.controls = controls
        self._call_idx = 0

    def healthcheck(self) -> tuple[bool, str]:
        return (True, "mock_tts")

    def synthesize(
        self,
        text_ru: str,
        ref_wav_path: Path,
        ref_text: str,
        output_wav_path: Path,
        *,
        speed: float = 1.0,
    ) -> Path:
        del text_ru, ref_wav_path, ref_text, speed
        seg_num = int(output_wav_path.stem.split("_")[1])
        if (
            self.controls.crash_s05_segment_id is not None
            and seg_num == self.controls.crash_s05_segment_id
        ):
            raise RuntimeError(f"simulated_s05_crash_seg_{seg_num}")
        self.controls.inc(f"s05_tts_seg_{seg_num}")
        self.controls.inc("s05_tts_total")
        dur = self.controls.tts_duration_by_id.get(seg_num, 1.0)
        self._call_idx += 1
        return write_pcm_wav(output_wav_path, duration_sec=dur, freq=520.0)


def build_mock_registry(
    profile: ModelsProfileConfig,
    controls: MockPipelineControls,
    *,
    models_dir: Path,
    secrets: SecretsStore | None = None,
) -> ProviderRegistry:
    """Create a `ProviderRegistry` with deterministic mock ML providers."""
    registry = ProviderRegistry(profile, models_dir=models_dir, secrets=secrets)
    registry.register(
        "audio_crowd",
        lambda cfg, mdir, sec: MockAudioSeparator(
            cfg, controls, "crowd", models_dir=mdir, secrets=sec
        ),
    )
    registry.register(
        "audio_vocals",
        lambda cfg, mdir, sec: MockAudioSeparator(
            cfg, controls, "vocals", models_dir=mdir, secrets=sec
        ),
    )
    registry.register(
        "audio_dereverb",
        lambda cfg, mdir, sec: MockAudioSeparator(
            cfg, controls, "dereverb", models_dir=mdir, secrets=sec
        ),
    )
    registry.register(
        "asr_primary",
        lambda cfg, mdir, sec: MockASRPrimary(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "asr_arbiter",
        lambda cfg, mdir, sec: MockASRArbiter(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "diarization",
        lambda cfg, mdir, sec: MockDiarization(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "llm",
        lambda cfg, mdir, sec: MockLLM(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "voiceprint",
        lambda cfg, mdir, sec: MockVoiceprint(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "face_recognition",
        lambda cfg, mdir, sec: MockFace(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "accentizer",
        lambda cfg, mdir, sec: MockAccentizer(cfg, controls, models_dir=mdir, secrets=sec),
    )
    registry.register(
        "tts",
        lambda cfg, mdir, sec: MockTTS(cfg, controls, models_dir=mdir, secrets=sec),
    )
    return registry
