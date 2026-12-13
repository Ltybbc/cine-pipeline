"""Pipeline execution stages for cine-pipeline."""

from cine_pipeline.stages.s01_extract import run_s01_extract
from cine_pipeline.stages.s02_audio_stems import run_s02_audio_stems
from cine_pipeline.stages.s03_asr_diarize import run_s03_asr_diarize
from cine_pipeline.stages.s03b_sub_sync import run_s03b_sub_sync

__all__ = [
    "run_s01_extract",
    "run_s02_audio_stems",
    "run_s03_asr_diarize",
    "run_s03b_sub_sync",
]
