"""Voice bank storage, triple-signal matching, and reference extractor."""

from cine_pipeline.voice_bank.extractor import (
    extract_voice_bank_entry,
    find_cleanest_speech_window,
)
from cine_pipeline.voice_bank.matcher import (
    match_speakers_to_voice_bank,
    select_speaker_keyframe_timestamps,
    solve_bipartite_assignment,
)
from cine_pipeline.voice_bank.store import VoiceBankStore

__all__ = [
    "VoiceBankStore",
    "extract_voice_bank_entry",
    "find_cleanest_speech_window",
    "match_speakers_to_voice_bank",
    "select_speaker_keyframe_timestamps",
    "solve_bipartite_assignment",
]
