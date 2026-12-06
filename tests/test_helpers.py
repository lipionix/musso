import wave
from pathlib import Path

from _pytest.monkeypatch import MonkeyPatch
from helpers import (
    SLOW_STAGE_ENV,
    apply_slow_stage_hook,
    write_chord_wav,
    write_melody_wav,
    write_tone_wav,
)


def _read_wav_info(path: Path) -> tuple[int, int, int, int]:
    with wave.open(str(path), "rb") as wav:
        return (
            wav.getnchannels(),
            wav.getsampwidth(),
            wav.getframerate(),
            wav.getnframes(),
        )


def test_write_tone_wav(tmp_path: Path) -> None:
    path = write_tone_wav(tmp_path / "tone.wav", freq_hz=440.0, seconds=0.25)
    assert _read_wav_info(path) == (1, 2, 44100, 11025)


def test_write_chord_wav(tmp_path: Path) -> None:
    path = write_chord_wav(tmp_path / "chord.wav", [60, 64, 67], seconds=0.1)
    assert _read_wav_info(path) == (1, 2, 44100, 4410)


def test_write_melody_wav(tmp_path: Path) -> None:
    notes = [(0.0, 0.1, 69), (0.1, 0.2, 72)]
    path = write_melody_wav(tmp_path / "melody.wav", notes)
    assert _read_wav_info(path) == (1, 2, 44100, 8820)


def test_slow_stage_hook_noop_by_default(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.delenv(SLOW_STAGE_ENV, raising=False)
    assert apply_slow_stage_hook() == 0.0


def test_slow_stage_hook_zero_seconds(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv(SLOW_STAGE_ENV, "0")
    assert apply_slow_stage_hook() == 0.0
