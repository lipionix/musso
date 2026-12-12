"""R1 (#42): plan_track over synthetic fixture sidecars."""

import hashlib
from collections.abc import Sequence

import pytest

from musso.constants import SAMPLE_RATE
from musso.schedule import Gains, derive_seed, plan_track
from musso.sidecar import Segment, Sidecar, Tonic, TonicCandidate
from musso.transcription import NoteEvent, ProcessedLine

H = hashlib.sha256(b"fixture-pcm").hexdigest()
H2 = hashlib.sha256(b"other-pcm").hexdigest()
SR = 22050


def _tonic(pc: int = 9, mode: str = "minor") -> Tonic:
    return Tonic(
        tonic_pc=pc,
        mode=mode,
        top2=(
            TonicCandidate(tonic_pc=pc, mode=mode, correlation=0.9),
            TonicCandidate(tonic_pc=(pc + 7) % 12, mode=mode, correlation=0.5),
        ),
        margin=0.4,
    )


def _sidecar(
    *,
    pcm_hash: str = H,
    hints: Sequence[int | None] | None = (9, 9, 5, 5, 0, 0, 7, 7),
    pc_hist: list[float] | None = None,
    tempo_bpm: float = 120.0,
    bar_phase_s: float = 0.0,
    unit_bars: int = 4,
    end_s: float = 16.0,
    bassline: list[list[float | int]] | None = None,
    score: float | None = 0.9,
    tonic: Tonic | None = None,
    chosen: dict[str, object] | None = None,
    extra_segments: list[Segment] | None = None,
) -> Sidecar:
    segment = Segment(
        start_s=0.0,
        end_s=end_s,
        source="auto",
        score=score,
        edge=False,
        tempo_bpm=tempo_bpm,
        bar_phase_s=bar_phase_s,
        unit_bars=unit_bars,
        pc_hist=pc_hist,
        bass_root_hints=list(hints) if hints is not None else None,
        bassline=bassline,
    )
    segments = [*extra_segments, segment] if extra_segments else [segment]
    return Sidecar(
        pcm_hash=pcm_hash,
        duration_s=end_s,
        segments=segments,
        chosen=dict(chosen) if chosen else {},
        tonic=tonic if tonic is not None else _tonic(),
    )


def _phrase() -> ProcessedLine:
    notes = (
        NoteEvent(0.0, 0.4, 72, 0.9),
        NoteEvent(0.5, 0.4, 74, 0.9),
        NoteEvent(1.0, 0.5, 76, 0.9),
    )
    return ProcessedLine(notes=notes, phrase_len_s=1.5, transpose_st=12, min_gap_s=0.15)


def test_slots_aligned_to_bar_grid_and_repeated_per_unit() -> None:
    schedule = plan_track(_sidecar())
    # Post-v1: unit is the full 16 s segment (8 bars at 120 bpm), repeated.
    assert schedule.loop_repeats == 4  # 16s units -> closest >=32s to 64s
    assert len(schedule.slots) == 4 * 8
    assert [slot.start_bar for slot in schedule.slots] == list(range(32))
    assert all(slot.dur_bars == 1 for slot in schedule.slots)
    unit_roots = [slot.root_pc for slot in schedule.slots[:8]]
    assert unit_roots == [9, 5, 0, 7, 9, 5, 0, 7]  # hinted 4 bars + preset continuation
    for unit in range(4):
        assert [s.root_pc for s in schedule.slots[unit * 8 : (unit + 1) * 8]] == unit_roots


def test_total_length_is_n_times_unit_exact_samples() -> None:
    schedule = plan_track(_sidecar())
    assert schedule.unit_length_samples == 16 * SR  # full-segment unit (8 bars x 2 s)
    assert schedule.loop_length_samples == schedule.loop_repeats * schedule.unit_length_samples
    assert schedule.loop_length_samples == 64 * SR
    assert schedule.tempo.tempo_bpm == 120.0


def test_loop_repeats_closest_to_64_at_least_32() -> None:
    # 60 bpm, 8 bars: 32s unit -> n=2 (64s); 40 bpm, 8 bars: 48s unit -> n=1.
    slow = plan_track(_sidecar(tempo_bpm=60.0, unit_bars=8, hints=[9] * 16, end_s=32.0))
    assert slow.loop_repeats == 2
    assert slow.loop_length_samples == 64 * SR
    mid = plan_track(_sidecar(tempo_bpm=40.0, unit_bars=8, hints=[9] * 16, end_s=32.0))
    assert mid.loop_repeats == 1
    assert mid.loop_length_samples == 48 * SR
    # Odd tempo: exact n x unit, >=32s, no feasible n closer to 64s.
    odd = plan_track(_sidecar(tempo_bpm=100.0, hints=[9] * 8, end_s=16.0))
    assert odd.loop_length_samples == odd.loop_repeats * odd.unit_length_samples
    odd_s = odd.loop_length_samples / SR
    assert odd_s >= 32.0
    unit_s = odd.unit_length_samples / SR
    if odd.loop_repeats > 1 and (odd.loop_repeats - 1) * unit_s >= 32.0:
        assert abs(odd_s - 64.0) <= abs((odd.loop_repeats - 1) * unit_s - 64.0)


def test_seed_stable_and_changes_iff_pcm_hash() -> None:
    first = plan_track(_sidecar())
    second = plan_track(_sidecar())
    assert first == second
    assert first.seed == derive_seed(H)
    retagged = plan_track(_sidecar(end_s=20.0, hints=[9, 9, 5, 5]))
    assert retagged.seed == first.seed  # same PCM identity, other metadata
    other = plan_track(_sidecar(pcm_hash=H2))
    assert other.seed == derive_seed(H2)
    assert other.seed != first.seed


def test_dominant_root_by_salience_times_duration() -> None:
    pc_hist = [0.0] * 12
    pc_hist[5] = 0.9
    pc_hist[9] = 0.1
    schedule = plan_track(_sidecar(hints=[9, 5, 9, 9, 9, 9, 9, 9], pc_hist=pc_hist))
    assert schedule.slots[0].root_pc == 5  # salience beats first-position hint
    pc_hist[5], pc_hist[9] = 0.1, 0.9
    schedule = plan_track(_sidecar(hints=[5, 9, 9, 9, 9, 9, 9, 9], pc_hist=pc_hist))
    assert schedule.slots[0].root_pc == 9


def test_preset_rotation_breaks_tie() -> None:
    # Bar 0 ties 7 vs 9 at equal salience; bars 1-2 anchor rotation 0
    # of the minor preset [9, 5, 0, 7], so the preset root (9) wins.
    schedule = plan_track(_sidecar(hints=[7, 9, 5, 5, 0, 0, 7, 7]))
    assert [slot.root_pc for slot in schedule.slots[:4]] == [9, 5, 0, 7]


def test_silent_bars_fall_back_to_preset_and_tonic_quality() -> None:
    schedule = plan_track(_sidecar(hints=[None] * 8))
    assert [slot.root_pc for slot in schedule.slots[:4]] == [9, 5, 0, 7]
    assert [(s.quality, s.extensions) for s in schedule.slots[:4]] == [
        ("min", ()),
        ("maj", ()),
        ("maj", ()),
        ("maj", ()),  # pc 7 = VII in A minor (offset 10), not dominant
    ]
    dominant = plan_track(_sidecar(hints=[4, 4, 9, 9, 9, 9, 9, 9]))
    assert (dominant.slots[0].quality, dominant.slots[0].extensions) == ("maj", ("7",))


def test_phase_offset_bar_grid_uses_aligned_half_hints() -> None:
    # 120 bpm, phase 0.5s: first bar starts at -1.5s, first half-bar at
    # -0.5s, so bar 0's in-segment half is hints[0].
    hints = [3, 3, 10, 10, 8, 8, 7, 7] + [9] * 8
    schedule = plan_track(_sidecar(hints=hints, bar_phase_s=0.5))
    assert schedule.slots[0].root_pc == 3


def test_melody_repetition_breath_gap_and_register() -> None:
    schedule = plan_track(_sidecar(), _phrase())
    assert schedule.melody is not None
    assert len(schedule.melody) == 4 * 3  # identical phrase each 16 s unit
    for unit in range(4):
        copy = schedule.melody[unit * 3 : (unit + 1) * 3]
        assert [n.midi for n in copy] == [72, 74, 76]
        assert [n.start for n in copy] == pytest.approx(
            [unit * 16.0, unit * 16.0 + 0.5, unit * 16.0 + 1.0]
        )
    assert schedule.breath_gap_s == pytest.approx(0.5)  # last IOI gap
    assert schedule.register_centre == 74.0  # median of folded phrase
    assert schedule.transpose_st == 0  # fold shift already baked into notes
    assert schedule.density_target == pytest.approx(1.3 / 16.0)


def test_register_fallback_without_melody() -> None:
    schedule = plan_track(_sidecar())
    assert schedule.melody is None
    assert schedule.register_centre == 69.0  # pc 9 nearest the 74 centre
    assert schedule.density_target == 0.0


def test_bassline_repeated_within_loop() -> None:
    bassline: list[list[float | int]] = [[0.0, 2.0, 45], [2.0, 2.0, 41], [20.0, 2.0, 36]]
    schedule = plan_track(_sidecar(bassline=bassline))
    assert schedule.bassline is not None
    assert len(schedule.bassline) == 4 * 2  # only within-unit (16 s) rows repeat; 20 s row drops
    assert [n.midi for n in schedule.bassline[:4]] == [45, 41, 45, 41]
    assert schedule.bassline[2].start == pytest.approx(16.0)


def test_gains_defaults_and_drift_pin() -> None:
    schedule = plan_track(_sidecar())
    assert schedule.gains == Gains()
    assert (schedule.gains.pad, schedule.gains.lead, schedule.gains.bass) == (1.0, 1.0, 1.0)
    assert schedule.gains.hiss == 1.0
    assert schedule.gains.trim_db == 0.0 and schedule.gains.common_db == 0.0
    assert schedule.drift_cycles == 1
    assert schedule.drift_period_samples == schedule.loop_length_samples
    assert schedule.hiss_drift_period_samples == schedule.loop_length_samples / 2


def test_chosen_segment_wins_over_score() -> None:
    chosen_segment = Segment(
        start_s=4.0,
        end_s=20.0,
        source="auto",
        score=0.1,
        tempo_bpm=120.0,
        bar_phase_s=0.0,
        unit_bars=4,
        bass_root_hints=[9, 9, 5, 5, 0, 0, 7, 7],
    )
    schedule = plan_track(
        _sidecar(
            chosen={"chosen_segment": {"start_s": 4.0, "end_s": 20.0}},
            extra_segments=[chosen_segment],
        )
    )
    # extra segment precedes the default (score 0.9) segment in the list
    # but was only appended for matching; chosen points at 4..20.
    assert (schedule.segment.start_s, schedule.segment.end_s) == (4.0, 20.0)
    assert schedule.segment.rank == 1


def test_plan_is_pure_and_does_not_mutate_sidecar() -> None:
    sidecar = _sidecar(bassline=[[0.0, 2.0, 45]])
    before = sidecar.to_dict()
    plan_track(sidecar, _phrase())
    assert sidecar.to_dict() == before


def test_plan_track_default_sr_is_sample_rate() -> None:
    assert plan_track(_sidecar()).sr == SAMPLE_RATE


def test_missing_inputs_raise_field_path_errors() -> None:
    with pytest.raises(ValueError, match=r"sidecar\.segments"):
        plan_track(Sidecar(pcm_hash=H, tonic=_tonic()))
    with pytest.raises(ValueError, match=r"sidecar\.tonic"):
        empty = _sidecar()
        empty.tonic = None
        plan_track(empty)
    no_tempo = _sidecar()
    no_tempo.segments[0].tempo_bpm = None
    with pytest.raises(ValueError, match=r"segments\[0\]\.tempo_bpm"):
        plan_track(no_tempo)
    no_unit = _sidecar()
    no_unit.segments[0].unit_bars = None
    with pytest.raises(ValueError, match=r"segments\[0\]\.unit_bars"):
        plan_track(no_unit)
