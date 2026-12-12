"""R3 (#45): generic tier + 2-D ladder behaviour over fixture sidecars.

Fixture sidecars are forced into each of the 9 A6 grid cells; every
cell renders (``render_track`` at sr=8000, 64 s loop) and its stderr
report line must carry the exact ``grid melody=... harmony=...
rung=...`` substring with the A6 filename suffix. Plan-level tests
pin the contour thinning, the bell slot-energy quota (starter pinned
by #45 in ``musso.schedule``), the 1.5 s bell gap, drone harmony, and
the spoken-rhythm (A6 note-list) non-collapse. No audio files.
"""

import hashlib
import io
import math

import numpy as np
import pytest

from musso.analysis import rung_filename_suffix
from musso.plan import CollectionInput, plan_collection
from musso.schedule import (
    BELL_AMP_MAX,
    BELL_AMP_MIN,
    BELL_GAP_MIN_S,
    CONTOUR_FRAME_DT_S,
    Gains,
    Key,
    SegmentSchedule,
    Slot,
    Tempo,
    grid_filename_suffix,
    grid_label,
    plan_track,
)
from musso.sidecar import Segment, Sidecar, Tonic, TonicCandidate
from musso.synth import HOOK_SKETCH_LABEL, SynthState, hiss_seed, render_bell, render_track
from musso.synth.render import render_range
from musso.transcription import NoteEvent, ProcessedLine

H = hashlib.sha256(b"r3-fixture-pcm").hexdigest()
SR = 8000  # render-matrix speed; plan logic is sr-independent

CELLS = [
    ("transcribed", "fitted", "L2", ""),
    ("transcribed", "detected", "L2", ""),
    ("transcribed", "drone", "L1", "-L1"),
    ("contour", "fitted", "L2", ""),
    ("contour", "detected", "L2", ""),
    ("contour", "drone", "L1", "-L1"),
    ("chord-tone", "fitted", "L1", "-L1"),
    ("chord-tone", "detected", "L1", "-L1"),
    ("chord-tone", "drone", "L0", "-L0"),
]

# 6 contour runs (> one unit's worth of distinct durations), 4 s total.
CONTOUR_RUNS = [(0.5, 69), (0.25, 72), (1.0, 74), (0.5, 76), (0.25, 74), (1.5, 72)]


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


def _contour_pair(runs: list[tuple[float, int]]) -> tuple[list[float], list[bool]]:
    f0: list[float] = []
    voiced: list[bool] = []
    for dur_s, midi in runs:
        frames = max(1, int(round(dur_s / CONTOUR_FRAME_DT_S)))
        f0.extend([440.0 * 2 ** ((midi - 69) / 12)] * frames)
        voiced.extend([True] * frames)
    return f0, voiced


def _phrase() -> ProcessedLine:
    notes = (
        NoteEvent(0.0, 0.4, 72, 0.9),
        NoteEvent(0.5, 0.4, 74, 0.9),
        NoteEvent(1.0, 0.5, 76, 0.9),
    )
    return ProcessedLine(notes=notes, phrase_len_s=1.5, transpose_st=0, min_gap_s=0.1)


def _sidecar(
    *,
    melody_source: str | None = None,
    harmony_source: str | None = None,
    rung: str | None = None,
    slot_energy: list[float] | None = None,
    contour: tuple[list[float], list[bool]] | None = None,
    tempo_bpm: float = 120.0,
    tonic: Tonic | None = None,
    melody_confidence: float | None = None,
    tonic_margin: float | None = None,
    bass_hint_agreement: float | None = None,
) -> Sidecar:
    f0, voiced = contour if contour is not None else (None, None)
    segment = Segment(
        start_s=0.0,
        end_s=16.0,
        source="auto",
        score=0.9,
        tempo_bpm=tempo_bpm,
        bar_phase_s=0.0,
        unit_bars=4,
        bass_root_hints=[9, 9, 5, 5, 0, 0, 7, 7],
        slot_energy=slot_energy,
        contour_f0_hz=f0,
        contour_voiced=voiced,
        melody_source=melody_source,
        harmony_source=harmony_source,
        rung=rung,
        melody_confidence=melody_confidence,
        tonic_margin=tonic_margin,
        bass_hint_agreement=bass_hint_agreement,
    )
    return Sidecar(
        pcm_hash=H, duration_s=16.0, segments=[segment], tonic=tonic if tonic else _tonic()
    )


def _cell_sidecar(melody_source: str, harmony_source: str, rung: str) -> Sidecar:
    return _sidecar(
        melody_source=melody_source,
        harmony_source=harmony_source,
        rung=rung,
        slot_energy=[1.0, 1.0, 1.0, 1.0],
        contour=_contour_pair(CONTOUR_RUNS),
    )


def _first_unit(notes: tuple[NoteEvent, ...] | None, unit_s: float = 8.0) -> list[NoteEvent]:
    if notes is None:
        return []
    return [n for n in notes if n.start < unit_s]


def _assert_bell_gaps(bells: tuple[NoteEvent, ...], loop_s: float) -> None:
    onsets = sorted(n.start for n in bells)
    for prev, cur in zip(onsets, onsets[1:], strict=False):
        assert cur - prev >= BELL_GAP_MIN_S - 1e-9
    if len(onsets) > 1:
        assert loop_s - onsets[-1] + onsets[0] >= BELL_GAP_MIN_S - 1e-9


@pytest.mark.parametrize(("melody_source", "harmony_source", "rung", "suffix"), CELLS)
def test_grid_cell_renders_and_labels(
    melody_source: str, harmony_source: str, rung: str, suffix: str
) -> None:
    schedule = plan_track(_cell_sidecar(melody_source, harmony_source, rung), _phrase(), sr=SR)
    assert schedule.melody_source == melody_source
    assert schedule.harmony_source == harmony_source
    assert schedule.rung == rung
    expected_grid = f"grid melody={melody_source} harmony={harmony_source} rung={rung}"
    assert grid_label(schedule) == expected_grid
    assert grid_filename_suffix(schedule) == suffix
    assert rung_filename_suffix(rung) == suffix

    if melody_source == "transcribed":
        assert schedule.bells is None
        assert _first_unit(schedule.melody) == list(_phrase().notes)  # hook-led, full density
    elif melody_source == "contour":
        assert schedule.bells is None
        # 6 derived contour notes thinned to the longest 3 per unit.
        assert len(_first_unit(schedule.melody)) == 3
    else:
        assert schedule.melody is None
        assert schedule.bells is not None
        assert len(_first_unit(schedule.bells, unit_s=16.0)) == 6  # quota, full-segment 16 s unit
        _assert_bell_gaps(schedule.bells, schedule.loop_length_samples / SR)
        for bell in schedule.bells:
            assert BELL_AMP_MIN <= bell.confidence <= BELL_AMP_MAX

    if harmony_source == "drone":
        assert {slot.root_pc for slot in schedule.slots} == {9}  # tonic drone (A minor fixture)
    else:
        assert [slot.root_pc for slot in schedule.slots[:4]] == [9, 5, 0, 7]

    stream = io.StringIO()
    result = render_track(schedule, report=stream)
    printed = stream.getvalue()
    print(f"{expected_grid}: {printed.strip()}")
    assert expected_grid in printed
    assert HOOK_SKETCH_LABEL in printed
    assert result.label == HOOK_SKETCH_LABEL
    assert result.rung == rung
    assert result.grid_label == expected_grid
    assert result.filename_suffix == suffix
    assert result.pcm.size == schedule.loop_length_samples
    assert np.all(np.isfinite(result.pcm.astype(np.float64)))
    assert result.post_crush_true_peak_dbfs <= -1.0
    assert result.seam.passed, f"seam gate failed for {expected_grid}: {result.seam}"


def test_contour_thinning_keeps_longest_runs() -> None:
    runs = [(0.16, 69), (0.32, 71), (0.48, 72), (0.64, 74), (0.8, 76), (0.96, 77)]
    sidecar = _sidecar(
        melody_source="contour", harmony_source="fitted", rung="L2", contour=_contour_pair(runs)
    )
    schedule = plan_track(sidecar, sr=SR)
    kept = _first_unit(schedule.melody)
    assert [n.midi for n in kept] == [74, 76, 77]  # longest three, in time order
    assert len(kept) == 3  # ceil(0.5 * 6 derived)


def test_contour_fallback_thins_explicit_phrase_by_confidence() -> None:
    notes = (
        NoteEvent(0.0, 0.3, 69, 0.9),
        NoteEvent(0.4, 0.3, 71, 0.4),
        NoteEvent(0.8, 0.3, 72, 0.8),
        NoteEvent(1.2, 0.3, 74, 0.5),
    )
    phrase = ProcessedLine(notes=notes, phrase_len_s=1.5, transpose_st=0, min_gap_s=0.1)
    sidecar = _sidecar(melody_source="contour", harmony_source="detected", rung="L2")
    schedule = plan_track(sidecar, phrase, sr=SR)
    kept = _first_unit(schedule.melody)
    assert [n.midi for n in kept] == [69, 72]  # top-0.5 by confidence, time order


def _bells_for_energies(energies: list[float] | None) -> SegmentSchedule:
    sidecar = _sidecar(
        melody_source="chord-tone",
        harmony_source="fitted",
        rung="L1",
        slot_energy=energies,
    )
    return plan_track(sidecar, _phrase(), sr=SR)


def test_bell_quota_from_slot_energy() -> None:
    full = _bells_for_energies([1.0, 1.0, 1.0, 1.0])
    bells = _first_unit(full.bells, unit_s=16.0)
    assert [n.start for n in bells] == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]  # js_round(0.4*16*1.0) = 6
    assert all(n.confidence == pytest.approx(1.0) for n in bells)

    sparse = _bells_for_energies([1.0, 0.5, 0.25, 0.0])
    bells = _first_unit(sparse.bells, unit_s=16.0)
    assert len(bells) == 1  # js_round(0.4*16*0.21875) = 1 (energies pad with last value)
    assert bells[0].start == 0.0  # highest-energy slot wins

    ranked = _bells_for_energies([1.0, 0.5, 0.5, 0.5])
    bells = _first_unit(ranked.bells, unit_s=16.0)
    assert len(bells) == 4  # js_round(0.4*16*0.5625) = 4
    assert bells[0].confidence == pytest.approx(BELL_AMP_MAX)
    assert bells[1].confidence == pytest.approx(BELL_AMP_MIN + 0.5 * (BELL_AMP_MAX - BELL_AMP_MIN))

    silent = _bells_for_energies([0.0, 0.0, 0.0, 0.0])
    assert silent.bells is None and silent.melody is None

    defaulted = _bells_for_energies(None)
    assert len(_first_unit(defaulted.bells, unit_s=16.0)) == 6  # absent energy defaults to 1.0/bar


def test_bell_gap_filter_and_chord_tone_pitches() -> None:
    fast = _sidecar(
        melody_source="chord-tone",
        harmony_source="fitted",
        rung="L1",
        slot_energy=[1.0, 1.0, 1.0, 1.0],
        tempo_bpm=240.0,  # 1 s bars: adjacent slot onsets would break the 1.5 s gap
    )
    schedule = plan_track(fast, sr=SR)
    assert schedule.bells is not None
    assert len(_first_unit(schedule.bells, unit_s=16.0)) == 3  # gap filter keeps every other slot
    _assert_bell_gaps(schedule.bells, schedule.loop_length_samples / SR)

    fitted = _bells_for_energies([1.0, 1.0, 1.0, 1.0])
    assert fitted.bells is not None
    # Slots A-min/F/C/G rotations on triads from MIDI 72 up, preset roots
    # continuing past the 4 hinted bars over the full-segment unit.
    assert [n.midi for n in _first_unit(fitted.bells, unit_s=16.0)] == [81, 81, 79, 79, 72, 72]

    drone_sidecar = _sidecar(
        melody_source="chord-tone",
        harmony_source="drone",
        rung="L0",
        slot_energy=[1.0, 1.0, 1.0, 1.0],
    )
    drone = plan_track(drone_sidecar, sr=SR)
    assert drone.bells is not None
    assert [slot.root_pc for slot in drone.slots[:4]] == [9, 9, 9, 9]
    assert [n.midi for n in _first_unit(drone.bells, unit_s=16.0)] == [
        81,
        72,
        76,
        81,
        72,
        76,
    ]  # A-min triad rotations over the full-segment unit


def _rap_notes() -> tuple[NoteEvent, ...]:
    # A6 spoken-rhythm note-list spec (issue #22): speech-like IOIs
    # 80-180 ms with clear pitch classes on a beat grid.
    iois = [0.10, 0.15, 0.10, 0.15, 0.10, 0.15, 0.10, 0.10, 0.15, 0.10, 0.15, 0.10]
    midis = [69, 72, 74, 76, 74, 72, 69, 67, 69, 72, 74, 72]
    notes: list[NoteEvent] = []
    start = 0.0
    for ioi, midi in zip(iois, midis, strict=True):
        notes.append(NoteEvent(start=start, duration=ioi, midi=midi, confidence=0.95))
        start += ioi
    return tuple(notes)


def test_spoken_rhythm_does_not_collapse_to_mood_only() -> None:
    notes = _rap_notes()
    phrase = ProcessedLine(notes=notes, phrase_len_s=notes[-1].end, transpose_st=0, min_gap_s=0.08)
    transcribed = plan_track(
        _sidecar(melody_source="transcribed", harmony_source="drone", rung="L1"), phrase, sr=SR
    )
    assert transcribed.rung == "L1" and transcribed.rung != "L0"
    assert transcribed.melody is not None and len(transcribed.melody) > 0

    contour = _contour_pair([(n.duration, n.midi) for n in notes])
    via_contour = plan_track(
        _sidecar(melody_source="contour", harmony_source="drone", rung="L1", contour=contour),
        sr=SR,
    )
    assert via_contour.melody is not None and len(via_contour.melody) > 0
    assert len(_first_unit(via_contour.melody)) == 6  # 12 derived runs thinned to top half
    # Pitched content survives on the lead voice (not pad-only)
    # in both source modes.
    for schedule in (transcribed, via_contour):
        assert schedule.melody is not None and len(schedule.melody) > 0


def test_derived_cell_from_raw_scores() -> None:
    contour = _contour_pair(CONTOUR_RUNS)
    sidecar = _sidecar(
        contour=contour,
        melody_confidence=0.1,
        tonic_margin=0.4,
        bass_hint_agreement=1.0,
    )
    schedule = plan_track(sidecar, sr=SR)
    assert (schedule.melody_source, schedule.harmony_source, schedule.rung) == (
        "contour",
        "fitted",
        "L2",
    )
    assert schedule.melody is not None and schedule.bells is None

    weak = _sidecar(
        contour=([0.0] * 86, [False] * 86),
        melody_confidence=0.1,
        tonic_margin=0.0,
        bass_hint_agreement=0.0,
        slot_energy=[1.0, 1.0, 1.0, 1.0],
    )
    weak_schedule = plan_track(weak, sr=SR)
    assert (weak_schedule.melody_source, weak_schedule.harmony_source, weak_schedule.rung) == (
        "chord-tone",
        "drone",
        "L0",
    )
    assert weak_schedule.bells is not None and weak_schedule.melody is None
    assert {slot.root_pc for slot in weak_schedule.slots} == {9}


def test_legacy_schedule_has_no_grid_and_bell_state_untouched() -> None:
    schedule = plan_track(_sidecar(), _phrase(), sr=SR)
    assert schedule.melody_source is None and schedule.harmony_source is None
    assert schedule.rung is None and schedule.bells is None
    assert grid_label(schedule) is None
    assert grid_filename_suffix(schedule) == ""

    seed = schedule.seed
    assert seed is not None
    state = SynthState(seed=hiss_seed(seed), sr=SR)
    _pcm, state_out = render_range(schedule, state, 0.0, 2.0)
    # No-bells path never drives the bell bus: its LP state stays at
    # the fresh zero initialisation and bell_index never advances.
    np.testing.assert_array_equal(state_out.lp_zi["bell"], np.zeros(1))
    assert state_out.bell_index == 0

    stream = io.StringIO()
    result = render_track(schedule, report=stream)
    assert "grid melody=" not in stream.getvalue()
    assert result.rung is None and result.grid_label is None and result.filename_suffix == ""


def test_bell_split_render_invariance_and_amps_default() -> None:
    schedule = _bells_for_energies([1.0, 1.0, 1.0, 1.0])
    seed = schedule.seed
    assert seed is not None
    fresh = lambda: SynthState(seed=hiss_seed(seed), sr=SR)  # noqa: E731
    whole, _state = render_range(schedule, fresh(), 0.0, 8.0)
    head, mid_state = render_range(schedule, fresh(), 0.0, 3.0)
    tail, _state2 = render_range(schedule, mid_state, 3.0, 8.0)
    np.testing.assert_array_equal(np.concatenate((head, tail)), whole)

    bells = _first_unit(schedule.bells)
    plain = render_bell(SynthState(seed=1, sr=SR), bells, total_samples=4 * SR)
    ones = render_bell(
        SynthState(seed=1, sr=SR), bells, total_samples=4 * SR, amps=[1.0] * len(bells)
    )
    np.testing.assert_array_equal(ones, plain)
    half = render_bell(
        SynthState(seed=1, sr=SR), bells, total_samples=4 * SR, amps=[0.5] * len(bells)
    )
    assert float(np.max(np.abs(half))) < float(np.max(np.abs(plain)))
    with pytest.raises(ValueError, match="amps"):
        render_bell(SynthState(seed=1, sr=SR), bells, total_samples=SR, amps=[1.0])


def test_schedule_grid_validation() -> None:
    from musso.schedule import Segment as ScheduleSegment

    def _valid_schedule(**kw: object) -> SegmentSchedule:
        base: dict[str, object] = {
            "pcm_hash": H,
            "segment": ScheduleSegment(0.0, 8.0, False, 0),
            "key": Key(9, "minor"),
            "tempo": Tempo(4, 0.0, tempo_bpm=120.0),
            "slots": (Slot(0, 4, 9, "minor"),),
            "density_target": 0.5,
            "register_centre": 74.0,
            "sr": SR,
        }
        base.update(kw)
        return SegmentSchedule(**base)  # type: ignore[arg-type]

    filled = _valid_schedule(melody_source="contour", harmony_source="fitted")
    assert filled.rung == "L2"  # filled from the frozen table
    with pytest.raises(ValueError, match="melody_source"):
        _valid_schedule(melody_source="sung")
    with pytest.raises(ValueError, match="rung"):
        _valid_schedule(melody_source="contour", harmony_source="fitted", rung="L0")
    with pytest.raises(ValueError, match="bells"):
        _valid_schedule(bells=(NoteEvent(0.0, 0.5, 81, 1.5),))
    assert Gains().pad == 1.0  # frozen I1 gains unchanged by R3
    assert not hasattr(Gains(), "bell")


def test_collection_transpose_shifts_bells() -> None:
    from musso.schedule import Segment as ScheduleSegment

    def _hand_schedule(key: Key, hash_byte: str) -> SegmentSchedule:
        return SegmentSchedule(
            pcm_hash=hashlib.sha256(hash_byte.encode()).hexdigest(),
            segment=ScheduleSegment(0.0, 8.0, False, 0),
            key=key,
            tempo=Tempo(4, 0.0, tempo_bpm=120.0),
            slots=(Slot(0, 4, key.tonic_pc, "major"),),
            density_target=0.5,
            register_centre=74.0,
            sr=SR,
        )

    anchor = _hand_schedule(Key(7, "major"), "anchor")
    sidecar = _sidecar(
        melody_source="chord-tone",
        harmony_source="fitted",
        rung="L1",
        slot_energy=[1.0, 1.0, 1.0, 1.0],
        tonic=_tonic(pc=10, mode="major"),
    )
    bells_schedule = plan_track(sidecar, sr=SR)
    assert bells_schedule.bells
    plan = plan_collection(
        [
            CollectionInput(anchor),
            CollectionInput(bells_schedule, generic_tier=True),
        ]
    )
    planned = [t for t in plan.tracks if t.input_index == 1][0]
    assert planned.shift_st == 2  # Bb (10) -> C (0), the C-major neighbour of anchor G
    assert planned.schedule.bells is not None
    shifted = [n.midi for n in _first_unit(planned.schedule.bells)]
    original = [n.midi for n in _first_unit(bells_schedule.bells)]
    assert shifted == [m + 2 for m in original]
    assert planned.schedule.melody_source == "chord-tone"
    assert planned.schedule.rung == "L1"
    assert math.isfinite(sum(shifted))
