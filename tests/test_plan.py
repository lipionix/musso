"""C1 (#47): pure collection planning over synthetic schedules."""

import hashlib
import itertools
import math
from pathlib import Path

import pytest

from musso.plan import (
    CAMELOT_WHEEL,
    CollectionInput,
    PlannedTrack,
    camelot_position,
    circular_shift_st,
    expand_inputs,
    keydist,
    neighbour_targets,
    ordering_cost,
    plan_collection,
)
from musso.schedule import Key, Segment, SegmentSchedule, Slot, Tempo
from musso.sidecar import Segment as SidecarSegment
from musso.sidecar import Sidecar
from musso.transcription import NoteEvent

_counter = itertools.count()


def _hash() -> str:
    return hashlib.sha256(f"plan-fixture-{next(_counter)}".encode()).hexdigest()


def _schedule(
    pc: int,
    mode: str,
    *,
    intervals: tuple[int, ...] = (0, 0, 7, 5),
    roots: tuple[int, ...] | None = None,
    density: float = 0.5,
    register: float = 72.0,
    melody_midis: tuple[int, ...] | None = None,
    bass_midis: tuple[int, ...] = (),
    loop_repeats: int = 1,
) -> SegmentSchedule:
    slot_roots = roots if roots is not None else tuple((pc + iv) % 12 for iv in intervals)
    melody = (
        tuple(NoteEvent(i * 0.25, 0.2, midi, 0.9) for i, midi in enumerate(melody_midis))
        if melody_midis is not None
        else None
    )
    bassline = (
        tuple(NoteEvent(i * 0.5, 0.4, midi, 1.0) for i, midi in enumerate(bass_midis)) or None
    )
    return SegmentSchedule(
        pcm_hash=_hash(),
        segment=Segment(0.0, 32.0, False, 0),
        key=Key(pc, mode),  # pyright: ignore[reportArgumentType]
        tempo=Tempo(4, 0.25),
        slots=tuple(Slot(i, 1, root, "maj") for i, root in enumerate(slot_roots)),
        density_target=density,
        register_centre=register,
        melody=melody,
        bassline=bassline,
        loop_repeats=loop_repeats,
    )


AM = Key(9, "minor")
C_MAJ = Key(0, "major")
G_MAJ = Key(7, "major")
EM = Key(4, "minor")
F_MAJ = Key(5, "major")
D_MAJ = Key(2, "major")


def _inputs(*schedules: SegmentSchedule, **kw: object) -> list[CollectionInput]:
    return [CollectionInput(schedule=s, **kw) for s in schedules]  # pyright: ignore[reportArgumentType]


def test_camelot_wheel_and_keydist() -> None:
    assert len(CAMELOT_WHEEL) == 12
    all_keys = [key for pair in CAMELOT_WHEEL for key in pair]
    assert len({(k.tonic_pc, k.mode) for k in all_keys}) == 24
    assert camelot_position(C_MAJ) == 1 and camelot_position(AM) == 1
    assert camelot_position(F_MAJ) == 12 and camelot_position(Key(2, "minor")) == 12
    assert keydist(AM, AM) == 0
    assert keydist(AM, C_MAJ) == 1  # relative
    assert keydist(AM, EM) == 1  # +1 fifth, same mode
    assert keydist(AM, Key(2, "minor")) == 1  # -1 fifth, same mode
    assert keydist(AM, G_MAJ) == 12  # position+1 but other mode: not a neighbour
    assert keydist(C_MAJ, D_MAJ) == 12


def test_neighbour_targets_and_circular_shift() -> None:
    assert neighbour_targets(C_MAJ) == (C_MAJ, AM, G_MAJ, F_MAJ)
    assert neighbour_targets(AM) == (AM, C_MAJ, EM, Key(2, "minor"))
    # Rule computed in-test: ((target - current + 6) mod 12) - 6.
    assert circular_shift_st(0, 9) == ((9 - 0 + 6) % 12) - 6 == -3  # relative minor
    assert circular_shift_st(7, 0) == ((0 - 7 + 6) % 12) - 6 == 5  # fifth down = +5 circular
    assert circular_shift_st(0, 7) == -5  # fifth up = -5 circular
    assert circular_shift_st(5, 4) == -1


def test_constructed_case_walk_shifts_le_3st() -> None:
    # Binding constructed case: keys [Am, C, G, Em, F], equal density/brightness.
    # Greedy NN alone gives input order; 2-opt then reverses positions 1..3
    # (Am,Em,G,C,F tail cost 4 steps vs 15), so the walk needs no transposes.
    schedules = [
        _schedule(9, "minor"),  # Am
        _schedule(0, "major"),  # C
        _schedule(7, "major"),  # G
        _schedule(4, "minor"),  # Em
        _schedule(5, "major"),  # F
    ]
    plan = plan_collection(_inputs(*schedules))
    assert plan.tracks[0].source_key == AM  # anchor stays first
    assert plan.tracks[0].input_index == 0
    assert [t.source_key for t in plan.tracks] == [AM, EM, G_MAJ, C_MAJ, F_MAJ]
    for track in plan.tracks:
        expected_shift = ((track.target_key.tonic_pc - track.source_key.tonic_pc + 6) % 12) - 6
        assert track.shift_st == expected_shift
        assert abs(track.shift_st) <= 3
        assert track.target_key == track.source_key
        assert track.fits


def test_walk_transposes_to_closest_neighbour_key() -> None:
    # F after Am: admissible {Am, C, Em, Dm}; closest to F (pc 5) is Em, -1st.
    plan = plan_collection(_inputs(_schedule(9, "minor"), _schedule(5, "major")))
    second = plan.tracks[1]
    assert second.source_key == F_MAJ
    assert second.target_key == EM
    assert second.shift_st == ((4 - 5 + 6) % 12) - 6 == -1
    assert abs(second.shift_st) <= 3


def test_anchor_is_first_input_regardless_of_keys() -> None:
    plan = plan_collection(
        _inputs(_schedule(5, "major"), _schedule(0, "major"), _schedule(9, "minor"))
    )
    assert plan.anchor.input_index == 0
    assert plan.anchor.source_key == F_MAJ


def test_ordering_cost_formula_and_missing_brightness() -> None:
    a = CollectionInput(schedule=_schedule(0, "major", density=0.2), brightness_hz=1000.0)
    b = CollectionInput(schedule=_schedule(7, "major", density=0.5), brightness_hz=2000.0)
    # 3*keydist(1) + 1.5*|0.2-0.5|/3 + 0.5*|1-2|kHz
    assert ordering_cost(a, b) == pytest.approx(3.0 + 1.5 * 0.3 / 3.0 + 0.5)
    assert ordering_cost(b, a) == pytest.approx(ordering_cost(a, b))
    c = CollectionInput(schedule=_schedule(7, "major", density=0.5))
    assert ordering_cost(a, c) == pytest.approx(3.0 + 1.5 * 0.3 / 3.0)  # missing brightness = 0


def test_transpose_baked_into_planned_copy_and_inputs_untouched() -> None:
    anchor = _schedule(9, "minor", register=60.0)
    second = _schedule(
        5, "major", intervals=(0, 5), register=70.0, melody_midis=(72, 74), bass_midis=(45, 41)
    )
    inputs = _inputs(anchor, second)
    plan = plan_collection(inputs)
    planned = plan.tracks[1]
    assert planned.target_key == EM and planned.shift_st == -1
    assert planned.schedule.key == EM
    assert planned.schedule.transpose_st == -1
    assert [s.root_pc for s in planned.schedule.slots] == [4, 9]  # 5,10 shifted -1
    assert planned.schedule.melody is not None
    assert [n.midi for n in planned.schedule.melody] == [71, 73]
    assert planned.schedule.bassline is not None
    assert [n.midi for n in planned.schedule.bassline] == [44, 40]
    # Own folded centre transposed, not remapped toward the anchor's register.
    assert planned.schedule.register_centre == 69.0
    # Originals untouched (pure planning).
    assert second.key == F_MAJ and second.transpose_st == 0
    assert second.melody is not None and [n.midi for n in second.melody] == [72, 74]
    assert second.register_centre == 70.0
    assert plan == plan_collection(inputs)  # deterministic


def test_outlier_flagged_not_crashed_and_not_walk_tail() -> None:
    anchor = _schedule(0, "major", intervals=(0, 0))  # C, relative roots all tonic
    outlier = _schedule(5, "major", intervals=(11, 11))  # F, relative roots all leading tone
    third = _schedule(2, "major", intervals=(0, 0))  # D, relative roots all tonic
    plan = plan_collection(_inputs(anchor, outlier, third))
    assert [t.input_index for t in plan.tracks] == [0, 1, 2]
    flagged = plan.tracks[1]
    assert flagged.fits is False
    assert flagged.reason is not None and "root-histogram" in flagged.reason
    assert "standalone" in flagged.reason
    # Outlier does not become the tail: D is walked from anchor C
    # (targets {C, Am, G, F} -> C at -2), not from the outlier's F
    # (targets {F, Dm, C, Bb} -> Dm at 0).
    assert plan.tracks[2].target_key == C_MAJ
    assert plan.tracks[2].shift_st == -2
    assert plan.tracks[2].fits
    assert [t.input_index for t in plan.master_tracks] == [0, 2]
    assert plan.master_ready


def test_single_outlier_leaves_master_not_ready_but_plan_survives() -> None:
    plan = plan_collection(
        _inputs(_schedule(0, "major", intervals=(0, 0)), _schedule(5, "major", intervals=(11, 11)))
    )
    assert len(plan.tracks) == 2  # standalone loop still planned
    assert plan.tracks[1].fits is False
    assert len(plan.master_tracks) == 1
    assert not plan.master_ready


def test_generic_density_compressed_hook_preserved() -> None:
    hi, lo = math.sqrt(1.8), 1 / math.sqrt(1.8)
    inputs = [
        CollectionInput(
            schedule=_schedule(0, "major", density=0.9), generic_tier=True, notes_per_unit=20.0
        ),
        CollectionInput(
            schedule=_schedule(0, "major", density=0.1), generic_tier=True, notes_per_unit=20.0
        ),
        CollectionInput(
            schedule=_schedule(0, "major", density=0.9), generic_tier=False, notes_per_unit=20.0
        ),
        CollectionInput(
            schedule=_schedule(0, "major", density=0.1), generic_tier=False, notes_per_unit=20.0
        ),
    ]
    plan = plan_collection(inputs)
    by_index = {t.input_index: t.schedule.density_target for t in plan.tracks}
    # Set median 0.5; generic band [0.5/sqrt(1.8), 0.5*sqrt(1.8)].
    assert by_index[0] == pytest.approx(0.5 * hi)
    assert by_index[1] == pytest.approx(0.5 * lo)
    assert by_index[0] / by_index[1] == pytest.approx(1.8)
    assert by_index[2] == 0.9  # hook preserved
    assert by_index[3] == 0.1


def test_density_cap_at_14_notes_per_unit() -> None:
    inputs = [
        CollectionInput(
            schedule=_schedule(0, "major", density=0.95), generic_tier=True, notes_per_unit=14.0
        ),
        CollectionInput(
            schedule=_schedule(0, "major", density=0.95), generic_tier=True, notes_per_unit=20.0
        ),
        CollectionInput(
            schedule=_schedule(0, "major", density=0.2), generic_tier=True, notes_per_unit=20.0
        ),
        CollectionInput(
            schedule=_schedule(0, "major", density=0.2), generic_tier=True, notes_per_unit=20.0
        ),
    ]
    by_index = {t.input_index: t.schedule.density_target for t in plan_collection(inputs).tracks}
    assert by_index[0] == 0.95  # at cap: formula not applied
    assert by_index[1] == pytest.approx(0.575 * math.sqrt(1.8))  # above cap: compressed


def test_hook_tier_derived_from_melody_presence() -> None:
    hook = _schedule(0, "major", density=0.95, melody_midis=tuple(range(60, 80)))
    inputs = [
        CollectionInput(schedule=hook),
        CollectionInput(schedule=_schedule(0, "major", density=0.2)),
        CollectionInput(schedule=_schedule(0, "major", density=0.2)),
    ]
    by_index = {t.input_index: t.schedule.density_target for t in plan_collection(inputs).tracks}
    assert by_index[0] == 0.95  # melody present -> hook, preserved despite 20 notes/unit


def test_expand_inputs_dirs_alpha_sorted_inline(tmp_path: Path) -> None:
    directory = tmp_path / "set"
    directory.mkdir()
    for name in ("sub.wav", "b.mp3", "a.flac", "ignored.txt"):
        (directory / name).touch()
    nested = directory / "inner"
    nested.mkdir()
    (nested / "nested.wav").touch()
    first = tmp_path / "first.wav"
    first.touch()
    last = tmp_path / "last.wav"
    last.touch()
    assert expand_inputs([first, directory, last]) == (
        first,
        directory / "a.flac",
        directory / "b.mp3",
        directory / "sub.wav",
        last,
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    assert expand_inputs([first, empty]) == (first,)


def test_from_sidecar_supplies_brightness_and_tier() -> None:
    schedule = _schedule(0, "major")
    sidecar = Sidecar(
        segments=[
            SidecarSegment(start_s=0.0, end_s=32.0, centroid_hz=1234.0, melody_source="contour")
        ]
    )
    item = CollectionInput.from_sidecar(schedule, sidecar, path="x.wav")
    assert item.brightness_hz == 1234.0
    assert item.generic_tier is False  # contour-led: density preserved (R3 thins)
    assert item.path == Path("x.wav")
    bells_sidecar = Sidecar(
        segments=[
            SidecarSegment(start_s=0.0, end_s=32.0, centroid_hz=900.0, melody_source="chord-tone")
        ]
    )
    assert CollectionInput.from_sidecar(schedule, bells_sidecar).generic_tier is True
    unmatched = _schedule(0, "major")
    unmatched = SegmentSchedule(
        pcm_hash=unmatched.pcm_hash,
        segment=Segment(4.0, 36.0, False, 0),
        key=unmatched.key,
        tempo=unmatched.tempo,
        slots=unmatched.slots,
        density_target=0.5,
        register_centre=72.0,
    )
    item2 = CollectionInput.from_sidecar(unmatched, sidecar)
    assert item2.brightness_hz is None and item2.generic_tier is None


def test_validation_errors() -> None:
    with pytest.raises(ValueError, match=r"^inputs:"):
        plan_collection([])
    with pytest.raises(ValueError, match=r"brightness_hz"):
        CollectionInput(schedule=_schedule(0, "major"), brightness_hz=-1.0)
    with pytest.raises(ValueError, match=r"inputs\[0\]"):
        expand_inputs([Path("/nonexistent-musso-fixture.wav")])
    anchor = _schedule(0, "major")
    with pytest.raises(ValueError, match=r"^reason:"):
        PlannedTrack(
            input_index=0,
            path=None,
            schedule=anchor,
            source_key=C_MAJ,
            target_key=C_MAJ,
            shift_st=0,
            fits=False,
            reason=None,
        )
