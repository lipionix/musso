"""R2 (#43): single-loop render — loudness staging, TP anchor, seam, label.

Acceptance (issue #43): fixture loop has no NaN, post-finalize true
peak <= -1.0 dBTP (S8 meter), exact length, S7 seam gate passes, and
bus-excl-hiss integrated within +/-0.5 LU of TARGET_I_LUFS (S8 meter;
re-measured post-crush within +/-0.7 LU, crush shift documented).
Metrics are printed. The tame fixture reuses the #37 seam fixture
schedule (crest ~12.9 LU, so normalisation alone lands TP ~-5 dBTP);
two crestier variants exercise the tanh safety ceiling (excess within
the 1.5 dB GR budget) and linear attenuation instead (excess beyond).
"""

import io
import math

import numpy as np
import pytest

import musso.synth as synth_pkg
from musso.constants import SAMPLE_RATE
from musso.loudness import measure_loudness
from musso.schedule import Gains, Key, Segment, SegmentSchedule, Slot, Tempo
from musso.synth import (
    GR_MAX_DB,
    HISS_REL_RMS_DB,
    HOOK_SKETCH_LABEL,
    TARGET_I_LUFS,
    TRUE_PEAK_CEILING_DBTP,
    RenderedTrack,
    render_track,
)
from musso.transcription import NoteEvent

SR = SAMPLE_RATE

MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(0.0, 0.5, 69, 1.0),
    NoteEvent(1.0, 0.5, 72, 1.0),
    NoteEvent(2.5, 0.5, 74, 1.0),
    NoteEvent(4.0, 0.5, 76, 1.0),
    NoteEvent(6.0, 0.5, 72, 1.0),
    NoteEvent(7.9, 0.5, 79, 1.0),
)
BASSLINE: tuple[NoteEvent, ...] = (
    NoteEvent(0.5, 1.5, 45, 1.0),
    NoteEvent(3.0, 1.0, 41, 1.0),
    NoteEvent(7.5, 1.0, 43, 1.0),
)

# Crestier variants (same 8 s loop): a short loud high lead note over a
# quieter pad pushes TP-LUFS crest past the ~17 LU the -18 LUFS /
# -1 dBTP pair allows. Measured crests: mild ~18.1 LU (excess ~1.1 dB,
# tanh path), wild ~20.6 LU (excess ~3.6 dB, attenuate path).
CREST_MELODY: tuple[NoteEvent, ...] = (
    NoteEvent(1.0, 0.15, 88, 1.0),
    NoteEvent(3.0, 0.4, 72, 1.0),
)


def _schedule(**kw: object) -> SegmentSchedule:
    base: dict[str, object] = {
        "pcm_hash": "cd" * 32,
        "segment": Segment(0.0, 8.0, False, 0),
        "key": Key(9, "minor"),
        "tempo": Tempo(4, 0.0, tempo_bpm=120.0),
        "slots": (
            Slot(0, 1, 9, "minor"),
            Slot(1, 1, 5, "major"),
            Slot(2, 1, 0, "major"),
            Slot(3, 1, 3, "major"),
        ),
        "density_target": 0.5,
        "register_centre": 69.0,
        "melody": MELODY,
        "bassline": BASSLINE,
        "gains": Gains(pad=1.2, lead=0.4, bass=0.8, hiss=1.0),
    }
    base.update(kw)
    return SegmentSchedule(**base)  # pyright: ignore[reportArgumentType]


def _print_result(tag: str, r: RenderedTrack) -> None:
    print(
        f"render_track[{tag}] bus {r.bus_lufs_before_db:.3f} -> {r.bus_lufs_after_db:.3f} LUFS "
        f"(default target {TARGET_I_LUFS}, norm {r.normalization_gain_db:+.3f} dB, "
        f"trim {r.trim_db:+.2f} common {r.common_db:+.2f}); "
        f"hiss {r.hiss_rms_db_re_bus:.2f} dB re bus RMS (scale {r.hiss_scale_db:+.2f} dB); "
        f"ceiling={r.ceiling_applied} GR={r.gain_reduction_db:.3f} dB "
        f"anchor={r.tp_anchor_gain_db:+.3f} dB post-crush gain={r.post_crush_gain_db:+.3f} dB; "
        f"pre-crush {r.pre_crush_lufs:.3f} LUFS -> post-crush {r.post_crush_lufs:.3f} LUFS "
        f"(crush shift {r.crush_shift_lu:+.4f} LU), post TP {r.post_crush_true_peak_dbfs:.3f} "
        "dBTP; "
        f"seam (a) wrap={r.seam.second_diff_wrap:.6g} p99={r.seam.second_diff_internal_p99:.6g} "
        f"pass={r.seam.second_diff_pass}, (b) wrap={r.seam.band_rms_wrap_dbfs:.2f} dBFS "
        f"p99={r.seam.band_rms_internal_p99_dbfs:.2f} dBFS pass={r.seam.band_pass}, "
        f"passed={r.seam.passed}; len={r.pcm.size} dtype={r.pcm.dtype}; label={r.label!r}"
    )


def _remeasure(r: RenderedTrack) -> tuple[float, float]:
    """Independent S8 re-measure of the final int16 loop (32767 = FS 1.0)."""
    m = measure_loudness(r.pcm.astype(np.float64) / 32767.0, SR)
    return m.integrated_lufs, m.true_peak_dbfs


def test_fixture_loop_passes_acceptance_gates() -> None:
    schedule = _schedule()
    r = render_track(schedule)
    _print_result("fixture", r)
    # Exact int16 loop, finite, labelled.
    assert r.pcm.dtype == np.int16
    assert r.pcm.size == schedule.loop_length_samples == r.loop_length_samples
    assert np.all(np.isfinite(r.pcm.astype(np.float64)))
    assert r.label == "hook sketch — contour/rhythm kept, harmony/tempo/timbre approximated"
    # Bus excl. hiss: within +/-0.5 LU of TARGET (by construction ~exact).
    assert abs(r.bus_lufs_after_db - TARGET_I_LUFS) <= 0.5
    # Post-crush re-measure within +/-0.7 LU; TP <= -1.0 dBTP (S8 meter,
    # independently re-measured here rather than trusting the report).
    post_lufs, post_tp = _remeasure(r)
    assert abs(post_lufs - TARGET_I_LUFS) <= 0.7
    assert abs(r.post_crush_lufs - post_lufs) < 1e-9
    assert post_tp <= TRUE_PEAK_CEILING_DBTP
    assert r.post_crush_true_peak_dbfs <= TRUE_PEAK_CEILING_DBTP
    # Crush shift documented and small on this fixture.
    assert abs(r.crush_shift_lu) <= 0.1
    # S7 seam gate on the rendered (pre-crush) loop.
    assert r.seam.passed, f"seam gate failed: {r.seam}"
    # Tame fixture: no ceiling needed, hiss at the default -30 dB re bus RMS.
    assert not r.ceiling_applied
    assert r.gain_reduction_db == 0.0
    assert r.hiss_rms_db_re_bus == pytest.approx(HISS_REL_RMS_DB, abs=0.1)


def test_tanh_ceiling_only_as_safety() -> None:
    schedule = _schedule(
        gains=Gains(pad=0.6, lead=1.6, bass=0.3, hiss=1.0),
        melody=CREST_MELODY,
        bassline=None,
    )
    r = render_track(schedule)
    _print_result("tanh safety", r)
    assert r.ceiling_applied
    assert 0.0 < r.gain_reduction_db <= GR_MAX_DB
    assert r.tp_anchor_gain_db == 0.0
    _post_lufs, post_tp = _remeasure(r)
    assert post_tp <= TRUE_PEAK_CEILING_DBTP
    assert abs(r.post_crush_lufs - TARGET_I_LUFS) <= 0.7
    assert r.seam.passed, f"seam gate failed: {r.seam}"


def test_attenuate_instead_when_excess_would_break_gr_budget() -> None:
    schedule = _schedule(
        gains=Gains(pad=0.4, lead=2.5, bass=0.2, hiss=1.0),
        melody=CREST_MELODY,
        bassline=None,
    )
    r = render_track(schedule)
    _print_result("attenuate instead", r)
    # No waveshaper: GR reports 0.0; the excess is taken as linear attenuation.
    assert not r.ceiling_applied
    assert r.gain_reduction_db == 0.0
    assert r.tp_anchor_gain_db < -GR_MAX_DB
    _post_lufs, post_tp = _remeasure(r)
    assert post_tp <= TRUE_PEAK_CEILING_DBTP
    # Bus normalisation still landed on target before the anchor cut it.
    assert abs(r.bus_lufs_after_db - TARGET_I_LUFS) <= 0.5
    assert r.pre_crush_lufs == pytest.approx(
        r.bus_lufs_after_db + r.tp_anchor_gain_db + r.post_crush_gain_db, abs=0.3
    )


def test_hiss_gain_from_schedule() -> None:
    quiet = render_track(_schedule(gains=Gains(pad=1.2, lead=0.4, bass=0.8, hiss=0.0)))
    _print_result("hiss=0", quiet)
    assert math.isinf(quiet.hiss_rms_db_re_bus) and quiet.hiss_rms_db_re_bus < 0
    assert math.isinf(quiet.hiss_scale_db) and quiet.hiss_scale_db < 0

    loud = render_track(_schedule(gains=Gains(pad=1.2, lead=0.4, bass=0.8, hiss=2.0)))
    _print_result("hiss=2", loud)
    assert loud.hiss_rms_db_re_bus == pytest.approx(
        HISS_REL_RMS_DB + 20.0 * math.log10(2.0), abs=0.1
    )


def test_trim_common_applied_pre_crush() -> None:
    schedule = _schedule(gains=Gains(pad=1.2, lead=0.4, bass=0.8, hiss=1.0, trim_db=3.0))
    r = render_track(schedule)
    _print_result("trim +3 dB", r)
    assert r.trim_db == 3.0 and r.common_db == 0.0
    # Normalisation measured excl. trims; trims then shift the pre-crush mix.
    assert abs(r.bus_lufs_after_db - TARGET_I_LUFS) <= 0.5
    assert r.pre_crush_lufs == pytest.approx(TARGET_I_LUFS + 3.0, abs=0.1)
    assert abs(r.post_crush_lufs - (TARGET_I_LUFS + 3.0)) <= 0.7


def test_target_override_silence_and_validation() -> None:
    r = render_track(_schedule(), target_lufs=-20.0)
    _print_result("target -20", r)
    assert abs(r.bus_lufs_after_db - (-20.0)) <= 0.5

    with pytest.raises(ValueError, match="target_lufs"):
        render_track(_schedule(), target_lufs=math.inf)
    silent = _schedule(gains=Gains(pad=0.0, lead=0.0, bass=0.0, hiss=1.0))
    with pytest.raises(ValueError, match="silent"):
        render_track(silent)


def test_label_report_stream_and_determinism() -> None:
    stream = io.StringIO()
    first = render_track(_schedule(), report=stream)
    printed = stream.getvalue()
    print(f"render_track[report line] {printed.strip()}")
    assert HOOK_SKETCH_LABEL in printed
    assert first.label == HOOK_SKETCH_LABEL
    second = render_track(_schedule())
    np.testing.assert_array_equal(second.pcm, first.pcm)  # fresh state per call


def test_shim_reexports_render_track() -> None:
    import musso.synth.render as render_mod

    assert synth_pkg.render_track is render_mod.render_track
    assert synth_pkg.RenderedTrack is render_mod.RenderedTrack
    assert synth_pkg.HOOK_SKETCH_LABEL is render_mod.HOOK_SKETCH_LABEL
    # Starter constants pinned by #43 / DESIGN Appendix (P0.8 owns tuning).
    assert TARGET_I_LUFS == -18.0
    assert HISS_REL_RMS_DB == -30.0
    assert TRUE_PEAK_CEILING_DBTP == -1.0
    assert GR_MAX_DB == 1.5
