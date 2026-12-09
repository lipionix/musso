"""S9 (issue #39): sample-rate decision A/B, 22050 vs 44100.

Same fixture schedule (the S11 calibration fixture, ``test_calibration``
``load_schedule`` with only ``sr`` replaced) rendered at both rates
through the public synth API. Numeric gates from #39:

- alias-image FFT peaks rel. fundamental on the bell fixture
  (repo pitches MIDI 81/79, single-note ``render_bell`` renders):
  worst first-fold candidate (``sr - k*f0`` for ``k*f0`` above
  Nyquist) in a +-max(2 bins, 0.2% of ``k*f0``) band, whole-render
  Hann FFT, must be <= -40 dB at the ship SR. Candidates whose band
  would reach the nearest true harmonic (halfwidth >= sep/2 - bin)
  are unresolvable (fold lands on the harmonic series) and are
  skipped with counts printed; folds below 150 Hz are skipped (DC /
  envelope skirt, not a resolvable peak). The measurer is validated
  by synthetic controls below (clean harmonics pass, an injected
  -20 dB alias tone is detected at the right ``k``).
- S7 seam metric (``seam_metrics``) at each SR.
- render wall-time median-of-3 at each SR: #39 names no absolute
  threshold, so it is measured and printed but not asserted (a
  machine-dependent assert would flake; the C-14 extrapolation is
  PR evidence, not a gate here).

Decision rule (#39, frozen in DESIGN): ship SR flips from 22050
only if a numeric gate FAILS at 22050 while passing at 44100.
Duration-in-seconds, FFT pitch peaks, loudness and sha256 are
comparison measures, not flip gates. S11 calibration ran at 22050
before this decision (issue #41); the 22050 render sha256 must
equal the frozen self-golden (asserted), so this decision does not
invalidate #41. Optional ``resample_poly`` upsample wrapper: the
mechanical path is exercised here, but no wrapper ships in v1
(recorded in docs/DECISIONS.md).
"""

import hashlib
import importlib.util
import json
import math
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from musso.constants import SAMPLE_RATE
from musso.loudness import LoudnessMeasurement, measure_loudness
from musso.schedule import DEFAULT_SR, SegmentSchedule
from musso.synth import (
    SeamMetrics,
    SynthState,
    finalize,
    hiss_seed,
    midi_hz,
    render_bell,
    render_loop,
    seam_metrics,
)
from musso.transcription import NoteEvent

SR_LOW = 22050
SR_HIGH = 44100
ALIAS_GATE_DB = -40.0
BELL_MIDIS = (81, 79)  # repo bell fixture pitches (tests/test_voices.py)
FIXTURES = Path(__file__).parent / "fixtures"


def _calibration_module() -> Any:
    """Load tests/test_calibration.py (precedent: it loads test_voices)."""
    spec = importlib.util.spec_from_file_location(
        "musso_calibration_fixture", Path(__file__).parent / "test_calibration.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _schedule(sr: int) -> SegmentSchedule:
    """The S11 fixture schedule at ``sr`` (only the rate differs)."""
    base: SegmentSchedule = _calibration_module().load_schedule()  # pyright: ignore[reportAny]
    return replace(base, sr=sr)


def _render(schedule: SegmentSchedule) -> tuple[NDArray[np.float32], NDArray[np.int16]]:
    assert schedule.seed is not None  # derived from pcm_hash in __post_init__
    state = SynthState(seed=hiss_seed(schedule.seed), sr=schedule.sr)
    loop, _state_out = render_loop(schedule, state)
    return loop, finalize(loop)


@dataclass(frozen=True)
class _AbRender:
    loop: NDArray[np.float32]
    int16: NDArray[np.int16]
    sha256: str
    wall_median_s: float
    walls_s: tuple[float, ...]
    deterministic: bool
    seam: SeamMetrics
    loudness: LoudnessMeasurement
    peak_hz: float


_CACHE: dict[int, _AbRender] = {}


def _ab(sr: int) -> _AbRender:
    """Render the fixture at ``sr`` (median-of-3 wall time + determinism)."""
    cached = _CACHE.get(sr)
    if cached is not None:
        return cached
    schedule = _schedule(sr)
    walls: list[float] = []
    loop: NDArray[np.float32] | None = None
    int16: NDArray[np.int16] | None = None
    for _ in range(3):
        t0 = time.perf_counter()
        loop, int16 = _render(schedule)
        walls.append(time.perf_counter() - t0)
    assert loop is not None and int16 is not None
    _loop_again, int16_again = _render(schedule)
    result = _AbRender(
        loop=loop,
        int16=int16,
        sha256=hashlib.sha256(int16.astype("<i2").tobytes()).hexdigest(),
        wall_median_s=float(statistics.median(walls)),
        walls_s=tuple(walls),
        deterministic=bool(int16.tobytes() == int16_again.tobytes()),
        seam=seam_metrics(loop, sr),
        loudness=measure_loudness(int16.astype(np.float64) / 32768.0, sr),
        peak_hz=_fft_peak_hz(loop.astype(np.float64), sr),
    )
    _CACHE[sr] = result
    print(
        f"sr_ab sr={sr} samples={int16.size} dur_s={int16.size / sr:.6f} "
        f"sha256={result.sha256} wall_median3_s={result.wall_median_s:.4f} "
        f"walls={[round(w, 4) for w in walls]} deterministic={result.deterministic} "
        f"seam_pass={result.seam.passed} seam_band_pass={result.seam.band_pass} "
        f"seam_sd_pass={result.seam.second_diff_pass} "
        f"seam_sd_wrap={result.seam.second_diff_wrap:.6g} "
        f"seam_sd_p99={result.seam.second_diff_internal_p99:.6g} "
        f"seam_band_wrap={result.seam.band_rms_wrap_dbfs:.3f} "
        f"seam_band_p99={result.seam.band_rms_internal_p99_dbfs:.3f} "
        f"loud_I={result.loudness.integrated_lufs:.4f} "
        f"loud_TP={result.loudness.true_peak_dbfs:.4f} "
        f"loud_SP={result.loudness.sample_peak_dbfs:.4f} peak_hz={result.peak_hz:.3f}"
    )
    return result


def _fft_peak_hz(x: np.ndarray, sr: int) -> float:
    mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    mag[freqs < 50.0] = 0.0
    return float(freqs[int(np.argmax(mag))])


@dataclass(frozen=True)
class _AliasResult:
    worst_db: float  # -inf when no resolvable candidate
    worst_k: int
    worst_hz: float
    fund_hz: float
    candidates: int
    skipped: int


def _alias_worst(seg: NDArray[np.float64], sr: int, f0: float) -> _AliasResult:
    """Worst resolvable alias-image peak rel. fundamental (see module doc)."""
    mag = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    bin_hz = float(freqs[1] - freqs[0])
    fund_band = (freqs >= f0 * 0.97) & (freqs <= f0 * 1.03)
    fund_idx = int(np.argmax(np.where(fund_band, mag, -1.0)))
    fund = float(mag[fund_idx])
    nyq = sr / 2.0
    worst_db, worst_k, worst_hz = -math.inf, 0, 0.0
    candidates = skipped = 0
    for k in range(2, int(sr // f0) + 1):
        true_hz = k * f0
        if true_hz <= nyq:
            continue
        folded = sr - true_hz
        if folded < 150.0:
            skipped += 1
            continue
        halfwidth = max(2.0 * bin_hz, 0.002 * true_hz)
        nearest = max(1, round(folded / f0))
        sep = abs(folded - nearest * f0)
        if halfwidth >= sep / 2.0 - bin_hz:
            skipped += 1  # unresolvable: fold lands on the harmonic series
            continue
        band = (freqs >= folded - halfwidth) & (freqs <= folded + halfwidth)
        peak_idx = int(np.argmax(np.where(band, mag, -1.0)))
        rel = 20.0 * math.log10(float(mag[peak_idx]) / fund)
        candidates += 1
        if rel > worst_db:
            worst_db, worst_k, worst_hz = rel, k, float(freqs[peak_idx])
    return _AliasResult(
        worst_db=worst_db,
        worst_k=worst_k,
        worst_hz=worst_hz,
        fund_hz=float(freqs[fund_idx]),
        candidates=candidates,
        skipped=skipped,
    )


_BELL_CACHE: dict[tuple[int, int], _AliasResult] = {}


def _bell_alias(sr: int, midi: int) -> _AliasResult:
    key = (sr, midi)
    cached = _BELL_CACHE.get(key)
    if cached is not None:
        return cached
    f0 = float(midi_hz(midi))
    bell = render_bell(
        SynthState(seed=1, sr=sr),
        (NoteEvent(0.0, 0.5, midi, 1.0),),
        total_samples=2 * sr,
    )
    result = _alias_worst(np.asarray(bell, dtype=np.float64), sr, f0)
    _BELL_CACHE[key] = result
    print(
        f"sr_ab alias sr={sr} midi={midi} fund={result.fund_hz:.2f}Hz "
        f"worst={result.worst_db:.2f}dB k={result.worst_k}@{result.worst_hz:.1f}Hz "
        f"cand={result.candidates} skip={result.skipped}"
    )
    return result


def _fixture_alias_worst(sr: int) -> float:
    """Worst alias peak over the bell-fixture pitches at ``sr``."""
    worst = -math.inf
    candidates = 0
    for midi in BELL_MIDIS:
        result = _bell_alias(sr, midi)
        worst = max(worst, result.worst_db)
        candidates += result.candidates
    assert candidates > 0, f"sr={sr}: alias gate vacuous (no resolvable candidates)"
    return worst


def test_ship_sr_pinned_at_22050() -> None:
    assert SAMPLE_RATE == SR_LOW
    assert DEFAULT_SR == SR_LOW


def test_durations_and_pitch_match_at_both_rates() -> None:
    low, high = _ab(SR_LOW), _ab(SR_HIGH)
    for sr, rendered in ((SR_LOW, low), (SR_HIGH, high)):
        assert rendered.loop.size / sr == 8.0
        assert rendered.loop.size == _schedule(sr).loop_length_samples
    assert abs(low.peak_hz - high.peak_hz) <= 0.25  # 8 s FFT bin = 0.125 Hz
    for midi in BELL_MIDIS:
        f0 = float(midi_hz(midi))
        for sr in (SR_LOW, SR_HIGH):
            fund_hz = _bell_alias(sr, midi).fund_hz
            assert abs(fund_hz - f0) <= 0.01 * f0
        delta = abs(_bell_alias(SR_LOW, midi).fund_hz - _bell_alias(SR_HIGH, midi).fund_hz)
        assert delta <= 1.0, f"midi {midi}: fund peak delta {delta:g} Hz"


def test_alias_gate_fixture_bells_both_rates() -> None:
    for sr in (SR_LOW, SR_HIGH):
        worst = _fixture_alias_worst(sr)
        print(f"sr_ab alias_gate sr={sr} worst={worst:.2f}dB gate<={ALIAS_GATE_DB:g}dB")
        assert worst <= ALIAS_GATE_DB


def test_alias_measurer_synthetic_controls() -> None:
    """Validity: clean harmonics pass; a -20 dB alias tone is detected."""
    f0 = 784.0  # MIDI 79 fixture pitch
    for sr in (SR_LOW, SR_HIGH):
        t = np.arange(2 * sr, dtype=np.float64) / sr
        clean = (
            np.sin(2.0 * np.pi * f0 * t)
            + 0.1 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.0316 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
        clean_result = _alias_worst(clean, sr, f0)
        print(f"sr_ab alias_control sr={sr} clean_worst={clean_result.worst_db:.2f}dB")
        assert clean_result.worst_db <= -60.0
        k_alias = 20 if sr == SR_LOW else 40
        alias_hz = sr - k_alias * f0
        injected = np.sin(2.0 * np.pi * f0 * t) + 0.1 * np.sin(2.0 * np.pi * alias_hz * t)
        alias_result = _alias_worst(injected, sr, f0)
        print(
            f"sr_ab alias_control sr={sr} injected={alias_result.worst_db:.2f}dB "
            f"k={alias_result.worst_k} (want k={k_alias})"
        )
        assert alias_result.worst_k == k_alias
        assert abs(alias_result.worst_db - (-20.0)) <= 1.0


def test_seam_gate_both_rates() -> None:
    for sr in (SR_LOW, SR_HIGH):
        seam = _ab(sr).seam
        assert seam.passed, f"sr={sr}: seam gate failed: {seam}"


def test_loudness_comparison_both_rates() -> None:
    low, high = _ab(SR_LOW).loudness, _ab(SR_HIGH).loudness
    for rendered in (low, high):
        assert math.isfinite(rendered.integrated_lufs)
        assert rendered.true_peak_dbfs <= 1.0
    delta = abs(low.integrated_lufs - high.integrated_lufs)
    print(f"sr_ab loudness delta_I={delta:.4f} LU")
    assert delta <= 0.5


def test_sha256_determinism_and_self_golden_continuity() -> None:
    low, high = _ab(SR_LOW), _ab(SR_HIGH)
    assert low.deterministic and high.deterministic
    assert low.int16.size == 176_400
    assert high.int16.size == 352_800
    assert low.sha256 != high.sha256
    frozen = json.loads((FIXTURES / "self_golden.json").read_text(encoding="utf-8"))
    assert low.sha256 == frozen["int16"]["sha256"], "S11 self-golden must not change"


def test_wall_time_median_of_3_reported() -> None:
    for sr in (SR_LOW, SR_HIGH):
        rendered = _ab(sr)
        assert rendered.wall_median_s > 0.0 and math.isfinite(rendered.wall_median_s)
        print(
            f"sr_ab wall sr={sr} median3={rendered.wall_median_s:.4f}s "
            f"all={[round(w, 4) for w in rendered.walls_s]}"
        )


def test_resample_poly_upsample_path_mechanical() -> None:
    """C-30 fallback path works; no wrapper ships in v1 (decision record)."""
    from scipy.signal import resample_poly  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]  # lazy

    loop = _ab(SR_LOW).loop.astype(np.float64)
    up = np.asarray(resample_poly(loop, 2, 1, axis=0), dtype=np.float64)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    assert up.size == 2 * loop.size == 352_800
    native = measure_loudness(loop, SR_LOW).integrated_lufs
    upsampled = measure_loudness(up, SR_HIGH).integrated_lufs
    print(f"sr_ab upsample loud_I native={native:.4f} upsampled={upsampled:.4f}")
    assert abs(upsampled - native) <= 0.5


def test_decision_rule_outcome_pins_22050() -> None:
    """#39 rule: flip only if a gate fails at 22050 while passing at 44100."""
    gates: dict[int, bool] = {}
    for sr in (SR_LOW, SR_HIGH):
        alias_pass = _fixture_alias_worst(sr) <= ALIAS_GATE_DB
        seam_pass = _ab(sr).seam.passed
        gates[sr] = alias_pass and seam_pass
        print(f"sr_ab gate sr={sr} alias_pass={alias_pass} seam_pass={seam_pass}")
    derived_ship = SR_HIGH if (not gates[SR_LOW] and gates[SR_HIGH]) else SR_LOW
    print(f"sr_ab decision derived_ship_sr={derived_ship}")
    assert derived_ship == SAMPLE_RATE == SR_LOW
