"""P0.5 RMVPE spike (#6). Throwaway, deletable; NOT production code.

Trigger (recorded before this run): P0.7 (#7, PR #66) BP-only results on the
P0.2 fixtures — hook-hit IoU>=0.5: 9/10 PASS, note-F1>=0.5: 1/10 FAIL. Issue
#6 fires iff hook recall <ceil(0.8n) OR the note-F1 gate fails -> fired.

Question: does a monophonic vocal-F0 tracker (RMVPE ONNX) beat Basic Pitch
notes under the IDENTICAL P0.2 metrics, on the identical rank-1 segment?

Stated recipes (frozen for this spike, before the run):
- Weights: HF lj1995/VoiceConversionWebUI `rmvpe.onnx` (361688443 bytes,
  sha256 5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd,
  == HF x-linked-etag) fetched to the XDG cache, never the repo. Session IO
  dumped from the model: input [1,128,time] float, output [_,_,360] float.
- Preprocessing/decode parameters replicate the RVC reference RMVPE
  implementation (infer/lib/rmvpe.py: MelSpectrogram + RMVPE.decode),
  rewritten here with numpy/scipy only: resample 22050->16000
  (resample_poly 320/441); STFT hann(win 1024, periodic), hop 160, reflect
  centre pad 512, magnitude; HTK mel filterbank (128 bins, 30-8000 Hz,
  Slaney norm); log-clamp at 1e-5; time padded to a multiple of 32 frames.
  Decode: local-average cents over +-4 pitch bins (bin = 20 cents, offset
  1997.3794084376191), frame unvoiced when max salience <= 0.03,
  f0 = 10 * 2^(cents/1200) Hz. Frame dt = 160/16000 = 10 ms.
- Median filter (own spike choice, recorded): per voiced frame, median of
  voiced f0 within +-2 frames.
- Note segmentation (own glue per #6 scope): contiguous voiced runs, split
  where consecutive median-filtered frames jump >= 0.7 st, drop runs
  < 80 ms (8 frames); note midi = round(median midi of run).
- Metrics IDENTICAL to P0.7: segment = P0.7 rank-1 candidate (same chroma
  recipe); note-F1 via tools/note_f1.py, predicted notes with start inside
  the GT hook vs GT notes with start inside the GT hook; BPM from decoded
  note onset-train autocorrelation (tools/spikes/p07 estimate_bpm, no
  octave fold); bar = 4*60/est_bpm vs GT hook/2. A diagnostic second pair
  (BP and RMVPE both run on the GT-hook segment itself) isolates
  transcription from segment error; the rank-1 pair is the A/B verdict.
- Decision rule (recorded before the run): adopt dual-source only if RMVPE
  rank-1 note-F1 gate count (>=0.5 on >=ceil(0.7n) fixtures) beats BP's AND
  RMVPE does not regress the BPM/bar gate counts; BP-only if it loses or
  ties within noise; defer vocal-led (contour honesty labels) if RMVPE
  wins only on the GT-hook diagnostic but not on rank-1 segments.

Run: MUSSO_CACHE_DIR=<dir-with-bench-fixtures> uv run python \
    tools/spikes/p05_rmvpe_spike.py
Model path: $RMVPE_MODEL_PATH or ~/.cache/musso/models/rmvpe.onnx.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_ref import iou  # noqa: E402
from gen_fixtures import bench_dir  # noqa: E402
from note_f1 import Note, note_f1  # noqa: E402
from p07_prototype import (  # noqa: E402
    bp_outputs,
    chroma_blocks,
    decode_notes,
    estimate_bpm,
    load_wav,
    top_candidates,
)

SAMPLE_RATE = 22050
RMVPE_SR = 16000
HOP = 160
WIN = 1024
N_MELS = 128
FMIN, FMAX = 30.0, 8000.0
LOG_CLAMP = 1e-5
CENTS_OFFSET = 1997.3794084376191
CENTS_STEP = 20.0
VOICING_THRED = 0.03
MEDIAN_HALF = 2
SPLIT_ST = 0.7
MIN_NOTE_FRAMES = 8  # 80 ms at 10 ms/frame
FRAME_DT = HOP / RMVPE_SR
BP_MODEL_PATH = Path(__file__).resolve().parents[2] / "src" / "musso" / "models" / "nmp.onnx"


def rmvpe_model_path() -> Path:
    override = os.environ.get("RMVPE_MODEL_PATH")
    if override:
        return Path(override)
    cache = os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    return Path(cache) / "musso" / "models" / "rmvpe.onnx"


def mel_filterbank() -> np.ndarray:
    """HTK mel filterbank (128 x 513), Slaney-normed. Own implementation."""

    def hz_to_mel(f: float) -> float:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    bin_freqs = np.fft.rfftfreq(WIN, d=1.0 / RMVPE_SR)
    weights = np.zeros((N_MELS, len(bin_freqs)), dtype=np.float64)
    for i in range(N_MELS):
        left, centre, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (bin_freqs - left) / (centre - left)
        down = (right - bin_freqs) / (right - centre)
        weights[i] = np.maximum(0.0, np.minimum(up, down))
    enorm = 2.0 / (hz_points[2:] - hz_points[:-2])
    return (weights * enorm[:, None]).astype(np.float32)


def stft_magnitude(audio16k: np.ndarray) -> np.ndarray:
    """Centred STFT magnitude (513 x T): reflect pad WIN/2, periodic hann."""
    padded = np.pad(audio16k, WIN // 2, mode="reflect")
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN) / WIN)
    frames = np.lib.stride_tricks.sliding_window_view(padded, WIN)[::HOP]
    spec = np.fft.rfft(frames * window, axis=1)
    return np.abs(spec).T.astype(np.float32)


def decode_f0(salience: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local-average cents decode. salience: (T, 360). -> (f0_hz, voicing)."""
    cents_map = np.pad(CENTS_OFFSET + CENTS_STEP * np.arange(360), (4, 4))
    padded = np.pad(salience, ((0, 0), (4, 4)))
    centre = np.argmax(salience, axis=1) + 4
    starts = centre - 4
    gathered = np.stack([padded[i, starts[i] : starts[i] + 9] for i in range(len(centre))])
    weights = gathered.sum(axis=1)
    weighted = (gathered * cents_map[starts[:, None] + np.arange(9)]).sum(axis=1)
    cents = np.where(weights > 0, weighted / np.maximum(weights, 1e-12), 0.0)
    voicing = salience.max(axis=1)
    cents = np.where(voicing <= VOICING_THRED, 0.0, cents)
    f0 = 10.0 * (2.0 ** (cents / 1200.0))
    f0[cents == 0.0] = 0.0
    return f0, voicing


def rmvpe_f0(session: ort.InferenceSession, audio: np.ndarray) -> np.ndarray:
    """22050 Hz float32 audio -> f0 track (T,) @100 fps, 0 = unvoiced."""
    audio16k = resample_poly(audio, 320, 441).astype(np.float32)
    mel = mel_filterbank() @ stft_magnitude(audio16k)
    log_mel = np.log(np.maximum(mel, LOG_CLAMP))
    n_frames = log_mel.shape[1]
    n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
    if n_pad > 0:
        log_mel = np.pad(log_mel, ((0, 0), (0, n_pad)))
    hidden = session.run(None, {"input": log_mel[None, :, :]})[0][0]
    f0, _ = decode_f0(hidden[:n_frames].astype(np.float64))
    return f0


def median_voiced(f0: np.ndarray) -> np.ndarray:
    out = np.zeros_like(f0)
    for i in range(len(f0)):
        if f0[i] <= 0:
            continue
        window = f0[max(0, i - MEDIAN_HALF) : i + MEDIAN_HALF + 1]
        out[i] = np.median(window[window > 0])
    return out


def segment_notes(f0: np.ndarray, offset_s: float) -> list[Note]:
    """Voiced runs -> notes; split on >=0.7 st consecutive jumps; min 80 ms."""
    notes: list[Note] = []
    run: list[int] = []

    def flush(run_idx: list[int]) -> None:
        if len(run_idx) < MIN_NOTE_FRAMES:
            return
        midis = 69.0 + 12.0 * np.log2(f0[run_idx] / 440.0)
        notes.append(
            Note(
                start_s=offset_s + run_idx[0] * FRAME_DT,
                end_s=offset_s + (run_idx[-1] + 1) * FRAME_DT,
                midi=int(round(float(np.median(midis)))),
            )
        )

    prev_cents: float | None = None
    for i, value in enumerate(f0):
        if value <= 0:
            flush(run)
            run, prev_cents = [], None
            continue
        cents = 1200.0 * np.log2(value / 440.0)
        if run and prev_cents is not None and abs(cents - prev_cents) >= SPLIT_ST * 100.0:
            flush(run)
            run = []
        run.append(i)
        prev_cents = cents
    flush(run)
    return notes


def f1_in_hook(gt: list[Note], pred: list[Note]) -> float:
    return note_f1(gt, pred)[2]


def main() -> int:
    directory = bench_dir()
    model_path = rmvpe_model_path()
    if not directory.is_dir():
        print(f"error: {directory} missing; run gen_fixtures first", file=sys.stderr)
        return 1
    if not model_path.is_file():
        print(f"error: RMVPE model missing at {model_path}", file=sys.stderr)
        return 1
    bp_session = ort.InferenceSession(str(BP_MODEL_PATH), providers=["CPUExecutionProvider"])
    rm_session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    print("P0.5 RMVPE spike (#6) vs BP (#7 recipe), identical metrics/segments")
    print("id style/wave | hook_iou | BP_f1 RM_f1 (rank-1) | BP_f1 RM_f1 (GT hook)")
    print("                | BP_bpm_err RM_bpm_err | BP_bar_err RM_bar_err | notes BP/RM")
    rows = []
    for json_path in sorted(directory.glob("*.json")):
        gt = json.loads(json_path.read_text())
        fid = gt["id"]
        hook_gt = (float(gt["hook_interval_s"][0]), float(gt["hook_interval_s"][1]))
        gt_bar = (hook_gt[1] - hook_gt[0]) / 2.0
        gt_bpm = float(gt["bpm"])
        audio = load_wav(directory / f"{fid}.wav")
        cand = top_candidates(chroma_blocks(audio))[0]
        seg = audio[int(round(cand[0] * SAMPLE_RATE)) : int(round(cand[1] * SAMPLE_RATE))]
        gt_notes = [
            Note(float(n["start_s"]), float(n["end_s"]), int(n["midi"])) for n in gt["notes"]
        ]
        gt_in_hook = [n for n in gt_notes if hook_gt[0] <= n.start_s < hook_gt[1]]

        def score_bp(segment: np.ndarray, offset: float) -> list[Note]:
            return decode_notes(bp_outputs(bp_session, segment), offset)

        def score_rm(segment: np.ndarray, offset: float) -> list[Note]:
            return segment_notes(median_voiced(rmvpe_f0(rm_session, segment)), offset)

        bp_rank1 = score_bp(seg, cand[0])
        rm_rank1 = score_rm(seg, cand[0])

        def in_hook(notes: list[Note], hook: tuple[float, float] = hook_gt) -> list[Note]:
            return [n for n in notes if hook[0] <= n.start_s < hook[1]]

        bp_f1 = f1_in_hook(gt_in_hook, in_hook(bp_rank1))
        rm_f1 = f1_in_hook(gt_in_hook, in_hook(rm_rank1))
        hook_seg = audio[
            int(round(hook_gt[0] * SAMPLE_RATE)) : int(round(hook_gt[1] * SAMPLE_RATE))
        ]
        bp_gt_f1 = f1_in_hook(gt_in_hook, in_hook(score_bp(hook_seg, hook_gt[0])))
        rm_gt_notes = score_rm(hook_seg, hook_gt[0])
        rm_gt_f1 = f1_in_hook(gt_in_hook, in_hook(rm_gt_notes))

        def rel(notes: list[Note], offset: float) -> list[Note]:
            return [Note(n.start_s - offset, n.end_s - offset, n.midi) for n in notes]

        est = {}
        for label, notes in (("bp", bp_rank1), ("rm", rm_rank1)):
            est[label] = estimate_bpm(rel(notes, cand[0]), len(seg) / SAMPLE_RATE)
        errs = {}
        for label in ("bp", "rm"):
            e = est[label]
            errs[label] = (
                abs(e - gt_bpm) / gt_bpm * 100.0 if e is not None else None,
                abs(4 * 60.0 / e - gt_bar) / gt_bar * 100.0 if e is not None else None,
            )
        hook_iou = iou((cand[0], cand[1]), hook_gt)
        rows.append(
            {
                "fid": fid,
                "style": gt["style"],
                "hook_iou": hook_iou,
                "bp_f1": bp_f1,
                "rm_f1": rm_f1,
                "bp_gt_f1": bp_gt_f1,
                "rm_gt_f1": rm_gt_f1,
                "bp_bpm_err": errs["bp"][0],
                "rm_bpm_err": errs["rm"][0],
                "bp_bar_err": errs["bp"][1],
                "rm_bar_err": errs["rm"][1],
                "bp_notes": len(bp_rank1),
                "rm_notes": len(rm_rank1),
            }
        )
        r = rows[-1]
        print(
            f"{fid} {r['style']}/{gt['wave']} | {hook_iou:.3f} | {bp_f1:.3f} {rm_f1:.3f}"
            f" | {bp_gt_f1:.3f} {rm_gt_f1:.3f} |"
            f" {r['bp_bpm_err'] if r['bp_bpm_err'] is None else round(r['bp_bpm_err'], 2)}"
            f" {r['rm_bpm_err'] if r['rm_bpm_err'] is None else round(r['rm_bpm_err'], 2)} |"
            f" {r['bp_bar_err'] if r['bp_bar_err'] is None else round(r['bp_bar_err'], 2)}"
            f" {r['rm_bar_err'] if r['rm_bar_err'] is None else round(r['rm_bar_err'], 2)}"
            f" | {len(bp_rank1)}/{len(rm_rank1)}"
        )

    def gate(key: str, need: float) -> int:
        return sum(1 for r in rows if r[key] is not None and r[key] >= need)  # type: ignore[operator]

    def gate_err(key: str) -> int:
        return sum(1 for r in rows if r[key] is not None and r[key] <= 2.0)  # type: ignore[operator]

    vocal = [r for r in rows if r["style"] == "vocal-like"]
    print(f"tracks: {len(rows)}/10")
    print(
        f"note-F1>=0.5 rank-1: BP {gate('bp_f1', 0.5)}/10 RM {gate('rm_f1', 0.5)}/10"
        f" (need >=7/10); vocal subset: BP"
        f" {sum(1 for r in vocal if r['bp_f1'] >= 0.5)}/{len(vocal)} RM"
        f" {sum(1 for r in vocal if r['rm_f1'] >= 0.5)}/{len(vocal)}"
    )
    print(
        f"note-F1>=0.5 GT-hook diagnostic: BP {gate('bp_gt_f1', 0.5)}/10"
        f" RM {gate('rm_gt_f1', 0.5)}/10; vocal subset BP"
        f" {sum(1 for r in vocal if r['bp_gt_f1'] >= 0.5)}/{len(vocal)} RM"
        f" {sum(1 for r in vocal if r['rm_gt_f1'] >= 0.5)}/{len(vocal)}"
    )
    print(
        f"bpm within 2%: BP {gate_err('bp_bpm_err')}/10 RM {gate_err('rm_bpm_err')}/10;"
        f" bar within 2%: BP {gate_err('bp_bar_err')}/10 RM {gate_err('rm_bar_err')}/10"
    )
    print(f"all hook_iou>=0.5: {sum(1 for r in rows if r['hook_iou'] >= 0.5)}/10 (segment shared)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
