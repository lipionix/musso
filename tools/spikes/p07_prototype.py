"""P0.7 throwaway prototype pipeline spike (#7). deletable; NOT production code.

Pipeline: coarse chroma -> top-3 segment candidates (recurrence) -> rank-1
segment through Basic Pitch ONNX (own minimal glue, P0.3 metadata) -> the
four P0.2 metrics vs ground truth. Correctness bar = metric honesty.

Stated recipes (frozen for this spike; DESIGN pins only the STFT params
n_fft=4096/hop=1024 and 0.5 s aggregation, not the chroma mapping):
- Chroma: scipy.signal.stft (hann, nperseg=4096, hop=1024), bin magnitudes
  in 55-3520 Hz summed by nearest-MIDI pitch class (MIDI 36-96), L1-normalised
  per frame, averaged into 0.5 s blocks, renormalised.
- Candidates: multi-scale windows of 7/8/10 blocks (3.5/4/5 s; fixture hooks
  are 2 bars, i.e. ~3.4-5.8 s). Score(window i) = max over j>=i+4 blocks of
  mean per-block chroma cosine between windows i and j. Greedy top-3,
  suppressing any overlapping candidate. Rank-1 feeds the rest.
- BP glue: windows of 43844 samples @22050 Hz (P0.3 metadata), step
  43844-7680, 3840 leading zero pad, 15 frames trimmed at each window edge,
  outputs requested as note/onset/contour = StatefulPartitionedCall:1/:2/:0.
  Frame dt = 43844/172 samples (172 = actual output frames per window).
- BP decode (own, throwaway): start = onset>0.5 and note>0.3 at same frame/
  pitch (pitch index 0..87 -> MIDI 21..108); extend while note>0.3, stop at
  next onset>0.5 same pitch; drop notes <3 frames. No contour/melodia trick.
- Note-F1: predicted notes (rank-1 segment) with start inside the GT hook
  vs GT notes with start inside the GT hook, via tools/note_f1.py.
- BPM: autocorrelation of decoded-note onset train (10 ms bins, segment
  only), lag search 40-200 BPM, argmax wins (octaves not folded).
- Bar: est_bar_s = 4*60/est_bpm vs gt_bar_s = GT hook duration/2 (hook is
  exactly 2 bars); for drift fixture f10 this is the drift-averaged bar
  over beats 16-24, not the nominal 240/bpm.

Run: MUSSO_CACHE_DIR=<dir-with-bench-fixtures> uv run python \
    tools/spikes/p07_prototype.py
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import stft

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_ref import iou  # noqa: E402
from gen_fixtures import bench_dir  # noqa: E402
from note_f1 import Note, note_f1  # noqa: E402

SAMPLE_RATE = 22050
BLOCK_S = 0.5
WINDOW_BLOCKS = (7, 8, 10)
MODEL_PATH = Path(__file__).resolve().parents[2] / "src" / "musso" / "models" / "nmp.onnx"
BP_WINDOW_SAMPLES = 43844
BP_OVERLAP_SAMPLES = 7680
BP_TRIM_FRAMES = 15
ONSET_THRESH = 0.5
FRAME_THRESH = 0.3
MIN_NOTE_FRAMES = 3
BPM_MIN, BPM_MAX = 40.0, 200.0


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1:
            raise ValueError(f"{path.name}: expected mono {SAMPLE_RATE} Hz WAV")
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def chroma_blocks(audio: np.ndarray) -> np.ndarray:
    freqs, times, spec = stft(
        audio,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=4096,
        noverlap=4096 - 1024,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(spec)
    keep = (freqs >= 55.0) & (freqs <= 3520.0)
    midi = np.full(len(freqs), -1)
    midi[keep] = np.round(69 + 12 * np.log2(freqs[keep] / 440.0)).astype(int)
    chroma = np.zeros((12, mag.shape[1]))
    for pc in range(12):
        sel = keep & (midi % 12 == pc) & (midi >= 36) & (midi <= 96)
        if sel.any():
            chroma[pc] = mag[sel].sum(axis=0)
    sums = chroma.sum(axis=0)
    sums[sums == 0.0] = 1.0
    chroma = chroma / sums
    n_blocks = int(np.ceil(times[-1] / BLOCK_S)) if len(times) else 0
    blocks = np.zeros((n_blocks, 12))
    for i in range(n_blocks):
        sel = (times >= i * BLOCK_S) & (times < (i + 1) * BLOCK_S)
        if sel.any():
            blocks[i] = chroma[:, sel].mean(axis=1)
    norms = blocks.sum(axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return blocks / norms


def top_candidates(blocks: np.ndarray) -> list[tuple[float, float, float]]:
    n = len(blocks)
    pool: list[tuple[float, float, float, int]] = []  # start_s, end_s, score, -start tiebreak
    for width in WINDOW_BLOCKS:
        for i in range(n - width + 1):
            best = -2.0
            win_i = blocks[i : i + width]
            for j in range(i + 4, n - width + 1):
                win_j = blocks[j : j + width]
                num = (win_i * win_j).sum(axis=1)
                den = np.linalg.norm(win_i, axis=1) * np.linalg.norm(win_j, axis=1)
                score = float(np.where(den > 0, num / np.maximum(den, 1e-12), 0.0).mean())
                best = max(best, score)
            pool.append((i * BLOCK_S, (i + width) * BLOCK_S, best, i))
    pool.sort(key=lambda c: (-c[2], c[3], c[1]))
    picked: list[tuple[float, float, float]] = []
    for start, end, score, _ in pool:
        if any(start < p_end and end > p_start for p_start, p_end, _ in picked):
            continue
        picked.append((start, end, score))
        if len(picked) == 3:
            break
    return picked


def bp_outputs(session: ort.InferenceSession, audio: np.ndarray) -> dict[str, np.ndarray]:
    names = [
        "StatefulPartitionedCall:1",
        "StatefulPartitionedCall:2",
        "StatefulPartitionedCall:0",
    ]
    keys = ("note", "onset", "contour")
    padded = np.concatenate([np.zeros(BP_OVERLAP_SAMPLES // 2, dtype=np.float32), audio])
    step = BP_WINDOW_SAMPLES - BP_OVERLAP_SAMPLES
    collected: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for start in range(0, len(padded), step):
        window = padded[start : start + BP_WINDOW_SAMPLES]
        if len(window) < BP_WINDOW_SAMPLES:
            window = np.pad(window, (0, BP_WINDOW_SAMPLES - len(window)))
        results = session.run(names, {"serving_default_input_2:0": window.reshape(1, -1, 1)})
        for key, value in zip(keys, results, strict=True):
            collected[key].append(value[0])
    frame_dt = BP_WINDOW_SAMPLES / collected["note"][0].shape[0] / SAMPLE_RATE
    out: dict[str, np.ndarray] = {}
    for key, parts in collected.items():
        merged = np.concatenate(parts)[BP_TRIM_FRAMES:-BP_TRIM_FRAMES]
        n_frames = int(np.floor(len(audio) / SAMPLE_RATE / frame_dt))
        out[key] = merged[:n_frames]
    out["_frame_dt"] = np.array([frame_dt])
    return out


def decode_notes(outputs: dict[str, np.ndarray], offset_s: float) -> list[Note]:
    note = outputs["note"]
    onset = outputs["onset"]
    frame_dt = float(outputs["_frame_dt"][0])
    notes: list[Note] = []
    n_frames, n_pitches = note.shape
    for pitch in range(n_pitches):
        t = 0
        while t < n_frames:
            if onset[t, pitch] > ONSET_THRESH and note[t, pitch] > FRAME_THRESH:
                end = t + 1
                while end < n_frames and note[end, pitch] > FRAME_THRESH:
                    if onset[end, pitch] > ONSET_THRESH:
                        break
                    end += 1
                if end - t >= MIN_NOTE_FRAMES:
                    notes.append(
                        Note(
                            start_s=offset_s + t * frame_dt,
                            end_s=offset_s + end * frame_dt,
                            midi=21 + pitch,
                        )
                    )
                t = max(end, t + 1)
            else:
                t += 1
    return sorted(notes, key=lambda n: (n.start_s, n.midi))


def estimate_bpm(notes: list[Note], duration_s: float) -> float | None:
    if len(notes) < 3 or duration_s <= 0:
        return None
    bin_s = 0.01
    n_bins = int(np.ceil(duration_s / bin_s))
    train = np.zeros(n_bins)
    for note in notes:
        idx = int(round((note.start_s) / bin_s))
        if 0 <= idx < n_bins:
            train[idx] += 1.0
    train = train - train.mean()
    corr = np.correlate(train, train, mode="full")[n_bins - 1 :]
    min_lag = int(round(60.0 / BPM_MAX / bin_s))
    max_lag = int(round(60.0 / BPM_MIN / bin_s))
    if max_lag >= len(corr):
        return None
    lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
    return 60.0 / (lag * bin_s)


def main() -> int:
    directory = bench_dir()
    if not directory.is_dir():
        print(
            f"error: {directory} missing; run tools/spikes/gen_fixtures.py first", file=sys.stderr
        )
        return 1
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    print("P0.7 prototype spike (throwaway, tools/spikes only)")
    print(
        "recipe: STFT n_fft=4096 hop=1024 (DESIGN-pinned params only); chroma"
        " 55-3520Hz nearest-MIDI pc-sum, 0.5s blocks (own); candidates"
        " multi-scale 3.5/4/5s recurrence top-3 (own); BP own glue, segment=rank-1;"
        " note-F1 in GT hook; BPM onset-autocorr argmax 40-200 (no octave fold);"
        " bar=4*60/est_bpm vs GT hook/2"
    )
    print("id style/wave gt_bpm est_bpm bpm_err% hook_iou note_f1 bar_err% cand notes classify")
    counts = {"hook": 0, "note": 0, "bpm": 0, "bar": 0}
    rows = 0
    for json_path in sorted(directory.glob("*.json")):
        gt = json.loads(json_path.read_text())
        fid = gt["id"]
        rows += 1
        hook_gt = (float(gt["hook_interval_s"][0]), float(gt["hook_interval_s"][1]))
        gt_bpm = float(gt["bpm"])
        gt_bar = (hook_gt[1] - hook_gt[0]) / 2.0
        try:
            audio = load_wav(directory / f"{fid}.wav")
            candidates = top_candidates(chroma_blocks(audio))
            cand = candidates[0]
            seg_start = int(round(cand[0] * SAMPLE_RATE))
            seg_end = int(round(cand[1] * SAMPLE_RATE))
            segment = audio[seg_start:seg_end]
            outputs = bp_outputs(session, segment)
            pred_all = decode_notes(outputs, cand[0])
            rel_notes = [Note(n.start_s - cand[0], n.end_s - cand[0], n.midi) for n in pred_all]
            est_bpm = estimate_bpm(rel_notes, len(segment) / SAMPLE_RATE)
            hook_iou = iou((cand[0], cand[1]), hook_gt)
            pred_in_hook = [n for n in pred_all if hook_gt[0] <= n.start_s < hook_gt[1]]
            gt_in_hook = [
                Note(float(n["start_s"]), float(n["end_s"]), int(n["midi"]))
                for n in gt["notes"]
                if hook_gt[0] <= float(n["start_s"]) < hook_gt[1]
            ]
            _, _, f1 = note_f1(gt_in_hook, pred_in_hook)
            bpm_err = abs(est_bpm - gt_bpm) / gt_bpm * 100.0 if est_bpm is not None else None
            bar_err = (
                abs(4 * 60.0 / est_bpm - gt_bar) / gt_bar * 100.0 if est_bpm is not None else None
            )
            hook_ok = hook_iou >= 0.5
            note_ok = f1 >= 0.5
            bpm_ok = bpm_err is not None and bpm_err <= 2.0
            bar_ok = bar_err is not None and bar_err <= 2.0
            counts["hook"] += int(hook_ok)
            counts["note"] += int(note_ok)
            counts["bpm"] += int(bpm_ok)
            counts["bar"] += int(bar_ok)
            labels: list[str] = []
            if not hook_ok:
                labels.append("segment")
            if not note_ok:
                labels.append("vocal" if gt["style"] == "vocal-like" else "instrumental")
            if not bpm_ok or not bar_ok:
                labels.append("tempo")
            print(
                f"{fid} {gt['style']}/{gt['wave']} {gt_bpm:g} "
                f"{est_bpm if est_bpm is None else round(est_bpm, 2)} "
                f"{bpm_err if bpm_err is None else round(bpm_err, 2)} "
                f"{round(hook_iou, 3)} {round(f1, 3)} "
                f"{bar_err if bar_err is None else round(bar_err, 2)} "
                f"[{cand[0]:.1f},{cand[1]:.1f}] {len(pred_all)} "
                f"{','.join(labels) if labels else '-'}"
            )
        except Exception as exc:  # honest per-track failure, table stays complete
            print(
                f"{fid} {gt.get('style', '?')}/{gt.get('wave', '?')} {gt_bpm:g} None None"
                f" 0.0 0.0 None [error] 0 segment,tempo ERROR {exc}"
            )
    print(f"tracks: {rows}/10")
    for name, key, need in (
        ("hook-hit IoU>=0.5", "hook", 8),
        ("note-F1>=0.5", "note", 7),
        ("bpm within 2% (octave=fail)", "bpm", 8),
        ("bar-length within 2%", "bar", 8),
    ):
        verdict = "PASS" if counts[key] >= need else "FAIL"
        print(f"gate {name}: {counts[key]}/10 (need >={need}/10) {verdict}")
    print("f10: gt_bar=(hook_end-hook_start)/2 over drift beats 16-24, not nominal 240/84")
    print("promotion: A1/A2/T2.2 rewrite (not copy) from this spike, then delete spike")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
