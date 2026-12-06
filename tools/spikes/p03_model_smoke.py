"""P0.3 (#4) model smoke spike: load staged nmp.onnx, dump IO metadata verbatim.

T2.2 (#24) consumes the printed metadata; do not hand-edit shapes elsewhere.
Run: uv run python tools/spikes/p03_model_smoke.py
"""

import hashlib
import sys
import time
from pathlib import Path

_t0 = time.perf_counter()
import numpy as np  # noqa: E402

_t1 = time.perf_counter()
import onnxruntime as ort  # noqa: E402

ORT_IMPORT_S = time.perf_counter() - _t1
NUMPY_IMPORT_S = _t1 - _t0

MODEL_PATH = Path(__file__).resolve().parents[2] / "src" / "musso" / "models" / "nmp.onnx"
EXPECTED_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
SAMPLE_RATE = 22050
TONE_SECONDS = 2.0


def harmonic_tone(n_samples: int) -> np.ndarray:
    t = np.arange(n_samples) / SAMPLE_RATE
    tone = sum(
        amp * np.sin(2 * np.pi * freq * t)
        for freq, amp in [(220.0, 0.5), (440.0, 0.25), (660.0, 0.125), (880.0, 0.0625)]
    )
    return tone.astype(np.float32)


def main() -> int:
    sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    print(f"model_path={MODEL_PATH}")
    print(f"model_sha256={sha}")
    if sha != EXPECTED_SHA256:
        print(f"error: sha256 mismatch, expected {EXPECTED_SHA256}", file=sys.stderr)
        return 1

    print(f"numpy_version={np.__version__}")
    print(f"onnxruntime_version={ort.__version__}")
    print(f"numpy_import_s={NUMPY_IMPORT_S:.3f}")
    print(f"onnxruntime_import_s={ORT_IMPORT_S:.3f}")

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    for meta in inputs:
        print(f"input name={meta.name} shape={meta.shape} type={meta.type}")
    for meta in outputs:
        print(f"output name={meta.name} shape={meta.shape} type={meta.type}")

    spec = inputs[0]
    batch = spec.shape[0] if isinstance(spec.shape[0], int) else 1
    window = spec.shape[1]
    if not isinstance(window, int):
        print(f"error: dynamic window dim in {spec.shape}", file=sys.stderr)
        return 1

    tone = harmonic_tone(int(TONE_SECONDS * SAMPLE_RATE))
    if len(tone) >= window:
        tone = tone[:window]
    else:
        tone = np.pad(tone, (0, window - len(tone)))
    audio = tone.reshape(batch, window, 1) if len(spec.shape) == 3 else tone.reshape(batch, window)
    print(f"tone_seconds={TONE_SECONDS} sample_rate={SAMPLE_RATE} window_samples={window}")

    results = session.run(None, {spec.name: audio})
    for meta, value in zip(outputs, results, strict=True):
        print(f"run_output name={meta.name} shape={list(value.shape)} dtype={value.dtype}")
        if not np.isfinite(value).all():
            print(f"error: non-finite values in {meta.name}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
