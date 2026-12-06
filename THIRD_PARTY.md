# Third-party notices

Musso uses two third-party model weights: the Basic Pitch ONNX model
vendored below, and the RMVPE ONNX model fetched to the XDG cache (never
vendored; see its section below). T2.1 (#23) wrote the Basic Pitch
section; T2.5 (#27) added the RMVPE section. The `basic-pitch` pip
package is **not** a runtime dependency; only its model weights are vendored
and Musso runs them with its own onnxruntime glue.

## Basic Pitch model (`src/musso/models/nmp.onnx`)

- File: `src/musso/models/nmp.onnx` (230444 bytes)
- sha256 (pinned, checked at load): `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`
- Source: `basic-pitch` 0.4.0 wheel
  (`basic_pitch-0.4.0-py2.py3-none-any.whl`, sha256
  `738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0`),
  member `basic_pitch/saved_models/icassp_2022/nmp.onnx`
- License: Apache License 2.0 — full text in `src/musso/models/LICENSE`,
  copied verbatim from the wheel's `basic_pitch-0.4.0.dist-info/LICENSE`
- Copyright: 2022 Spotify AB

```text
Basic Pitch
Copyright 2022 Spotify AB

This product includes software developed at
Spotify AB (http://www.spotify.com/).
```

The wheel's `NOTICE` also credits Librosa, mir_eval, numpy, pretty-midi,
resampy, scipy, and tensorflow. Those are components of the upstream
`basic-pitch` package; Musso does **not** vendor or ship them — it ships
only the `nmp.onnx` weights above, under the Apache-2.0 license text in
`src/musso/models/LICENSE`.

## RMVPE model (XDG cache `models/rmvpe.onnx`, never vendored)

- File: `~/.cache/musso/models/rmvpe.onnx` (361688443 bytes), resolved at
  runtime via `musso.cache.cache_dir()` + `models/rmvpe.onnx`, or
  `$RMVPE_MODEL_PATH`. Fetched once by P0.5 (#6), reused by T2.5 (#27);
  never committed to the repo (`*.onnx` is gitignored except the pinned
  Basic Pitch model above).
- sha256 (pinned, checked at load): `5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd`
- Source: Hugging Face `lj1995/VoiceConversionWebUI`, sibling file
  `rmvpe.onnx`:
  `https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx`
  (content-length 361688443; `x-linked-etag` equals the sha256 above;
  both re-verified for #27 — if the cached file is missing, re-fetch
  from this URL to the same path and re-verify size + sha256).
- License: weights are MIT-tagged on Hugging Face (`license:mit` in the
  repo API metadata / card data). The reference RMVPE code Musso's glue
  parameters replicate (RVC `infer/lib/rmvpe.py`) is Apache-2.0 per
  DESIGN.md Legal scope / the P0.5 (#6) record. Musso's inference glue
  in `src/musso/transcription.py` is its own rewrite (numpy/scipy +
  onnxruntime); no upstream code is copied. HF author: `lj1995`; the
  HF card carries no separate copyright notice beyond the MIT tag.
- Role: monophonic vocal F0 tracker for the conditional dual-source
  line (vocal-led segments → RMVPE notes; instrumental → Basic Pitch;
  P0.5 Decision in PR #72). Session IO dumped from the model: input
  `[1, 128, time]` float, output `[_, _, 360]` float.
