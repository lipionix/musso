# Third-party notices

Musso vendors exactly one third-party binary: the Basic Pitch ONNX model
below. T2.1 (#23) is the sole writer of this file. The `basic-pitch` pip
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
