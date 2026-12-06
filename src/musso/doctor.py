"""Environment checks for ``musso --doctor`` (F2, issue #10).

Every line is prefixed ``PASS``/``FAIL``/``WARN``/``INFO``. Hard checks
(python range, ffmpeg/ffprobe, runtime imports, vendored model sha256,
cache writability) FAIL the run with exit 1; CPU/RAM are informational.
This module must never raise.
"""

import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import IO

from musso.model import MODEL_SHA256, ModelError, verify_model
from musso.model import model_path as default_model_path

_INSTALL_HINT = "hint: pacman -S ffmpeg (Arch)"


def _resolve_cache_dir(environ: Mapping[str, str]) -> Path:
    override = environ.get("MUSSO_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    xdg = environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "musso"
    return Path.home() / ".cache" / "musso"


def _binary_check(name: str) -> tuple[str, str]:
    path = shutil.which(name)
    if path is None:
        return "FAIL", f"FAIL {name}: not found on PATH ({_INSTALL_HINT})"
    try:
        proc = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - doctor must never raise
        return "FAIL", f"FAIL {name}: {path} failed to run: {exc}"
    first_line = ""
    for source in (proc.stdout, proc.stderr):
        lines = source.splitlines()
        if lines:
            first_line = lines[0].strip()
            break
    if proc.returncode != 0:
        detail = f" ({first_line})" if first_line else ""
        return "FAIL", f"FAIL {name}: {path} exited {proc.returncode}{detail}"
    if first_line:
        return "PASS", f"PASS {name}: {path} ({first_line})"
    return "PASS", f"PASS {name}: {path}"


def _package_check(name: str) -> tuple[str, str]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - doctor must never raise
        return "FAIL", f"FAIL {name}: import failed: {exc}"
    version = getattr(module, "__version__", None)
    if isinstance(version, str) and version:
        return "PASS", f"PASS {name}: {version}"
    return "PASS", f"PASS {name}: unknown version"


def _cache_check(cache_dir: Path) -> tuple[str, str]:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache_dir, prefix=".doctor-write-", delete=False
        ) as probe:
            probe.write(b"x")
            probe_path = Path(probe.name)
        probe_path.unlink()
    except Exception as exc:  # noqa: BLE001 - doctor must never raise
        return "FAIL", f"FAIL cache dir: {cache_dir} not writable: {exc}"
    return "PASS", f"PASS cache dir: {cache_dir} writable"


def _ram_bytes() -> int | None:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and pages > 0:
            return page_size * pages
    except Exception:  # noqa: BLE001 - informational only, degrade to unknown
        pass
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - informational only, degrade to unknown
        return None
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) * 1024
                except ValueError:
                    return None
    return None


def run_doctor(
    *,
    model_path: Path | None = None,
    cache_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
    out: IO[str] | None = None,
) -> int:
    """Run all checks, print one line per check, return 1 on any hard FAIL."""
    lines: list[str] = []
    failed = False

    def record(status: str, line: str) -> None:
        nonlocal failed
        lines.append(line)
        if status == "FAIL":
            failed = True

    # Python range: pyproject requires-python >=3.12,<3.15.
    info = sys.version_info
    version_text = f"{info.major}.{info.minor}.{info.micro}"
    if (3, 12) <= (info.major, info.minor) < (3, 15):
        record("PASS", f"PASS python: {version_text} (>=3.12,<3.15)")
    else:
        record("FAIL", f"FAIL python: {version_text} outside >=3.12,<3.15")

    # System binaries.
    for binary in ("ffmpeg", "ffprobe"):
        status, line = _binary_check(binary)
        record(status, line)

    # Runtime packages.
    for package in ("numpy", "scipy", "onnxruntime"):
        status, line = _package_check(package)
        record(status, line)

    # Model: vendored by T2.1; missing/corrupt (sha256 mismatch) FAILs.
    model = default_model_path() if model_path is None else model_path
    try:
        verified = verify_model(model)
        size = verified.stat().st_size
    except ModelError as exc:
        record("FAIL", f"FAIL model: {exc}")
    except Exception as exc:  # noqa: BLE001 - doctor must never raise
        record("FAIL", f"FAIL model: {model}: {exc}")
    else:
        record(
            "PASS",
            f"PASS model: {verified} ({size} bytes, sha256 {MODEL_SHA256})",
        )

    # Cache dir writable.
    env = os.environ if environ is None else environ
    resolved_cache = cache_dir
    if resolved_cache is None:
        try:
            resolved_cache = _resolve_cache_dir(env)
        except Exception as exc:  # noqa: BLE001 - doctor must never raise
            record("FAIL", f"FAIL cache dir: cannot resolve: {exc}")
            resolved_cache = None
    if resolved_cache is not None:
        status, line = _cache_check(resolved_cache)
        record(status, line)

    # Informational CPU/RAM summary; never fails.
    cpu_count = os.cpu_count()
    cpu_text = str(cpu_count) if cpu_count is not None else "unknown"
    record("INFO", f"INFO cpu: {cpu_text} cores")
    ram = _ram_bytes()
    ram_text = f"{ram / 1024**3:.1f} GiB" if ram is not None else "unknown"
    record("INFO", f"INFO ram: {ram_text}")

    stream = sys.stdout if out is None else out
    for line in lines:
        print(line, file=stream)
    return 1 if failed else 0
