"""rdna3/download.sh with a docker stub: which repository, revision and directory it downloads, and its disk check.

Nothing is downloaded; the stub logs the `docker run` that downloads, and runs the `python3` one (tools/checkpoint.py)
on the host's Python with a fake huggingface_hub that answers the Hub size query with STUB_SIZE. checkpoint.py's own
parsing is tested in test_checkpoint.py.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD = ROOT / "rdna3" / "download.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

DOCKER_STUB = r"""#!/usr/bin/env bash
case "$1" in
  image) exit 0 ;;
  run)
    if [[ "$*" == *"--entrypoint python3"* ]]; then
      script="" args=() prev="" started=""
      for a in "$@"; do
        [ "$prev" != -v ] || [[ "$a" != *:/checkpoint.py:ro ]] || script="${a%:/checkpoint.py:ro}"
        [ -z "$started" ] || args+=("$a")
        [ "$a" != /checkpoint.py ] || started=1
        prev="$a"
      done
      echo "$*" >> "$STUB_PY_LOG"
      PYTHONPATH="$STUB_PY_PATH" exec "$STUB_PYTHON" "$script" "${args[@]}"
    fi
    printf '%s\n' "$@" > "$STUB_LOG"; exit 0 ;;
esac
exit 0
"""

FAKE_HUB = """import os
from types import SimpleNamespace


class HfApi:
    def model_info(self, repo, revision=None, files_metadata=False):
        if not os.environ.get("STUB_SIZE"):
            raise OSError("the Hub cannot be reached")
        return SimpleNamespace(siblings=[SimpleNamespace(size=int(os.environ["STUB_SIZE"]))])
"""


@pytest.fixture
def download(tmp_path):
    """Returns run(*args, **env) -> (returncode, stderr, argv of the `docker run` that downloads, or None)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(DOCKER_STUB)
    (bin_dir / "docker").chmod(0o755)
    hub = tmp_path / "pylib" / "huggingface_hub"
    hub.mkdir(parents=True)
    (hub / "__init__.py").write_text(FAKE_HUB)
    log = tmp_path / "run.log"
    py_log = tmp_path / "py.log"

    def run(*args, **env):
        log.unlink(missing_ok=True)
        py_log.unlink(missing_ok=True)
        e = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path), "STUB_LOG": str(log),
             "STUB_PY_LOG": str(py_log), "STUB_PY_PATH": str(tmp_path / "pylib"), "STUB_PYTHON": sys.executable}
        e.pop("HF_TOKEN", None)
        e.update(env)
        p = subprocess.run(["bash", str(DOWNLOAD), *args], env=e, capture_output=True, text=True, timeout=30)
        return p.returncode, p.stderr, (log.read_text().splitlines() if log.exists() else None)

    return run


def _target(argv):
    """(repo, revision or None, host directory) of a logged `docker run ... hf download`."""
    i = argv.index("download")
    rev = argv[argv.index("--revision") + 1] if "--revision" in argv else None
    mount = argv[argv.index("-v") + 1]
    return argv[i + 1], rev, mount.rsplit(":/out", 1)[0]


@pytest.mark.parametrize("arg, repo, rev, name", [
    ("exl3-3.05", "turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5", "Qwen3.8-Flash-Next-exl3-3.05bpw"),
    ("RadixArk/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-NVFP4", None, "Qwen4-35B-A3B-NVFP4"),
])
def test_names(download, tmp_path, arg, repo, rev, name):
    # a known size: the Hub is not asked, and a huge STUB_SIZE would fail the disk check if it were
    code, err, argv = download(arg, STUB_SIZE=str(10**18))
    assert code == 0, err
    assert _target(argv) == (repo, rev, str(tmp_path / "models" / name))


def test_other_repository(download, tmp_path):
    code, err, argv = download("https://huggingface.co/someone/Some-Model/tree/4.0bpw", STUB_SIZE="1000")
    assert code == 0, err
    assert _target(argv) == ("someone/Some-Model", "4.0bpw", str(tmp_path / "models" / "Some-Model-4.0bpw"))


def test_other_repository_dir_and_extra_flags(download, tmp_path):
    # part of it: the Hub is not asked (STUB_SIZE would fail the disk check), no disk check
    code, err, argv = download("someone/Some-Model", str(tmp_path / "x"), "--", "--include", "*.json",
                               STUB_SIZE=str(10**18))
    assert code == 0, err
    assert "--no-size" in (tmp_path / "py.log").read_text()
    assert _target(argv)[2] == str(tmp_path / "x")
    assert argv[-2:] == ["--include", "*.json"]


def test_other_repository_too_big(download):
    code, err, argv = download("someone/Some-Model", STUB_SIZE=str(10**18))
    assert code == 2 and argv is None
    assert "not enough disk space" in err


def test_other_repository_size_unknown(download):
    code, err, argv = download("someone/Some-Model")
    assert code == 0, err
    assert "no disk check" in err and argv is not None


@pytest.mark.parametrize("arg", ["", "nvfp5", "someone/Some Model"])
def test_rejected(download, arg):
    code, err, argv = download(*([arg] if arg else []))
    assert code == 2 and argv is None
    assert "usage:" in err
