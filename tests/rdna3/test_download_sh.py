"""rdna3/download.sh with a docker stub: which repository, revision and directory each kind of argument resolves to.

Nothing is downloaded; the stub logs the `docker run` it is given and answers the Hub size query with STUB_SIZE.
"""

from __future__ import annotations

import os
import shutil
import subprocess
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
      [ -n "${STUB_SIZE:-}" ] || exit 1          # the Hub cannot be reached
      echo "$STUB_SIZE"; exit 0
    fi
    printf '%s\n' "$@" > "$STUB_LOG"; exit 0 ;;
esac
exit 0
"""


@pytest.fixture
def download(tmp_path):
    """Returns run(*args, **env) -> (returncode, stderr, argv of the `docker run` that downloads, or None)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(DOCKER_STUB)
    (bin_dir / "docker").chmod(0o755)
    log = tmp_path / "run.log"

    def run(*args, **env):
        log.unlink(missing_ok=True)
        e = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path), "STUB_LOG": str(log)}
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
    ("nvfp4", "RadixArk/Qwen3.8-Flash-Next-NVFP4", None, "Qwen3.8-Flash-Next-NVFP4"),
    ("exl3-3.05", "turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5", "Qwen3.8-Flash-Next-exl3-3.05bpw"),
    ("qwen4-35b", "RadixArk/Qwen4-35B-A3B-NVFP4", None, "Qwen4-35B-A3B-NVFP4"),
    # the names' repositories, given in full, keep their directory
    ("RadixArk/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-NVFP4", None, "Qwen4-35B-A3B-NVFP4"),
    ("turboderp/Qwen3.8-Flash-Next-exl3@3.05bpw_h5_ng5", "turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5",
     "Qwen3.8-Flash-Next-exl3-3.05bpw"),
])
def test_names_and_their_repositories(download, tmp_path, arg, repo, rev, name):
    # a known size: the Hub is not asked, and a huge STUB_SIZE would fail the disk check if it were
    code, err, argv = download(arg, STUB_SIZE=str(10**18))
    assert code == 0, err
    assert _target(argv) == (repo, rev, str(tmp_path / "models" / name))


@pytest.mark.parametrize("arg, repo, rev, name", [
    ("someone/Some-Model-AWQ", "someone/Some-Model-AWQ", None, "Some-Model-AWQ"),
    ("someone/Some-Model@4.0bpw", "someone/Some-Model", "4.0bpw", "Some-Model-4.0bpw"),
    ("https://huggingface.co/someone/Some-Model", "someone/Some-Model", None, "Some-Model"),
    ("https://huggingface.co/someone/Some-Model/tree/4.0bpw", "someone/Some-Model", "4.0bpw", "Some-Model-4.0bpw"),
    ("hf.co/someone/Some-Model/", "someone/Some-Model", None, "Some-Model"),
])
def test_other_repositories(download, tmp_path, arg, repo, rev, name):
    code, err, argv = download(arg, STUB_SIZE="1000")
    assert code == 0, err
    assert _target(argv) == (repo, rev, str(tmp_path / "models" / name))


def test_other_repository_dir_and_extra_flags(download, tmp_path):
    code, err, argv = download("someone/Some-Model", str(tmp_path / "x"), "--", "--include", "*.json")
    assert code == 0, err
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


@pytest.mark.parametrize("arg", ["", "nvfp5", "someone", "a/b/c", "someone/Some Model"])
def test_rejected(download, arg):
    code, err, argv = download(*([arg] if arg else []))
    assert code == 2 and argv is None
    assert "usage:" in err
