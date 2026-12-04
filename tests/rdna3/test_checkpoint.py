"""rdna3/tools/checkpoint.py: a checkpoint name or a Hugging Face repository -> repository, revision, directory, size."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[2] / "rdna3" / "tools" / "checkpoint.py"
_spec = importlib.util.spec_from_file_location("rdna3_checkpoint", _PATH)
checkpoint = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = checkpoint  # NamedTuple looks its module up
_spec.loader.exec_module(checkpoint)


@pytest.fixture
def hub(monkeypatch):
    """Records the Hub size queries; answers `size` (an int, or an exception to raise)."""
    calls = []
    state = SimpleNamespace(size=1000, calls=calls)

    class HfApi:
        def model_info(self, repo, revision=None, files_metadata=False):
            calls.append((repo, revision, files_metadata))
            if isinstance(state.size, Exception):
                raise state.size
            return SimpleNamespace(siblings=[SimpleNamespace(size=state.size), SimpleNamespace(size=None)])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=HfApi))
    return state


@pytest.mark.parametrize("arg, repo, rev, name, size", [
    ("nvfp4", "RadixArk/Qwen3.8-Flash-Next-NVFP4", "", "Qwen3.8-Flash-Next-NVFP4", 135253765159),
    ("exl3-3.05", "turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5", "Qwen3.8-Flash-Next-exl3-3.05bpw",
     85139450503),
    ("qwen4-35b", "RadixArk/Qwen4-35B-A3B-NVFP4", "", "Qwen4-35B-A3B-NVFP4", 46924327472),
    # the names' repositories, given in full, keep their directory and measured size
    ("RadixArk/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-NVFP4", "", "Qwen4-35B-A3B-NVFP4", 46924327472),
    ("https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.05bpw_h5_ng5", "turboderp/Qwen3.8-Flash-Next-exl3",
     "3.05bpw_h5_ng5", "Qwen3.8-Flash-Next-exl3-3.05bpw", 85139450503),
])
def test_names_never_ask_the_hub(hub, arg, repo, rev, name, size):
    assert checkpoint.resolve(arg) == (repo, rev, name, size)
    assert hub.calls == []


@pytest.mark.parametrize("arg, repo, rev, name", [
    ("someone/Some-Model-AWQ", "someone/Some-Model-AWQ", "", "Some-Model-AWQ"),
    ("someone/Some-Model@4.0bpw", "someone/Some-Model", "4.0bpw", "Some-Model-4.0bpw"),
    ("https://huggingface.co/someone/Some-Model", "someone/Some-Model", "", "Some-Model"),
    ("https://www.huggingface.co/someone/Some-Model/tree/4.0bpw/", "someone/Some-Model", "4.0bpw", "Some-Model-4.0bpw"),
    ("hf.co/someone/Some-Model/", "someone/Some-Model", "", "Some-Model"),
    ("someone/Some-Model@refs/pr/1", "someone/Some-Model", "refs/pr/1", "Some-Model-refs-pr-1"),
    ("RadixArk/Qwen3.8-Flash-Next-NVFP4@main", "RadixArk/Qwen3.8-Flash-Next-NVFP4", "main",
     "Qwen3.8-Flash-Next-NVFP4-main"),  # another revision than the name's: not its measured size
])
def test_other_repositories(hub, arg, repo, rev, name):
    assert checkpoint.resolve(arg) == (repo, rev, name, 1000)
    assert hub.calls == [(repo, rev or None, True)]


def test_no_size(hub):
    assert checkpoint.resolve("someone/Some-Model", ask_hub=False).size is None
    assert hub.calls == []


@pytest.mark.parametrize("answer", [OSError("offline"), 0])
def test_hub_cannot_tell(hub, answer):
    hub.size = answer
    assert checkpoint.resolve("someone/Some-Model").size is None


@pytest.mark.parametrize("arg", ["", "nvfp5", "someone", "a/b/c", "someone/Some Model", "someone/Some-Model@",
                                 "-x/y", "someone/Some-Model/tree/"])
def test_rejected(hub, arg):
    with pytest.raises(ValueError, match="not a checkpoint name"):
        checkpoint.parse(arg)


def test_main(hub, capsys):
    assert checkpoint.main(["exl3-3.05"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5", "Qwen3.8-Flash-Next-exl3-3.05bpw", "85139450503"]
    assert checkpoint.main(["someone/Some-Model", "--no-size"]) == 0
    assert capsys.readouterr().out.splitlines() == ["someone/Some-Model", "", "Some-Model", ""]
    assert checkpoint.main(["nvfp5"]) == 2
    assert checkpoint.main([]) == 2
