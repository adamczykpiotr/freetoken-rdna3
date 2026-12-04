"""What rdna3/download.sh downloads: a checkpoint name or a Hugging Face repository -> repository, revision, directory, size.

    python3 rdna3/tools/checkpoint.py CHECKPOINT [--no-size]

CHECKPOINT is a name below or a repository: OWNER/NAME, OWNER/NAME@REVISION or its
https://huggingface.co/OWNER/NAME[/tree/REVISION] link. Prints four lines: the repository, the revision (empty for the
default branch), the default directory name under ~/models, and the size in bytes of a complete download (empty when
unknown). A name's size is the one measured below, with no network; another repository's is asked of the Hub, unless
--no-size. Exits 2 on an argument that is neither a name nor a repository.

download.sh runs this file from the working tree in the image (its Python and huggingface_hub), so a change here needs
no rebuild.
"""

from __future__ import annotations

import re
import sys
from typing import NamedTuple


class Checkpoint(NamedTuple):
    repo: str
    rev: str  # "" for the default branch
    name: str  # the default directory under ~/models
    size: int | None  # bytes of a complete download, None when unknown


# size: `du -sb` of a complete download (the Hub's sum of the files is a little smaller: it misses .cache/huggingface)
NAMES = {
    "nvfp4": Checkpoint("RadixArk/Qwen3.8-Flash-Next-NVFP4", "", "Qwen3.8-Flash-Next-NVFP4", 135253765159),
    "exl3-3.05": Checkpoint("turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5", "Qwen3.8-Flash-Next-exl3-3.05bpw",
                            85139450503),
    "qwen4-35b": Checkpoint("RadixArk/Qwen4-35B-A3B-NVFP4", "", "Qwen4-35B-A3B-NVFP4", 46924327472),
}
_KNOWN = {(c.repo, c.rev): c for c in NAMES.values()}
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


def parse(arg: str) -> tuple[str, str]:
    """(repository, revision) of a name or a repository id / Hub link; ValueError when it is neither."""
    if arg in NAMES:
        return NAMES[arg].repo, NAMES[arg].rev
    s = arg
    for prefix in ("https://", "http://", "www.", "huggingface.co/", "hf.co/"):
        s = s.removeprefix(prefix)
    m = re.fullmatch(r"([^/]+/[^/@]+)/tree/(.+)", s) or re.fullmatch(r"([^/]+/[^/@]+)@(.+)", s)
    repo, rev = (m[1], m[2].rstrip("/")) if m else (s.rstrip("/"), "")
    if not _REPO.fullmatch(repo) or (m and not rev):
        raise ValueError(f"not a checkpoint name or a Hugging Face repository: {arg}")
    return repo, rev


def hub_size(repo: str, rev: str) -> int | None:
    """The sum of the repository's files at that revision, None when the Hub cannot tell."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, revision=rev or None, files_metadata=True)
        size = sum(f.size or 0 for f in info.siblings or [])
    except Exception:  # offline, private, gated, unknown repository: no disk check rather than no download
        return None
    return size or None


def resolve(arg: str, ask_hub: bool = True) -> Checkpoint:
    repo, rev = parse(arg)
    if (repo, rev) in _KNOWN:
        return _KNOWN[repo, rev]
    name = repo.split("/")[1] + (f"-{rev.replace('/', '-')}" if rev else "")
    return Checkpoint(repo, rev, name, hub_size(repo, rev) if ask_hub else None)


def main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--no-size"]
    if len(args) != 1:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    try:
        c = resolve(args[0], ask_hub="--no-size" not in argv)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    print(c.repo, c.rev, c.name, "" if c.size is None else c.size, sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
