#!/usr/bin/env bash
# Download a checkpoint with the image's own Hugging Face CLI: nothing to install on the host, the files belong to your
# user. Run it again after an interruption: files already complete are skipped.
#
#   rdna3/download.sh <checkpoint> [DIR] [-- extra `hf download` flags]
#
# <checkpoint> is one of the names below or a Hugging Face repository: OWNER/NAME, OWNER/NAME@REVISION or its
# https://huggingface.co/OWNER/NAME[/tree/REVISION] link. A repository's default DIR is ~/models/NAME (NAME-REVISION
# with a revision); its size, for the disk check, is asked of the Hub (skipped when that fails). The names, sizes and
# parsing live in rdna3/tools/checkpoint.py.
#
# checkpoints (docs/rdna3/getting-started.md#which-checkpoint), with their default DIR:
#   nvfp4       RadixArk/Qwen3.8-Flash-Next-NVFP4                            135 GB  ~/models/Qwen3.8-Flash-Next-NVFP4
#   exl3-3.05   turboderp/Qwen3.8-Flash-Next-exl3, revision 3.05bpw_h5_ng5    85 GB  ~/models/Qwen3.8-Flash-Next-exl3-3.05bpw
#   qwen4-35b   RadixArk/Qwen4-35B-A3B-NVFP4 (docs/rdna3/qwen4-35b.md)        47 GB  ~/models/Qwen4-35B-A3B-NVFP4
#
# Give the same DIR to `rdna3/serve.sh --model`.
# HF_TOKEN, when set, is passed on (higher rate limits). --image REF picks another image than freetoken-rdna3:latest.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER="$(command -v docker || echo docker)"
image="freetoken-rdna3:latest" which="" dir="" extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --image) [ $# -ge 2 ] || { echo "--image needs a value" >&2; exit 2; }; image="$2"; shift 2 ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    --) shift; extra=("$@"); break ;;
    -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    *) if [ -z "$which" ]; then which="$1"; elif [ -z "$dir" ]; then dir="$1"; else echo "too many arguments" >&2; exit 2; fi
       shift ;;
  esac
done
usage="usage: rdna3/download.sh nvfp4|exl3-3.05|qwen4-35b|OWNER/NAME[@REVISION] [DIR]   (see --help)"
[ -n "$which" ] || { echo "$usage" >&2; exit 2; }
"$DOCKER" image inspect "$image" >/dev/null 2>&1 ||
  { echo "no image $image: build it first (docker build -f Dockerfile.rdna3 -t $image .)" >&2; exit 2; }
token=()
[ -z "${HF_TOKEN:-}" ] || token=(-e HF_TOKEN)

# the disk check is skipped when --include / --exclude download part of it
part=""
for a in "${extra[@]}"; do case "$a" in --include|--include=*|--exclude|--exclude=*) part=1 ;; esac; done
# repository, revision, default DIR name and size, from tools/checkpoint.py of this tree (no rebuild after a change)
out=$("$DOCKER" run --rm --user "$(id -u):$(id -g)" -e HF_HOME=/tmp/hf "${token[@]}" \
  -v "$HERE/tools/checkpoint.py:/checkpoint.py:ro" --entrypoint python3 "$image" \
  -I /checkpoint.py "$which" ${part:+--no-size}) || { rc=$?; [ $rc -ne 2 ] || echo "$usage" >&2; exit $rc; }
{ read -r repo; read -r rev; read -r name; read -r bytes || :; } <<< "$out"  # $(...) drops an empty size line
dir="${dir:-$HOME/models/$name}"
gb=""
if [ -n "$bytes" ]; then
  gb=$(( (bytes + 500000000) / 1000000000 ))
elif [ -z "$part" ]; then
  echo "could not read the size of $repo${rev:+ ($rev)} from the Hub: no disk check" >&2; part=1
fi

# room left on that disk (the nearest directory that exists), counting what an earlier, interrupted run already
# wrote, plus 1 GB to spare
have=0 there="$dir"
[ ! -d "$dir" ] || have=$(du -sb "$dir" | cut -f1)
while [ ! -d "$there" ]; do there="$(dirname "$there")"; done
free=$(df -B1 --output=avail "$there" | tail -1 | tr -d ' ')
if [ -z "$part" ] && [ $((free + have)) -lt $((bytes + 1000000000)) ]; then
  echo "not enough disk space for $dir: the checkpoint takes $gb GB, $(( (free + have) / 1000000000 )) GB available" >&2
  exit 2
fi
mkdir -p "$dir"
dir="$(cd "$dir" && pwd)"

echo "$repo${rev:+ ($rev)}${gb:+, $gb GB} -> $dir" >&2
args=(download "$repo" --local-dir /out)
[ -z "$rev" ] || args+=(--revision "$rev")
"$DOCKER" run --rm --user "$(id -u):$(id -g)" -e HF_HOME=/out/.cache/huggingface "${token[@]}" -v "$dir:/out" --entrypoint hf "$image" "${args[@]}" "${extra[@]}"
printf 'done: rdna3/serve.sh --check --model %q\n' "$dir" >&2  # pasteable with spaces in DIR
