#!/usr/bin/env bash
# Download a checkpoint with the image's own Hugging Face CLI: nothing to install on the host, the files belong to your
# user. Run it again after an interruption: files already complete are skipped.
#
#   rdna3/download.sh <checkpoint> [DIR] [-- extra `hf download` flags]
#
# <checkpoint> is one of the names below or a Hugging Face repository: OWNER/NAME, OWNER/NAME@REVISION or its
# https://huggingface.co/OWNER/NAME[/tree/REVISION] link. A repository's default DIR is ~/models/NAME (NAME-REVISION
# with a revision); its size, for the disk check, is asked of the Hub (skipped when that fails).
#
# checkpoints (docs/rdna3/getting-started.md#which-checkpoint), with their default DIR:
#   nvfp4       RadixArk/Qwen3.8-Flash-Next-NVFP4                            135 GB  ~/models/Qwen3.8-Flash-Next-NVFP4
#   exl3-3.05   turboderp/Qwen3.8-Flash-Next-exl3, revision 3.05bpw_h5_ng5    85 GB  ~/models/Qwen3.8-Flash-Next-exl3-3.05bpw
#   qwen4-35b   RadixArk/Qwen4-35B-A3B-NVFP4 (docs/rdna3/qwen4-35b.md)        47 GB  ~/models/Qwen4-35B-A3B-NVFP4
#
# Give the same DIR to `rdna3/serve.sh --model`.
# HF_TOKEN, when set, is passed on (higher rate limits). --image REF picks another image than freetoken-rdna3:latest.
set -euo pipefail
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
case "$which" in
  nvfp4) which=RadixArk/Qwen3.8-Flash-Next-NVFP4 ;;
  exl3-3.05) which=turboderp/Qwen3.8-Flash-Next-exl3@3.05bpw_h5_ng5 ;;
  qwen4-35b) which=RadixArk/Qwen4-35B-A3B-NVFP4 ;;
  "") echo "$usage" >&2; exit 2 ;;
esac
# a repository id, from a Hub link too: https://huggingface.co/OWNER/NAME[/tree/REVISION]
which="${which#https://}" which="${which#http://}" which="${which#www.}"
which="${which#huggingface.co/}" which="${which#hf.co/}"
if [[ "$which" =~ ^([^/]+/[^/@]+)/tree/(.+)$ ]] || [[ "$which" =~ ^([^/]+/[^/@]+)@(.+)$ ]]; then
  repo="${BASH_REMATCH[1]}" rev="${BASH_REMATCH[2]%/}"
else
  repo="${which%/}" rev=""
fi
[[ "$repo" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
  { echo "not a checkpoint name or a Hugging Face repository: $which" >&2; echo "$usage" >&2; exit 2; }
# bytes: the size of a complete download (du -sb), for the disk check; name: the default DIR under ~/models
case "$repo@$rev" in
  RadixArk/Qwen3.8-Flash-Next-NVFP4@) gb=135 bytes=135253765159 name=Qwen3.8-Flash-Next-NVFP4 ;;
  turboderp/Qwen3.8-Flash-Next-exl3@3.05bpw_h5_ng5) gb=85 bytes=85139450503 name=Qwen3.8-Flash-Next-exl3-3.05bpw ;;
  RadixArk/Qwen4-35B-A3B-NVFP4@) gb=47 bytes=46924327472 name=Qwen4-35B-A3B-NVFP4 ;;
  *) gb="" bytes="" name="${repo#*/}${rev:+-${rev//\//-}}" ;;
esac
dir="${dir:-$HOME/models/$name}"

"$DOCKER" image inspect "$image" >/dev/null 2>&1 ||
  { echo "no image $image: build it first (docker build -f Dockerfile.rdna3 -t $image .)" >&2; exit 2; }
token=()
[ -z "${HF_TOKEN:-}" ] || token=(-e HF_TOKEN)

# room left on that disk (the nearest directory that exists), counting what an earlier, interrupted run already
# wrote, plus 1 GB to spare; skipped when --include / --exclude download part of it
part=""
for a in "${extra[@]}"; do case "$a" in --include|--include=*|--exclude|--exclude=*) part=1 ;; esac; done
if [ -z "$part" ] && [ -z "$bytes" ]; then
  # another repository: its size from the Hub, the sum of its files at that revision
  bytes=$("$DOCKER" run --rm --user "$(id -u):$(id -g)" -e HF_HOME=/tmp/hf "${token[@]}" --entrypoint python3 "$image" -c '
import sys
from huggingface_hub import HfApi
info = HfApi().model_info(sys.argv[1], revision=sys.argv[2] or None, files_metadata=True)
print(sum(f.size or 0 for f in info.siblings))' "$repo" "$rev" 2>/dev/null) || bytes=""
  if [[ "$bytes" =~ ^[0-9]+$ ]] && [ "$bytes" -gt 0 ]; then
    gb=$(( (bytes + 500000000) / 1000000000 ))
  else
    echo "could not read the size of $repo${rev:+ ($rev)} from the Hub: no disk check" >&2; part=1 bytes=0
  fi
fi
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
