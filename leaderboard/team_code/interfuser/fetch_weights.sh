#!/usr/bin/env bash
set -euo pipefail
dst=$(cd "$(dirname "$0")" && pwd)
# Source published in the upstream InterFuser evaluation instructions.
if [[ -n "${INTERFUSER_WEIGHTS_SOURCE:-}" ]]; then
    exec python3 "$dst/../fetch_checkpoint.py" "$INTERFUSER_WEIGHTS_SOURCE" "$dst/interfuser.pth.tar"
fi
# The second share is also documented by the CarlaLoop baseline maintainers.
for source in http://43.163.208.95/s/jRfM http://43.159.60.142/s/p2CN; do
    if python3 "$dst/../fetch_checkpoint.py" "$source" "$dst/interfuser.pth.tar"; then
        exit 0
    fi
done
echo "Public shares did not provide the InterFuser checkpoint. Set INTERFUSER_WEIGHTS_SOURCE to a local file or direct URL." >&2
exit 1
