#!/usr/bin/env bash
set -euo pipefail
dst=$(cd "$(dirname "$0")" && pwd)
base=${LAV_WEIGHTS_SOURCE:-https://raw.githubusercontent.com/dotchen/LAV/main/weights}
for name in seg_1.th bra_v2_9.th lidar_v2_7.th bev_v2_64.th uniplanner_v2_7.th; do
    if ! python3 "$dst/../fetch_checkpoint.py" "$base/$name" "$dst/weights/$name"; then
        [[ -z "${LAV_WEIGHTS_SOURCE:-}" ]] || exit 1
        # Large upstream weights may be served via Git LFS.
        python3 "$dst/../fetch_checkpoint.py" \
          "https://media.githubusercontent.com/media/dotchen/LAV/main/weights/$name" "$dst/weights/$name"
    fi
done
