#!/usr/bin/env bash
set -euo pipefail
dst=$(cd "$(dirname "$0")" && pwd)
# The single-model checkpoint used for the published LangProp TCP baseline.
source_url='https://hkustconnect-my.sharepoint.com/:u:/g/personal/qzhangcb_connect_ust_hk/ETe4OX79JldIsvgNGIs5NmIBkJnfPDG2G5Ij-8ha518rOw?download=1'
python3 "$dst/../fetch_checkpoint.py" "${TCP_WEIGHTS_SOURCE:-$source_url}" "$dst/tcp_model.ckpt"
