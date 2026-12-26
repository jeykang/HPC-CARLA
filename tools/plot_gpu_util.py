#!/usr/bin/env python3
"""Plot GPU utilization over time from the metrics that metrics_daemon.py writes.

Usage:
  python3 tools/plot_gpu_util.py --input collection_state/metrics/node/<node>/gpu.<SLURM job>.jsonl \\
                                 --out plots/gpu_util.png

Reads the file with its earlier parts, one sample per line with the fields ts, index (the GPU) and
util_sm (percent), and writes a PNG and a CSV with the time series. Without matplotlib, the CSV only.
"""
import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_streams import samples  # noqa: E402

plt = None


def parse_file(path, max_samples=None):
    """{GPU: [(time, utilization in percent)]}"""
    per_gpu = defaultdict(list)
    for count, sample in enumerate(samples(path)):
        if max_samples and count >= max_samples:
            break
        gpu, util, ts = sample.get('index'), sample.get('util_sm'), sample.get('ts')
        if gpu is None or util is None or not ts:      # nvidia-smi gives "[N/A]" for a GPU in error
            continue
        try:
            per_gpu[int(gpu)].append((datetime.fromisoformat(ts.replace('Z', '+00:00')), float(util)))
        except ValueError:
            continue
    return per_gpu


def save_csv(per_gpu, out_csv):
    import csv
    rows = []
    for g, series in per_gpu.items():
        for ts, util in series:
            rows.append((g, ts.isoformat(), util))
    rows.sort(key=lambda r: (r[0], r[1]))
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    with open(out_csv, 'w', newline='') as csvf:
        w = csv.writer(csvf)
        w.writerow(['gpu', 'ts', 'util'])
        w.writerows(rows)


def plot(per_gpu, out_png, title=None, downsample=None):
    # lazy import matplotlib so script can run to produce CSV on systems
    # where matplotlib isn't installed
    global plt
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt
        plt = _plt
    except Exception as e:
        print('matplotlib not available; skipping plotting:', e)
        return
    os.makedirs(os.path.dirname(out_png) or '.', exist_ok=True)
    plt.figure(figsize=(12, 6))
    for g in sorted(per_gpu.keys()):
        series = per_gpu[g]
        series.sort(key=lambda x: x[0])
        if downsample and len(series) > downsample:
            step = max(1, len(series)//downsample)
            series = series[::step]
        ts = [s[0] for s in series]
        utils = [s[1] for s in series]
        plt.plot(ts, utils, label=f'GPU {g}')
    plt.xlabel('Time')
    plt.ylabel('GPU Utilization (%)')
    if title:
        plt.title(title)
    plt.legend(loc='upper right', ncol=2)
    plt.tight_layout()
    plt.savefig(out_png)
    print('Wrote', out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', '-i', required=True, help='Path to a gpu*.jsonl (can be large)')
    ap.add_argument('--out', '-o', required=False, default='plots/gpu_util.png')
    ap.add_argument('--csv', required=False, default='plots/gpu_util.csv')
    ap.add_argument('--max-lines', type=int, default=None, help='Max samples to read (for quick tests)')
    ap.add_argument('--downsample', type=int, default=2000, help='Downsample points per GPU for plotting')
    args = ap.parse_args()

    path = args.input
    print('Parsing', path)
    try:
        per_gpu = parse_file(path, args.max_lines)
    except FileNotFoundError:
        sys.exit(f'Input file not found: {path}')
    if not per_gpu:
        sys.exit(f'No GPU utilization data in {path}')
    print('Found GPUs:', sorted(per_gpu.keys()))
    save_csv(per_gpu, args.csv)
    plot(per_gpu, args.out, title=os.path.basename(path), downsample=args.downsample)


if __name__ == '__main__':
    main()
