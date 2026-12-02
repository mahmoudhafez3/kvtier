"""Run the disk_bw grid on one directory and append results to a CSV.

  python bench/run_disk_grid.py --dir /tmp/kv --label local_ext4 --out results.csv [--gib 32]

Grid: sequential write once; then sequential and random reads for several block sizes and thread counts
(thread count = queue depth: each thread keeps one request in flight). Three repetitions per point.
Files are removed at the end. O_DIRECT bypasses the client page cache; server-side caches on the parallel
filesystem cannot be dropped by an unprivileged user, so /dpc numbers are an upper bound.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

BLOCKS = [256 << 10, 1 << 20, 4 << 20, 16 << 20]
THREADS = [1, 2, 4, 8, 16, 32]


def run(binary, path, mode, block, threads, size, secs):
    r = subprocess.run([binary, path, mode, str(block), str(threads), str(size), str(secs)],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0 and not r.stdout:
        return None, r.stderr.strip()
    return r.stdout.strip().split(","), r.stderr.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default="bench/disk_bw")
    ap.add_argument("--gib", type=int, default=32)
    ap.add_argument("--secs", type=float, default=6.0)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    path = os.path.join(a.dir, f"kvdisk_{os.getpid()}.bin")
    size = a.gib << 30
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["label", "mode", "block", "threads", "rep", "bytes", "seconds", "MB_per_s", "errors"])

        def record(mode, block, threads, rep):
            row, err = run(a.bin, path, mode, block, threads, size, a.secs)
            if row is None:
                print("FAIL", mode, block, threads, err, flush=True)
                return
            w.writerow([a.label] + [row[0], row[1], row[2], rep] + row[3:])
            f.flush()
            print(f"{a.label:12s} {mode:8s} block={block>>10:6d}KiB thr={threads:3d} rep={rep} {row[5]:>9s} MB/s", flush=True)

        try:
            for rep in range(a.reps):  # write bandwidth (creates the file)
                for threads in (1, 4, 16):
                    record("seqwrite", 4 << 20, threads, rep)
            for mode in ("seqread", "randread"):
                for block in BLOCKS:
                    for threads in THREADS:
                        for rep in range(a.reps):
                            record(mode, block, threads, rep)
        finally:
            if os.path.exists(path):
                os.remove(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
