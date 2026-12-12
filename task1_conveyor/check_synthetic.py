#!/usr/bin/env python3
"""Score the counter's summary against the synthetic ground truth.

  python check_synthetic.py synthetic/synthetic_gt.json synthetic/summary.json
"""

import json
import sys

import numpy as np


def main(gt_path, summary_path):
    gt = json.load(open(gt_path))
    sm = json.load(open(summary_path))
    true_v = np.array(gt["belt_speed_cms"][: sm["frames"]])
    est = np.array([np.nan if v is None else v for v in sm["belt_speed_cms"]])
    valid = ~np.isnan(est)
    err = np.abs(est[valid] - true_v[valid])

    print(f"count: estimated {sm['count']}  true {gt['gt_count']}")
    print(f"belt speed: mean abs error {err.mean():.2f} cm/s, median {np.median(err):.2f} cm/s "
          f"(speed known on {valid.mean() * 100:.0f}% of frames)")
    stopped = (true_v == 0) & valid
    if stopped.any():
        print(f"belt stopped: reported < 0.5 cm/s on {(np.abs(est[stopped]) < 0.5).mean() * 100:.0f}% of stopped frames")
    for lo, hi in ((5, 12), (15.5, 19), (28, 40)):
        sel = valid & (np.arange(len(true_v)) >= lo * gt["fps"]) & (np.arange(len(true_v)) < hi * gt["fps"])
        if sel.any():
            print(f"  {lo:>4}-{hi:<4}s  true {true_v[sel].mean():5.1f}  estimated {est[sel].mean():5.1f} cm/s")
    obj_err = [abs(e["speed_cms"] - true_v[e["frame"]]) for e in sm["events"] if e["speed_cms"] != ""]
    if obj_err:
        print(f"object speed at the line: mean abs error {np.mean(obj_err):.2f} cm/s over {len(obj_err)} objects")
    print(f"processing: {sm['mean_proc_ms']:.1f} ms/frame")


if __name__ == "__main__":
    main(*sys.argv[1:3])
