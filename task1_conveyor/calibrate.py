#!/usr/bin/env python3
"""One-time set-up for a camera: click the 4 corners of a belt section and give its size.

  python calibrate.py --source belt.mp4 --length-cm 100 --width-cm 40 --object-cm2 60 --out belt_config.json

Click the corners in this order (objects travel from the 1st/4th corners to the 2nd/3rd):
  1. entry edge, near side      2. exit edge, near side
  3. exit edge, far side        4. entry edge, far side
Measure the real length and width of that section with a tape (this sets the cm scale).
Keys: r = reset clicks, s = save, q = quit without saving.
"""

import argparse
import json

import cv2
import numpy as np

from conveyor_counter import resize_to_width

LABELS = ["1 entry/near", "2 exit/near", "3 exit/far", "4 entry/far"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file or camera index")
    ap.add_argument("--length-cm", type=float, required=True, help="real length of the marked section (along travel)")
    ap.add_argument("--width-cm", type=float, required=True, help="real width of the marked section")
    ap.add_argument("--object-cm2", type=float, help="rough footprint of one object, e.g. 9x7 cm box = 63")
    ap.add_argument("--frame-width", type=int, default=960, help="frames are resized to this width before processing")
    ap.add_argument("--line", type=float, default=0.6, help="counting line position, 0 = entry, 1 = exit")
    ap.add_argument("--skip", type=int, default=0, help="skip this many frames to find a clear view")
    ap.add_argument("--out", default="belt_config.json")
    args = ap.parse_args()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    for _ in range(args.skip + 1):
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("could not read a frame")
    frame = resize_to_width(frame, args.frame_width)
    pts = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_click)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, tuple(p), 5, (0, 255, 255), -1)
            cv2.putText(vis, LABELS[i], (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if len(pts) > 1:
            cv2.polylines(vis, [np.int32(pts)], len(pts) == 4, (0, 255, 255), 1)
        msg = f"click corner {LABELS[len(pts)]}" if len(pts) < 4 else "s = save, r = reset"
        cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("calibrate", vis)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            pts.clear()
        elif key == ord("q"):
            return
        elif key == ord("s") and len(pts) == 4:
            break
    cv2.destroyAllWindows()

    cfg = dict(belt_quad=pts, belt_length_cm=args.length_cm, belt_width_cm=args.width_cm,
               frame_width=args.frame_width, count_line_frac=args.line)
    if args.object_cm2:
        cfg["object_area_cm2"] = args.object_cm2
    with open(args.out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
