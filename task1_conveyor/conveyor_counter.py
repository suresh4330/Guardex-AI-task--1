#!/usr/bin/env python3
"""Real-time conveyor belt counter with classical computer vision (CPU only, no neural nets).

From one fixed camera it gives three live numbers:
  1. how many objects have passed a counting line,
  2. the speed of each object (cm/s),
  3. the speed of the belt itself (cm/s) and its state (RUNNING / SLOWING / STOPPED).

How it works (per frame):
  - Warp the belt area to a flat top-down strip (homography from 4 clicked corners).
    In that strip, pixels map to centimetres and motion runs left to right.
  - Belt speed: track corner features on the belt surface (Lucas-Kanade optical flow,
    skipping pixels covered by objects) and take the median shift along the belt.
  - Objects: compare each pixel with a learned model of the empty belt (mean and variance
    in Lab colour). Brightness counts less than colour, and a per-frame brightness offset is
    removed, so shadows and light changes do not create false objects.
  - Touching objects: a blob much bigger than one object holds several; the blob area
    says how many. If two tracked objects merge into one blob, the hidden one is carried
    along with the belt, so it is neither lost nor counted twice.
  - Tracking: match blobs frame to frame, using the belt motion as the prediction.
    Count each track once when its centre crosses the line. Object speed = slope of
    position vs time over the last ~0.8 s.

Usage:
  python conveyor_counter.py --source belt.mp4 --config belt_config.json --out result.mp4
  python conveyor_counter.py --source 0 --config belt_config.json     # webcam (or an RTSP URL)
Keys: q = quit, p = pause.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

# ---------------- tuning constants ----------------
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0], np.float32)  # brightness (L) counts less than colour (a, b)
VAR_FLOOR = np.array([6.0, 2.0, 2.0], np.float32)  # minimum variance per Lab channel (camera noise)
INIT_FRAMES = 40  # frames used to learn the empty belt at start-up
BG_RATE = 0.03  # how fast the belt model follows slow light changes
BG_RATE_UNDER = 0.0005  # nearly frozen under objects, so a stopped object stays visible
MULTI_AREA_RATIO = 1.6  # blob bigger than this x typical object => several touching objects
MAX_UNSEEN_S = 0.6  # drop a track after this long without a match
MIN_AGE = 4  # frames a track must be matched before it can be counted or carried
TRACK_WINDOW = 20  # frames used for the object speed fit
SPEED_WINDOW_S = 0.6  # belt speed = median over this window
STOP_SPEED_CMS = 0.5  # below this the belt counts as stopped
SLOW_FRAC = 0.7  # below this fraction of the recent normal speed => SLOWING


# ---------------- geometry ----------------
class BeltGeometry:
    """Maps the clicked belt quad to a flat strip: x = along the belt (cm * ppc), y = across."""

    def __init__(self, quad, length_cm, width_cm, px_per_cm):
        self.ppc = float(px_per_cm)
        self.w = int(round(length_cm * self.ppc))
        self.h = int(round(width_cm * self.ppc))
        dst = np.float32([[0, 0], [self.w - 1, 0], [self.w - 1, self.h - 1], [0, self.h - 1]])
        self.H = cv2.getPerspectiveTransform(np.float32(quad), dst)
        self.Hinv = np.linalg.inv(self.H)

    def rectify(self, frame):
        return cv2.warpPerspective(frame, self.H, (self.w, self.h), flags=cv2.INTER_LINEAR)

    def to_image(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    for key in ("belt_quad", "belt_length_cm", "belt_width_cm", "frame_width"):
        if key not in cfg:
            raise SystemExit(f"config is missing '{key}' (run calibrate.py first)")
    cfg.setdefault("count_line_frac", 0.6)
    cfg.setdefault("min_object_cm2", 6.0)  # ignore blobs smaller than this
    cfg.setdefault("object_area_cm2", None)  # typical object footprint; learned if not given
    cfg.setdefault("threshold", 9.0)  # colour distance (squared sigmas) that counts as "not belt"
    if cfg["object_area_cm2"]:  # known product size: anything much smaller is belt marks or noise
        cfg["min_object_cm2"] = max(cfg["min_object_cm2"], 0.3 * cfg["object_area_cm2"])
    if not cfg.get("px_per_cm"):
        cfg["px_per_cm"] = float(np.clip(400.0 / cfg["belt_length_cm"], 2.0, 8.0))
    return cfg


def resize_to_width(frame, width):
    h, w = frame.shape[:2]
    if w == width:
        return frame
    return cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def to_lab(bgr):
    f = cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) / 255.0
    return cv2.cvtColor(f, cv2.COLOR_BGR2Lab)


# ---------------- empty-belt model ----------------
class BeltModel:
    """Per-pixel mean and variance of the empty belt in the flat view (Lab colour).

    Static light patterns stay fixed in this view while belt texture slides through, so the
    texture ends up as variance. The model is updated only where there is no object."""

    def __init__(self, lab_frames):
        stack = np.stack(lab_frames)
        self.mean = np.median(stack, axis=0)
        mad = np.median(np.abs(stack - self.mean), axis=0)
        self.var = np.maximum((1.4826 * mad) ** 2, VAR_FLOOR)

    def distance(self, lab, exclude_mask):
        diff = lab - self.mean
        keep = exclude_mask == 0 if exclude_mask is not None else np.ones(lab.shape[:2], bool)
        sample = diff[keep][::5] if keep.sum() > 500 else diff.reshape(-1, 3)[::5]
        offset = np.median(sample, axis=0)  # global light change (camera gain, lights on/off)
        diff -= offset
        d2 = (diff * diff / self.var) @ LAB_WEIGHTS
        return d2, offset

    def update(self, lab, obj_mask, offset):
        a = np.where(obj_mask > 0, BG_RATE_UNDER, BG_RATE).astype(np.float32)[..., None]
        diff = lab - self.mean
        self.mean += a * diff
        diff -= offset
        self.var += a * (diff * diff - self.var)
        np.maximum(self.var, VAR_FLOOR, out=self.var)


# ---------------- belt speed ----------------
class BeltSpeed:
    """Belt speed from optical flow of belt-surface features (objects are masked out)."""

    def __init__(self, geom):
        full = np.full((geom.h, geom.w), 255, np.uint8)
        self.border = cv2.erode(full, np.ones((9, 9), np.uint8))
        self.ppc = geom.ppc
        self.prev_gray = None
        self.prev_t = None
        self.samples = deque()  # (t, instantaneous cm/s)
        self.history = deque()  # (t, smoothed cm/s) for the last 60 s

    def step(self, gray, prev_obj_mask, t):
        inst = None
        if self.prev_gray is not None and t > self.prev_t:
            mask = self.border.copy()
            if prev_obj_mask is not None:
                mask[prev_obj_mask > 0] = 0
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, 150, 0.01, 5, mask=mask, blockSize=7)
            if p0 is not None and len(p0) >= 8:
                lk = dict(winSize=(21, 21), maxLevel=3)
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **lk)
                p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **lk)
                fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
                d = (p1 - p0).reshape(-1, 2)
                ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.8)
                ok &= np.abs(d[:, 1]) < 1.5 + 0.2 * np.abs(d[:, 0])  # belt moves along x only
                if ok.sum() >= 8:
                    inst = float(np.median(d[ok, 0])) / (t - self.prev_t) / self.ppc
        self.prev_gray, self.prev_t = gray, t
        if inst is not None:
            self.samples.append((t, inst))
        while self.samples and self.samples[0][0] < t - SPEED_WINDOW_S:
            self.samples.popleft()
        return inst

    def smoothed(self):
        if len(self.samples) < 3:
            return None
        return float(np.median([v for _, v in self.samples]))

    def state(self, v, t):
        if v is None:
            return "UNKNOWN"
        self.history.append((t, v))
        while self.history and self.history[0][0] < t - 60.0:
            self.history.popleft()
        if abs(v) < STOP_SPEED_CMS:
            return "STOPPED"
        if v < 0:
            return "REVERSE"
        normal = np.percentile([s for _, s in self.history], 75)
        return "SLOWING" if v < SLOW_FRAC * normal else "RUNNING"


# ---------------- detection ----------------
@dataclass
class Detection:
    cx: float
    cy: float
    area: float
    contour: np.ndarray
    solidity: float
    at_edge: bool
    mult: int = 1


def foreground_mask(d2, threshold):
    fg = (d2 > threshold).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, contours, -1, 255, -1)  # fill holes (glare, labels)
    return filled


def find_objects(fg, geom, min_area_px, typical_area, learned=True):
    """One detection per blob. Touching objects stay one blob; the blob area says how many.
    Until a real single blob has been measured, typical_area is the configured product size, which
    is smaller than a blob on camera (shadow, blur): then round down, not to the nearest.
    (Splitting with watershed was tried: on flush boxes it flickers between 1 and 2 pieces
    from frame to frame, which breaks tracking. Area is stable.)"""
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_px:
            continue
        bx, _, bw, bh = cv2.boundingRect(c)
        if bh > 0.9 * geom.h and bw < 0.06 * geom.w:  # thin line across the belt = seam or tape
            continue
        solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
        mult = 1
        if typical_area and area > MULTI_AREA_RATIO * typical_area:
            ratio = area / typical_area
            mult = max(1, int(round(ratio)) if learned else int(ratio))
        m = cv2.moments(c)
        dets.append(Detection(m["m10"] / m["m00"], m["m01"] / m["m00"], area, c, solidity,
                              at_edge=bx <= 1 or bx + bw >= geom.w - 2, mult=mult))
    return dets


# ---------------- tracking & counting ----------------
class Track:
    def __init__(self, tid, det, t):
        self.id = tid
        self.det = det
        self.start_x = det.cx
        self.last_t = t  # last time the track was updated (matched or carried inside a blob)
        self.seen_t = t  # last time it was matched to its own detection
        self.age = 1
        self.counted = False
        self.hidden = False  # merged into another object's blob, carried along with the belt
        self.vx = None  # px/s along the belt
        self.hist = deque(maxlen=TRACK_WINDOW)
        self.clean_areas = []  # areas while fully in view, alone and compact
        if not det.at_edge:
            self.hist.append((t, det.cx))

    def predict(self, t, fallback_vx):
        vx = self.vx if self.vx is not None and not self.hidden else fallback_vx
        return self.det.cx + vx * (t - self.last_t), self.det.cy

    def carry(self, px, py, t):
        """Object is hidden inside a merged blob: move it with the belt until it reappears."""
        shift = np.array([px - self.det.cx, py - self.det.cy])
        contour = (self.det.contour + shift).astype(np.int32)
        self.det = Detection(px, py, self.det.area, contour, self.det.solidity, self.det.at_edge, 1)
        self.last_t = t
        self.hidden = True

    def update(self, det, t):
        if abs(det.area - self.det.area) > 0.4 * self.det.area:
            self.hist.clear()  # merge or split: centre jumps, restart the speed fit
        self.det, self.last_t, self.seen_t = det, t, t
        self.hidden = False
        self.age += 1
        if det.at_edge:  # partly in view: its centre does not move with the object
            return
        if det.mult == 1 and det.solidity > 0.9:
            self.clean_areas.append(det.area)
        self.hist.append((t, det.cx))
        if len(self.hist) >= 4:
            ts = np.array([h[0] for h in self.hist])
            xs = np.array([h[1] for h in self.hist])
            if ts[-1] - ts[0] > 0.1:
                self.vx = float(np.polyfit(ts - ts[0], xs, 1)[0])


class Tracker:
    def __init__(self, geom, line_x):
        self.geom = geom
        self.line_x = line_x
        self.tracks: list[Track] = []
        self.next_id = 1
        self.total = 0

    def step(self, dets, t, belt_vx_px):
        pairs = []
        preds = [tr.predict(t, belt_vx_px) for tr in self.tracks]
        # outlines of already-counted groups, moved with the belt: a piece that splits off one of
        # them later was already in that group's count
        counted_groups = [(tr.det.contour + np.array([p[0] - tr.det.cx, p[1] - tr.det.cy])).astype(np.int32)
                          for tr, p in zip(self.tracks, preds) if tr.counted and tr.det.mult > 1]
        for i, tr in enumerate(self.tracks):
            px, py = preds[i]
            gate = max(12.0, 0.7 * np.sqrt(tr.det.area))
            for j, d in enumerate(dets):
                cost = np.hypot(d.cx - px, 2.0 * (d.cy - py))  # sideways jumps are less likely
                if cost < gate:
                    pairs.append((cost, i, j))
        pairs.sort(key=lambda p: p[0])
        used_t, used_d = set(), set()
        for _, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            self.tracks[i].update(dets[j], t)
            used_t.add(i)
            used_d.add(j)
        def holds(d, p):
            return cv2.pointPolygonTest(d.contour, (float(p[0]), float(p[1])), False) >= 0

        # a merged blob (centre outside every gate) belongs to the established tracks inside it,
        # not to a new track: give it to the nearest one
        for j, d in enumerate(dets):
            if j in used_d:
                continue
            inside = [(np.hypot(d.cx - preds[i][0], d.cy - preds[i][1]), i) for i, tr in enumerate(self.tracks)
                      if i not in used_t and tr.age >= MIN_AGE and holds(d, preds[i])]
            if inside:
                i = min(inside)[1]
                self.tracks[i].update(d, t)
                used_t.add(i)
                used_d.add(j)
        # the other tracks inside a blob are hidden by a neighbour: keep them alive and move
        # them with the belt until the blob splits again
        for i, tr in enumerate(self.tracks):
            if i not in used_t and tr.age >= MIN_AGE and any(holds(d, preds[i]) for d in dets):
                tr.carry(preds[i][0], preds[i][1], t)
        for j, d in enumerate(dets):
            if j not in used_d:
                tr = Track(self.next_id, d, t)
                tr.counted = any(cv2.pointPolygonTest(c, (float(d.cx), float(d.cy)), False) >= 0
                                 for c in counted_groups)
                self.tracks.append(tr)
                self.next_id += 1
        self.tracks = [tr for tr in self.tracks
                       if t - tr.last_t <= MAX_UNSEEN_S and tr.det.cx < self.geom.w + 10]

        events = []
        for tr in self.tracks:
            # count once, only for tracks first seen before the line (no double count when the
            # belt stops on the line or a group splits after it)
            if tr.counted or tr.age < MIN_AGE or not tr.start_x < self.line_x <= tr.det.cx:
                continue
            tr.counted = True
            n = 1
            if not tr.hidden and tr.det.mult > 1:
                # a merged blob: objects that have (or will get) their own track are not added again
                inside = sum(1 for o in self.tracks if o is not tr and o.age >= MIN_AGE
                             and (o.counted or o.start_x < self.line_x)
                             and cv2.pointPolygonTest(tr.det.contour, (float(o.det.cx), float(o.det.cy)), False) >= 0)
                n = max(0, tr.det.mult - inside)
            if n:
                self.total += n
                events.append((tr, n))
        return events

    def visible(self, t):
        return [tr for tr in self.tracks if tr.seen_t == t]


# ---------------- drawing ----------------
def put_text(img, text, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw(frame, rect, fg, geom, quad, line_x, tracks, ppc, info):
    out = frame.copy()
    cv2.polylines(out, [np.int32(quad)], True, (0, 220, 255), 1, cv2.LINE_AA)
    a, b = geom.to_image([[line_x, 0], [line_x, geom.h - 1]])
    cv2.line(out, tuple(np.int32(a)), tuple(np.int32(b)), (255, 0, 255), 2, cv2.LINE_AA)
    for tr in tracks:
        pts = np.int32(geom.to_image(tr.det.contour.reshape(-1, 2)))
        color = (0, 200, 0) if tr.counted else (0, 165, 255)
        cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)
        top = pts[pts[:, 1].argmin()]
        label = f"#{tr.id}"
        if tr.vx is not None:
            label += f" {tr.vx / ppc:.1f} cm/s"
        if tr.det.mult > 1:
            label += f" x{tr.det.mult}"
        put_text(out, label, (int(top[0]) - 20, int(top[1]) - 6), 0.45, color)

    lines = [f"COUNT: {info['count']}", f"BELT: {info['belt']}", info["perf"]]
    cv2.rectangle(out, (8, 8), (330, 18 + 24 * len(lines)), (0, 0, 0), -1)
    for k, s in enumerate(lines):
        put_text(out, s, (16, 30 + 24 * k), 0.6 if k < 2 else 0.45, (255, 255, 255), 2 if k < 2 else 1)

    # inset: flat belt view with the object mask, so viewers see what the system sees
    inset = rect.copy()
    red = np.zeros_like(inset)
    red[:] = (0, 0, 255)
    inset[fg > 0] = cv2.addWeighted(inset, 0.5, red, 0.5, 0)[fg > 0]
    cv2.line(inset, (line_x, 0), (line_x, geom.h - 1), (255, 0, 255), 1)
    sc = min(min(320, out.shape[1] // 3) / geom.w, (out.shape[0] // 3) / geom.h)  # fit width and height
    iw, ih = max(1, int(geom.w * sc)), max(1, int(geom.h * sc))
    inset = cv2.resize(inset, (iw, ih))
    y0, x0 = out.shape[0] - ih - 8, out.shape[1] - iw - 8
    out[y0:y0 + ih, x0:x0 + iw] = inset
    cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (255, 255, 255), 1)
    put_text(out, "flat belt view + mask", (x0, y0 - 6), 0.4)
    return out


# ---------------- main loop ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, camera index (0) or RTSP/HTTP URL")
    ap.add_argument("--config", required=True, help="belt config JSON from calibrate.py")
    ap.add_argument("--out", help="write the annotated video here (.mp4)")
    ap.add_argument("--log", help="write one CSV row per counted object here")
    ap.add_argument("--summary", help="write a JSON summary (count, belt speed per frame) here")
    ap.add_argument("--no-display", action="store_true", help="run without a window")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = int(args.source) if args.source.isdigit() else args.source
    live = isinstance(src, int) or str(src).startswith(("rtsp://", "http://", "https://"))
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 25.0

    quad = np.float32(cfg["belt_quad"])
    geom = BeltGeometry(quad, cfg["belt_length_cm"], cfg["belt_width_cm"], cfg["px_per_cm"])
    ppc = geom.ppc
    line_x = int(round(cfg["count_line_frac"] * geom.w))
    min_area_px = cfg["min_object_cm2"] * ppc * ppc
    fixed_area = cfg["object_area_cm2"] * ppc * ppc if cfg["object_area_cm2"] else None
    clean_areas = deque(maxlen=15)  # blob area of the last 15 single objects (includes shadow, blur)

    speed = BeltSpeed(geom)
    tracker = Tracker(geom, line_x)
    model = None
    init_frames = []
    prev_mask = None
    writer = None
    log_rows = []
    belt_series = []
    proc_ms = deque(maxlen=50)
    t0 = time.monotonic()
    frame_idx = 0
    paused = False

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            tic = time.perf_counter()
            frame = resize_to_width(frame, cfg["frame_width"])
            if live:  # prefer the camera's own frame time; buffered reads arrive in bursts
                pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0  # 0 when the camera does not report it
                t = pos if pos > 0 else time.monotonic() - t0
            else:
                t = frame_idx / fps

            rect = geom.rectify(frame)
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            lab = to_lab(rect)
            speed.step(gray, prev_mask, t)
            v_belt = speed.smoothed()

            if model is None:  # learning the empty belt
                init_frames.append(lab)
                fg = np.zeros(gray.shape, np.uint8)
                if len(init_frames) >= INIT_FRAMES:
                    model = BeltModel(init_frames)
                    init_frames = []
                tracks, belt_src = [], "flow"
            else:
                d2, offset = model.distance(lab, prev_mask)
                fg = foreground_mask(d2, cfg["threshold"])
                # typical single-object blob, learned from clean blobs (it includes the shadow and
                # blur the camera adds); the configured product size is only the starting guess
                samples = list(clean_areas) + [float(np.median(tr.clean_areas)) for tr in tracker.tracks
                                               if len(tr.clean_areas) >= 10]  # singles in view now
                typical = float(np.median(samples)) if samples else fixed_area
                dets = find_objects(fg, geom, min_area_px, typical, learned=bool(samples))

                belt_src = "flow"
                if v_belt is None:  # no belt texture visible: objects ride the belt, use them
                    obj_v = [tr.vx / ppc for tr in tracker.tracks if tr.vx is not None]
                    if obj_v:
                        v_belt, belt_src = float(np.median(obj_v)), "objects"
                vx_px = (v_belt or 0.0) * ppc
                for tr, n in tracker.step(dets, t, vx_px):
                    if n == 1 and tr.clean_areas:  # one size sample per counted single object
                        clean_areas.append(float(np.median(tr.clean_areas)))
                    log_rows.append(dict(time_s=round(t, 3), frame=frame_idx, track_id=tr.id, objects=n,
                                         speed_cms=round(tr.vx / ppc, 2) if tr.vx is not None else "",
                                         belt_cms=round(v_belt, 2) if v_belt is not None else "",
                                         total=tracker.total))
                tracks = tracker.visible(t)
                obj_mask = cv2.dilate(fg, np.ones((7, 7), np.uint8))
                model.update(lab, obj_mask, offset)
                prev_mask = obj_mask

            state = speed.state(v_belt, t)
            belt_series.append(round(v_belt, 3) if v_belt is not None else None)
            proc_ms.append((time.perf_counter() - tic) * 1000)
            ms = float(np.mean(proc_ms))
            belt_txt = "learning belt..." if model is None else (
                f"{abs(v_belt) if abs(v_belt) < 0.05 else v_belt:.1f} cm/s  {state}"
                + (" (from objects)" if belt_src == "objects" else "")
                if v_belt is not None else "n/a (no texture)")
            info = dict(count=tracker.total, belt=belt_txt,
                        perf=f"processing {ms:.1f} ms/frame (~{1000 / max(ms, 1e-3):.0f} FPS on CPU)")
            vis = draw(frame, rect, fg, geom, quad, line_x, tracks, ppc, info)

            if args.out and writer is None:
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
            if writer is not None:
                writer.write(vis)
            frame_idx += 1
            if args.no_display and frame_idx % 100 == 0:
                print(f"frame {frame_idx}: count={tracker.total} belt={belt_txt} {ms:.1f} ms/frame")
            if args.max_frames and frame_idx >= args.max_frames:
                break

        if not args.no_display:
            cv2.imshow("Conveyor counter", vis)
            key = cv2.waitKey(1 if live else max(1, int(1000 / fps) - int(np.mean(proc_ms)))) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = not paused

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    if args.log:
        with open(args.log, "w", newline="") as f:
            fields = ["time_s", "frame", "track_id", "objects", "speed_cms", "belt_cms", "total"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(log_rows)
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(dict(frames=frame_idx, fps=fps, count=tracker.total, mean_proc_ms=float(np.mean(proc_ms)),
                           belt_speed_cms=belt_series, events=log_rows), f)
    print(f"done: {frame_idx} frames, count = {tracker.total}, mean processing {np.mean(proc_ms):.1f} ms/frame")


if __name__ == "__main__":
    main()
