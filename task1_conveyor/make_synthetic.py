#!/usr/bin/env python3
"""Make a synthetic CCTV-style conveyor video with known answers, to test the counter.

The scene: an off-angle fixed camera over a textured belt. Objects of different colours and
shapes ride the belt with uneven gaps, some touching. The belt runs, slows, stops, and
restarts faster. The lights dim and then jump brighter, with a little flicker. The output
is blurred, noisy, JPEG-compressed 960x540 video, like a cheap CCTV camera.

Writes:
  synthetic_belt.mp4      the video
  synthetic_config.json   the belt config (the exact belt corners, so no clicking needed)
  synthetic_gt.json       ground truth: belt speed per frame and the true count
"""

import argparse
import json

import cv2
import numpy as np

PPC = 8  # render resolution, px per cm (world plane)
WORLD_W_CM, WORLD_H_CM = 130, 75
BELT_X0, BELT_X1 = 15.0, 115.0  # region of interest along the belt (100 cm)
BELT_Y0, BELT_Y1 = 17.5, 57.5  # belt surface across (40 cm)
LINE_FRAC = 0.6
FPS = 25
OUT_W, OUT_H = 960, 540

# belt speed profile (cm/s): run, slow down, stop, restart faster
PROFILE_T = [0, 12, 15, 19, 21, 25, 27, 60]
PROFILE_V = [15, 15, 6, 6, 0, 0, 20, 20]
# global light level: steady, dims, then a light is switched on
LIGHT_T = [0, 8, 11, 30, 30.2, 60]
LIGHT_G = [1.0, 1.0, 0.65, 0.65, 1.15, 1.15]

MIXED = False
COLORS = [(90, 140, 190), (225, 225, 220), (40, 40, 190), (60, 150, 60), (170, 95, 40), (60, 60, 66), (40, 180, 220)]


def make_belt_texture(rng, length_cm=400):
    h, w = int((BELT_Y1 - BELT_Y0) * PPC), int(length_cm * PPC)
    base = np.full((h, w, 3), (95, 98, 92), np.float32)
    blobs = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 5)
    blobs *= 10 / blobs.std()
    fine = rng.normal(0, 3, (h, w)).astype(np.float32)
    tex = base + (blobs + fine)[..., None]
    for x_cm in np.arange(10, length_cm, 37):  # tape marks / wear spots
        x = int(x_cm * PPC)
        y = int(rng.uniform(0.1, 0.8) * h)
        cv2.rectangle(tex, (x, y), (x + 2 * PPC, y + 5 * PPC), (150, 150, 145), -1)
    for x_cm in (0, 200):  # belt joints (thin lines across the belt)
        x = int(x_cm * PPC)
        tex[:, x:x + 4] *= 0.6
    return np.clip(tex, 0, 255).astype(np.float32)


def make_objects(rng):
    """Objects placed on the belt with uneven gaps; x0 = world x (cm) at t=0."""
    objs = []
    x = -30.0  # first object reaches the belt area after ~3 s
    while x > -620:
        # one product type per run (like a real line), with some size spread; --mixed adds round items
        kind = "round" if MIXED and rng.random() < 0.4 else "box"
        size = 9.0 * rng.uniform(0.95, 1.05)
        dims = (size, size * 0.78) if kind == "box" else (size * 0.9, size * 0.9)
        y = rng.uniform(BELT_Y0 + 7, BELT_Y1 - 7)
        objs.append(dict(x0=x, y=y, w=dims[0], h=dims[1], kind=kind, angle=rng.uniform(-12, 12),
                         color=COLORS[rng.integers(len(COLORS))]))
        r = rng.random()
        if r < 0.15:  # touching the next one along the belt
            x -= dims[0] + 0.1
            objs[-1]["angle"] = 0.0
        elif r < 0.22:  # touching side by side
            objs.append(dict(objs[-1], y=objs[-1]["y"] + dims[1] * (1 if objs[-1]["y"] < 37 else -1) + 0.1,
                             angle=0.0, color=COLORS[rng.integers(len(COLORS))]))
            objs[-2]["angle"] = 0.0
            x -= dims[0] + rng.choice([4, 12, 25])
        else:
            x -= dims[0] + rng.choice([2, 4, 8, 15, 25, 40])
    return objs


def object_polygon(o, x):
    if o["kind"] == "box":
        box = cv2.boxPoints(((x, o["y"]), (o["w"], o["h"]), o["angle"]))
    else:
        box = cv2.ellipse2Poly((0, 0), (100, 100), 0, 0, 360, 10).astype(np.float32) / 100.0
        box = box * [o["w"] / 2, o["h"] / 2] + [x, o["y"]]
    return np.float32(box) * PPC


def render_world(tex, s_cm, objs, static_world, rng):
    world = static_world.copy()
    # belt across the whole canvas width, texture shifted by belt travel (sub-pixel)
    y0, y1 = int(BELT_Y0 * PPC), int(BELT_Y1 * PPC)
    xs = (np.arange(world.shape[1], dtype=np.float32) - s_cm * PPC) % tex.shape[1]
    map_x = np.repeat(xs[None, :], y1 - y0, axis=0)
    map_y = np.repeat(np.arange(y1 - y0, dtype=np.float32)[:, None], world.shape[1], axis=1)
    world[y0:y1] = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    shadow = np.zeros(world.shape[:2], np.float32)
    polys = []
    for o in objs:
        x = o["x0"] + s_cm
        if -15 < x < WORLD_W_CM + 15:
            poly = object_polygon(o, x)
            polys.append((o, poly))
            cv2.fillPoly(shadow, [np.int32((poly + [0.7 * PPC, 0.9 * PPC]) * 16)], 1.0, cv2.LINE_AA, shift=4)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 0.8 * PPC)
    world *= (1 - 0.4 * shadow)[..., None]
    for o, poly in polys:
        p = np.int32(poly * 16)
        color = np.array(o["color"], np.float32)
        cv2.fillPoly(world, [p], color.tolist(), cv2.LINE_AA, shift=4)
        cv2.polylines(world, [p], True, (color * 0.6).tolist(), 2, cv2.LINE_AA, shift=4)
        if o["kind"] == "box":  # a label on the box
            c = poly.mean(axis=0)
            cv2.rectangle(world, tuple(np.int32(c - [12, 8])), tuple(np.int32(c + [12, 8])), (235, 235, 235), -1)
    return world


def make_static_world(rng):
    h, w = WORLD_H_CM * PPC, WORLD_W_CM * PPC
    floor = np.full((h, w, 3), (120, 125, 128), np.float32)
    floor += cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 2)[..., None]
    for y_a, y_b in ((BELT_Y0 - 3, BELT_Y0), (BELT_Y1, BELT_Y1 + 3)):  # side rails
        cv2.rectangle(floor, (0, int(y_a * PPC)), (w, int(y_b * PPC)), (55, 58, 60), -1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lamp = 0.8 + 0.35 * np.exp(-(((xx - 0.35 * w) / (0.5 * w)) ** 2 + ((yy - 0.4 * h) / (0.7 * h)) ** 2))
    return floor, lamp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--prefix", default="synthetic")
    ap.add_argument("--mixed", action="store_true", help="mix boxes with smaller round items (harder)")
    args = ap.parse_args()
    global MIXED
    MIXED = args.mixed
    rng = np.random.default_rng(args.seed)

    tex = make_belt_texture(rng)
    objs = make_objects(rng)
    static_world, lamp = make_static_world(rng)
    # camera: off-angle view of the world plane (far side squeezed, slight roll)
    world_corners = np.float32([[0, 0], [WORLD_W_CM * PPC, 0], [WORLD_W_CM * PPC, WORLD_H_CM * PPC], [0, WORLD_H_CM * PPC]])
    img_corners = np.float32([[190, 70], [820, 35], [1010, 560], [-70, 515]])
    Hcam = cv2.getPerspectiveTransform(world_corners, img_corners)

    belt_world = np.float32([[BELT_X0, BELT_Y0], [BELT_X1, BELT_Y0], [BELT_X1, BELT_Y1], [BELT_X0, BELT_Y1]]) * PPC
    quad = cv2.perspectiveTransform(belt_world.reshape(-1, 1, 2), Hcam).reshape(-1, 2)
    assert (quad >= 0).all() and (quad[:, 0] < OUT_W).all() and (quad[:, 1] < OUT_H).all(), quad

    n = int(args.seconds * FPS)
    writer = cv2.VideoWriter(f"{args.prefix}_belt.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H))
    s = 0.0
    speeds, travel = [], []
    for i in range(n):
        t = i / FPS
        v = float(np.interp(t, PROFILE_T, PROFILE_V))
        speeds.append(v)
        travel.append(s)
        world = render_world(tex, s, objs, static_world, rng)
        gain = float(np.interp(t, LIGHT_T, LIGHT_G)) * (1 + 0.015 * np.sin(2 * np.pi * 3.1 * t))
        world = world * lamp[..., None] * gain
        frame = cv2.warpPerspective(np.clip(world, 0, 255).astype(np.uint8), Hcam, (OUT_W, OUT_H),
                                    flags=cv2.INTER_AREA, borderValue=(40, 40, 40))
        frame = cv2.GaussianBlur(frame, (0, 0), 0.8).astype(np.float32)
        frame += rng.normal(0, 3.0, frame.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])[1], cv2.IMREAD_COLOR)
        put_ts = f"CAM-03  2026-12-09 14:{(i // FPS) // 60:02d}:{(i // FPS) % 60:02d}"
        cv2.putText(frame, put_ts, (OUT_W - 330, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        writer.write(frame)
        s += v / FPS
    writer.release()

    # ground truth: objects whose centre crosses the counting line during the video
    line_x = BELT_X0 + LINE_FRAC * (BELT_X1 - BELT_X0)
    travel = np.array(travel)
    crossings = []
    for k, o in enumerate(objs):
        xs = o["x0"] + travel
        if xs[0] < line_x <= xs[-1]:
            crossings.append(dict(object=k, frame=int(np.argmax(xs >= line_x))))
    with open(f"{args.prefix}_gt.json", "w") as f:
        json.dump(dict(fps=FPS, frames=n, belt_speed_cms=speeds, gt_count=len(crossings), crossings=crossings), f)
    with open(f"{args.prefix}_config.json", "w") as f:
        json.dump(dict(belt_quad=quad.round(1).tolist(), belt_length_cm=BELT_X1 - BELT_X0,
                       belt_width_cm=BELT_Y1 - BELT_Y0, frame_width=OUT_W, count_line_frac=LINE_FRAC,
                       object_area_cm2=60), f, indent=2)  # rough product footprint (9 x 7 cm box)
    print(f"wrote {args.prefix}_belt.mp4 ({n} frames), true count = {len(crossings)}")


if __name__ == "__main__":
    main()
