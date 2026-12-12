# Guardex CV assignment

Two classical computer-vision tools. Both run on a plain CPU with OpenCV and NumPy only: no neural networks, no pre-trained models, no GPU.

```
pip install -r requirements.txt
```

## Task 1: conveyor belt counter (`task1_conveyor/`)

Gives three live numbers from one fixed camera: objects counted, speed of each object, and belt speed (with RUNNING / SLOWING / STOPPED).

| File | What it does |
|---|---|
| `calibrate.py` | One-time set-up: click the 4 corners of a belt section, give its real size in cm and the rough object size |
| `conveyor_counter.py` | The counter. Works on a video file, a webcam (`--source 0`) or an RTSP stream |
| `make_synthetic.py` | Makes a CCTV-style test video with known answers (belt slows, stops, restarts; light dims and jumps) |
| `check_synthetic.py` | Scores the counter against those known answers |

```
cd task1_conveyor
python calibrate.py --source my_belt.mp4 --length-cm 100 --width-cm 40 --object-cm2 60 --out belt_config.json
python conveyor_counter.py --source my_belt.mp4 --config belt_config.json --out result.mp4 --log counts.csv
```

### How it works

1. **Flat view.** A homography from the 4 clicked corners turns the slanted camera view into a flat top-down strip of the belt, where pixels are centimetres and motion runs left to right.
2. **Belt speed.** Track corner features on the belt surface between frames (Lucas-Kanade optical flow with a forward-backward check). Pixels covered by objects are skipped. The median shift along the belt gives the speed, smoothed over 0.6 s. If the belt has no texture, it falls back to the speed of the objects riding on it.
3. **Objects.** A per-pixel model of the empty belt (mean and variance in Lab colour) is learned during the first ~1.6 s. Each frame, pixels far from that model are "object". Brightness counts for less than colour, and a whole-frame brightness offset is removed every frame, so shadows and lights switching on and off do not create objects. The model keeps adapting to slow light changes, but almost not under objects, so an object sitting on a stopped belt does not fade away.
4. **Touching objects.** A blob much bigger than one object holds several; the blob area says how many. The typical one-object size is learned from clean single objects (it includes the shadow and blur the camera adds). If two tracked objects merge into one blob, the hidden one is carried along with the belt, so it is neither lost nor counted twice.
5. **Tracking and counting.** Blobs are matched frame to frame, using the belt motion to predict where each object should be. Each track is counted once when its centre crosses the line, and only if it was first seen before the line. So a belt that stops with an object on the line, or a group that splits after the line, does not double count.
6. **Object speed.** Slope of position against time over the last ~0.8 s for each track (not while it is only partly in view).

### Results on synthetic test videos

40 s each, 960x540, 25 fps, off-angle, blurred, noisy, JPEG-compressed. The belt runs at 15 cm/s, slows to 6, stops for 4 s, then restarts at 20. The light dims by 35%, then jumps up. Objects are similar boxes in different colours, with uneven gaps and touching pairs and trains.

| Scene | True count | Counted | Belt speed error | Object speed error |
|---|---|---|---|---|
| seed 7 | 20 | 20 | 0.32 cm/s | 0.65 cm/s |
| seed 11 | 22 | 22 | 0.31 cm/s | 0.47 cm/s |
| seed 23 | 22 | 22 | 0.32 cm/s | 0.53 cm/s |
| seed 31 | 18 | 18 | 0.31 cm/s | 0.42 cm/s |
| mixed sizes (boxes + smaller round items) | 25 | 27 | 0.31 cm/s | 0.65 cm/s |

- The stop is reported on 95% of stopped frames; the rest is the 0.6 s smoothing delay.
- Processing takes about 7–11 ms per frame on a laptop CPU (about 90–150 FPS), so there is a lot of headroom for a small edge board. This was not measured on an edge device.
- In seed 11 the very first objects are a touching pair, seen before any single object, so the size is not learned yet. Until then the configured product size is used and the count is rounded down, because a blob on camera is a bit bigger than the product (shadow, blur).
- These are synthetic videos. Real footage will need a check of `threshold` and `object_area_cm2` in the config.

### Known limits

- **Mixed product sizes.** Counting touching objects by area assumes one product type at a time (normal on a real line). With mixed sizes, a train of touching items can be off by one. A fix: learn one size per product, or split blobs using their shape.
- **Object colour close to the belt colour.** Such objects are hard to separate. A fix: a belt colour with contrast, or an added edge cue.
- **Tall objects.** Their tops are above the belt plane, so their speed is slightly off in the flat view. Measuring at the object's base would fix this.
- **Start-up.** The belt must be empty or moving for the first ~1.6 s while the model learns.
- **One direction only.** Objects are counted when they cross the line in the normal direction. If the belt runs backwards, the speed shows REVERSE but nothing is subtracted from the count.
- **Count timing.** An object is counted when its centre crosses the line. If the belt stops with an object half-way over the line, it is counted once the belt moves again.

## Task 2: find every instance from one example (`task2_find_items/`)

```
cd task2_find_items
python find_items.py photo.jpg --pick apple orange --out result.png --json result.json --debug debug/
```

A window opens for each label: draw a box around ONE apple, press Enter, then ONE orange. The boxes are saved, so later runs can use `--exemplars result_exemplars.json`. More than one example per label is allowed: add another entry with the same label, for example for a different apple variety.

### How it works (search, describe, match)

1. **Learn from the example.** GrabCut (colour models plus a graph cut) separates the item from its background inside the box. From those pixels: a hue-saturation colour histogram and the item's radius.
2. **Search.** Every pixel gets a soft score for how much its colour looks like the item, compared with how common that colour is in the whole photo. So the table or bowl colour scores low (the ratio-histogram idea from Swain and Ballard). Averaging the score over a disc half the item's size is a sliding-window search done in one filter. The peaks of that map are item centres, and touching items still give one peak each. Each peak is moved to the centre of its blob with mean-shift.
3. **Describe.** Each candidate and each example are described in exactly the same way, as a disc at the centre:
   - colour histogram (coarse bins, tolerant to shading)
   - texture histogram (rotation-invariant LBP: orange peel is dimpled, apple skin is smooth)
   - how much of the disc looks like the item
   - how much of the disc is ONE solid patch of item colour (a pile of small look-alike things is not)
4. **Match.** Compare with every example (Bhattacharyya distance), take the best label, keep it only above a score threshold, then remove duplicates (two centres closer than about one radius are the same item).

About 0.2 s per photo on a laptop CPU at 1000 px.

### Tested on (public photos, not included here)

- A bowl with 2 oranges, 5 green apples and 3 russet apples, with nuts, a patterned brass bowl and a cloth. With one example each: 2/2 oranges, 5/5 green apples, no false hits. The russet apples are a different colour variety and are not found from a green example. A second russet example finds them, but also some hazelnut piles of the same brown (see limits).
- A market stack with about 35 oranges and 25 red apples, tightly packed. No wrong labels, but it finds only 15 oranges and 5 apples: in very dense piles, neighbouring peaks merge.

### Known limits

- Colour is the main cue. Items of the same colour but a different kind (russet apple and hazelnut) need a shape or edge cue to separate. The next step would be a gradient shape descriptor (HOG) in the match.
- Circular search window: good for fruit, cans and bottles seen from above. For long items (bottles on their side, cartons), use an oriented box window.
- Very dense piles lose recall.
