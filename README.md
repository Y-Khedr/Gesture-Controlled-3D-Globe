# Gesture-Controlled 3D Globe

A webcam project: make a fist and open your hand to create a globe, then spin it with a flick, tilt it, carry it, and resize it with two hands. Everything runs on a laptop CPU.

![Demo](demo.gif)

> The hand landmarks come from Google's **pretrained** MediaPipe Hand Landmarker. I did not train a model. Everything on top of it is my own code: the gesture rules, the pinch measurement, the flick physics and the sphere renderer.

## Controls

| Gesture | Result |
| --- | --- |
| Fist (0.4 s), then open hand | The globe grows out of your palm |
| Pinch on the globe and drag | Spin (left/right) and tilt (up/down) |
| Release the pinch while moving | The globe keeps spinning and slowly stops |
| Pinch again while it spins | Catches it |
| Fist on the globe, then move | Carries it around |
| Pinch with both hands | Moves it and sets its size to the distance between your hands |
| Point with your index finger and swipe across the globe | A hard spin, the faster the swipe the harder it spins |
| Pinch with both hands and squeeze them together | Closes the globe |
| Fist away from the globe, then open | Summons it to that spot |

Keys: `d` shows/hides the debug numbers, `r` removes the globe, `q` quits. The outline color shows the mode: grey = idle, green = spin, orange = move, blue = resize, purple = swipe, red = closing.

## How it works

1. **Hand landmarks.** MediaPipe returns 21 points per hand in `VIDEO` mode, so it tracks between frames instead of re-detecting.
2. **Finger states.** A finger counts as extended when its tip is farther from the wrist than its middle joint. This works at any hand rotation, unlike comparing screen heights.
3. **Pinch measure.** The thumb-to-index distance is divided by the palm size (wrist to middle-finger base), so it is the same near or far from the camera.
4. **Pinch without flicker.** A pinch starts below 0.25 and only ends above 0.40 (hysteresis, like a Schmitt trigger).
5. **Smooth motion.** The webcam delivers new pictures less often than the loop runs, so the drawn rotation chases a target angle instead of jumping.
6. **Flick.** On release, a straight line is fitted through the last 0.2 s of palm movement. Its slope is the spin speed, which then fades exponentially (frame-rate independent).
7. **Swipe.** While a pointing finger moves over the globe faster than a threshold, the globe's speed is pulled toward the finger's speed, so a faster swipe gives a harder spin and a slow pass does nothing.
8. **Close.** Squeezing two pinches closer than a set distance shrinks the globe away, the reverse of pulling them apart to make it bigger.
9. **Sphere rendering.** For every output pixel the code works out which pixel of the flat world map it shows (inverse mapping), applies the spin and tilt rotations, samples the map with `cv2.remap`, and multiplies by a simple lighting term.

## Setup

Tested on Windows with Python 3.13 and MediaPipe 1.3.0.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the two files that are not in this repo:

```
python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', 'hand_landmarker.task')"
python -c "import urllib.request; urllib.request.urlretrieve('https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg', 'earth.jpg')"
```

Then run:

```
python hand_points.py
```

## Files

| File | What it does |
| --- | --- |
| `hand_points.py` | Camera loop, gestures, globe state and physics |
| `gestures.py` | Finger states, pinch ratio and the pinch detector |
| `globe.py` | Sphere rendering, shading and pasting onto the frame |

## Limitations

- The pinch and fist rules are heuristics tuned on my own hand, so other hands may need different thresholds.
- Hidden fingers are guessed by the model, so poses with hidden fingers are less reliable.
- Hands are told apart by MediaPipe's left/right label, which can swap when hands cross.
- The globe is drawn with a simple texture lookup, so it is not a 3D engine (no zoom or perspective).

## What I learned

The trickiest part wasn't the model—it was dealing with camera frame-rate mismatches causing jerky motion, and keeping gesture detection smooth when hands cross or occlude. 
## Credits

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) for the pretrained hand model.
- World map texture from the three.js examples (downloaded separately, not included here).
- Inspired by [chrisoh-zip/hand-tracking-model](https://github.com/chrisoh-zip/hand-tracking-model) and [chrisoh-zip/3d-globe](https://github.com/chrisoh-zip/3d-globe). I wrote this version from scratch.
