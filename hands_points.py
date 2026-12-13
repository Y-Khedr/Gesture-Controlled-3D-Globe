import time  # timer for fps, dt and the MediaPipe timestamps
import cv2  # OpenCV: camera, drawing and the window
import numpy as np  # numpy for the circle mask and for fitting a line to my hand movement
import mediapipe as mp  # MediaPipe finds the 21 points on each hand
import math  # distances (math.dist) and the slowdown curve (math.exp)
from collections import deque  # a list that is quick to trim from the front, I use it to remember my last hand movements
from mediapipe.tasks.python import BaseOptions, vision  # the pieces needed to set up the hand detector
from gestures import finger_states, pinch_ratio, PinchDetector  # my own gesture code from gestures.py
from globe import make_grid, render_globe, paste_circle  # my own globe code from globe.py

CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS  # pairs of points that make the lines of the hand skeleton

options = vision.HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path="hand_landmarker.task"),  # where the downloaded model file is
    running_mode = vision.RunningMode.VIDEO,  # VIDEO mode so it tracks my hand from one frame to the next
    num_hands = 2, #caps the number of hands
)
landmarker = vision.HandLandmarker.create_from_options(options)  # built once here, it is heavy so never inside the loop

cap = cv2.VideoCapture(0)  # first camera on my laptop
if not cap.isOpened():
    raise SystemExit("Could not open the webcam.")  # stop right away with a clear message if the camera won't open
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the newest frame so I never see old ones

start = time.perf_counter()  # the moment my program started, used for the timestamps
last_ts = -1  # the last timestamp given to MediaPipe, they must always go up


detectors = {"Left": PinchDetector(), "Right": PinchDetector()}  # one pinch memory per hand so they don't mix

texture = cv2.imread("earth.jpg")  # the flat world map that gets wrapped around the globe
if texture is None:
    raise SystemExit("Could not load earth.jpg")  # missing file or wrong folder
texture = cv2.resize(texture, (1024, 512), interpolation=cv2.INTER_AREA)  # shrinking the map once, with averaging, stops the surface from shimmering when it turns
RENDER_SIZE = 400  # the globe is always drawn this big, then stretched to the size I want
grid = make_grid(RENDER_SIZE)  # sphere coordinates and shading, built once because they never change
inside = grid[3]  # the mask of pixels inside the circle
mask_small = inside.astype(np.uint8)  # same mask as 0s and 1s so OpenCV can resize it

# settings, all the numbers I can tweak to change how it feels
SMOOTHING = 0.3  # how much of the gap the drawn rotation closes each loop (1.0 = no smoothing)
MOVE_SMOOTHING = 0.3  # same idea for the globe's position and size
DRAG_GAIN = 1.3  # 1.0 means the surface follows my hand exactly, higher turns it more per movement
SPIN_GAIN = 1.4  # multiplies my release speed, higher makes a flick spin harder
SPIN_WINDOW = 0.2  # seconds of hand movement before the release that decide the flick speed
FRICTION_SECONDS = 2.0  # time for the spin to fade to about 37%, higher means it coasts longer
MAX_SPIN = 15.0  # cap on the spin speed in radians per second so a glitch can't fling it
MIN_SPIN = 0.05  # below this speed the spin just stops instead of crawling forever
PITCH_LIMIT = 1.3  # how far I can tilt the globe up or down, in radians (about 75 degrees)
GRAB_ZONE = 1.25  # a pinch or fist must start within this many radii of the globe's center to grab it
DEFAULT_DIAMETER = 300  # size of a new globe
MIN_DIAMETER = 80  # smallest size
MAX_DIAMETER = 600  # biggest size
FIST_HOLD = 0.4  # seconds a fist must be held before it counts
ARM_WINDOW = 1.5  # after the fist I have this long to open my hand and create the globe
FLICK_MIN_SPEED = 500  # my pointing finger must move faster than this (pixels per second) to push the globe
FLICK_GAIN = 1.6  # how much spin a swipe gives, higher means a harder spin from the same swipe
FLICK_MAX = 25.0  # the fastest a swipe can make it spin, in radians per second
FLICK_WINDOW = 0.12  # seconds of hand movement used to measure the swipe speed
PUSH_RATE = 12.0  # how quickly the globe's speed catches up with my finger while I push it
POST_GRAB_PAUSE = 0.3  # seconds after letting go of the globe before a swipe counts, so releasing can't push it twice
CLOSE_DISTANCE = 45  # squeezing both pinches closer than this (pixels) closes the globe
WARN_DISTANCE = 65  # closer than this the outline turns red, a warning that one more squeeze closes it
PALM = (0, 5, 9, 13, 17)  # the wrist and the four finger bases, their average is the middle of my palm
LABELS = ("Left", "Right")


def clamp(value, low, high):
    return max(low, min(high, value))  # keeps a number between low and high


def palm_center(points):
    return (sum(points[i][0] for i in PALM) // len(PALM),
            sum(points[i][1] for i in PALM) // len(PALM))  # middle of the palm, much steadier than the fingertips


def release_velocity(history):
    # the flick speed: fit a straight line through the last moments of the drag, the slope is the speed
    if len(history) < 3:
        return 0.0, 0.0
    t_end = history[-1][0]
    recent = [s for s in history if t_end - s[0] <= SPIN_WINDOW]  # only the last SPIN_WINDOW seconds
    if len(recent) < 3:
        return 0.0, 0.0
    ts = np.array([s[0] for s in recent]) - recent[0][0]  # times, starting from 0
    if ts[-1] < 0.05:
        return 0.0, 0.0  # too short to measure a speed
    yaw_speed = np.polyfit(ts, [s[1] for s in recent], 1)[0]  # radians per second around the vertical axis
    pitch_speed = np.polyfit(ts, [s[2] for s in recent], 1)[0]  # radians per second for the tilt
    return float(yaw_speed), float(pitch_speed)  # a line fit survives the camera's every-third-frame jumps, two single readings would not


def hand_velocity(hist):
    # how fast my hand moves in pixels per second, a straight line fit through its last FLICK_WINDOW seconds
    if len(hist) < 3:
        return 0.0, 0.0
    t_end = hist[-1][0]
    recent = [s for s in hist if t_end - s[0] <= FLICK_WINDOW]  # only the newest samples
    if len(recent) < 3:
        return 0.0, 0.0
    ts = np.array([s[0] for s in recent]) - recent[0][0]  # times starting from 0
    if ts[-1] < 0.04:
        return 0.0, 0.0  # too short to measure a speed
    vx = np.polyfit(ts, [s[1] for s in recent], 1)[0]  # sideways speed
    vy = np.polyfit(ts, [s[2] for s in recent], 1)[0]  # up/down speed
    return float(vx), float(vy)


yaw, pitch = 0.0, 0.0  # the spin and tilt I actually draw
target_yaw, target_pitch = 0.0, 0.0  # where my hand says they should be, the drawn ones chase these
vel_yaw, vel_pitch = 0.0, 0.0  # current spin speeds in radians per second, needed for the coasting after a flick
prev_pos = None  # where my palm was last frame while spinning, None means I was not spinning
history = deque()  # recent (time, yaw, pitch) samples while I drag

globe_exists = False  # nothing exists until I make a fist and open my hand
globe_x, globe_y, globe_d = 0.0, 0.0, 0.0  # center and diameter I draw right now
target_x, target_y, target_d = 0.0, 0.0, 0.0  # center and diameter my hands asked for, the drawn ones chase these
fist_start = {name: None for name in LABELS}  # when each hand started its fist, None if it is not a fist
armed_until = {name: 0.0 for name in LABELS}  # until when each hand is ready to create the globe by opening
fist_grab = {name: False for name in LABELS}  # True while that hand's fist is carrying the globe
fist_offset = {name: (0.0, 0.0) for name in LABELS}  # where the globe's center is relative to my fist, so it doesn't jump
pinch_latch = {name: False for name in LABELS}  # True while that hand's pinch started on the globe and still holds it
was_pinched = {name: False for name in LABELS}  # was that hand pinching last frame
palm_hist = {name: deque() for name in LABELS}  # recent palm positions of each hand, needed to measure swipe speed
closing = False  # True while the globe is shrinking away after I squeezed it closed
last_grab_time = -10.0  # the last time I was holding the globe, used for the pause after letting go
show_debug = True  # the d key hides or shows the numbers on the screen
mode = "idle"  # what I am doing with the globe right now

prev_t = time.perf_counter()  # time of the previous frame
fps = 0  # smoothed frames per second
while True:
    ok, frame = cap.read()  # newest picture from the camera
    if not ok:
        break  # the camera stopped giving frames
    frame = cv2.flip(frame, 1)  # mirror it so it moves like a mirror and the left/right labels are correct
    now = time.perf_counter()  # the time right now
    dt = now - prev_t  # seconds since the last frame
    prev_t = now  # remember for next round
    step = min(dt, 0.1)  # dt capped at 0.1 s so a freeze can't throw the globe far in one jump
    if dt > 0:
        fps = 0.9 * fps + 0.1 * (1 / dt)  # 10% of the new reading goes into my average so the number stays calm
    if show_debug:
        cv2.putText(frame, f"FPS {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)  # fps in green at the top left

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is blue-green-red, MediaPipe wants red-green-blue
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb)  # wrapped in the format MediaPipe expects

    timestamp_ms = int((time.perf_counter() - start) * 1000)  # milliseconds since my program started
    if(timestamp_ms <= last_ts):
        timestamp_ms = last_ts + 1  # timestamps must always increase so nudge it forward if it didn't
    last_ts = timestamp_ms  # remember it for the next frame

    result = landmarker.detect_for_video(image, timestamp_ms)  # the model finds my hands here

    h, w, _ = frame.shape  # height and width of the frame in pixels
    #for Globe
    yaw += SMOOTHING * (target_yaw - yaw)  # drawn spin moves a fraction toward the target, this hides the camera's jumpy frames
    pitch += SMOOTHING * (target_pitch - pitch)  # same for the tilt
    globe_x += MOVE_SMOOTHING * (target_x - globe_x)  # drawn center glides toward where my hands want it
    globe_y += MOVE_SMOOTHING * (target_y - globe_y)
    globe_d += MOVE_SMOOTHING * (target_d - globe_d)  # and the size too
    d = int(globe_d)  # diameter in whole pixels
    if globe_exists and d >= 4:
        globe_img = render_globe(texture, grid, yaw, pitch)  # the globe at the current spin and tilt, at the fixed render size
        interp = cv2.INTER_AREA if d < RENDER_SIZE else cv2.INTER_LINEAR  # averaging looks best when shrinking, linear when stretching
        globe_img = cv2.resize(globe_img, (d, d), interpolation=interp)  # stretched or shrunk to the size I want right now
        mask = cv2.resize(mask_small, (d, d), interpolation=cv2.INTER_NEAREST).astype(bool)  # circle mask resized to match, nearest keeps the edge sharp
        paste_circle(frame, globe_img, mask, int(globe_x), int(globe_y))  # paste only the circle, it handles the screen edges
    if not globe_exists:
        cv2.putText(frame, "Make a fist, then open your hand", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # hint so I remember how to create the globe

    seen = set()  # hands seen in this frame
    pinch_pts = {}  # label -> the point between that hand's thumb and index, only for pinching hands
    palms = {}  # label -> the middle of that hand's palm
    pointers = {}  # label -> index fingertip, only for hands that are pointing
    create_at = None  # where to create the globe this frame, None if I didn't just open a hand
    for hand, handedness in zip(result.hand_landmarks, result.handedness):  # each detected hand with its left/right label
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]  # the 21 points from 0-1 values to pixel positions

        for c in CONNECTIONS:
            cv2.line(frame, points[c.start], points[c.end], (255, 255, 255), 2)  # white skeleton lines


        for p in points:
            cv2.circle(frame, p, 4, (0,255,0), -1)  # green dot on each of the 21 points

        label = handedness[0].category_name  # "Left" or "Right"
        score = handedness[0].score  # how sure the model is about that label
        wx, wy = points[0]  # point 0 is my wrist, used as the spot to write text
        palm = palm_center(points)  # the middle of this palm, I follow this when dragging
        palms[label] = palm
        hist = palm_hist[label]  # this hand's recent positions
        hist.append((now, palm[0], palm[1]))  # add where the palm is now
        while hist and now - hist[0][0] > 0.3:
            hist.popleft()  # forget positions older than 0.3 seconds

        if show_debug:
            cv2.putText(frame, f"{label} {score:.2f}", (wx, wy + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)  # hand label and score under the wrist
        
        states = finger_states(points)  # which of my fingers are up
        is_fist = not any(states.values())  # a fist means no finger is up
        is_open = all(states.values())  # an open hand means all five are up

        ratio = pinch_ratio(points)  # thumb to index distance compared to my palm size
        raw = math.dist(points[4], points[8])  # same distance in plain pixels, just to compare
        if show_debug:
            cv2.putText(frame, f"pinch {ratio:.2f}  raw {raw:.0f}px", (wx, wy + 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)  # both numbers on the screen

        if is_fist:
            detectors[label].pinched = False  # in a fist my thumb touches my fingers, that must not count as a pinch
            pinched = False
        else:
            pinched = detectors[label].update(ratio)  # this hand's pinch memory decides if it is pinched now
        seen.add(label)  # this hand was seen
        is_point = states["index"] and not (states["middle"] or states["ring"] or states["pinky"]) and not pinched  # only my index finger is up and I am not pinching
        if is_point:
            pointers[label] = points[8]  # the index fingertip is what pushes the globe

        # fist: carries the globe if it starts on it, otherwise it prepares the creation gesture
        if is_fist:
            if fist_start[label] is None:
                fist_start[label] = now  # the fist just started
                radius = max(globe_d, 1.0) / 2  # current radius of the globe
                if globe_exists and math.dist(palm, (globe_x, globe_y)) <= GRAB_ZONE * radius:
                    fist_grab[label] = True  # the fist started on the globe, so I carry it
                    fist_offset[label] = (globe_x - palm[0], globe_y - palm[1])  # remember where the globe is relative to my fist
                else:
                    fist_grab[label] = False  # the fist started away from the globe
            elif now - fist_start[label] >= FIST_HOLD and not fist_grab[label]:
                armed_until[label] = now + ARM_WINDOW  # held long enough, so opening my hand soon will create the globe
        else:
            fist_start[label] = None  # no fist anymore so the timer resets
            fist_grab[label] = False  # and I let go of the globe
            if is_open and now < armed_until[label]:
                create_at = palm  # the globe appears in the middle of my palm
                armed_until[label] = 0.0  # gesture used up so it can't fire twice

        if pinched:
            mid = ((points[4][0] + points[8][0]) // 2, (points[4][1] + points[8][1]) // 2)  # point between my thumb tip and index tip
            cv2.circle(frame, mid, 14, (0, 0, 255), 3)  # red ring on the pinch
            if show_debug:
                cv2.putText(frame, "PINCH", (wx, wy + 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)  # the word PINCH in red
            pinch_pts[label] = mid  # saved so I can use both hands later
            if not was_pinched[label]:
                radius = max(globe_d, 1.0) / 2
                pinch_latch[label] = globe_exists and math.dist(mid, (globe_x, globe_y)) <= GRAB_ZONE * radius  # this pinch just started, it only grabs the globe if it started on it
        else:
            pinch_latch[label] = False  # no pinch, no grab
        was_pinched[label] = pinched  # remembered for the next frame
        
        #this keeps only the the finger names whos value is true
        up = [name for name, is_up in states.items() if is_up]

        if show_debug:
            cv2.putText(frame, " ".join(up) or "none", (wx, wy + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)  # which fingers are up, or "none" for a fist

    if create_at is not None:
        globe_exists = True  # the globe now exists
        closing = False  # and it is not closing anymore if it was
        globe_x = target_x = float(create_at[0])  # it appears right in my palm
        globe_y = target_y = float(create_at[1])
        globe_d = 40.0  # starts small...
        target_d = float(DEFAULT_DIAMETER)  # ...and grows to its normal size
        vel_yaw = vel_pitch = 0.0  # no spin to begin with
        prev_pos = None  # nothing is being dragged yet
        history.clear()

    mode = "idle"  # nothing is happening unless one of the cases below applies
    fist_movers = [name for name in LABELS if fist_grab[name] and name in seen]  # hands carrying the globe with a fist
    spinners = [name for name in pinch_pts if pinch_latch[name]]  # hands holding the globe with a pinch
    if closing:
        # the globe is shrinking away
        target_d = 0.0  # shrink toward nothing
        vel_yaw = vel_pitch = 0.0
        prev_pos = None
        history.clear()
        mode = "close"
        if globe_d < 8:
            globe_exists = False  # small enough, the globe is gone
            closing = False
    elif globe_exists and len(pinch_pts) == 2 and spinners:
        # both hands pinch (at least one started on the globe): move and resize
        ax, ay = pinch_pts["Left"]  # where my left hand pinches
        bx, by = pinch_pts["Right"]  # where my right hand pinches
        target_x = (ax + bx) / 2  # the globe's center goes between my two hands
        target_y = (ay + by) / 2
        target_d = clamp(math.dist((ax, ay), (bx, by)), MIN_DIAMETER, MAX_DIAMETER)  # diameter is the distance between my hands, kept inside the limits
        gap = math.dist((ax, ay), (bx, by))  # the real distance between my hands, before the limits
        cv2.line(frame, (ax, ay), (bx, by), (255, 200, 0), 2)  # a line between my hands so I see what sets the size
        vel_yaw = vel_pitch = 0.0  # no spin while I hold it with two hands
        prev_pos = None
        history.clear()
        last_grab_time = now  # I am holding the globe
        mode = "resize"
        if gap < WARN_DISTANCE:
            mode = "close"  # squeezing my hands together, the outline turns red as a warning
        if gap < CLOSE_DISTANCE:
            closing = True  # squeezed all the way, the globe closes
    elif globe_exists and fist_movers:
        # a fist on the globe carries it around
        name = fist_movers[0]
        target_x = palms[name][0] + fist_offset[name][0]  # the globe keeps its place relative to my fist
        target_y = palms[name][1] + fist_offset[name][1]
        vel_yaw = vel_pitch = 0.0  # grabbing it stops the spin
        prev_pos = None
        history.clear()
        last_grab_time = now  # I am holding the globe
        mode = "move"
    elif globe_exists and spinners:
        # one hand pinching on the globe: drag to spin and tilt
        pos = palms[spinners[0]]  # I follow the palm, it is much steadier than the fingertips
        if prev_pos is None:
            vel_yaw = vel_pitch = 0.0  # first frame of the grab, so any spinning stops, like catching it
            history.clear()
        else:
            #print("dx", pos[0] - prev_pos[0])
            radius = max(globe_d, 1.0) / 2  # current radius, so the surface follows my hand at any size
            target_yaw -= (pos[0] - prev_pos[0]) / radius * DRAG_GAIN  # moving right turns the surface right
            target_pitch = clamp(target_pitch - (pos[1] - prev_pos[1]) / radius * DRAG_GAIN, -PITCH_LIMIT, PITCH_LIMIT)  # moving up or down tilts it, clamped so it can't flip over
        prev_pos = pos  # remembered for the next frame
        last_grab_time = now  # I am holding the globe
        history.append((now, target_yaw, target_pitch))  # keep a record of the movement, the flick speed is measured from it
        while history and now - history[0][0] > 0.4:
            history.popleft()  # forget movements older than 0.4 seconds
        mode = "spin"
    else:
        # nothing is holding the globe, so it coasts
        if prev_pos is not None:
            vel_yaw, vel_pitch = release_velocity(history)  # I just let go, so measure how fast I was moving
            vel_yaw = clamp(vel_yaw * SPIN_GAIN, -MAX_SPIN, MAX_SPIN)  # boosted a bit and kept inside the safety limit
            vel_pitch = clamp(vel_pitch * SPIN_GAIN, -MAX_SPIN, MAX_SPIN)
            history.clear()
        prev_pos = None  # next time I grab it counts as a fresh grab
        if now - last_grab_time > POST_GRAB_PAUSE:
            # a pointing finger swiped across the globe pushes it, the faster the swipe the harder it spins
            radius = max(globe_d, 1.0) / 2
            for name, tip in pointers.items():
                if math.dist(tip, (globe_x, globe_y)) > radius * 1.1:
                    continue  # my fingertip is not over the globe
                vx, vy = hand_velocity(palm_hist[name])  # how fast my hand is moving
                if abs(vx) < FLICK_MIN_SPEED or abs(vx) < 2 * abs(vy):
                    continue  # too slow, or not a mostly sideways swipe
                desired = clamp(-vx / radius * FLICK_GAIN, -FLICK_MAX, FLICK_MAX)  # the spin speed my swipe asks for (moving right turns it right)
                if desired * vel_yaw > 0 and abs(desired) <= abs(vel_yaw):
                    continue  # it already spins faster that way, my finger shouldn't slow it
                vel_yaw += (desired - vel_yaw) * min(1.0, PUSH_RATE * step)  # the globe's speed catches up with my finger
                mode = "flick"
        target_yaw += vel_yaw * step  # keeps turning at its current speed
        target_pitch += vel_pitch * step
        if abs(target_pitch) >= PITCH_LIMIT:
            target_pitch = clamp(target_pitch, -PITCH_LIMIT, PITCH_LIMIT)
            vel_pitch = 0.0  # it hit the tilt limit so the tilt stops
        fade = math.exp(-step / FRICTION_SECONDS)  # how much speed is left after this frame, same fade at any fps
        vel_yaw *= fade
        vel_pitch *= fade
        if abs(vel_yaw) < MIN_SPIN:
            vel_yaw = 0.0  # too slow to matter, stop
        if abs(vel_pitch) < MIN_SPIN:
            vel_pitch = 0.0

    if globe_exists:
        outline = {"idle": (200, 200, 200), "spin": (0, 255, 0), "move": (0, 165, 255), "resize": (255, 200, 0), "flick": (255, 0, 255), "close": (0, 0, 255)}[mode]  # outline color shows what I am doing: grey idle, green spin, orange move, blue resize, purple flick, red closing
        cv2.circle(frame, (int(globe_x), int(globe_y)), int(globe_d / 2), outline, 2)  # draw the outline around the globe
    if show_debug:
        cv2.putText(frame, f"mode: {mode}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)  # current mode under the fps
    
    for name in LABELS:
        if name not in seen:
            detectors[name].pinched = False  # a hand left the frame so its pinch can't stay stuck on
            fist_start[name] = None  # and its fist timer resets
            fist_grab[name] = False
            pinch_latch[name] = False
            was_pinched[name] = False
            palm_hist[name].clear()  # and its position history
    cv2.imshow("Hand points", frame)  # the finished frame in the window
    key = cv2.waitKey(1) & 0xFF  # which key I pressed, if any
    if key == ord("q"):
        break  # q ends the program
    elif key == ord("d"):
        show_debug = not show_debug  # d shows or hides the numbers
    elif key == ord("r"):
        globe_exists = False  # r removes the globe so I can create it again
        closing = False
        vel_yaw = vel_pitch = 0.0
        prev_pos = None
        history.clear()

landmarker.close()  # free the hand detector
cap.release()  # give the camera back
cv2.destroyAllWindows()  # close the window