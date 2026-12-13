import math


WRIST = 0
FINGERS = {
    "index": (6, 8),
    "middle": (10, 12),
    "ring": (14, 16),
    "pinky": (18, 20),
}

class PinchDetector:
    def __init__(self, on_below=0.25, off_above=0.4):
        self.on_below = on_below
        self.off_above = off_above
        self.pinched = False

    def update(self, ratio):
        if self.pinched and ratio > self.off_above:
            self.pinched = False
        elif not self.pinched and ratio < self.on_below:
            self.pinched = True
        return self.pinched

def pinch_ratio(points):
    palm_size = math.dist(points[0], points[9])
    return math.dist(points[4], points[8]) / palm_size


def finger_states(points):
    wrist = points[WRIST]
    states = {}

    for name, (joint, tip) in FINGERS.items():
        states[name] = math.dist(points[tip], wrist) > math.dist(points[joint], wrist)

    thumb_tip = points[4]
    thumb_joint = points[3]
    pinky_base = points[17]
    states["thumb"] = math.dist(thumb_tip, pinky_base) > math.dist(thumb_joint, pinky_base)

    return states
