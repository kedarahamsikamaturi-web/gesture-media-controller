"""Finger counter and hand-gesture media controller.

It finds your hands on the webcam, counts the raised fingers, and uses two
hand gestures to control the music or video that is playing on the same
computer.

SETUP (Windows)
1. Put this file in a folder and open a Command Prompt in that folder.
2. Install the libraries:   python -m pip install mediapipe==0.10.35
   (that also brings OpenCV, which is the cv2 module)
3. Run it:                  python finger_counter.py

THE TWO GESTURES
- Volume: pinch the thumb tip and the index tip of one hand together, then
  move them apart to go louder and together to go quieter. Touching is 0 and
  wide is 100. The level is written on screen like "vol: 60". The pinch is
  measured against your own hand size, so it works near or far from the
  camera. A closed hand does not move the volume, so counting a fist is safe.
- Play/pause: hold up the index and the middle finger with the ring and the
  pinky folded down (a peace sign) for about one second. "play/pause" shows
  on screen for a second, and the toggle does not happen again until you put
  the hand down and make the sign again.

Volume and play/pause work by pressing the Windows media keys, so that part
needs Windows. On any other system the program prints one line about it and
the finger counting keeps working as it did.

WHAT YOU SHOULD SEE
A window called "Finger Counter" opens with your webcam picture, mirrored
like a selfie. Show one hand or both hands and each hand gets 21 red dots with
white lines. Each hand's own count is written just below its wrist, and the
total of all hands is in the top left corner like "total: 7", with "vol: 60"
under it.

The volume number starts at 50 and counts from there, because Windows does not
tell another program the exact volume level without extra libraries.

IF SOMETHING GOES WRONG
- "No camera found": another app (Zoom, Teams, Camera) is using the webcam.
  Close that app and run again. The file already tries camera 0, 1 and 2.
- "Could not download the model": no internet on the first run. Open the
  MODEL_URL link below in a browser, save hand_landmarker.task in this same
  folder, then run again.
- "No module named cv2" or "No module named mediapipe": the pip line did
  not finish. Run it again and read the last red line.
- The count stays at 0 or jumps: keep your hands up, palm to the camera,
  fingers apart, in a well lit room, about an arm away.
- The volume does not move: this part needs Windows. On a Mac or a Linux
  machine the count still works and the volume line stays put.

QUIT: press q (or Esc).

Note: many YouTube tutorials use mp.solutions.hands. Newer MediaPipe removed
that old API, so this file uses the current tasks API instead.
"""

import ctypes
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# The hand model file MediaPipe needs. It is downloaded once, next to this script.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
# A script has __file__ (the path of this file). A notebook cell has none, so
# the model goes in the working folder, which is the folder the notebook is in.
MODEL_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
MODEL_FILE = os.path.join(MODEL_DIR, "hand_landmarker.task")

# MediaPipe numbers the 21 hand points from 0 (wrist) to 20 (pinky tip).
TIPS = [4, 8, 12, 16, 20]     # the five finger tips
JOINTS = [6, 10, 14, 18]      # middle joint of index, middle, ring, pinky
THUMB_BASE = 2                # where the thumb joins the palm
THUMB_JOINT = 3               # the thumb's own middle joint
PINKY_BASE = 17               # where the pinky joins the palm
INDEX_MCP = 5                 # where the index joins the palm

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_POS = (10, 50)

# Media controller settings.
MIDDLE_MCP = 9                # base of the middle finger, used to measure hand size
PINCH_MIN = 0.05              # pinch this closed means volume 0
PINCH_MAX = 1.00              # pinch this wide means volume 100
PINCH_ENGAGE = 0.25           # the pinch takes over only when the tips get this close
PINCH_RELEASE = 1.05          # opening wider than this lets the volume go
VOLUME_STEP = 2               # one Windows volume key moves the level about this much
VOLUME_START = 50             # where the shown level starts
PEACE_HOLD = 1.0              # seconds the peace sign must be held to toggle
PEACE_GRACE = 0.2             # seconds the sign may blink out and still count as held
TOGGLE_COOLDOWN = 1.0         # seconds before another toggle can be sent
CONFIRM_SECONDS = 1.0         # how long "play/pause" stays on screen

# Windows virtual-key codes for the media keys, and the "key released" flag.
VK_VOLUME_UP = 0xAF
VK_VOLUME_DOWN = 0xAE
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002

# Checked once, so a machine without Windows never reaches the Windows call.
WINDOWS = sys.platform.startswith("win")


def ensure_model():
    """Download the model file on the first run only."""
    if os.path.exists(MODEL_FILE):
        return MODEL_FILE
    print("Downloading the hand model (about 8 MB, only the first time)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    except Exception as error:
        print("Could not download the model:", error)
        print("Open this link in a browser, save the file in this folder:")
        print(MODEL_URL)
        sys.exit(1)
    return MODEL_FILE


def gap(a, b):
    """Straight line distance between two points."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def count_fingers(points):
    """Count raised fingers. points are pixel (x, y) pairs, index 0 = wrist."""
    count = 0
    wrist = points[0]

    # Thumb: it counts as up when its tip has moved out past the base of the
    # thumb (measured from the base of the pinky) and also past the thumb's
    # middle joint (measured from the wrist). A folded thumb, in a fist or
    # tucked under the fingers, fails at least one of those two, so it does not
    # count. Every distance is between points on the same hand, so the rule
    # works near or far from the camera and for either hand.
    thumb_tip = points[TIPS[0]]
    thumb_joint = points[THUMB_JOINT]
    if (gap(thumb_tip, points[PINKY_BASE]) > gap(points[THUMB_BASE], points[PINKY_BASE])
            and gap(wrist, thumb_tip) > 1.1 * gap(wrist, thumb_joint)):
        count += 1

    # The other four: a finger is up when its tip is farther from the wrist
    # than the middle joint of that finger is. Works with the hand held any way.
    for tip, joint in zip(TIPS[1:], JOINTS):
        if gap(wrist, points[tip]) > gap(wrist, points[joint]):
            count += 1

    return count


def draw_hand(frame, points, connections):
    """Draw the white bones and the red dots on the hand."""
    for a, b in connections:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


def draw_text(frame, text, size=1.5, y=TEXT_POS[1]):
    """Write text in the top left corner, or lower down when y is given."""
    # black outline first, then white letters, so the words stay readable
    # over a dark wall and over a bright wall
    cv2.putText(frame, text, (TEXT_POS[0], y), FONT, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (TEXT_POS[0], y), FONT, size, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hand_count(frame, wrist, count):
    """Write one hand's own count just below that hand's wrist point."""
    height, width = frame.shape[:2]
    text = "count:" + str(count)
    x = int(wrist[0]) - 40
    y = int(wrist[1]) + 30
    # keep the label inside the picture when the wrist is near an edge
    x = max(5, min(x, width - 170))
    y = max(25, min(y, height - 10))
    cv2.putText(frame, text, (x, y), FONT, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), FONT, 1.0, (255, 255, 255), 1, cv2.LINE_AA)


def press_key(vk, count=1):
    """Press one media key count times. Does nothing when not on Windows."""
    if not WINDOWS:
        return 0
    user32 = ctypes.windll.user32
    for _ in range(count):
        user32.keybd_event(vk, 0, 0, 0)                 # key down
        user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)   # key up
    return count


def hand_size(points):
    """A steady length of the hand itself, the wrist to the middle knuckle."""
    return gap(points[0], points[MIDDLE_MCP])


def pinch_ratio(points):
    """Thumb tip to index tip, divided by the hand size, so it is a ratio."""
    size = hand_size(points)
    if size <= 0:
        return 0.0
    return gap(points[TIPS[0]], points[TIPS[1]]) / size


def index_extended(points):
    """True when the index reaches out of the palm instead of curling into it.

    A fist curls the index tip back towards the wrist, past the knuckle, and
    that is also how a fist can come close to the thumb tip. The pinch is only
    allowed on a hand whose index still reaches out, so counting a fist does
    not change the volume.
    """
    return gap(points[0], points[TIPS[1]]) > gap(points[0], points[INDEX_MCP])


def pinch_level(ratio):
    """Turn a pinch ratio into a volume level from 0 to 100."""
    span = PINCH_MAX - PINCH_MIN
    level = (ratio - PINCH_MIN) / span * 100
    return int(max(0, min(100, round(level))))


def volume_steps(level, target, step=VOLUME_STEP):
    """How to move from level to target: (direction, number of key presses).

    direction is 1 for louder, -1 for quieter and 0 when no key is needed.
    """
    change = target - level
    steps = int(round(abs(change) / step))
    if steps == 0:
        return 0, 0
    return (1 if change > 0 else -1), steps


def fingers_up(points):
    """Which of index, middle, ring, pinky are up, using the counting rule."""
    wrist = points[0]
    return [gap(wrist, points[tip]) > gap(wrist, points[joint])
            for tip, joint in zip(TIPS[1:], JOINTS)]


def is_peace(points):
    """Index and middle up with ring and pinky down: the play/pause sign."""
    index_up, middle_up, ring_up, pinky_up = fingers_up(points)
    return index_up and middle_up and not ring_up and not pinky_up


class GestureController:
    """Turns the hands of one frame into volume steps and play/pause toggles.

    It keeps its own idea of the volume level, because reading the real
    Windows level needs extra libraries. It starts at VOLUME_START and moves
    by VOLUME_STEP for each media key it sends.
    """

    def __init__(self, press=press_key, clock=time.monotonic):
        self.press = press              # how a media key gets sent
        self.clock = clock              # where "now" comes from
        self.volume = VOLUME_START      # the level the keys have been driven to
        self.pinching = False           # is the pinch in control right now
        self.peace_since = None         # when the current peace sign started
        self.peace_seen = None          # the last frame the peace sign was there
        self.armed = True               # a fresh peace sign may toggle again
        self.cooldown_until = 0.0
        self.confirm_until = 0.0

    def update(self, hands, now=None):
        """Read the hands of one frame and send the keys they ask for."""
        if now is None:
            now = self.clock()
        self._update_play_pause(hands, now)
        self._update_volume(hands)

    def _update_play_pause(self, hands, now):
        if any(is_peace(points) for points in hands):
            if self.peace_since is None:
                self.peace_since = now
            self.peace_seen = now
        elif self.peace_since is None or now - self.peace_seen > PEACE_GRACE:
            # the sign is gone, so the next one has to be held again from zero
            self.peace_since = None
            self.armed = True

        held = self.peace_since is not None and now - self.peace_since >= PEACE_HOLD
        if held and self.armed and now >= self.cooldown_until:
            self.press(VK_MEDIA_PLAY_PAUSE, 1)
            self.confirm_until = now + CONFIRM_SECONDS
            self.cooldown_until = now + TOGGLE_COOLDOWN
            self.peace_since = None
            self.armed = False

    def _update_volume(self, hands):
        for points in hands:
            if is_peace(points) or not index_extended(points):
                continue        # the play/pause hand, or a closed hand, is not the volume hand
            ratio = pinch_ratio(points)
            if self.pinching:
                if ratio > PINCH_RELEASE:
                    self.pinching = False       # the fingers opened wide, let go
                else:
                    self._set_volume(pinch_level(ratio))
                    return
            elif ratio <= PINCH_ENGAGE:
                self.pinching = True
                self._set_volume(pinch_level(ratio))
                return

    def _set_volume(self, target):
        """Step the system volume towards target with the Windows media keys."""
        direction, steps = volume_steps(self.volume, target)
        if steps == 0:
            return
        self.press(VK_VOLUME_UP if direction > 0 else VK_VOLUME_DOWN, steps)
        self.volume = max(0, min(100, self.volume + direction * steps * VOLUME_STEP))

    def show_play_pause(self, now=None):
        """True while the short "play/pause" note should be on screen."""
        if now is None:
            now = self.clock()
        return now < self.confirm_until


def open_camera():
    """Open the first camera that actually gives a picture."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
    for index in range(3):
        cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                print("Using camera", index)
                return cap
        cap.release()
    return None


def main():
    if not WINDOWS:
        print("Volume and play/pause control need Windows. Finger counting still works.")

    model = ensure_model()

    cap = open_camera()
    if cap is None:
        print("No camera found. Close other apps that use the camera and run again.")
        return

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    connections = [(c.start, c.end)
                   for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

    window = "Finger Counter"
    frame_ms = 0
    controller = GestureController()

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera. Closing.")
                break

            frame = cv2.flip(frame, 1)          # mirror view, like a selfie
            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            frame_ms += 33                      # video mode wants a rising time
            result = landmarker.detect_for_video(image, frame_ms)

            # Every hand MediaPipe found gets its own bones, dots and count.
            hands = result.hand_landmarks or []
            total = 0
            all_points = []
            for hand in hands:
                points = [(int(p.x * width), int(p.y * height)) for p in hand]
                draw_hand(frame, points, connections)
                fingers = count_fingers(points)
                total += fingers
                draw_hand_count(frame, points[0], fingers)
                all_points.append(points)

            # The same hands also drive the volume and the play/pause key.
            now = time.monotonic()
            controller.update(all_points, now)

            if hands:
                draw_text(frame, "total: " + str(total))
                draw_text(frame, "vol: " + str(controller.volume), 1.0, 100)
                if controller.show_play_pause(now):
                    draw_text(frame, "play/pause", 1.0, 150)
            else:
                draw_text(frame, "no hand", 1.0)

            cv2.putText(frame, "q = quit", (10, height - 15), FONT, 0.6,
                        (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "q = quit", (10, height - 15), FONT, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
