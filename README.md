# Gesture Media Controller

A webcam hand tracker that counts raised fingers and controls the volume and
play/pause of whatever is playing on the same computer, using two hand
gestures. Python, MediaPipe and OpenCV, no other dependencies.

Show one hand or both hands to the camera. Each hand gets 21 red dots joined by
white lines, its own count written under the wrist, and the total of all hands
in the top left corner.

## The gestures

**Volume.** Pinch the thumb tip and the index tip of one hand together, then
move them apart to go louder and together to go quieter. Touching is 0 and wide
is 100, and the level is written on screen like `vol: 60`. The pinch is
measured against the hand's own size, so it works near or far from the camera.
A closed hand does not move the volume.

**Play/pause.** Hold up the index and the middle finger with the ring and the
pinky folded down (a peace sign) for about one second. `play/pause` shows on
screen for a second, and the toggle does not happen again until the hand goes
down and the sign is made again.

**Finger count.** Each hand's raised fingers are counted on their own, and the
total of all hands is written as `total: 7`.

## What it needs

- Windows, for the volume and play/pause keys. The program sends the Windows
  media keys, so that part does not work on macOS or Linux. The finger
  counting works everywhere.
- Python 3.
- mediapipe 0.10.35, which also brings OpenCV.
- A webcam.

The hand model file, `hand_landmarker.task`, is about 8 MB. It downloads itself
on the first run and is not in the repository. The link is in the script:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

## Install and run

Script:

```
python -m pip install mediapipe==0.10.35
python finger_counter.py
```

Notebook: open `finger_counter.ipynb` in Jupyter and run the cells in order.
The first cell installs mediapipe, and the stop button on the toolbar ends the
camera. This needs a local Jupyter, because a notebook on Colab cannot reach
the laptop's webcam.

Press `q` or Esc in the camera window to quit.

## Files

- `finger_counter.py`: the script
- `finger_counter.ipynb`: the same code as a notebook
- `README.md`
- `.gitignore`

## Notes

Built as a college project. The volume level starts at 50 and counts from
there, because Windows does not tell another program the exact volume level
without extra libraries.

## If something goes wrong

- **"No camera found"**: another app (Zoom, Teams, Camera) is using the webcam.
  Close that app and run again. The program already tries cameras 0, 1 and 2.
- **"Could not download the model"**: no internet on the first run. Open the
  model link above in a browser, save `hand_landmarker.task` in the same folder
  as the script, and run again.
- **"No module named cv2" or "No module named mediapipe"**: the pip line did
  not finish. Run it again and read the last red line.
- **The count stays at 0 or jumps**: keep the hands up, palm to the camera,
  fingers apart, in a well lit room, about an arm away.
- **The volume does not move**: the volume and play/pause keys need Windows.
