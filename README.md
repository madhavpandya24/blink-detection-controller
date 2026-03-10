# Blink Detection Controller

This is a real-time computer vision project built in Python that detects eye blinks from a webcam feed, triggering a configurable action that can be used for mouseclicks, game inputs and mapped to any action.

## Features

- Real-time webcam processing with OpenCV
- Face landmark detection using MediaPipe
- Blink detection using Eye Aspect Ratio (EAR)
- Modular blink action handler
- Visual overlay for recognised eye landmarks
- Cross-platform development workflow for macOS and Windows

## Technology Stack

- Python
- OpenCV
- MediaPipe
- NumPy
- PyAutoGUI / PyDirectInput
- pyttsx3

## How It Works

The program reads frames from a webcam, detects facial landmarks, extracts eye landmark positions, and calculates an Eye Aspect Ratio (EAR). When the ratio drops below a defined threshold and the eyes reopen, the blink is detected and an action is triggered. This eye aspect ratio can be tuned for specific users, however is set at a universal level.

## Setup

Tune CAMERA_INDEX to find your webcam index (usually 0-3)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt