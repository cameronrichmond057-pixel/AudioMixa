import cv2
import math
import pygame
import mediapipe as mp
import os
import urllib.request
import time
import numpy as np


MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
CAMERA_INDEX = 1
AUDIO_FILE = "freesound_community-random-beep-76811 (1).mp3"

LEFT_PINCH_MIN = 14
LEFT_PINCH_MAX = 170
RIGHT_PINCH_MIN = 14
RIGHT_PINCH_MAX = 170
HANDS_MIN = 80
HANDS_MAX = 1100

PITCH_MIN = 0.1
PITCH_MAX = 2
SPEED_MIN = 0.7
SPEED_MAX = 1.6

RATE_CHANGE_THRESHOLD = 0.12
RATE_UPDATE_INTERVAL_SEC = 0.45
SMOOTHING = 0.42

ADAPT_ALPHA = 0.08
CURVE_GAMMA = 1.85
SPEED_SMOOTHING = 0.22
MISSING_HAND_HOLD_SEC = 0.45
RATE_STEP = 0.10
PROCESS_EVERY_N_FRAMES = 1
DETECT_SCALE = 1.00
DRAW_DEBUG = True
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
NO_RESET_AUDIO = False

MODE_PROFILES = {
    "performance": {
        "process_every_n_frames": 1,
        "detect_scale": 1.00,
        "draw_debug": True,
        "rate_step": 0.05,
        "rate_change_threshold": 0.06,
        "rate_update_interval_sec": 0.20,
    },
    "precision": {
        "process_every_n_frames": 1,
        "detect_scale": 1.00,
        "draw_debug": True,
        "rate_step": 0.05,
        "rate_change_threshold": 0.06,
        "rate_update_interval_sec": 0.20,
    },
}


def distance(point1, point2):
    return math.hypot(point2[0] - point1[0], point2[1] - point1[1])


def clamp(value, low, high):
    return max(low, min(high, value))


def map_range(value, in_min, in_max, out_min, out_max):
    value = clamp(value, in_min, in_max)
    ratio = (value - in_min) / (in_max - in_min)
    return out_min + ratio * (out_max - out_min)

def map_curve(value, in_min, in_max, out_min, out_max, gamma):
    value = clamp(value, in_min, in_max)
    ratio = (value - in_min) / (in_max - in_min)
    curved = ratio ** gamma
    return out_min + curved * (out_max - out_min)


def lerp(current, target, alpha):
    return current + (target - current) * alpha


def make_resampled_sound(samples, rate, start_index=0):
    total = samples.shape[0]
    if total < 2:
        return pygame.sndarray.make_sound(np.ascontiguousarray(samples))

    start_index = int(start_index) % total
    if start_index > 0:
        samples = np.concatenate((samples[start_index:], samples[:start_index]), axis=0)

    new_total = max(2000, int(total / rate))
    old_idx = np.arange(total)
    new_idx = np.linspace(0, total - 1, new_total)

    if samples.ndim == 1:
        resampled = np.interp(new_idx, old_idx, samples).astype(samples.dtype)
    else:
        channels = samples.shape[1]
        resampled = np.empty((new_total, channels), dtype=samples.dtype)
        for channel in range(channels):
            resampled[:, channel] = np.interp(
                new_idx, old_idx, samples[:, channel]
            ).astype(samples.dtype)

    return pygame.sndarray.make_sound(np.ascontiguousarray(resampled))


pygame.mixer.init()
base_sound = pygame.mixer.Sound(AUDIO_FILE)
base_samples = pygame.sndarray.array(base_sound)
sample_rate = pygame.mixer.get_init()[0]
total_samples = base_samples.shape[0]
channel = pygame.mixer.Channel(0)
current_sound = base_sound
channel.play(current_sound, loops=-1)
sound_cache = {}

use_solutions_api = hasattr(mp, "solutions")
hands = None
mp_hands = None
mp_draw = None
landmarker = None
using_tasks_api = False

if use_solutions_api:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    mp_draw = mp.solutions.drawing_utils
else:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    using_tasks_api = True

    if not os.path.exists(MODEL_PATH):
        print("Model file not found. Downloading hand_landmarker.task...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:
            raise RuntimeError(
                "Could not download hand_landmarker.task. "
                "Download it manually and place it next to Camera.py."
            ) from exc

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

left_pitch = 1.0
right_volume = 0.7
speed_factor = 1.0
effective_rate = 1.0
last_rate_applied = 1.0
last_rate_update = 0.0
phase_cursor = 0.0
last_frame_time = time.time()
last_two_hand_time = 0.0

left_min_obs = LEFT_PINCH_MIN
left_max_obs = LEFT_PINCH_MAX
right_min_obs = RIGHT_PINCH_MIN
right_max_obs = RIGHT_PINCH_MAX
hands_min_obs = HANDS_MIN
hands_max_obs = HANDS_MAX

channel.set_volume(right_volume)
last_detected_hands = []
frame_count = 0

mode_name = "performance"
process_every_n_frames = MODE_PROFILES[mode_name]["process_every_n_frames"]
detect_scale = MODE_PROFILES[mode_name]["detect_scale"]
draw_debug = MODE_PROFILES[mode_name]["draw_debug"]
rate_step = MODE_PROFILES[mode_name]["rate_step"]
rate_change_threshold = MODE_PROFILES[mode_name]["rate_change_threshold"]
rate_update_interval_sec = MODE_PROFILES[mode_name]["rate_update_interval_sec"]
no_reset_audio = NO_RESET_AUDIO

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_count += 1
    detect_now = (frame_count % process_every_n_frames) == 0
    h, w, _ = frame.shape
    hands_data = {}
    detected_hands = []

    if detect_now:
        proc_w = max(1, int(w * detect_scale))
        proc_h = max(1, int(h * detect_scale))
        inv_detect_scale = 1.0 / detect_scale
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_proc = cv2.resize(rgb_frame, (proc_w, proc_h))

        if using_tasks_api:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_proc)
            result = landmarker.detect(mp_image)
            if result.hand_landmarks:
                for idx, hand in enumerate(result.hand_landmarks):
                    thumb = hand[4]
                    index = hand[8]
                    thumb_pos = (int((thumb.x * proc_w) * inv_detect_scale), int((thumb.y * proc_h) * inv_detect_scale))
                    index_pos = (int((index.x * proc_w) * inv_detect_scale), int((index.y * proc_h) * inv_detect_scale))
                    center = (
                        int((thumb_pos[0] + index_pos[0]) / 2),
                        int((thumb_pos[1] + index_pos[1]) / 2),
                    )

                    detected_hands.append({
                        "thumb": thumb_pos,
                        "index": index_pos,
                        "center": center,
                        "palm": (
                            int((((hand[0].x + hand[9].x) * 0.5) * proc_w) * inv_detect_scale),
                            int((((hand[0].y + hand[9].y) * 0.5) * proc_h) * inv_detect_scale),
                        ),
                        "wrist": (
                            int((hand[0].x * proc_w) * inv_detect_scale),
                            int((hand[0].y * proc_h) * inv_detect_scale),
                        ),
                    })
        else:
            results = hands.process(rgb_proc)
            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    thumb_tip = hand_landmarks.landmark[4]
                    index_tip = hand_landmarks.landmark[8]
                    thumb_pos = (int((thumb_tip.x * proc_w) * inv_detect_scale), int((thumb_tip.y * proc_h) * inv_detect_scale))
                    index_pos = (int((index_tip.x * proc_w) * inv_detect_scale), int((index_tip.y * proc_h) * inv_detect_scale))
                    center = (
                        int((thumb_pos[0] + index_pos[0]) / 2),
                        int((thumb_pos[1] + index_pos[1]) / 2),
                    )

                    detected_hands.append({
                        "thumb": thumb_pos,
                        "index": index_pos,
                        "center": center,
                        "palm": (
                            int((((hand_landmarks.landmark[0].x + hand_landmarks.landmark[9].x) * 0.5) * proc_w) * inv_detect_scale),
                            int((((hand_landmarks.landmark[0].y + hand_landmarks.landmark[9].y) * 0.5) * proc_h) * inv_detect_scale),
                        ),
                        "wrist": (
                            int((hand_landmarks.landmark[0].x * proc_w) * inv_detect_scale),
                            int((hand_landmarks.landmark[0].y * proc_h) * inv_detect_scale),
                        ),
                    })
        last_detected_hands = detected_hands
    else:
        detected_hands = last_detected_hands

    if len(detected_hands) >= 2:
        sorted_by_x = sorted(detected_hands, key=lambda item: item["center"][0])
        hands_data["left"] = sorted_by_x[0]
        hands_data["right"] = sorted_by_x[-1]
    elif len(detected_hands) == 1:
        only_hand = detected_hands[0]
        if only_hand["center"][0] < (w // 2):
            hands_data["left"] = only_hand
        else:
            hands_data["right"] = only_hand

    for label, data in hands_data.items():
        thumb_pos = data["thumb"]
        index_pos = data["index"]
        color = (255, 140, 0) if label == "left" else (0, 255, 255)
        cv2.circle(frame, thumb_pos, 8, color, -1)
        cv2.circle(frame, index_pos, 8, color, -1)
        cv2.circle(frame, data["palm"], 6, (255, 255, 255), -1)
        if draw_debug:
            cv2.line(frame, thumb_pos, index_pos, color, 2)
            cv2.putText(
                frame,
                label.upper(),
                (data["center"][0] + 10, data["center"][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

    if "left" in hands_data:
        left_dist = distance(hands_data["left"]["thumb"], hands_data["left"]["index"])
        left_min_obs = min(left_min_obs, left_dist)
        left_max_obs = max(left_max_obs, left_dist)
        left_in_min = lerp(LEFT_PINCH_MIN, left_min_obs, ADAPT_ALPHA)
        left_in_max = lerp(LEFT_PINCH_MAX, left_max_obs, ADAPT_ALPHA)
        left_pitch = lerp(
            left_pitch,
            map_curve(left_dist, left_in_min, left_in_max, PITCH_MIN, PITCH_MAX, CURVE_GAMMA),
            SMOOTHING,
        )

    if "right" in hands_data:
        right_dist = distance(hands_data["right"]["thumb"], hands_data["right"]["index"])
        right_min_obs = min(right_min_obs, right_dist)
        right_max_obs = max(right_max_obs, right_dist)
        right_in_min = lerp(RIGHT_PINCH_MIN, right_min_obs, ADAPT_ALPHA)
        right_in_max = lerp(RIGHT_PINCH_MAX, right_max_obs, ADAPT_ALPHA)
        right_volume = lerp(
            right_volume,
            map_curve(right_dist, right_in_min, right_in_max, 0.0, 1.0, CURVE_GAMMA),
            SMOOTHING,
        )
        channel.set_volume(clamp(right_volume, 0.0, 1.0))

    if "left" in hands_data and "right" in hands_data:
        hands_dist = distance(hands_data["left"]["palm"], hands_data["right"]["palm"])
        hands_min_obs = min(hands_min_obs, hands_dist)
        hands_max_obs = max(hands_max_obs, hands_dist)
        hands_in_min = lerp(HANDS_MIN, hands_min_obs, ADAPT_ALPHA)
        hands_in_max = lerp(HANDS_MAX, hands_max_obs, ADAPT_ALPHA)
        speed_factor = lerp(
            speed_factor,
            map_curve(hands_dist, hands_in_min, hands_in_max, SPEED_MIN, SPEED_MAX, CURVE_GAMMA),
            SPEED_SMOOTHING,
        )
        cv2.line(frame, hands_data["left"]["palm"], hands_data["right"]["palm"], (255, 255, 255), 2)
        last_two_hand_time = time.time()
    elif (time.time() - last_two_hand_time) > MISSING_HAND_HOLD_SEC:
        speed_factor = lerp(speed_factor, 1.0, 0.08)

    now_frame = time.time()
    dt = now_frame - last_frame_time
    last_frame_time = now_frame
    phase_cursor = (phase_cursor + dt * sample_rate * last_rate_applied) % total_samples

    effective_rate = clamp(left_pitch * speed_factor, 0.5, 2.2)
    now = now_frame
    if not no_reset_audio:
        if (
            abs(effective_rate - last_rate_applied) > rate_change_threshold
            and (now - last_rate_update) >= rate_update_interval_sec
        ):
            try:
                quantized_rate = round(effective_rate / rate_step) * rate_step
                current_sound = make_resampled_sound(
                    base_samples, quantized_rate, start_index=phase_cursor
                )
                channel.play(current_sound, loops=-1, fade_ms=60)
                channel.set_volume(clamp(right_volume, 0.0, 1.0))
                last_rate_applied = quantized_rate
                last_rate_update = now
            except Exception:
                pass

    if draw_debug:
        cv2.putText(frame, f"Pitch (left pinch): {left_pitch:.2f}x", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 140, 0), 2)
        cv2.putText(frame, f"Volume (right pinch): {int(clamp(right_volume, 0.0, 1.0) * 100)}%", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(frame, f"Speed (hands apart): {speed_factor:.2f}x", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if no_reset_audio:
            cv2.putText(frame, "No-Reset Audio: ON (rate locked)", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        else:
            cv2.putText(frame, f"Applied rate: {effective_rate:.2f}x", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(frame, "M: mode | N: no-reset | ESC/Q: quit", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    else:
        no_reset_state = "ON" if no_reset_audio else "OFF"
        cv2.putText(frame, f"Mode: {mode_name.upper()} | NoReset: {no_reset_state} (M/N)", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)

    cv2.imshow("Hand Tracker", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("m"):
        mode_name = "precision" if mode_name == "performance" else "performance"
        profile = MODE_PROFILES[mode_name]
        process_every_n_frames = profile["process_every_n_frames"]
        detect_scale = profile["detect_scale"]
        draw_debug = profile["draw_debug"]
        rate_step = profile["rate_step"]
        rate_change_threshold = profile["rate_change_threshold"]
        rate_update_interval_sec = profile["rate_update_interval_sec"]
        frame_count = 0
    if key == ord("n"):
        no_reset_audio = not no_reset_audio
    if key == 27 or key == ord("q"):
        break

cap.release()
if hands is not None:
    hands.close()
if landmarker is not None:
    landmarker.close()
cv2.destroyAllWindows()
channel.stop()
pygame.mixer.quit()
