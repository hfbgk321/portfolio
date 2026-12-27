# Track one person's pose through a time window of a video with MediaPipe.
#   pip install mediapipe opencv-python-headless numpy scipy
#   curl -O https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
#   python track.py <video> <start_s> <end_s> <left|right> <out.json> [overlay_dir]
# Picks the person on the given side in the first frame, then follows them by
# nearest hip position. Writes world landmarks (metres, hip-centred, camera
# axes) and image landmarks (normalised) per frame.
import sys, json, cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

src, t0, t1, side, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
overlay = sys.argv[6] if len(sys.argv) > 6 else None
MODEL = "pose_landmarker_heavy.task"  # from the curl above, in the working folder

opts = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO, num_poses=2,
    min_pose_detection_confidence=0.4, min_tracking_confidence=0.4)
lm = vision.PoseLandmarker.create_from_options(opts)

cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
frames, prev, i = [], None, 0
EDGES = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (23, 24), (11, 23), (12, 24),
         (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (0, 11), (0, 12)]

def hip(img_lms):
    return np.array([(img_lms[23].x + img_lms[24].x) / 2, (img_lms[23].y + img_lms[24].y) / 2])

while True:
    t = t0 + i / fps
    if t > t1: break
    ok, bgr = cap.read()
    if not ok: break
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
    pick = None
    if res.pose_landmarks:
        hips = [hip(p) for p in res.pose_landmarks]
        if prev is None:
            pick = int(np.argmax([h[0] for h in hips]) if side == "right" else np.argmin([h[0] for h in hips]))
        else:
            d = [np.linalg.norm(h - prev) for h in hips]
            pick = int(np.argmin(d)) if min(d) < 0.12 else None
    if pick is None:
        frames.append(None)
    else:
        img = res.pose_landmarks[pick]
        prev = hip(img)
        frames.append({
            "world": [[p.x, p.y, p.z] for p in res.pose_world_landmarks[pick]],
            "img": [[p.x, p.y] for p in img],
        })
        if overlay and i % 3 == 0:
            h, w = bgr.shape[:2]
            for a, b in EDGES:
                cv2.line(bgr, (int(img[a].x * w), int(img[a].y * h)), (int(img[b].x * w), int(img[b].y * h)), (0, 255, 255), 3)
    if overlay and i % 3 == 0:
        cv2.putText(bgr, f"{t:.2f}", (10, 40), 0, 1.2, (0, 0, 255), 3)
        cv2.imwrite(f"{overlay}/o{i:04d}.jpg", cv2.resize(bgr, (480, 270)))
    i += 1

json.dump({"fps": fps, "t0": t0, "aspect": cap.get(3) / cap.get(4), "frames": frames}, open(out, "w"))
print(f"{len(frames)} frames, {sum(f is None for f in frames)} missing")
