# Cut the fighter (red shorts) out of a window of real footage, steady the
# handheld camera, give him a fuller build and shorter hair, and write the frames
# plus their pose landmarks for the site.
#   python cut.py <video> <t0> <t1> <out_dir>
# Needs pose_landmarker_heavy.task and selfie_multiclass_256x256.tflite next to it.
import sys, os, json, cv2, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

HERE = os.path.dirname(os.path.abspath(__file__))
src, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
# optional: where his hips are in the first frame (0..1 of width, height), for a crowded room;
# then he is followed by whoever's hips are nearest the last frame's. Without it: the red shorts.
start = np.array([float(sys.argv[5]), float(sys.argv[6])]) if len(sys.argv) > 6 else None
os.makedirs(out, exist_ok=True)
BOX_H = 360  # output frame height in px

pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(HERE, "pose_landmarker_heavy.task")),
    running_mode=vision.RunningMode.VIDEO, num_poses=4, output_segmentation_masks=True,
    min_pose_detection_confidence=0.4, min_tracking_confidence=0.4))
parts = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(HERE, "selfie_multiclass_256x256.tflite")),
    running_mode=vision.RunningMode.IMAGE, output_category_mask=True))
HAIR, FACE_SKIN = 1, 3


def redness(bgr, p, W, H):
    xs = [p[23].x, p[24].x]; ys = [p[23].y, p[24].y, p[25].y, p[26].y]
    x0, x1 = int(max(0, min(xs) * W - 20)), int(min(W, max(xs) * W + 20))
    y0, y1 = int(max(0, min(ys[:2]) * H)), int(min(H, (np.mean(ys[:2]) * 0.4 + np.mean(ys[2:]) * 0.6) * H))
    if x1 <= x0 or y1 <= y0: return -1e9
    b = bgr[y0:y1, x0:x1].astype(np.float32)
    return float(np.mean(b[..., 2] - np.maximum(b[..., 1], b[..., 0])))


def shorts_light(bgr, p, W, H):
    """0..1 brightness of the shorts (same box as redness): tells dark shorts from a trainer's white ones."""
    xs = [p[23].x, p[24].x]; ys = [p[23].y, p[24].y, p[25].y, p[26].y]
    x0, x1 = int(max(0, min(xs) * W - 20)), int(min(W, max(xs) * W + 20))
    y0, y1 = int(max(0, min(ys[:2]) * H)), int(min(H, (np.mean(ys[:2]) * 0.4 + np.mean(ys[2:]) * 0.6) * H))
    if x1 <= x0 or y1 <= y0: return 1.0
    return float(np.mean(bgr[y0:y1, x0:x1].max(axis=2))) / 255


def mask_of(m):
    a = m.numpy_view()
    return a[..., 0] if a.ndim == 3 else a


def head_parts(rgb, L):
    """Category mask (frame-sized) around the head, from the multiclass segmenter."""
    H, W = rgb.shape[:2]
    nose, sh = L[0], (L[11] + L[12]) / 2
    s = int(np.linalg.norm(nose - sh) * 1.6) + 20
    x0, y0 = int(max(0, nose[0] - s)), int(max(0, nose[1] - s))
    x1, y1 = int(min(W, nose[0] + s)), int(min(H, nose[1] + s))
    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    cat = parts.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)).category_mask.numpy_view()
    cat = cv2.resize(np.squeeze(cat), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    cat[cat == 0] = 255  # background, but only where the segmenter looked
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = cat
    return full


def shorter_hair(rgb, alpha, cat, eye_y):
    """A shorter cut: squash the head above the eye line down toward the eyes
    (and a little inward), so the hair sits close to the skull. Moving pixels
    instead of deleting them leaves no holes and stays steady frame to frame."""
    head = cv2.dilate(((cat == HAIR) | (cat == FACE_SKIN)).astype(np.uint8), np.ones((5, 5))) > 0
    face = cat == FACE_SKIN
    if face.sum() < 20: return rgb, alpha
    hair = (cat == HAIR) & (alpha > 0)
    glare = hair & (rgb.mean(axis=2) > 150)  # window light through the hair
    if (hair & ~glare).sum() > 20:
        rgb[glare] = np.median(rgb[hair & ~glare], axis=0).astype(np.uint8)
    cx = np.where(face)[1].mean()
    H, W = alpha.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    above = yy < eye_y
    mapy = np.where(above, eye_y - (eye_y - yy) / 0.7, yy).astype(np.float32)
    mapx = np.where(above, cx + (xx - cx) / 0.92, xx).astype(np.float32)
    layer = (alpha * head).astype(np.uint8)
    w_rgb = cv2.remap(rgb, mapx, mapy, cv2.INTER_LINEAR)
    w_a = cv2.remap(layer, mapx, mapy, cv2.INTER_LINEAR, borderValue=0)
    alpha = alpha.copy(); alpha[head & above] = 0
    t = (w_a.astype(np.float32) / 255)[..., None]
    rgb = (w_rgb * t + rgb * (1 - t)).astype(np.uint8)
    return rgb, np.maximum(alpha, w_a)


def drop_specks(alpha):
    """Keep the body and anything big attached to the picture; drop stray specks."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((alpha > 40).astype(np.uint8))
    if n <= 2: return alpha
    big = stats[1:, cv2.CC_STAT_AREA].max()
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.02 * big
    alpha[~keep[lab]] = 0
    return alpha


def fuller_build(rgb, alpha, L):
    """Widen the chest, shoulders and arms around the spine, tapering to the
    waist (a V) and to the neck, and deepen the muscle shading."""
    H, W = alpha.shape
    sh, hp = (L[11] + L[12]) / 2, (L[23] + L[24]) / 2
    torso = max(10.0, np.linalg.norm(sh - hp))
    y_top, y_sh, y_chest, y_hip = sh[1] - 0.3 * torso, sh[1], sh[1] + 0.35 * torso, hp[1]
    ys = np.arange(H, dtype=np.float32)
    w = np.interp(ys, [y_top, y_sh, y_chest, y_hip], [0, 1, 1, 0], left=0, right=0)
    k = 1 + 0.15 * w
    cx = np.interp(ys, [sh[1], hp[1]], [sh[0], hp[0]])
    xs = np.arange(W, dtype=np.float32)
    mapx = (cx[:, None] + (xs[None, :] - cx[:, None]) / k[:, None]).astype(np.float32)
    mapy = np.repeat(ys[:, None], W, 1).astype(np.float32)
    rgb = cv2.remap(rgb, mapx, mapy, cv2.INTER_LINEAR)
    alpha = cv2.remap(alpha, mapx, mapy, cv2.INTER_LINEAR)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), alpha, (cx, k)


def widen_points(P, cx, k):
    P = P.copy()
    for i, (x, y) in enumerate(P):
        yi = int(np.clip(round(y), 0, len(k) - 1))
        P[i, 0] = cx[yi] + (x - cx[yi]) * k[yi]
    return P


cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t0 * fps)))
n = int(round((t1 - t0) * fps))
cum = np.eye(3)  # current frame -> first frame
prev_gray = None
layers, marks = [], []
for i in range(n):
    ok, bgr = cap.read()
    if not ok: break
    if bgr.shape[1] > 2000: bgr = cv2.resize(bgr, (bgr.shape[1] // 2, bgr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((t0 + i / fps) * 1000))
    if not res.pose_landmarks:
        print("nobody found at frame", i); continue  # a blurred frame: leave it out
    if start is None:
        k_ = int(np.argmax([redness(bgr, p, W, H) for p in res.pose_landmarks]))
    else:
        hips = [np.array([(p[23].x + p[24].x) / 2, (p[23].y + p[24].y) / 2]) for p in res.pose_landmarks]
        # nearest to where he was, and in dark shorts: overlapping with the trainer can swap the nearest
        cost = [4 * np.linalg.norm(h - start) + shorts_light(bgr, p, W, H) for h, p in zip(hips, res.pose_landmarks)]
        k_ = int(np.argmin(cost))
        if cost[k_] > 0.8:  # he is not among the people found this frame (only the trainer is): leave it out
            print("skipped frame", i); continue
        start = hips[k_]
    L = np.array([[q.x * W, q.y * H] for q in res.pose_landmarks[k_]], np.float32)
    people = np.zeros((H, W), np.float32)
    for m in res.segmentation_masks: people = np.maximum(people, mask_of(m))
    alpha = (np.clip((mask_of(res.segmentation_masks[k_]) - 0.35) / 0.3, 0, 1) * 255).astype(np.uint8)

    # camera motion from the background only (both people masked out)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        bg = (cv2.dilate((prev_people > 0.3).astype(np.uint8), np.ones((41, 41))) == 0).astype(np.uint8) * 255
        pts = cv2.goodFeaturesToTrack(prev_gray, 600, 0.01, 12, mask=bg)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
        good = st[:, 0] == 1
        M, _ = cv2.estimateAffinePartial2D(nxt[good], pts[good], method=cv2.RANSAC, ransacReprojThreshold=2)
        cum = cum @ np.vstack([M, [0, 0, 1]])  # cur -> prev -> ... -> first
    prev_gray, prev_people = gray, people

    cat = head_parts(rgb, L)
    rgb, alpha = shorter_hair(rgb, alpha, cat, float(min(L[2][1], L[5][1])))
    rgb, alpha, (cx, kk) = fuller_build(rgb, alpha, L)
    alpha = drop_specks(alpha)
    L = widen_points(L, cx, kk)

    A = cum[:2]
    layers.append((cv2.warpAffine(rgb, A, (W, H)), cv2.warpAffine(alpha, A, (W, H))))
    marks.append(cv2.transform(L[None], A)[0])

# Undo walking toward or away from the camera: hold his size steady (torso
# length, smoothed) and keep the standing foot on the first frame's floor.
M = np.array(marks)
torso = np.linalg.norm((M[:, 11] + M[:, 12]) / 2 - (M[:, 23] + M[:, 24]) / 2, axis=1)
kern = np.ones(15) / 15
size = np.convolve(np.pad(torso, 7, mode="edge"), kern, "valid")
feet = np.max(M[:, [29, 30, 31, 32], 1], axis=1)
feet = np.convolve(np.pad(feet, 1, mode="edge"), np.ones(3) / 3, "valid")
for j in range(len(layers)):
    f = size[0] / size[j]
    hx = (M[j, 23, 0] + M[j, 24, 0]) / 2
    A = np.array([[f, 0, hx - f * hx], [0, f, feet[0] - f * feet[j]]], np.float32)
    rgb, a = layers[j]
    H, W = a.shape
    layers[j] = (cv2.warpAffine(rgb, A, (W, H)), cv2.warpAffine(a, A, (W, H)))
    marks[j] = cv2.transform(M[j][None].astype(np.float32), A)[0]

# one fixed box round every frame, in first-frame coordinates
ys, xs = np.where(np.max([a for _, a in layers], axis=0) > 40)
pad = 12
x0, x1, y0, y1 = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad
scale = BOX_H / (y1 - y0)
bw = int(round((x1 - x0) * scale))
frames = []
for j, ((rgb, a), L) in enumerate(zip(layers, marks)):
    rgba = np.dstack([rgb, a])[y0:y1, x0:x1]
    rgba = cv2.resize(rgba, (bw, BOX_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, f"{j:03d}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    frames.append([[round(float((x - x0) * scale), 1), round(float((y - y0) * scale), 1)] for x, y in L])
json.dump({"fps": fps, "size": [bw, BOX_H], "landmarks": frames}, open(os.path.join(out, "clip.json"), "w"))
print(len(frames), "frames", bw, "x", BOX_H)
