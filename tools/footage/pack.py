# Pack cut clips (cut.py, graft_feet.py, puppet.py) into what the page plays: one
# sprite sheet per move, and per move the sheet cells to show plus the same
# joints-per-frame motion the physics reads (metres, x toward the bag, y up).
#   python pack.py <site_dir> idle=<dir>[:a-b] jab=<dir>[:a-b] cross=... kick=... teep=... knee=...
# a-b picks frames a..b of that dir (inclusive), b-a the same backwards; a-b,c-d leaves out the frames between. Clips may come from different
# shots: each is mirrored to face left, scaled to the same upright standing height
# (90th-percentile body pixel height across the selected frames, immune to hunched unused frames)
# and set on the same floor and starting spot as the idle.
import sys, os, json, cv2, numpy as np

NOSE_HEIGHT = 1.61  # metres, for a 1.72 m fighter
DIR = -1  # every clip is turned to face left; the page mirrors him to face the bag
COLS = 8
# slower than filmed: at full speed a strike is a blink in text, and the short idle loop jitters
SPEED = {"idle": 0.45, "jab": 0.80, "cross": 0.78, "knee": 0.65, "kick": 0.85, "teep": 0.68}
NAMES = ["hips", "chest", "neck", "head", "crown", "lsh", "lel", "lwr", "lfist", "rsh", "rel", "rwr", "rfist",
         "lhip", "lknee", "lank", "lball", "ltoe", "rhip", "rknee", "rank", "rball", "rtoe"]
FEET = [29, 30, 31, 32]


def frame_range(part):
    """"a-b" -> a..b inclusive, "a" -> just a; "b-a" plays them backwards (a strike pulling back)."""
    a, _, b = part.partition("-")
    a, b = int(a), int(b or a)
    return range(a, b + 1) if a <= b else range(a, b - 1, -1)


def load(spec):
    """name=dir[:a-b] -> name, frames (RGBA list), 33 landmarks per frame, fps; mirrored to face left."""
    name, rest = spec.split("=", 1)
    d, _, rng = rest.partition(":")
    c = json.load(open(os.path.join(d, "clip.json")))
    LM = np.array(c["landmarks"], np.float32)
    # a-b[,c-d...]: frame ranges, inclusive (leave out broken frames)
    idx = [i for part in rng.split(",") for i in frame_range(part)] if rng else list(range(len(LM)))
    ims = [cv2.imread(os.path.join(d, f"{i:03d}.png"), cv2.IMREAD_UNCHANGED) for i in idx]
    LM = LM[idx]
    if np.mean(LM[:, [19, 20], 0]) > np.mean(LM[:, [23, 24], 0]):  # gloves right of the hips: faces right
        W = ims[0].shape[1]
        ims = [im[:, ::-1].copy() for im in ims]
        LM[..., 0] = W - 1 - LM[..., 0]
    return name, ims, LM, c["fps"]


def floor_and_mpp(LM):
    """The floor row (feet in the calmest third) and metres per pixel from the nose height."""
    n = max(1, len(LM) // 3)
    floor = float(np.median(np.max(LM[:, FEET, 1], axis=1)[:n]))
    return floor, NOSE_HEIGHT / float(np.median(floor - LM[:n, 0, 1]))


def joints(LM, floor, mpp, x0):
    """33 MediaPipe points per frame -> our joints, in metres from x0 (the idle's first hips)."""
    m = lambda a, b: (LM[:, a] + LM[:, b]) / 2
    neck, hips, head = m(11, 12), m(23, 24), m(7, 8)
    P = [hips, hips + (neck - hips) * 0.55, neck, head, head + (head - neck) * 0.7,
         LM[:, 11], LM[:, 13], LM[:, 15], LM[:, 19], LM[:, 12], LM[:, 14], LM[:, 16], LM[:, 20],
         LM[:, 23], LM[:, 25], LM[:, 27], LM[:, 31], LM[:, 31], LM[:, 24], LM[:, 26], LM[:, 28], LM[:, 32], LM[:, 32]]
    P = np.stack(P, 1)
    W = np.stack([(P[..., 0] - x0) * mpp * DIR, (floor - P[..., 1]) * mpp, np.zeros(P.shape[:2])], -1)
    return [np.round(f, 3).ravel().tolist() for f in W], [float(h) for h in hips[:, 0]]


def hit_of(name, LM):
    """The impact frame and the joint that lands, read from the motion (forward is -x)."""
    hips = (LM[:, 23] + LM[:, 24]) / 2
    n = len(LM)
    mid = slice(max(1, n // 6), n - max(1, n // 6))
    if name in ("jab", "cross"):
        score = {k: hips[:, 0] - LM[:, j, 0] for k, j in {"lfist": 19, "rfist": 20}.items()}
    elif name == "knee":
        score = {k: hips[:, 0] - LM[:, j, 0] for k, j in {"lknee": 25, "rknee": 26}.items()}
    else:  # kick lands with the shin, teep with the foot
        cand = {"lank": 27, "rank": 28} if name == "kick" else {"ltoe": 31, "rtoe": 32}
        score = {k: hips[:, 0] - LM[:, j, 0] for k, j in cand.items()}
    best = max(score, key=lambda k: score[k][mid].max())
    return {"frame": int(np.argmax(score[best][mid])) + mid.start, "joint": best}


def tone(bgr, L):
    """Ink is darkness, so the near-black navy shirt (V ~ 18/255) draws as one solid block.
    Lift dark coloured cloth into the mid-tones and boost its local detail so the folds
    pick different glyphs; skin and the black shorts stay as they are."""
    hsv = cv2.cvtColor(skin_ankles(bgr, L), cv2.COLOR_BGR2HSV).astype(np.float32)
    cloth = (hsv[..., 0] > 80) & (hsv[..., 0] < 130) & (hsv[..., 1] > 50) & (hsv[..., 2] < 150)
    cloth[int((L[23, 1] + L[24, 1]) / 2):] = False  # the shirt only: the black shorts can look navy too
    w = cv2.GaussianBlur(cloth.astype(np.float32), (0, 0), 2)
    v = hsv[..., 2]
    lifted = 125 + 1.2 * v + 4 * (v - cv2.GaussianBlur(v, (0, 0), 6))
    hsv[..., 2] = np.clip(v * (1 - w) + lifted * w, 0, 255)
    hsv[..., 1] *= 1 - 0.4 * w
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def skin_ankles(bgr, L):
    """His navy ankle supports (and bits of support and wrap on grafted feet) draw as dense blobs
    that read as boots; paint them his shin's skin tone, keeping their shading."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s = hsv[..., 0], hsv[..., 1]
    shin = max(float(np.linalg.norm(L[25] - L[27])), float(np.linalg.norm(L[26] - L[28])))
    near, r = np.zeros(h.shape, np.uint8), max(4, int(shin * 0.35))
    pt = lambda p: (int(p[0]), int(p[1]))
    for knee, ank, heel, toe in ((25, 27, 29, 31), (26, 28, 30, 32)):  # the lower half of each shin, and the foot
        cv2.line(near, pt(L[ank]), pt(L[ank] + 0.5 * (L[knee] - L[ank])), 1, 2 * r)
        for j in (ank, heel, toe): cv2.circle(near, pt(L[j]), r, 1, -1)
    # blue or navy support, pink wrap, green edge fringe; near-black has no reliable hue. Not his skin.
    wrap = (((h > 35) & (h < 130) & (s > 50)) | ((h >= 150) & (s > 80)) | (hsv[..., 2] < 70)) & (near > 0)
    skin = (near > 0) & ~wrap & (h < 25) & (s > 40) & (hsv[..., 2] > 80)
    if wrap.sum() == 0 or skin.sum() < 20: return bgr
    w = cv2.GaussianBlur(wrap.astype(np.float32), (0, 0), 1.5)[..., None]
    v = hsv[..., 2]
    painted = np.dstack([np.full_like(v, np.median(h[skin])), np.full_like(v, np.median(s[skin])),
                         np.clip(np.median(v[skin]) + 1.5 * (v - cv2.GaussianBlur(v, (0, 0), 4)), 0, 255)])
    return cv2.cvtColor((hsv * (1 - w) + painted * w).astype(np.uint8), cv2.COLOR_HSV2BGR)


def skin_light(ims):
    """His skin's median lightness (Lab L) over a clip: skin is the one thing every clip shows."""
    L = []
    for im in ims:
        hsv = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2HSV)
        skin = (im[..., 3] > 128) & (hsv[..., 0] < 25) & (hsv[..., 1] > 40) & (hsv[..., 2] > 60)
        L.append(cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2LAB)[..., 0][skin])
    return float(np.median(np.concatenate(L)))


def match_light(bgr, gamma):
    """Gamma-match a clip's lightness so skin matches the other clips without clipping
    highlights (white gloves, lit faces) to blank white on the page."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = 255.0 * np.power(np.clip(lab[..., 0] / 255.0, 0.0, 1.0), gamma)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def keep_body(alpha):
    """Drop pieces not touching his body (bits of the pad holder near his feet)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((alpha > 40).astype(np.uint8))
    if n <= 2: return alpha
    body = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    near = cv2.dilate(body, np.ones((25, 25), np.uint8))
    keep = np.isin(lab, np.unique(lab[(near > 0) & (lab > 0)]))
    return np.where(keep | (alpha <= 40), alpha, 0).astype(np.uint8)


def body_bounds(im):
    """Top and bottom body pixel rows (crown and standing sole) for this frame."""
    ys = np.where(keep_body(im[..., 3]) > 40)[0]
    return (float(ys.min()), float(ys.max())) if len(ys) else (0.0, float(im.shape[0] - 1))


def pose(F):
    """Shoulders down, relative to the hips: what the eye compares between two frames."""
    return F[..., 11:33, :] - (F[..., 23:24, :] + F[..., 24:25, :]) / 2


def main():
    site, specs = sys.argv[1], sys.argv[2:]
    clips = [load(s) for s in specs]
    assert clips[0][0] == "idle", "the idle comes first: every other clip is fitted to it"
    _, idle_ims, LI, fps = clips[0]
    floor_ref, mpp_ref = floor_and_mpp(LI)
    idle_bounds = [body_bounds(im) for im in idle_ims]
    height_ref = float(np.percentile([max(1.0, y1 - y0) for y0, y1 in idle_bounds], 90))
    sole_ref = float(np.median([y1 for _, y1 in idle_bounds]))
    hip_ref = float((LI[0, 23, 0] + LI[0, 24, 0]) / 2)

    # fit each clip to the idle: same upright standing height, starting from the same spot,
    # and ground each frame's standing sole to sole_ref so camera tilt or crop drift never sinks a foot
    fitted = []
    for name, ims, LM, _ in clips:
        bounds = [body_bounds(im) for im in ims]
        s = height_ref / float(np.percentile([max(1.0, y1 - y0) for y0, y1 in bounds], 90))
        dx = hip_ref - s * float((LM[0, 23, 0] + LM[0, 24, 0]) / 2)
        dys = np.array([sole_ref - s * y1 for _, y1 in bounds], np.float32)
        LMf = LM * s
        LMf[..., 0] += dx
        LMf[..., 1] += dys[:, None]
        fitted.append((name, ims, LMf, s, dx, dys))
    # one cell size that holds every frame of every clip
    x0 = y0 = x1 = y1 = 0.0
    for _, ims, _, s, dx, dys in fitted:
        h, w = ims[0].shape[:2]
        x0, x1 = min(x0, dx), max(x1, s * w + dx)
        y0, y1 = min(y0, float(dys.min())), max(y1, s * h + float(dys.max()))
    off = np.array([-x0, -y0], np.float32)
    cw, ch = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    floor_ref += float(off[1])

    ref = float(np.median([skin_light(ims) for _, ims, *_ in fitted]))  # the middle clip: no clip pushed far
    out, idle_pose = {}, None
    for name, ims, LM, s, dx, dys in fitted:
        LM = LM + off
        rows = (len(ims) + COLS - 1) // COLS
        S = np.zeros((rows * ch, COLS * cw, 4), np.uint8)
        sl = skin_light(ims)
        gamma = float(np.clip(np.log(np.clip(ref / 255.0, 0.05, 0.95)) / np.log(np.clip(sl / 255.0, 0.05, 0.95)), 0.65, 1.5))
        print(name, 'gamma %.2f' % gamma)
        for i, im in enumerate(ims):
            A = np.array([[s, 0, dx + float(off[0])], [0, s, float(dys[i]) + float(off[1])]], np.float32)
            im = cv2.warpAffine(im, A, (cw, ch), flags=cv2.INTER_AREA)
            im[..., 3] = keep_body(im[..., 3])
            im[..., :3] = tone(match_light(im[..., :3], gamma), LM[i])
            S[(i // COLS) * ch:(i // COLS + 1) * ch, (i % COLS) * cw:(i % COLS + 1) * cw] = im
        url = f"fighter-{name}.webp"
        cv2.imwrite(os.path.join(site, url), S, [cv2.IMWRITE_WEBP_QUALITY, 82])
        frames, hip = joints(LM, floor_ref, mpp_ref, hip_ref + float(off[0]))
        sprite = {"sheet": url, "cells": list(range(len(ims))), "hip": hip}
        hit = None
        if name == "idle":
            idle_pose = pose(LM)
        else:
            hit = hit_of(name, LM)
            # cap the hit joint's forward reach to actual visible dark ink on the hit frame
            # so a landmark floating past a pale toe/glove never parks the fighter short of the bag
            hk = hit["frame"]
            cell = S[(hk // COLS) * ch:(hk // COLS + 1) * ch, (hk % COLS) * cw:(hk % COLS + 1) * cw]
            xs = np.where((cell[..., 3] > 40) & (cv2.cvtColor(cell[..., :3], cv2.COLOR_BGR2GRAY) < 190))[1]
            if len(xs):
                vis_x = float((int(xs.min()) - (hip_ref + float(off[0]))) * mpp_ref * DIR)
                ji = NAMES.index(hit["joint"]) * 3
                if frames[hk][ji] > vis_x:
                    frames[hk][ji] = round(vis_x, 3)
            # the idle frame closest to where the move ends: where the idle loop picks up
            sprite["back"] = int(np.argmin(np.abs(idle_pose - pose(LM[-1:])).sum((1, 2))))
        out[name] = {"fps": fps * SPEED.get(name, 1), "hit": hit, "sprite": sprite, "frames": frames}
        print(name, len(ims), "frames, hit", hit, "back to idle", sprite.get("back"))

    json.dump({"source": "own footage", "joints": NAMES,
               "sprite": {"cell": [cw, ch], "cols": COLS, "mpp": mpp_ref, "dir": DIR, "floor": floor_ref},
               "clips": out}, open(os.path.join(site, "fighter.json"), "w"))
    print(f"cell {cw}x{ch}, {mpp_ref * 1000:.2f} mm/px; sheets",
          sum(os.path.getsize(os.path.join(site, f)) for f in os.listdir(site) if f.startswith("fighter-")) // 1024, "KB")


if __name__ == "__main__":
    main()
