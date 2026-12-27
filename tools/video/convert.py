# Turn tracked MediaPipe landmarks into the page's joints (metres, y up,
# lowest foot on the floor, steady bone lengths), as a pose JSON that
# tools/extract-motion.mjs reads like a BVH clip.
#   python convert.py <track.json> <start_s> <end_s> <out.json>
import sys, json, numpy as np
from scipy.signal import butter, filtfilt

trk = json.load(open(sys.argv[1]))
t0, t1, out = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
fps, aspect = trk["fps"], trk["aspect"]
a, b = round((t0 - trk["t0"]) * fps), round((t1 - trk["t0"]) * fps)
fr = trk["frames"][a:b + 1]
idx = [i for i, f in enumerate(fr) if f]
assert len(idx) > len(fr) * 0.8, f"too many missing: {len(fr) - len(idx)} of {len(fr)}"

def fill(key, dims):
    # Missing frames: interpolate each coordinate across the gap.
    arr = np.array([fr[i][key] for i in idx])
    t = np.arange(len(fr))
    return np.stack([np.stack([np.interp(t, idx, arr[:, j, d]) for d in range(dims)], -1) for j in range(33)], 1)

W = fill("world", 3) * np.array([1, -1, -1])   # rotate about x: y up, z toward camera
I = fill("img", 2) * np.array([aspect, 1])     # image units: both axes in heights

def low(x, hz=7.0):
    bb, aa = butter(2, hz / (fps / 2))
    return filtfilt(bb, aa, x, axis=0, padlen=min(15, len(x) - 1))

# Root across the floor from the image: hip midpoint, in metres per image unit.
mid = lambda A, i, j: (A[:, i] + A[:, j]) / 2
torso_w = np.linalg.norm(mid(W, 11, 12) - mid(W, 23, 24), axis=1)
torso_i = np.linalg.norm(mid(I, 11, 12) - mid(I, 23, 24), axis=1)
scale = np.median(torso_w / torso_i)
root_x = mid(I, 23, 24)[:, 0] * scale  # smoothed with the rest just below
W[:, :, 0] += (root_x - root_x[0])[:, None]
W = low(W)

# Undo the camera's tilt: the median ankle-to-shoulder line is straight up.
up = np.median(mid(W, 11, 12) - mid(W, 27, 28), axis=0); up /= np.linalg.norm(up)
v = np.cross(up, [0, 1, 0]); s, c = np.linalg.norm(v), up @ [0, 1, 0]
K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
R = np.eye(3) + K + K @ K * ((1 - c) / (s * s)) if s > 1e-6 else np.eye(3)
W = W @ R.T

L = {"lear": 7, "rear": 8, "lsh": 11, "rsh": 12, "lel": 13, "rel": 14, "lwr": 15, "rwr": 16,
     "lhip": 23, "rhip": 24, "lknee": 25, "rknee": 26, "lank": 27, "rank": 28, "lfoot": 31, "rfoot": 32}
P = {k: W[:, i] for k, i in L.items()}
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
J = {}
J["hips"] = (P["lhip"] + P["rhip"]) / 2
shc = (P["lsh"] + P["rsh"]) / 2
J["chest"] = J["hips"] + (shc - J["hips"]) * 0.6
# Head on the spine: the ear points sit well in front of the shoulders, which
# drew him hunched. Only a little of their forward lean is kept, for the chin tuck.
spine = unit(shc - J["hips"])
ears = (P["lear"] + P["rear"]) / 2 - shc
lean = ears - spine * (ears * spine).sum(-1, keepdims=True)
lean = lean * np.minimum(1, 0.03 / np.maximum(np.linalg.norm(lean, axis=-1, keepdims=True), 1e-6))
J["neck"] = shc + spine * 0.06
J["head"] = shc + spine * 0.17 + lean
J["crown"] = J["head"] + spine * 0.12
for s_ in "lr":
    for n in ["sh", "el", "wr", "hip", "knee", "ank"]:
        J[s_ + n] = P[s_ + n]
    J[s_ + "fist"] = P[s_ + "wr"] + unit(P[s_ + "wr"] - P[s_ + "el"]) * 0.09
    J[s_ + "ball"] = P[s_ + "ank"] + (P[s_ + "foot"] - P[s_ + "ank"]) * 0.7
    J[s_ + "toe"] = P[s_ + "foot"]

# Steady bones: rebuild outward from the hips with each bone's median length.
BONES = [("hips", "chest"), ("chest", "neck"), ("neck", "head"), ("head", "crown")]
for s_ in "lr":
    BONES += [("neck", s_ + "sh"), (s_ + "sh", s_ + "el"), (s_ + "el", s_ + "wr"), (s_ + "wr", s_ + "fist"),
              ("hips", s_ + "hip"), (s_ + "hip", s_ + "knee"), (s_ + "knee", s_ + "ank"), (s_ + "ank", s_ + "ball"), (s_ + "ball", s_ + "toe")]
length = {bn: np.median(np.linalg.norm(J[bn[1]] - J[bn[0]], axis=1)) for bn in BONES}
# One camera underestimates depth, so limbs pointing toward or away from it
# come out short (upper arms ~0.22 m). Use standard proportions for the limbs
# (Drillis and Contini, as fractions of height) and keep only their directions.
H = 1.75
for s_ in "lr":
    length.update({("neck", s_ + "sh"): 0.13 * H, (s_ + "sh", s_ + "el"): 0.186 * H, (s_ + "el", s_ + "wr"): 0.146 * H,
                   (s_ + "wr", s_ + "fist"): 0.06, ("hips", s_ + "hip"): 0.055 * H, (s_ + "hip", s_ + "knee"): 0.245 * H,
                   (s_ + "knee", s_ + "ank"): 0.246 * H, (s_ + "ank", s_ + "ball"): 0.09, (s_ + "ball", s_ + "toe"): 0.06})
S = {"hips": J["hips"]}
for p, ch in BONES:
    S[ch] = S[p] + unit(J[ch] - J[p]) * length[(p, ch)]
# Scale so the crown sits about 1.72 m over the lowest foot, as in a fight stance.
lowest = np.stack([S[n][:, 1] for n in ["lank", "rank", "lball", "rball", "ltoe", "rtoe"]], 1).min(1)
k = 1.72 / np.median(S["crown"][:, 1] - lowest)
S = {n: v * k for n, v in S.items()}

# Lowest foot point on the floor, smoothed so contact changes do not jolt.
feet = np.stack([S[n][:, 1] for n in ["lank", "rank", "lball", "rball", "ltoe", "rtoe"]], 1)
floor = low(feet.min(1), 5.0)
NAMES = ["hips", "chest", "neck", "head", "crown", "lsh", "lel", "lwr", "lfist", "rsh", "rel", "rwr", "rfist",
         "lhip", "lknee", "lank", "lball", "ltoe", "rhip", "rknee", "rank", "rball", "rtoe"]
frames = [{n: [round(float(S[n][t][0]), 4), round(float(S[n][t][1] - floor[t]), 4), round(float(S[n][t][2]), 4)] for n in NAMES}
          for t in range(len(fr))]
json.dump({"fps": round(fps), "frames": frames}, open(out, "w"))
print(f"{out}: {len(frames)} frames, missing {len(fr) - len(idx)}, scale {k:.2f}, tilt {np.degrees(np.arccos(c)):.1f} deg")
