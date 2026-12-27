# Give a cut clip whose feet are out of frame his real lower legs: shin and foot
# from a donor frame (same clip or session) where they show, hung from each knee
# and aimed at the tracker's estimate of the ankle, drawn behind the real pixels
# so only the missing part fills in (below the frame edge, or behind a pad on a kick).
# Legs are paired front-to-front, since the
# tracker's left/right labels swap in side views.
#   python graft_feet.py <clip_dir> <donor_dir> <donor_frame> <out_dir>
import sys, os, json, cv2, numpy as np

KNEE, ANKLE, HEEL, TOE = (25, 26), (27, 28), (29, 30), (31, 32)


def load(d):
    c = json.load(open(os.path.join(d, "clip.json")))
    return c, np.array(c["landmarks"], np.float32)


def frame(d, i):
    return cv2.imread(os.path.join(d, f"{i:03d}.png"), cv2.IMREAD_UNCHANGED)


PADX = 48  # room at the sides: a grafted heel or toe can reach past the clip's box


def padded(im):
    return cv2.copyMakeBorder(im, 0, 0, PADX, PADX, cv2.BORDER_CONSTANT, value=0)


def facing(L):
    """-1 if he faces left (gloves left of the hips), else 1."""
    return -1 if np.mean(L[..., [19, 20], 0]) < np.mean(L[..., [23, 24], 0]) else 1


def front_back(L, face):
    """The two legs as (front, back): front is the one whose ankle is further toward where he faces."""
    return (0, 1) if (L[ANKLE[0], 0] - L[ANKLE[1], 0]) * face > 0 else (1, 0)


def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab or 1), 0, 1)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)


def lower_leg(img, L, s):
    """Donor pixels of one shin and foot, below the knee."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    P = np.stack([xx, yy], -1)
    k, a, h, t = L[KNEE[s]], L[ANKLE[s]], L[HEEL[s]], L[TOE[s]]
    thigh = np.linalg.norm(L[23 + s] - k)
    m = (seg_dist(P, k, a) < 0.28 * thigh) | (seg_dist(P, h, t) < 0.2 * thigh) | (np.linalg.norm(P - a, axis=-1) < 0.3 * thigh)
    m &= ((P - k) @ (a - k)) > 0  # not the thigh above the knee
    return (img[..., 3] * m).astype(np.uint8)


def warp_onto(a, b, a2, b2):
    """Similarity transform taking a->b onto a2->b2."""
    d, d2 = b - a, b2 - a2
    k = np.linalg.norm(d2) / (np.linalg.norm(d) or 1)
    ang = np.arctan2(d2[1], d2[0]) - np.arctan2(d[1], d[0])
    M = k * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return np.hstack([M, (a2 - M @ a)[:, None]]).astype(np.float32)


def along(shape, k, ank):
    """Per pixel: distance from the knee along the shin (knee -> ankle), and across it."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    u = (ank - k) / (np.linalg.norm(ank - k) or 1)
    dx, dy = xx - k[0], yy - k[1]
    return dx * u[0] + dy * u[1], dy * u[0] - dx * u[1]


def visible_shin(a, k, ank):
    """Where the real shin ends at the cutoff edge: distance along the shin, its centerline
    exit point, horizontal span (x0, x1) at the cut, and the cutoff row y_bot."""
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    P = np.stack([xx, yy], -1)
    t, c = along((H, W), k, ank)
    band = (seg_dist(P, k, ank) < 0.3 * np.linalg.norm(ank - k)) & (a > 0.5) & (t > 0)
    if band.sum() < 20: return None
    y_bot = float(yy[band].max())
    edge = band & (yy >= y_bot - 2.5)
    xs = np.sort(np.unique(xx[edge]))
    # if two legs touch the bottom inside the corridor, pick the contiguous x-run closest to k->ank
    splits = np.where(np.diff(xs) > 3)[0] + 1
    runs = np.split(xs, splits)
    dy = float(ank[1] - k[1])
    x_pred = float(k[0] + (ank[0] - k[0]) * (y_bot - k[1]) / dy) if abs(dy) > 1.0 else float(ank[0])
    run = min(runs, key=lambda r: abs((r[0] + r[-1]) / 2 - x_pred))
    pt = np.array([(run[0] + run[-1]) / 2, y_bot - 1.0], np.float32)
    return float(np.linalg.norm(pt - k)), pt, (float(run[0]), float(run[-1])), y_bot


def smooth(x, n=5):
    """Running median over frames: estimated ankles out of frame jitter, planted feet do not."""
    p = n // 2
    xp = np.pad(x, ((p, p), (0, 0)), mode="edge")
    return np.array([np.median(xp[i:i + n], axis=0) for i in range(len(x))])


def main():
    src, ddir, di, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    os.makedirs(out, exist_ok=True)
    c, LM = load(src)
    LM[..., 0] += PADX
    _, DL = load(ddir)
    D, DLi = frame(ddir, di), DL[di].copy()
    face = facing(LM)
    if facing(DL) != face:  # mirror the donor to face the same way
        D = D[:, ::-1].copy()
        DLi[:, 0] = D.shape[1] - 1 - DLi[:, 0]
    dfb = front_back(DLi, face)
    donor = [(D[..., :3], lower_leg(D, DLi, s)) for s in (0, 1)]

    n = len(LM)
    order = [front_back(LM[i], face) for i in range(n)]
    # the front and back ankle tracks, smoothed
    ank = {r: smooth(np.array([LM[i][ANKLE[order[i][r]]] for i in range(n)])) for r in (0, 1)}
    knee = {r: np.array([LM[i][KNEE[order[i][r]]] for i in range(n)]) for r in (0, 1)}

    H0, W = c["size"][1], c["size"][0] + 2 * PADX
    med_thigh = float(np.median([np.linalg.norm(LM[i][23 + s] - LM[i][KNEE[s]])
                                 for i in range(n) for s in (0, 1)]))
    # aim each cut-off shin through where the real one leaves the picture, as wide as it is there;
    # keep shin length close to the clip's median thigh so noisy knee tracks don't stretch a leg
    plans = []
    for i in range(n):
        a0 = padded(frame(src, i))[..., 3].astype(np.float32) / 255
        row = []
        for r in (0, 1):
            s_t = order[i][r]
            kd, ad, kt = DLi[KNEE[dfb[r]]], DLi[ANKLE[dfb[r]]], knee[r][i]
            vis = visible_shin(a0, kt, ank[r][i])
            if vis is None:
                row.append(None); continue
            end, pt, span, y_bot = vis
            # a raised leg (e.g. kicking leg) whose foot is already inside the frame needs no graft
            if LM[i][ANKLE[s_t], 1] < H0 - 30 and y_bot < H0 - 20:
                row.append(None); continue
            if end > 0.9 * np.linalg.norm(ank[r][i] - kt):
                row.append(None); continue
            th = float(np.linalg.norm(LM[i][23 + s_t] - kt))
            length = float(np.clip(max(np.linalg.norm(ank[r][i] - kt), th), 0.85 * med_thigh, 1.08 * med_thigh))
            at = kt + (pt - kt) / (end or 1) * max(length, end * 1.15)
            M = warp_onto(kd, ad, kt, at)
            row.append((M, at, span, y_bot))
        plans.append(row)
    low = max((float((p[0][:, :2] @ DLi[j[dfb[r]]] + p[0][:, 2])[1])
               for row in plans for r, p in enumerate(row) if p is not None for j in (ANKLE, HEEL, TOE)),
              default=float(H0))
    H = max(H0, int(np.ceil(low)) + 24)
    marks = []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    P_full = np.stack([xx, yy], -1)
    for i in range(n):
        im = padded(frame(src, i))
        im = np.vstack([im, np.zeros((H - H0, W, 4), np.uint8)])
        rgb, a = im[..., :3].astype(np.float32), im[..., 3].astype(np.float32) / 255
        L = LM[i].copy()
        for r in (0, 1):
            p = plans[i][r]
            if p is None: continue
            M, at, (xr0, xr1), y_bot = p
            s_d, s_t, k = dfb[r], order[i][r], knee[r][i]
            drgb = cv2.warpAffine(donor[s_d][0], M, (W, H)).astype(np.float32)
            da = cv2.warpAffine(donor[s_d][1], M, (W, H)).astype(np.float32) / 255
            # match the donor's left & right edges exactly to the real shin at y_bot, then
            # taper smoothly back to natural donor width by the ankle so no seam or Popeye calf shows
            dxs = np.where(da[max(0, int(y_bot) - 3):min(H, int(y_bot) + 2)] > 0.25)[1]
            if len(dxs) >= 4:
                cx_r, hw_r = (xr0 + xr1) / 2, max(4.0, (xr1 - xr0) / 2)
                cx_d, hw_d = float((dxs.min() + dxs.max()) / 2), max(4.0, float((dxs.max() - dxs.min()) / 2))
                s0 = float(np.clip(hw_r / hw_d, 0.70, 1.65))
                u = np.clip((yy - y_bot) / max(20.0, float(at[1]) - y_bot), 0.0, 1.0)
                e = (1.0 - u) ** 1.5
                cx_y = cx_d + e * (cx_r - cx_d)
                sc_y = 1.0 + e * (s0 - 1.0)
                map_x = (cx_d + (xx - cx_y) / sc_y).astype(np.float32)
                drgb = cv2.remap(drgb, map_x, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                da = cv2.remap(da, map_x, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            t_g, _ = along((H, W), k, at)
            band = (seg_dist(P_full, k, at) < 0.28 * np.linalg.norm(at - k)) & (a > 0.1) & (t_g > 0)
            # match the donor's skin to the real shin just above the cutoff
            real = band & (yy >= y_bot - 18) & (yy <= y_bot)
            dsh = (da > 0.5) & (yy >= y_bot - 18) & (yy <= y_bot)
            if real.sum() > 20 and dsh.sum() > 20:
                drgb *= np.clip(rgb[real].mean(0) / (drgb[dsh].mean(0) + 1), 0.6, 1.6)
            # cross-fade skin and alpha smoothly above the cutoff edge so no horizontal step shows
            ramp = np.clip((yy - (y_bot - 16)) / 16, 0, 1) * (t_g > 0)
            da *= ramp
            over = da * a
            rgb = rgb * (1 - over[..., None]) + drgb * over[..., None]
            behind = da * (1 - a)
            rgb = rgb * (1 - behind[..., None]) + drgb * behind[..., None]
            a = a + behind
            for j in (ANKLE, HEEL, TOE):
                L[j[s_t]] = M[:, :2] @ DLi[j[s_d]] + M[:, 2]
        cv2.imwrite(os.path.join(out, f"{i:03d}.png"), np.dstack([np.clip(rgb, 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8))
        marks.append([[round(float(x), 1), round(float(y), 1)] for x, y in L])
    c.update(size=[W, H], landmarks=marks)
    json.dump(c, open(os.path.join(out, "clip.json"), "w"))
    print(n, "frames", W, "x", H, "(was", H0, ")")


if __name__ == "__main__":
    main()
