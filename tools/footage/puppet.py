# Make strikes the footage does not have (jab, cross, teep) from his real
# frames: keep a stance frame, lift off the limb that strikes, and put on the
# same limb from another real frame where it is already straight (his lead arm
# shoots out for balance mid-kick, the rear arm swings straight, the kicking leg
# chambers and extends), turned to aim at the bag. Fast moves read as motion at
# 30 fps when the limb switches from guard to full reach over a frame or two.
# Timing is his own: punches out in ~0.1 s, back in ~0.2 s.
#   python puppet.py <cut_clip_dir> <move> <out_dir>
# Writes frames + clip.json (landmarks, hit) in the same form as cut.py.
import sys, os, json, cv2, numpy as np

src, move, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
clip = json.load(open(os.path.join(src, "clip.json")))
fps, LMS = clip["fps"], np.array(clip["landmarks"], np.float32)
FWD, UP = np.array([-1.0, 0.0]), np.array([0.0, -1.0])  # he faces left; image y runs down
J = {"l": dict(sh=11, el=13, wr=15, fi=19, hip=23, kn=25, an=27, he=29, to=31),
     "r": dict(sh=12, el=14, wr=16, fi=20, hip=24, kn=26, an=28, he=30, to=32)}
norm = lambda v: v / (np.linalg.norm(v) or 1)
out_e = lambda u: 1 - (1 - u) ** 2
smooth = lambda u: u * u * (3 - 2 * u)


def ramp(i, a, b, c, d):
    """0 before a, eased up to 1 at b, held to c, eased back to 0 at d."""
    if i <= a or i >= d: return 0.0
    if i < b: return out_e((i - a) / (b - a))
    return 1.0 if i <= c else smooth((d - i) / (d - c))


def img(i):
    im = cv2.imread(os.path.join(src, f"{i:03d}.png"), cv2.IMREAD_UNCHANGED)
    return im[..., :3].copy(), im[..., 3].copy()


def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab or 1), 0, 1)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)


def grid(shape):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.stack([xx, yy], -1)


def limb_mask(L, s, kind, shape, alpha):
    """The pixels of one whole arm (glove included) or leg (foot included)."""
    P, j = grid(shape), J[s]
    if kind == "arm":
        u = np.linalg.norm(L[j["sh"]] - L[j["el"]])
        glove = L[j["wr"]] + (L[j["fi"]] - L[j["wr"]]) * 1.8
        m = (seg_dist(P, L[j["sh"]], L[j["el"]]) < 0.33 * u) | (seg_dist(P, L[j["el"]], glove) < 0.42 * u)
        m |= np.linalg.norm(P - glove, axis=-1) < 0.5 * u
    else:
        t = np.linalg.norm(L[j["hip"]] - L[j["kn"]])
        m = (seg_dist(P, L[j["hip"]], L[j["kn"]]) < 0.42 * t) | (seg_dist(P, L[j["kn"]], L[j["an"]]) < 0.3 * t)
        m |= (seg_dist(P, L[j["he"]], L[j["to"]]) < 0.22 * t) | (np.linalg.norm(P - L[j["an"]], axis=-1) < 0.3 * t)
    return m & (alpha > 20)


def body_mask(L, shape):
    """Torso, head and hips: where a lifted limb leaves skin to fill in."""
    P = grid(shape)
    neck, hips = (L[11] + L[12]) / 2, (L[23] + L[24]) / 2
    sw = np.linalg.norm(L[11] - L[12]); tl = np.linalg.norm(neck - hips)
    return ((seg_dist(P, neck, hips) < 0.5 * max(sw, 0.55 * tl)) | (np.linalg.norm(P - L[0], axis=-1) < 0.45 * tl)
            | (seg_dist(P, L[23], L[24]) < 0.35 * tl))


def warp_onto(a, b, a2, b2, thick=1.0):
    """Affine taking a->b onto a2->b2: turned, scaled evenly, then widened across by thick."""
    d, d2 = b - a, b2 - a2
    k = np.linalg.norm(d2) / (np.linalg.norm(d) or 1)
    ang = np.arctan2(d2[1], d2[0]) - np.arctan2(d[1], d[0])
    M = k * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    nrm = norm(np.array([-d2[1], d2[0]]))
    M = (np.eye(2) + (thick - 1) * np.outer(nrm, nrm)) @ M
    return np.hstack([M, (a2 - M @ a)[:, None]]).astype(np.float32)


def rot_about(c, ang):
    ca, sa = np.cos(ang), np.sin(ang)
    M = np.array([[ca, -sa], [sa, ca]])
    return np.hstack([M, (c - M @ c)[:, None]]).astype(np.float32)


def paste(rgb, a, layer_rgb, layer_a):
    t = layer_a[..., None] / 255.0
    return (layer_rgb * t + rgb * (1 - t)).astype(np.uint8), np.maximum(a, layer_a)


def lift(rgb, a, L, s, kind):
    """Take a limb off a frame; fill the skin it covered, clear the air."""
    m = limb_mask(L, s, kind, a.shape, a)
    fill = m & body_mask(L, a.shape)
    if fill.any():
        rgb = cv2.inpaint(rgb, fill.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
        # inpainting streaks over a wide hole; smooth it to plain skin shading
        soft = cv2.GaussianBlur(rgb, (0, 0), 9)
        f = cv2.GaussianBlur(fill.astype(np.float32), (0, 0), 3)[..., None]
        rgb = (soft * f + rgb * (1 - f)).astype(np.uint8)
    a = a.copy(); a[m & ~fill] = 0
    return rgb, a


def donor(s, kind, i):
    """A real limb from frame i: its pixels, and its root and end points."""
    rgb, a = img(i)
    m = limb_mask(LMS[i], s, kind, a.shape, a)
    if kind == "leg":  # not the gloves that happen to be near the leg, nor the trainer's pad on the foot
        m &= ~(limb_mask(LMS[i], "l", "arm", a.shape, a) | limb_mask(LMS[i], "r", "arm", a.shape, a))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
        L, j = LMS[i], J[s]
        near_foot = np.linalg.norm(grid(a.shape) - L[j["to"]], axis=-1) < 0.6 * np.linalg.norm(L[j["hip"]] - L[j["kn"]])
        pad = near_foot & (((hsv[..., 1] < 30) & (hsv[..., 2] > 190)) | ((hsv[..., 0] > 90) & (hsv[..., 0] < 135) & (hsv[..., 1] > 60)))
        m &= ~cv2.dilate(pad.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    j = J[s]
    root, end = (LMS[i][j["sh"]], LMS[i][j["fi"]]) if kind == "arm" else (LMS[i][j["hip"]], LMS[i][j["to"]])
    return rgb, (a * m).astype(np.uint8), root, end


def facing(LM):
    """-1 if he faces left (gloves left of hips), else 1."""
    return -1.0 if np.mean(LM[..., [19, 20], 0]) < np.mean(LM[..., [23, 24], 0]) else 1.0


def torso_len(LM):
    return float(np.median(np.linalg.norm((LM[:, 11] + LM[:, 12]) / 2 - (LM[:, 23] + LM[:, 24]) / 2, axis=1)))


def cross_clip_jab(donor_dir, donor_i, out_dir):
    """Build a crisp lead-hand jab on the base clip's stance using a real extended sleeved arm
    from another clip (same outfit/session), sliding out at full thickness with zero stance cut."""
    dc = json.load(open(os.path.join(donor_dir, "clip.json")))
    DLM = np.array(dc["landmarks"], np.float32)
    dim = cv2.imread(os.path.join(donor_dir, f"{donor_i:03d}.png"), cv2.IMREAD_UNCHANGED)
    assert dim is not None, f"missing donor frame {donor_dir}/{donor_i:03d}.png"
    DL = DLM[donor_i].copy()
    face_b, face_d = facing(LMS), facing(DLM)
    if face_d != face_b:
        dim = dim[:, ::-1].copy()
        DL[:, 0] = dim.shape[1] - 1 - DL[:, 0]
    fwd = np.array([face_b, 0.0], np.float32)
    # pick whichever donor arm extends further toward fwd
    s_d = "l" if ((DL[19] - DL[11]) @ fwd) > ((DL[20] - DL[12]) @ fwd) else "r"
    jd = J[s_d]
    sh_d, el_d, fi_d = DL[jd["sh"]], DL[jd["el"]], DL[jd["fi"]]
    u_d = max(float(np.linalg.norm(sh_d - el_d)), 1.0)
    tip_d = fi_d + norm(fi_d - el_d) * 0.45 * u_d
    Pd = grid(dim.shape[:2])
    m = ((seg_dist(Pd, sh_d, el_d) < 0.34 * u_d) | (seg_dist(Pd, el_d, tip_d) < 0.34 * u_d)
         | (np.linalg.norm(Pd - fi_d, axis=-1) < 0.45 * u_d))
    along_d = (Pd - sh_d) @ norm(fi_d - sh_d)
    soft_d = np.clip((along_d + 0.04 * u_d) / (0.18 * u_d), 0.0, 1.0)
    drgb0 = dim[..., :3].astype(np.float32)
    da0 = (dim[..., 3].astype(np.float32) * m * soft_d).astype(np.uint8)
    # match the donor's dark navy sleeve colour to the base clip's shirt around the shoulder
    ref_i = min(3, len(LMS) - 1)
    b0_rgb, b0_a = img(ref_i)
    Pb = grid(b0_a.shape)
    b_sh = LMS[ref_i][11]
    b_hsv = cv2.cvtColor(b0_rgb, cv2.COLOR_BGR2HSV)
    d_hsv = cv2.cvtColor(dim[..., :3], cv2.COLOR_BGR2HSV)
    b_cloth = (b0_a > 128) & (np.linalg.norm(Pb - b_sh, axis=-1) < 35) & (b_hsv[..., 0] > 75) & (b_hsv[..., 0] < 130)
    d_cloth = (da0 > 128) & (d_hsv[..., 0] > 75) & (d_hsv[..., 0] < 130) & (d_hsv[..., 2] < 150)
    if b_cloth.sum() > 20 and d_cloth.sum() > 20:
        gain = np.clip(b0_rgb[b_cloth].mean(0) / (drgb0[d_cloth].mean(0) + 1), 0.65, 1.45)
        # apply colour match to sleeve pixels only, keeping glove highlights intact
        cw = cv2.GaussianBlur(d_cloth.astype(np.float32), (0, 0), 2)[..., None]
        drgb0 = np.clip(drgb0 * (1 - cw) + drgb0 * gain * cw, 0, 255)
    # tame overhead gym glare on the top of the sleeve and glove so white-paper ASCII stays solid
    d_lab = cv2.cvtColor(drgb0.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    d_lab[..., 0] = 255.0 * np.power(np.clip(d_lab[..., 0] / 255.0, 0.0, 1.0), 1.45)
    drgb0 = cv2.cvtColor(np.clip(d_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    tb = torso_len(LMS)
    reach = float(np.linalg.norm(fi_d - sh_d)) * (tb / (torso_len(DLM) or 1)) * 1.12
    aim = norm(fwd + UP * 0.05)
    # hips & lead foot step/rotate forward BEFORE the hand releases (teep 2->3->4->5),
    # then snap back cleanly into guard (teep 2 = idle 2, zero stance cut)
    bases = [min(b, len(LMS) - 1) for b in (2, 3, 4, 5, 5, 4, 3, 2)]
    exts = [0.0, 0.0, 0.62, 1.0, 0.94, 0.56, 0.0, 0.0]
    leans = [0.0, 0.03, 0.06, 0.09, 0.08, 0.05, 0.02, 0.0]  # forward hip/shoulder turn (rad)
    marks = []
    for i, (b, ext, lean) in enumerate(zip(bases, exts, leans)):
        rgb, a = img(b)
        L = LMS[b].copy()
        T = L.copy()
        sh_m = (L[11] + L[12]) / 2
        hip_m = (L[23] + L[24]) / 2
        if ext > 0:
            # step the lead leg forward and push the rear leg back so the feet split into an athletic jab stride
            below = np.clip((Pb[..., 1] - (hip_m[1] + 0.24 * tb)) / 14.0, 0.0, 1.0)
            # front leg is whichever ankle is further toward fwd (teep 4-5: right/bare leg is front)
            f_s = "l" if ((L[27] - L[28]) @ fwd) > 0 else "r"
            r_s = "r" if f_s == "l" else "l"
            jf, jr = J[f_s], J[r_s]
            df = np.minimum(seg_dist(Pb, L[jf["hip"]], L[jf["kn"]]),
                            np.minimum(seg_dist(Pb, L[jf["kn"]], L[jf["an"]]), seg_dist(Pb, L[jf["an"]], L[jf["to"]])))
            dr = np.minimum(seg_dist(Pb, L[jr["hip"]], L[jr["kn"]]),
                            np.minimum(seg_dist(Pb, L[jr["kn"]], L[jr["an"]]), seg_dist(Pb, L[jr["an"]], L[jr["to"]])))
            f_w = below * (df <= dr).astype(np.float32)
            r_w = below * (dr < df).astype(np.float32)
            Rf = rot_about(L[jf["hip"]], -0.22 * ext * face_b)
            Rr = rot_about(L[jr["hip"]], +0.16 * ext * face_b)
            fr, fa = cv2.warpAffine(rgb, Rf, a.shape[::-1]), cv2.warpAffine((a.astype(np.float32) * f_w).astype(np.uint8), Rf, a.shape[::-1])
            rr, ra = cv2.warpAffine(rgb, Rr, a.shape[::-1]), cv2.warpAffine((a.astype(np.float32) * r_w).astype(np.uint8), Rr, a.shape[::-1])
            a_top = (a.astype(np.float32) * (1.0 - below)).astype(np.uint8)
            rgb_legs, a_legs = paste(rr, ra, fr, fa)
            rgb, a = paste(rgb_legs, a_legs, rgb, a_top)
            for k in ("kn", "an", "he", "to"):
                T[jf[k]] = (Rf[:, :2] @ T[jf[k]]) + Rf[:, 2]
                T[jr[k]] = (Rr[:, :2] @ T[jr[k]]) + Rr[:, 2]

            # clear the protruding bent lead elbow/forearm and extended front glove,
            # while keeping head/chin AND the rear guard glove tucked under the chin
            ty = np.clip((Pb[..., 1] - sh_m[1]) / (hip_m[1] - sh_m[1] or 1), 0.0, 1.0)
            axis_x = sh_m[0] + (hip_m[0] - sh_m[0]) * ty
            in_front = (Pb[..., 0] - axis_x) * face_b
            chest_edge = 0.23 * tb
            arm_band = (Pb[..., 1] >= sh_m[1] - 0.30 * tb) & (Pb[..., 1] <= hip_m[1] - 0.16 * tb)
            face_keep = (Pb[..., 1] < sh_m[1] - 0.06 * tb) & (in_front < 0.56 * tb)
            rear_guard = ((Pb[..., 1] >= sh_m[1] - 0.22 * tb) & (Pb[..., 1] <= sh_m[1] + 0.06 * tb)
                          & (in_front < 0.50 * tb))
            keep = 1.0 - np.clip((in_front - chest_edge) / 4.0, 0.0, 1.0) * (arm_band & ~face_keep & ~rear_guard)
            a = (a.astype(np.float32) * keep).astype(np.uint8)
        if lean > 0:
            # rotate the upper body forward about the hips into the jab so hips/shoulders drive the punch
            R = rot_about(hip_m, lean * face_b)
            upper = np.clip((hip_m[1] + 16.0 - Pb[..., 1]) / 24.0, 0.0, 1.0)
            ur = cv2.warpAffine(rgb, R, a.shape[::-1])
            ua = cv2.warpAffine((a.astype(np.float32) * upper).astype(np.uint8), R, a.shape[::-1])
            a = (a.astype(np.float32) * (1.0 - upper)).astype(np.uint8)
            rgb, a = paste(rgb, a, ur, ua)
            for k in range(23):
                T[k] = (R[:, :2] @ T[k]) + R[:, 2]
        if ext > 0:
            # drive lead shoulder forward & slightly up toward the chin (classic boxing jab cover)
            sh = T[11] + fwd * (10.0 * ext) + UP * (3.0 * ext)
            fist = sh + aim * (reach * ext)
            sh_v = fist - aim * reach  # slide at full real arm thickness, no T-Rex squish
            M = warp_onto(sh_d, fi_d, sh_v, fist)
            wrgb = cv2.warpAffine(drgb0, M, a.shape[::-1])
            wa = cv2.warpAffine(da0, M, a.shape[::-1]).astype(np.float32)
            # feather cleanly at the shoulder so partial extension never pokes out behind the back
            wa *= np.clip(((Pb - sh) @ aim + 4.0) / 14.0, 0.0, 1.0)
            rgb, a = paste(rgb, a, wrgb, wa.astype(np.uint8))
            T[11], T[19] = sh, fist
            T[13], T[15] = sh + (fist - sh) * 0.48, sh + (fist - sh) * 0.86
        cv2.imwrite(os.path.join(out_dir, f"{i:03d}.png"), np.dstack([rgb, a]))
        marks.append([[round(float(x), 1), round(float(y), 1)] for x, y in T])
    json.dump({"name": "jab", "fps": fps, "size": clip["size"], "landmarks": marks,
               "hit": {"frame": 3, "joint": 19}}, open(os.path.join(out_dir, "clip.json"), "w"))
    print("jab (cross-clip)", len(marks), "frames, hit 3, donor", donor_dir, donor_i, "reach", round(reach, 1))


def spear_knee(out_dir):
    """Build a Muay Thai dagger spear knee (khao trong) from a teep clip: fold the raised
    shin tightly back under the thigh, drive the hips forward over the planted standing
    foot while leaning the torso back into a sharp `<` wedge, hold the thrust so the
    dagger knee clearly buries into the bag, and darken overhead glare on the thigh."""
    face = facing(LMS)
    tb = torso_len(LMS)
    ref_i = min(3, len(LMS) - 1)
    _, a0 = img(ref_i)
    P = grid(a0.shape)
    # stance (3) -> snap chamber (23) -> drive (11) -> 3-frame dagger thrust (11 x3) -> retract (23->5->3)
    specs = [
        (3,  0.00, 0.00, 0.00),
        (23, 0.70, 0.04, 0.08),
        (11, 0.95, 0.12, 0.18),
        (11, 1.05, 0.18, 0.26),
        (11, 1.12, 0.23, 0.32),
        (11, 1.05, 0.19, 0.27),
        (23, 0.65, 0.04, 0.08),
        (5,  0.00, 0.00, 0.00),
        (3,  0.00, 0.00, 0.00),
    ]
    marks = []
    hit_joint = 25
    # lock the reported hip anchor across the dagger thrust frames so the standing foot stays
    # glued to the mat while the pelvis and pointed kneecap drive deep forward into the bag
    base_hip_x = None
    for i, (b, tuck, thrust, lean) in enumerate(specs):
        b = min(b, len(LMS) - 1)
        rgb, a = img(b)
        L = LMS[b].copy()
        T = L.copy()
        if tuck > 0:
            # pick whichever leg is raised higher (smaller y = higher in image)
            s_k = "l" if L[25, 1] < L[26, 1] else "r"
            s_s = "r" if s_k == "l" else "l"
            jk, js = J[s_k], J[s_s]
            if i == 3:
                hit_joint = jk["kn"]
            hip, kn, an, he, to = L[jk["hip"]], L[jk["kn"]], L[jk["an"]], L[jk["he"]], L[jk["to"]]
            th_len = max(float(np.linalg.norm(kn - hip)), 1.0)
            sh_dir = norm(an - kn)
            # isolate raised shin + foot below the knee, keeping kneecap and standing leg intact
            d_sh = np.minimum(seg_dist(P, kn, an), np.minimum(seg_dist(P, an, to), seg_dist(P, he, to)))
            d_ft = np.minimum(np.linalg.norm(P - an, axis=-1), np.linalg.norm(P - to, axis=-1))
            d_st = np.minimum(seg_dist(P, L[js["hip"]], L[js["kn"]]),
                              np.minimum(seg_dist(P, L[js["kn"]], L[js["an"]]), seg_dist(P, L[js["an"]], L[js["to"]])))
            along_sh = (P - kn) @ sh_dir
            in_shin = ((d_sh < 0.55 * th_len) | (d_ft < 0.55 * th_len)) & (d_sh < d_st) & (a > 10)
            copy_w = in_shin.astype(np.float32) * np.clip((along_sh + 8.0) / 14.0, 0.0, 1.0)
            erase_w = in_shin.astype(np.float32) * np.clip((along_sh - 2.0) / 8.0, 0.0, 1.0)
            R_sh = rot_about(kn, tuck * face)
            sr = cv2.warpAffine(rgb, R_sh, a.shape[::-1])
            sa = cv2.warpAffine((a.astype(np.float32) * copy_w).astype(np.uint8), R_sh, a.shape[::-1])
            a_base = (a.astype(np.float32) * (1.0 - erase_w)).astype(np.uint8)
            rgb, a = paste(sr, sa, rgb, a_base)
            for k in ("an", "he", "to"):
                T[jk[k]] = (R_sh[:, :2] @ T[jk[k]]) + R_sh[:, 2]

            # drive the whole body forward about the planted standing ankle: standing leg angles
            # forward, hips thrust horizontally, and the raised thigh levels into a horizontal dagger
            if thrust > 0:
                st_ank = T[js["an"]]
                R_tr = rot_about(st_ank, thrust * face)
                rgb = cv2.warpAffine(rgb, R_tr, a.shape[::-1])
                a = cv2.warpAffine(a, R_tr, a.shape[::-1])
                for k in range(len(T)):
                    T[k] = (R_tr[:, :2] @ T[k]) + R_tr[:, 2]

            # lean ONLY the upper body back around the hips with wide waist overlap (zero slit)
            hip_m = (T[23] + T[24]) / 2
            hip_k, kn_k, an_k = T[jk["hip"]], T[jk["kn"]], T[jk["an"]]
            d_leg = np.minimum(seg_dist(P, hip_k, kn_k), seg_dist(P, kn_k, an_k))
            front_zone = np.clip(((P[..., 0] - hip_m[0]) * face - 0.28 * tb) / 10.0, 0.0, 1.0) * (P[..., 1] > hip_m[1] - 0.55 * tb)
            not_leg_copy = np.clip((d_leg - 0.34 * th_len) / 8.0, 0.0, 1.0) * (1.0 - front_zone)
            not_leg_erase = np.clip((d_leg - 0.58 * th_len) / 8.0, 0.0, 1.0) * (1.0 - front_zone)
            upper = np.clip((hip_m[1] + 12.0 - P[..., 1]) / 12.0, 0.0, 1.0) * not_leg_copy
            keep_low = 1.0 - np.clip((hip_m[1] - 14.0 - P[..., 1]) / 10.0, 0.0, 1.0) * not_leg_erase
            R_up = rot_about(hip_m, -(lean + thrust) * face)
            ur = cv2.warpAffine(rgb, R_up, a.shape[::-1])
            ua = cv2.warpAffine((a.astype(np.float32) * upper).astype(np.uint8), R_up, a.shape[::-1])
            a_low = (a.astype(np.float32) * keep_low).astype(np.uint8)
            rgb, a = paste(rgb, a_low, ur, ua)
            for k in range(23):
                T[k] = (R_up[:, :2] @ T[k]) + R_up[:, 2]

            # lock hip anchor to frame 2 so the standing foot stays planted while the knee surges deep
            if i == 2:
                base_hip_x = float((T[23, 0] + T[24, 0]) / 2)
            elif i in (3, 4, 5) and base_hip_x is not None:
                shift = base_hip_x - float((T[23, 0] + T[24, 0]) / 2)
                T[23, 0] += shift
                T[24, 0] += shift

            # tame bright overhead glare on the raised thigh & kneecap so the dagger pops in ASCII
            if thrust > 0:
                kn_w = cv2.GaussianBlur(((d_leg < 0.48 * th_len) & (a > 40)).astype(np.float32), (0, 0), 2)
                lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
                darkened = 255.0 * np.power(np.clip(lab[..., 0] / 255.0, 0.0, 1.0), 1.34)
                lab[..., 0] = lab[..., 0] * (1.0 - kn_w) + darkened * kn_w
                rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        cv2.imwrite(os.path.join(out_dir, f"{i:03d}.png"), np.dstack([rgb, a]))
        marks.append([[round(float(x), 1), round(float(y), 1)] for x, y in T])
    json.dump({"name": "knee", "fps": fps, "size": clip["size"], "landmarks": marks,
               "hit": {"frame": 4, "joint": hit_joint}}, open(os.path.join(out_dir, "clip.json"), "w"))
    print("knee (dagger)", len(marks), "frames, hit 4")


def mighty_teep(out_dir, donor_dir=None, donor_i=13):
    """Build a sliding Muay Thai push kick (thip trong / Tawanchai sliding teep):
    tight vertical-shin chamber coiled back onto the rear leg, explosive forward
    slide + hip thrust into a ramrod-straight leg with a 90-deg dorsiflexed foot
    stamp (_|) and downward counterbalance arm whip, then crisp re-chamber."""
    face = facing(LMS)
    tb = torso_len(LMS)
    ref_i = min(5, len(LMS) - 1)
    b0_rgb, b0_a = img(ref_i)
    P = grid(b0_a.shape)

    # load & colour-match the real extended sleeved arm + Twins glove for the downward counterbalance whip
    arm_donor = None
    if donor_dir:
        dc = json.load(open(os.path.join(donor_dir, "clip.json")))
        DLM = np.array(dc["landmarks"], np.float32)
        dim = cv2.imread(os.path.join(donor_dir, f"{donor_i:03d}.png"), cv2.IMREAD_UNCHANGED)
        if dim is not None:
            DL = DLM[donor_i].copy()
            if facing(DLM) != face:
                dim = dim[:, ::-1].copy()
                DL[:, 0] = dim.shape[1] - 1 - DL[:, 0]
            fwd = np.array([face, 0.0], np.float32)
            s_d = "l" if ((DL[19] - DL[11]) @ fwd) > ((DL[20] - DL[12]) @ fwd) else "r"
            jd = J[s_d]
            sh_d, el_d, fi_d = DL[jd["sh"]], DL[jd["el"]], DL[jd["fi"]]
            u_d = max(float(np.linalg.norm(sh_d - el_d)), 1.0)
            tip_d = fi_d + norm(fi_d - el_d) * 0.45 * u_d
            Pd = grid(dim.shape[:2])
            m = ((seg_dist(Pd, sh_d, el_d) < 0.34 * u_d) | (seg_dist(Pd, el_d, tip_d) < 0.34 * u_d)
                 | (np.linalg.norm(Pd - fi_d, axis=-1) < 0.45 * u_d))
            along_d = (Pd - sh_d) @ norm(fi_d - sh_d)
            soft_d = np.clip((along_d + 0.04 * u_d) / (0.18 * u_d), 0.0, 1.0)
            drgb0 = dim[..., :3].astype(np.float32)
            da0 = (dim[..., 3].astype(np.float32) * m * soft_d).astype(np.uint8)
            b_hsv = cv2.cvtColor(b0_rgb, cv2.COLOR_BGR2HSV)
            d_hsv = cv2.cvtColor(dim[..., :3], cv2.COLOR_BGR2HSV)
            b_cloth = (b0_a > 128) & (np.linalg.norm(P - LMS[ref_i][12], axis=-1) < 40) & (b_hsv[..., 0] > 75) & (b_hsv[..., 0] < 130)
            d_cloth = (da0 > 128) & (d_hsv[..., 0] > 75) & (d_hsv[..., 0] < 130) & (d_hsv[..., 2] < 150)
            if b_cloth.sum() > 20 and d_cloth.sum() > 20:
                gain = np.clip(b0_rgb[b_cloth].mean(0) / (drgb0[d_cloth].mean(0) + 1), 0.65, 1.45)
                cw = cv2.GaussianBlur(d_cloth.astype(np.float32), (0, 0), 2)[..., None]
                drgb0 = np.clip(drgb0 * (1 - cw) + drgb0 * gain * cw, 0, 255)
            # tame bright cyan gym glare on the donor sleeve so it blends seamlessly as matte navy
            dh = cv2.cvtColor(drgb0.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
            glare = (dh[..., 0] > 70) & (dh[..., 0] < 135) & (dh[..., 2] > 85)
            gw = cv2.GaussianBlur(glare.astype(np.float32), (0, 0), 2)
            dh[..., 1] = dh[..., 1] * (1 - gw) + np.minimum(dh[..., 1], 75.0) * gw
            dh[..., 2] = dh[..., 2] * (1 - gw) + np.minimum(dh[..., 2], 78.0) * gw
            drgb0 = cv2.cvtColor(np.clip(dh, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            d_lab = cv2.cvtColor(drgb0, cv2.COLOR_BGR2LAB).astype(np.float32)
            d_lab[..., 0] = 255.0 * np.power(np.clip(d_lab[..., 0] / 255.0, 0.0, 1.0), 1.35)
            drgb0 = cv2.cvtColor(np.clip(d_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
            arm_len = float(np.linalg.norm(fi_d - sh_d)) * (tb / (torso_len(DLM) or 1)) * 0.90
            arm_donor = (drgb0, da0, sh_d, fi_d, arm_len)

    # (base_frame, tuck_chamber, thrust_rad, lean_rad, flex_rad, arm_whip, slide_px)
    # coil back (-22 px) on tight vertical chamber -> slide forward (+32 px total!) into impact & push-through -> snap re-chamber
    specs = [
        (5,  0.00, 0.00, 0.00, 0.00, 0.00,   0.0),
        (11, 0.55, 0.00, 0.06, 0.00, 0.00, -22.0),
        (12, 0.00, 0.04, 0.10, 0.70, 0.45, -10.0),
        (17, 0.00, 0.09, 0.16, 1.08, 0.95,  -4.0),
        (17, 0.00, 0.13, 0.21, 1.12, 1.00,  +10.0),
        (17, 0.00, 0.11, 0.18, 1.08, 0.92,  +8.0),
        (11, 0.50, 0.00, 0.06, 0.00, 0.25,  -8.0),
        (23, 0.00, 0.00, 0.03, 0.00, 0.00,  -3.0),
        (5,  0.00, 0.00, 0.00, 0.00, 0.00,   0.0),
    ]
    marks = []
    hit_joint = 31
    for i, (b, tuck, thrust, lean, flex, whip, slide) in enumerate(specs):
        b = min(b, len(LMS) - 1)
        rgb, a = img(b)
        L = LMS[b].copy()
        T = L.copy()
        if tuck > 0 or thrust > 0 or lean > 0:
            s_k = "l" if L[27, 1] < L[28, 1] else "r"
            s_s = "r" if s_k == "l" else "l"
            jk, js = J[s_k], J[s_s]
            if i == 3:
                hit_joint = jk["to"]
            # tighten chamber frames so the shin hangs vertically before the piston fires straight out
            if tuck > 0:
                hip, kn, an, he, to = L[jk["hip"]], L[jk["kn"]], L[jk["an"]], L[jk["he"]], L[jk["to"]]
                th_len = max(float(np.linalg.norm(kn - hip)), 1.0)
                sh_dir = norm(an - kn)
                d_sh = np.minimum(seg_dist(P, kn, an), np.minimum(seg_dist(P, an, to), seg_dist(P, he, to)))
                d_ft = np.minimum(np.linalg.norm(P - an, axis=-1), np.linalg.norm(P - to, axis=-1))
                d_st = np.minimum(seg_dist(P, L[js["hip"]], L[js["kn"]]),
                                  np.minimum(seg_dist(P, L[js["kn"]], L[js["an"]]), seg_dist(P, L[js["an"]], L[js["to"]])))
                along_sh = (P - kn) @ sh_dir
                in_shin = ((d_sh < 0.55 * th_len) | (d_ft < 0.55 * th_len)) & (d_sh < d_st) & (a > 10)
                copy_w = in_shin.astype(np.float32) * np.clip((along_sh + 8.0) / 14.0, 0.0, 1.0)
                erase_w = in_shin.astype(np.float32) * np.clip((along_sh - 2.0) / 8.0, 0.0, 1.0)
                R_sh = rot_about(kn, tuck * face)
                sr = cv2.warpAffine(rgb, R_sh, a.shape[::-1])
                sa = cv2.warpAffine((a.astype(np.float32) * copy_w).astype(np.uint8), R_sh, a.shape[::-1])
                a_base = (a.astype(np.float32) * (1.0 - erase_w)).astype(np.uint8)
                rgb, a = paste(sr, sa, rgb, a_base)
                for k in ("an", "he", "to"):
                    T[jk[k]] = (R_sh[:, :2] @ T[jk[k]]) + R_sh[:, 2]

            # forward hip thrust around the planted standing ankle
            if thrust > 0:
                st_ank = T[js["an"]]
                R_tr = rot_about(st_ank, thrust * face)
                rgb = cv2.warpAffine(rgb, R_tr, a.shape[::-1])
                a = cv2.warpAffine(a, R_tr, a.shape[::-1])
                for k in range(len(T)):
                    T[k] = (R_tr[:, :2] @ T[k]) + R_tr[:, 2]

            # dorsiflex the kicking foot (~65 deg upward) around the REAL visible ankle pixel
            # (MediaPipe's ankle landmark floats ~25px past the foot on frame 17) so the flat sole (_|) stamps the bag
            if flex > 0:
                kn_k, an_k = T[jk["kn"]], T[jk["an"]]
                sh_dir = norm(an_k - kn_k)
                sh_nrm = np.array([-sh_dir[1], sh_dir[0]], np.float32)
                along_all = (P - kn_k) @ sh_dir
                perp_all = np.abs((P - kn_k) @ sh_nrm)
                on_shin = (a > 40) & (along_all > 10.0) & (perp_all < 28.0)
                if on_shin.any():
                    tip_along = float(np.percentile(along_all[on_shin], 99))
                    real_ank = kn_k + sh_dir * max(12.0, tip_along - 24.0)
                    along_f = (P - real_ank) @ sh_dir
                    near_f = (np.linalg.norm(P - real_ank, axis=-1) < 38.0) & (a > 10)
                    f_copy = near_f.astype(np.float32) * np.clip((along_f + 6.0) / 8.0, 0.0, 1.0)
                    f_erase = near_f.astype(np.float32) * np.clip((along_f - 1.0) / 5.0, 0.0, 1.0)
                    R_ft = rot_about(real_ank, -flex * face)
                    fr = cv2.warpAffine(rgb, R_ft, a.shape[::-1])
                    fa = cv2.warpAffine((a.astype(np.float32) * f_copy).astype(np.uint8), R_ft, a.shape[::-1])
                    a_nf = (a.astype(np.float32) * (1.0 - f_erase)).astype(np.uint8)
                    rgb, a = paste(rgb, a_nf, fr, fa)
                    T[jk["an"]] = real_ank
                    T[jk["to"]] = real_ank + np.array([10.0 * face, -14.0], np.float32)

            # lean torso/head slightly back around the hips as athletic counterbalance (wide waist overlap)
            hip_m = (T[23] + T[24]) / 2
            hip_k, kn_k, an_k, to_k = T[jk["hip"]], T[jk["kn"]], T[jk["an"]], T[jk["to"]]
            th_len = max(float(np.linalg.norm(kn_k - hip_k)), 1.0)
            d_leg = np.minimum(seg_dist(P, hip_k, kn_k), np.minimum(seg_dist(P, kn_k, an_k), seg_dist(P, an_k, to_k)))
            if lean > 0:
                front_zone = np.clip(((P[..., 0] - hip_m[0]) * face - 0.30 * tb) / 10.0, 0.0, 1.0) * (P[..., 1] > hip_m[1] - 0.55 * tb)
                not_leg_copy = np.clip((d_leg - 0.34 * th_len) / 8.0, 0.0, 1.0) * (1.0 - front_zone)
                not_leg_erase = np.clip((d_leg - 0.58 * th_len) / 8.0, 0.0, 1.0) * (1.0 - front_zone)
                upper = np.clip((hip_m[1] + 12.0 - P[..., 1]) / 12.0, 0.0, 1.0) * not_leg_copy
                keep_low = 1.0 - np.clip((hip_m[1] - 14.0 - P[..., 1]) / 10.0, 0.0, 1.0) * not_leg_erase
                R_up = rot_about(hip_m, -(lean + thrust) * face)
                ur = cv2.warpAffine(rgb, R_up, a.shape[::-1])
                ua = cv2.warpAffine((a.astype(np.float32) * upper).astype(np.uint8), R_up, a.shape[::-1])
                a_low = (a.astype(np.float32) * keep_low).astype(np.uint8)
                rgb, a = paste(rgb, a_low, ur, ua)
                for k in range(23):
                    T[k] = (R_up[:, :2] @ T[k]) + R_up[:, 2]

            # downward counterbalance arm whip past the hip (classic Muay Thai teep silhouette)
            if whip > 0 and arm_donor is not None:
                drgb0, da0, sh_d, fi_d, arm_len = arm_donor
                sh = T[12] + np.array([2.0 * face, 3.0], np.float32)
                ang = (0.30 + 1.62 * whip)  # whips down & past the back hip for athletic counterbalance
                aim = norm(np.array([np.cos(ang) * face, np.sin(ang)], np.float32))
                fist = sh + aim * arm_len
                M = warp_onto(sh_d, fi_d, sh, fist)
                wrgb = cv2.warpAffine(drgb0, M, a.shape[::-1])
                wa = cv2.warpAffine(da0, M, a.shape[::-1]).astype(np.float32)
                wa *= np.clip(((P - sh) @ aim + 6.0) / 14.0, 0.0, 1.0)
                rgb, a = paste(rgb, a, wrgb, wa.astype(np.uint8))

            # tame bright overhead glare on the horizontal kicking leg + flexed foot so it reads boldly in ASCII
            if thrust > 0 or flex > 0:
                leg_w = cv2.GaussianBlur((((d_leg < 0.45 * th_len) | (np.linalg.norm(P - an_k, axis=-1) < 0.50 * th_len)) & (a > 40)).astype(np.float32), (0, 0), 2)
                lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
                darkened = 255.0 * np.power(np.clip(lab[..., 0] / 255.0, 0.0, 1.0), 1.32)
                lab[..., 0] = lab[..., 0] * (1.0 - leg_w) + darkened * leg_w
                rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

        # encode the coil-back (-22px) -> explosive forward slide (+10px) via the hip anchor that sprite() pins
        if abs(slide) > 0.1:
            T[23, 0] -= slide * face
            T[24, 0] -= slide * face

        cv2.imwrite(os.path.join(out_dir, f"{i:03d}.png"), np.dstack([rgb, a]))
        marks.append([[round(float(x), 1), round(float(y), 1)] for x, y in T])
    json.dump({"name": "teep", "fps": fps, "size": clip["size"], "landmarks": marks,
               "hit": {"frame": 3, "joint": hit_joint}}, open(os.path.join(out_dir, "clip.json"), "w"))
    print("teep (sliding push)", len(marks), "frames, hit 3")


if move == "jab" and len(sys.argv) >= 6:
    cross_clip_jab(sys.argv[4], int(sys.argv[5]), out)
    sys.exit(0)
if move == "knee":
    spear_knee(out)
    sys.exit(0)
if move == "teep":
    mighty_teep(out, sys.argv[4] if len(sys.argv) >= 5 else None, int(sys.argv[5]) if len(sys.argv) >= 6 else 13)
    sys.exit(0)


# Only one arm ever goes straight toward the bag in the clip (the tracker calls it
# the right; side views swap sides), so both punches use it.
folded = (LMS[:, 28, 1] - LMS[:, 26, 1]) > 0.35 * np.linalg.norm(LMS[:, 26] - LMS[:, 28], axis=1)
DONOR = {
    "arm": int(np.argmax((LMS[:, 20] - LMS[:, 12]) @ FWD)),          # fist furthest toward the bag
    "rleg_out": int(np.argmax((LMS[:, 32] - LMS[:, 24]) @ FWD)),     # foot furthest toward the bag
    "rleg_up": int(np.argmax(np.where(folded, LMS[:, 24, 1] - LMS[:, 26, 1], -1e9))),  # knee up, shin folded
}
MOVES = {"jab": (18, 5, 19), "cross": (20, 6, 20), "teep": (24, 11, 32)}
n, hit, hit_joint = MOVES[move]
BOB = [0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]  # a little stance bounce under the strike
marks = []
for i in range(n):
    b = BOB[i % len(BOB)]
    rgb, a = img(b)
    L = LMS[b].copy()
    T = L.copy()
    if move in ("jab", "cross"):
        s = "l" if move == "jab" else "r"
        j = J[s]
        w = ramp(i, 2, 5, 6, 13) if move == "jab" else ramp(i, 2, 6, 7, 15)
        if w > 0.3:
            drgb, da, root, end = donor("r", "arm", DONOR["arm"])
            sh = L[j["sh"]] + (FWD * 0.3 * np.linalg.norm(L[11] - L[12]) * w if move == "cross" else 0)
            reach = np.linalg.norm(end - root)
            # out toward the bag at chin height; the arm shortens as it comes back
            fist = sh + norm(FWD + UP * 0.08) * reach * (0.55 + 0.45 * w)
            rgb, a = lift(rgb, a, L, s, "arm")
            M = warp_onto(root, end, sh, fist, thick=1.5)  # the donor arm is edge-on and blurred: thin
            rgb, a = paste(rgb, a, cv2.warpAffine(drgb, M, a.shape[::-1]), cv2.warpAffine(da, M, a.shape[::-1]))
            T[j["sh"]], T[j["fi"]] = sh, fist
            T[j["el"]], T[j["wr"]] = sh + (fist - sh) * 0.48, sh + (fist - sh) * 0.86
    else:  # teep with the rear leg: chamber, push straight out, chamber, down
        s, j = "r", J["r"]
        up = ramp(i, 2, 6, 17, 22)
        push = ramp(i, 7, 11, 12, 16)
        lean = 0.1 * up
        if up > 0.3:
            rgb, a = lift(rgb, a, L, s, "leg")
            hip = L[j["hip"]]
            key = "rleg_out" if push > 0.4 else "rleg_up"
            drgb, da, root, end = donor(s, "leg", DONOR[key])
            if key == "rleg_out":
                toe = hip + norm(FWD + UP * 0.15) * np.linalg.norm(end - root) * (0.8 + 0.2 * push)
            else:
                toe = hip + (end - root)  # the chamber as it was, hung from this hip
            M = warp_onto(root, end, hip, toe)
            rgb, a = paste(rgb, a, cv2.warpAffine(drgb, M, a.shape[::-1]), cv2.warpAffine(da, M, a.shape[::-1]))
            d = LMS[DONOR[key]]
            for k in ("kn", "an", "he", "to"):
                T[j[k]] = (M[:, :2] @ d[j[k]]) + M[:, 2]
        if lean:
            # lean back: the upper body turns away from the bag about the hips
            hipc = (L[23] + L[24]) / 2
            upper = (grid(a.shape)[..., 1] < hipc[1] + 10).astype(np.uint8)  # overlaps the hips: no seam
            R = rot_about(hipc, -lean * np.sign(FWD[0]))
            ur, ua = cv2.warpAffine(rgb, R, a.shape[::-1]), cv2.warpAffine(a * upper, R, a.shape[::-1])
            a = (a * (1 - upper)).astype(np.uint8)
            rgb, a = paste(rgb, a, ur, ua)
            for k in range(23):
                T[k] = (R[:, :2] @ T[k]) + R[:, 2]
    cv2.imwrite(os.path.join(out, f"{i:03d}.png"), np.dstack([rgb, a]))
    marks.append([[round(float(x), 1), round(float(y), 1)] for x, y in T])

json.dump({"name": move, "fps": fps, "size": clip["size"], "landmarks": marks,
           "hit": {"frame": hit, "joint": hit_joint}}, open(os.path.join(out, "clip.json"), "w"))
print(move, n, "frames, hit", hit, "donors", DONOR)
