// Turn pose clips traced from pad-work video into motion.json: joint
// positions in metres, the fighter facing +x, y up, feet on y = 0, each
// strike trimmed to its action and marked with the frame it lands.
//
// The clips come from tools/video/: track.py follows the fighter through a
// time window with MediaPipe, convert.py turns the landmarks into these
// joints (see the header of each). Then:
//   node tools/extract-motion.mjs <clips dir> > motion.json
import fs from "node:fs";
import path from "node:path";

// The joints the page draws, in the order motion.json stores them.
export const NAMES = ["hips", "chest", "neck", "head", "crown", "lsh", "lel", "lwr", "lfist", "rsh", "rel", "rwr", "rfist",
  "lhip", "lknee", "lank", "lball", "ltoe", "rhip", "rknee", "rank", "rball", "rtoe"];

// Orthodox: left jab, right cross, right-leg roundhouse, left teep. `at` is
// the window of the source video each clip was traced from; `faces` is which
// way the fighter faces in it (-1: toward the left of the frame).
const SOURCE = "https://www.youtube.com/watch?v=0RaoKkFINeY";
const CLIPS = {
  idle: { file: "idle.json", at: "147.2-150.2", faces: -1 },
  jab: { file: "jab.json", hit: "lfist", at: "154.9-156.0", faces: -1 },
  cross: { file: "cross.json", hit: "rfist", at: "145.8-146.9", faces: -1 },
  kick: { file: "kick.json", hit: "rank", at: "11.2-12.8", faces: -1 },
  teep: { file: "teep.json", hit: "ltoe", at: "206.9-208.6", faces: 1, raise: 0.3 },
};

const horiz = (a, b) => Math.hypot(a[0] - b[0], a[2] - b[2]);

// The frame where the striking joint is furthest out (or the given peak),
// and the frames around it where it is on its way out and back.
export function strikeWindow(frames, joint, peakAt = -1) {
  const d = frames.map((f) => horiz(f[joint], frames[0][joint]));
  let peak = 0;
  d.forEach((v, i) => { if (v > d[peak]) peak = i; });
  if (peakAt >= 0) peak = peakAt;
  let start = peak, end = peak;
  while (start > 0 && d[start] > d[peak] * 0.08) start--;
  while (end < d.length - 1 && d[end] > d[peak] * 0.12) end++;
  return { start: Math.max(0, start - 3), peak, end: Math.min(d.length - 1, end + 6), reach: d[peak] };
}

// A clip recorded in the other stance has the hands pointing back along the
// stance line. Mirror it: swap left and right, and flip side to side (z).
export function isOtherStance(f) {
  const hx = (f.lfist[0] + f.rfist[0]) / 2 - f.chest[0], hz = (f.lfist[2] + f.rfist[2]) / 2 - f.chest[2];
  return hx * (f.lank[0] - f.rank[0]) + hz * (f.lank[2] - f.rank[2]) < 0;
}

const swapSide = (n) => (n[0] === "l" ? "r" + n.slice(1) : n[0] === "r" ? "l" + n.slice(1) : n);

export function mirror(frames) {
  return frames.map((f) => Object.fromEntries(NAMES.map((n) => {
    const [x, y, z] = f[swapSide(n)];
    return [n, [x, y, -z]];
  })));
}

function orient(frames, yaw, origin) {
  const c = Math.cos(-yaw), s = Math.sin(-yaw);
  const floor = Math.min(...frames.flatMap((f) => [f.ltoe[1], f.rtoe[1], f.lball[1], f.rball[1]]));
  return frames.map((f) => Object.fromEntries(NAMES.map((n) => {
    const x = f[n][0] - origin[0], z = f[n][2] - origin[2];
    return [n, [x * c - z * s, f[n][1] - floor, x * s + z * c]];
  })));
}

// Once the fighter faces +x, a strike lands where its joint is furthest forward.
export function forwardPeak(frames, joint) {
  let peak = 0;
  frames.forEach((f, i) => { if (f[joint][0] > frames[peak][joint][0]) peak = i; });
  return peak;
}

// Take out the performer's drift across a clip (stepping in and not back),
// so every clip starts and ends on the spot and the page can chain them.
export function removeDrift(frames) {
  const last = frames.at(-1).hips, n = frames.length - 1 || 1;
  return frames.map((f, i) => Object.fromEntries(NAMES.map((k) => [k, [f[k][0] - (last[0] * i) / n, f[k][1], f[k][2] - (last[2] * i) / n]])));
}

// The idle loop: cut where the pose comes back closest to the first frame.
function poseDist(a, b) {
  return NAMES.reduce((t, n) => t + horiz(a[n], b[n]) + Math.abs(a[n][1] - b[n][1]), 0);
}

function loopEnd(frames) {
  let best = 20;
  for (let i = 20; i < frames.length; i++) if (poseDist(frames[i], frames[0]) < poseDist(frames[best], frames[0])) best = i;
  return best;
}

const sub = (a, b) => a.map((v, i) => v - b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const mul = (a, k) => a.map((v) => v * k);
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(...a);
const unit = (a) => mul(a, 1 / (len(a) || 1));
const lerp = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const smooth = (t) => t * t * (3 - 2 * t);
const clamp01 = (t) => Math.max(0, Math.min(1, t));

// The idle must loop without a jump: crossfade its last k frames into its
// first k, and drop them, so the frame after the last is the first.
export function loopCrossfade(frames, k) {
  const n = frames.length - k;
  return frames.slice(0, n).map((f, i) => (i >= k ? f : Object.fromEntries(NAMES.map((j) => [j, lerp(frames[n + i][j], f[j], smooth(i / k))]))));
}

// Ease a strike's first and last k frames into the reference pose (relative
// to the hips), so it leaves and rejoins the idle without a snap.
export function seam(frames, ref, k) {
  const last = frames.length - 1;
  return frames.map((f, i) => {
    const w = Math.max(1 - smooth(clamp01(i / k)), 1 - smooth(clamp01((last - i) / k)));
    if (!w) return f;
    return Object.fromEntries(NAMES.map((j) => {
      const target = [f.hips[0] + ref[j][0] - ref.hips[0], ref[j][1], f.hips[2] + ref[j][2] - ref.hips[2]];
      return [j, lerp(f[j], target, w)];
    }));
  });
}

// Two-bone reach from shoulder s toward t, bones a and b, the elbow bending
// toward `pole`. Returns [elbow, end].
export function ik(s, t, a, b, pole) {
  const d = Math.min(len(sub(t, s)), (a + b) * 0.999);
  const u = unit(sub(t, s));
  const v = unit(sub(pole, mul(u, dot(pole, u))));
  const cosA = Math.max(-1, Math.min(1, (a * a + d * d - b * b) / (2 * a * d || 1)));
  const elbow = add(s, add(mul(u, a * cosA), mul(v, a * Math.sqrt(1 - cosA * cosA))));
  return [elbow, add(s, mul(u, d))];
}

// Up the spine, across the body (toward his right), out of the chest.
function bodyFrame(f) {
  const up = unit(sub(f.neck, f.hips));
  const across = add(sub(f.rsh, f.lsh), sub(f.rhip, f.lhip));
  const side = unit(sub(across, mul(up, dot(across, up))));
  return { up, side, fwd: cross(up, side) };
}

const offset = (o, F, u, f, s) => add(o, add(mul(F.up, u), add(mul(F.fwd, f), mul(F.side, s))));

// A high Thai guard: gloves at brow height, lead hand further out.
function guard(f, F, side) {
  return side === "l" ? offset(f.neck, F, 0.15, 0.27, -0.05) : offset(f.neck, F, 0.13, 0.16, 0.08);
}

// 0 until frame a, up to 1 by b, held to c, back to 0 by d. The way out can
// be sharp (a punch); the way back is eased.
function bump(i, a, b, c, d, sharp) {
  if (i <= a || i >= d) return 0;
  if (i < b) {
    const u = (i - a) / (b - a);
    return sharp ? 1 - (1 - u) * (1 - u) : smooth(u);
  }
  return i <= c ? 1 : smooth((d - i) / (d - c));
}

// Where each glove heads on frame i of a strike, and how far along it is.
// Tracking cannot follow gloved hands at 30 fps, so the arms come from form:
// a punch snaps out along a line in ~0.13 s and comes straight back while the
// other hand stays on the chin; on a roundhouse the kicking-side arm swings
// down and back and the lead hand reaches to cover; on a teep the lead hand
// drops toward the hip.
function armPlan(f, F, hit, i, n) {
  if (!hit) return {};
  const h = hit.frame, j = hit.joint;
  if (j.endsWith("fist")) {
    const side = j[0], s = f[side + "sh"];
    const aim = unit(sub([s[0] + 1, side === "l" ? 1.5 : 1.45, 0], s));
    return { [side]: { to: add(s, mul(aim, 0.62)), w: bump(i, h - 4, h, h + 2, h + 9, true) } };
  }
  const w = bump(i, Math.max(0, h - 9), h - 2, h + 3, Math.min(n - 1, h + 12), false);
  // The swinging arm's elbow points back, so it never lines up with the guard's down-pointing pole and flips.
  if (j === "rank") return { r: { to: offset(f.hips, F, -0.05, -0.45, 0.28), w, pole: add(mul(F.fwd, -1), mul(F.side, 0.4)) }, l: { to: offset(f.neck, F, 0.1, 0.45, -0.02), w } };
  return { l: { to: offset(guard(f, F, "l"), F, -0.06, 0.1, 0), w } };
}

// Turn unit vector a toward b at an even angular rate.
export function slerp(a, b, w) {
  const th = Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  if (th < 1e-4) return unit(lerp(a, b, w));
  const k = Math.sin(th);
  return add(mul(a, Math.sin((1 - w) * th) / k), mul(b, Math.sin(w * th) / k));
}

// Gloves held relative to the hips, smoothed over time, so they ride the bounce
// instead of whipping round with every twitch of the tracked shoulders. The ends
// (a strike's first and last frame, the loop's first) stay exact so seams hold.
export function calmGuards(frames, k, loop) {
  const n = frames.length, m = loop ? n - 1 : n;
  const rel = frames.map((f) => { const F = bodyFrame(f); return { l: sub(guard(f, F, "l"), f.hips), r: sub(guard(f, F, "r"), f.hips) }; });
  const at = (i) => rel[loop ? ((i % m) + m) % m : Math.max(0, Math.min(n - 1, i))];
  const sm = rel.map((_, i) => {
    const out = {};
    for (const side of ["l", "r"]) {
      let v = [0, 0, 0], wsum = 0;
      for (let j = -k; j <= k; j++) { const w = k + 1 - Math.abs(j); v = add(v, mul(at(i + j)[side], w)); wsum += w; }
      out[side] = mul(v, 1 / wsum);
    }
    return out;
  });
  return frames.map((f, i) => {
    // weight of the exact value: 1 at the pinned ends, fading out over k frames
    const d = loop ? Math.min(i, m - i) : Math.min(i, n - 1 - i);
    const u = Math.max(0, 1 - d / k), e = !loop && i > (n - 1) / 2 ? n - 1 : 0;
    const out = {};
    for (const side of ["l", "r"]) out[side] = add(f.hips, add(sm[i][side], mul(sub(rel[e][side], sm[e][side]), u)));
    return out;
  });
}

// Lift the teeping leg about the hip by up to `angle` radians at weight w.
export function raiseLeg(f, side, angle, w) {
  const hip = f[side + "hip"], toe = f[side + "toe"];
  const out = sub(toe, hip);
  const axis = unit(cross([0, 1, 0], [out[0], 0, out[2]]));
  const th = -angle * w, c = Math.cos(th), sn = Math.sin(th);
  const o = { ...f };
  for (const j of ["knee", "ank", "ball", "toe"]) {
    const v = sub(f[side + j], hip);
    // Rodrigues rotation of v about axis
    const r = add(add(mul(v, c), mul(cross(axis, v), sn)), mul(axis, dot(axis, v) * (1 - c)));
    o[side + j] = add(hip, r);
  }
  return o;
}

// Blend two solved arms: swing the elbow around the shoulder, then put the bones back to length. Blending
// the target instead can pull it through the shoulder, where the elbow flips.
export function blendArms(s, a, b, w, upper, reach) {
  const elbow = add(s, mul(slerp(unit(sub(a[0], s)), unit(sub(b[0], s)), w), upper));
  return [elbow, add(elbow, mul(unit(sub(lerp(a[1], b[1], w), elbow)), reach))];
}

export function withArms(f, plan, guards = {}) {
  const F = bodyFrame(f);
  const out = { ...f };
  for (const side of ["l", "r"]) {
    const [s, el, wr, fi] = ["sh", "el", "wr", "fist"].map((n) => f[side + n]);
    const upper = len(sub(el, s)), fore = len(sub(wr, el)), hand = len(sub(fi, wr));
    const p = plan[side];
    const g = guards[side] ?? guard(f, F, side);
    // Thai guard: elbows down and tucked in front of the ribs, never flared out.
    const down = add(mul(F.up, -1), add(mul(F.side, side === "l" ? 0.1 : -0.1), mul(F.fwd, 0.35)));
    const [elbow, end] = p?.pole
      ? blendArms(s, ik(s, g, upper, fore + hand, down), ik(s, p.to, upper, fore + hand, p.pole), p.w, upper, fore + hand)
      : ik(s, p ? lerp(g, p.to, p.w) : g, upper, fore + hand, down);
    out[side + "el"] = elbow;
    out[side + "wr"] = add(elbow, mul(unit(sub(end, elbow)), fore));
    out[side + "fist"] = end;
  }
  return out;
}

const round = (v) => Math.round(v * 1000) / 1000;

function build(dir) {
  const raw = Object.fromEntries(Object.entries(CLIPS).map(([k, c]) => {
    const clip = JSON.parse(fs.readFileSync(path.join(dir, c.file), "utf8"));
    if (isOtherStance(clip.frames[0])) {
      process.stderr.write(`${k}: other stance, mirrored\n`);
      clip.frames = mirror(clip.frames);
    }
    return [k, clip];
  }));

  const out = { source: SOURCE, joints: NAMES, clips: {} };
  let ref = null; // the idle's first pose, which every strike leaves from and returns to
  for (const [k, c] of Object.entries(CLIPS)) {
    const { frames, fps } = raw[k];
    // The camera sees him side on, so his facing is the frame's left or right.
    const full = orient(frames, c.faces < 0 ? Math.PI : 0, frames[0].hips);
    const w = c.hit ? strikeWindow(full, c.hit, forwardPeak(full, c.hit)) : { start: 0, peak: 0, end: loopEnd(full), reach: 0 };
    let o = removeDrift(orient(full.slice(w.start, w.end + 1), 0, full[w.start].hips));
    o = c.hit ? seam(o, ref, 6) : loopCrossfade(o, 10);
    if (!c.hit) o = orient(o, 0, o[0].hips); // back on the spot after the crossfade
    ref ??= o[0];
    const hit = c.hit ? { frame: w.peak - w.start, joint: c.hit } : null;
    if (c.raise) o = o.map((f, i) => raiseLeg(f, c.hit[0], c.raise, bump(i, hit.frame - 7, hit.frame - 1, hit.frame + 2, hit.frame + 8, false)));
    const guards = calmGuards(o, 3, !c.hit);
    o = o.map((f, i) => withArms(f, armPlan(f, bodyFrame(f), hit, i, o.length), guards[i]));
    out.clips[k] = {
      at: c.at,
      fps,
      hit,
      frames: o.map((f) => NAMES.flatMap((n) => f[n].map(round))),
    };
    process.stderr.write(`${k}: ${o.length} frames, peak ${w.peak - w.start}, reach ${w.reach.toFixed(2)} m\n`);
  }
  return out;
}

if (process.argv[2]) process.stdout.write(JSON.stringify(build(process.argv[2])));
