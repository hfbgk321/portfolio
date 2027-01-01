// Pure logic for the bag scene: playing the motion-capture clips, the bag's
// swing, and the glyph lookup. World units are metres, y up, floor at y = 0.
// The fighter faces +x (orthodox, so the lead side is the left); the camera
// looks from his right (+z), turned a little so his chest shows.

// ----------------------------------------------------------------- clips
// motion.json (tools/extract-motion.mjs) holds, per clip, frames of joint
// positions: a flat [x, y, z, x, y, z, ...] in the order of motion.joints.
export const POWER = { jab: 0.55, cross: 0.9, kick: 1.7, teep: 2.05, knee: 1.85 };

export const duration = (clip) => (clip.frames.length - 1) / clip.fps;
export const hitTime = (clip) => clip.hit.frame / clip.fps;

// Joint positions t seconds into a clip, between frames; loop wraps for the idle.
export function clipPose(motion, clip, t, loop = false) {
  const n = clip.frames.length;
  let f = t * clip.fps;
  f = loop ? ((f % (n - 1)) + (n - 1)) % (n - 1) : Math.min(n - 1, Math.max(0, f));
  const i = Math.min(n - 2, Math.floor(f)), u = f - i;
  const a = clip.frames[i], b = clip.frames[i + 1];
  const pose = {};
  motion.joints.forEach((name, k) => {
    const o = k * 3;
    pose[name] = [a[o] * (1 - u) + b[o] * u, a[o + 1] * (1 - u) + b[o + 1] * u, a[o + 2] * (1 - u) + b[o + 2] * u];
  });
  return pose;
}

// a at w = 0, b at w = 1, exactly.
export function blendPose(a, b, w) {
  const o = {};
  for (const k in a) o[k] = [0, 1, 2].map((i) => a[k][i] * (1 - w) + b[k][i] * w);
  return o;
}

// How much of a strike shows over the idle: eased in and out so clips join.
export function strikeWeight(t, dur, fadeIn = 0.1, fadeOut = 0.16) {
  return Math.max(0, Math.min(1, t / fadeIn, (dur - t) / fadeOut));
}

// Move a pose to the fighter's spot on the floor.
export function placed(pose, x) {
  const o = {};
  for (const k in pose) o[k] = [pose[k][0] + x, pose[k][1], pose[k][2]];
  return o;
}

// The camera: turn the world by `yaw` about the vertical, keep depth for drawing order.
export function view(p, yaw) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [p[0] * c - p[2] * s, p[1], p[0] * s + p[2] * c];
}

// The point a strike lands with: the shin for the roundhouse, else the clip's joint.
export function strikePoint(pose, clip) {
  if (clip.hit.joint !== "rank") return pose[clip.hit.joint];
  const k = pose.rknee, a = pose.rank;
  return k.map((v, i) => v + (a[i] - v) * 0.62);
}

const down = (a) => [Math.sin(a), -Math.cos(a)];

// ------------------------------------------------------------------- bag
// A long Thai bag on a chain, swinging as a rigid pendulum about the pivot.
export const BAG = { pivot: [0.88, 2.95], chain: 0.35, length: 2.0, radius: 0.17 }; // a long banana bag, to the knees
const REACH = BAG.chain + BAG.length * 0.5; // pivot to the bag's middle
export const START_X = 0; // where the fighter starts and the demo drifts back to

// Near face of the bag at height y when swung to theta.
export function bagFaceX(y, theta = 0) {
  const [top, end] = bagEnds(theta);
  return top[0] + ((end[0] - top[0]) * (top[1] - y)) / (top[1] - end[1]) - BAG.radius;
}

// How far to slide a strike thrown from x so it lands just into the bag's
// face: short pad-range punches step in (at most STEP_MAX, so from far back
// they miss), and a long teep up close holds back instead of going through.
const SINK = 0.075;
export const STEP_MAX = 0.42;
export function reachShift(motion, clip, x, theta = 0) {
  const hit = strikePoint(placed(clipPose(motion, clip, hitTime(clip)), x), clip);
  return Math.min(STEP_MAX, bagFaceX(hit[1], theta) + SINK - hit[0]);
}

// The step rides the strike: none at the start, all of it at impact, none by
// the end, eased, so the feet travel with the punch instead of sliding.
export function stepWeight(t, clip) {
  const hit = hitTime(clip), dur = duration(clip);
  const u = Math.max(0, Math.min(1, t < hit ? t / hit : (dur - t) / (dur - hit)));
  return u * u * (3 - 2 * u);
}

// How far the fighter can step: into knee/clinch range by the bag, and a long step back out of range.
export const clampX = (x) => Math.min(START_X + 0.34, Math.max(START_X - 1.1, x));

export function bagEnds(theta) {
  const d = down(theta);
  const p = BAG.pivot;
  const top = [p[0] + d[0] * BAG.chain, p[1] + d[1] * BAG.chain];
  const end = BAG.chain + BAG.length;
  return [top, [p[0] + d[0] * end, p[1] + d[1] * end]];
}

// A strike lands if it reaches the bag's near face (or goes into it), level
// with the bag and not wide of it. pt is [x, y, z]; the bag hangs at z = 0.
export function touches(pt, theta) {
  const [top, end] = bagEnds(theta);
  if (pt[1] > top[1] || pt[1] < end[1] - BAG.radius || Math.abs(pt[2]) > BAG.radius + 0.3) return false;
  return pt[0] >= bagFaceX(pt[1], theta) - 0.07;
}

// The furthest back the bag can swing before it meets a fighter at x:
// it bounces off their guard at chest height.
export function backLimit(x) {
  const drop = BAG.pivot[1] - 1.3;
  return Math.atan((x + 0.42 + BAG.radius - BAG.pivot[0]) / drop);
}

// One step of the swing: gravity, air and leather damping, the wobble of
// the leather after a hit, and the bounce off the fighter.
export function stepBag(s, dt, minTheta = -Infinity, damping = 0.55) {
  let omega = s.omega + (-(9.81 / REACH) * Math.sin(s.theta) - damping * s.omega) * dt;
  let theta = s.theta + omega * dt;
  if (theta < minTheta) {
    theta = minTheta;
    omega = Math.abs(omega) * 0.3;
  }
  const wobbleV = s.wobbleV + (-260 * s.wobble - 9 * s.wobbleV) * dt;
  return { theta, omega, wobble: s.wobble + wobbleV * dt, wobbleV };
}

// Predict the bag's state `seconds` from now at the same 240 Hz step scene.js uses.
export function predictBag(s, seconds, minTheta = -Infinity, damping = 0.55) {
  let out = s;
  const steps = Math.max(0, Math.round(seconds * 240));
  for (let i = 0; i < steps; i++) out = stepBag(out, 1 / 240, minTheta, damping);
  return out;
}

// True when a strike with hip-relative impact offset `hitPt` thrown from `x`
// will land on the bag at `hitT` (and 20 ms later, for 60 fps frame jitter)
// without jamming past the bag's far side.
export function canLand(bag, x, hitPt, hitT, minTheta = -Infinity) {
  const b1 = predictBag(bag, hitT, minTheta);
  const b2 = predictBag(b1, 0.02, minTheta);
  const pt = [x + hitPt[0], hitPt[1], hitPt[2]];
  return touches(pt, b1.theta) && touches(pt, b2.theta) && pt[0] <= bagFaceX(hitPt[1], b1.theta) + 0.2;
}

// Where the demo fighter should walk to land `hitPt` flush on the bag at `hitT`.
export function demoTargetX(bag, hitPt, hitT, minTheta = -Infinity) {
  const { theta } = predictBag(bag, hitT, minTheta);
  return clampX(bagFaceX(hitPt[1], theta) + 0.06 - hitPt[0]);
}

// A strike at pt pushes the bag away from the fighter, harder the lower it
// lands (more lever about the pivot), and sets the leather shaking.
export function hitBag(s, pt, power) {
  const h = Math.hypot(pt[0] - BAG.pivot[0], pt[1] - BAG.pivot[1]);
  const lever = Math.min(1.5, Math.max(0.3, h / REACH));
  return { ...s, omega: s.omega + power * 0.42 * lever, wobbleV: s.wobbleV + power * 3 };
}

// ------------------------------------------------------------- glyph lookup
// Each glyph's ink in a 2x3 grid (left/right by top/middle/bottom) decides
// which glyph stands in for a cell. Six samples quantised to 4 levels make
// 4096 cases (2 bits a sample), so the nearest glyph for every case is
// found once, up front.
// White paper: a sample's ink is how much darker than the paper it is. The
// power above 1 keeps mid tones light, so skin does not turn into solid blocks.
export const ink = (l, paperL) => Math.max(0, (paperL - l) / paperL) ** 1.3;

// Scale a colour down until its luminance is at most maxL, so pale ink reads.
export const inkScale = (L, maxL = 0.5) => Math.min(1, maxL / Math.max(L, 1e-3));

// Convex hull of points by their x and y (monotone chain), anticlockwise.
// Extra coordinates, like depth, ride along untouched.
const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
export function hull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const lower = [], upper = [];
  for (const q of p) {
    while (lower.length > 1 && turn(lower.at(-2), lower.at(-1), q) <= 0) lower.pop();
    lower.push(q);
  }
  for (const q of p.reverse()) {
    while (upper.length > 1 && turn(upper.at(-2), upper.at(-1), q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

export function lutIndex(s) {
  let i = 0;
  for (let k = 0; k < 6; k++) i |= Math.min(3, Math.round(s[k] * 3)) << (2 * k);
  return i;
}

export function buildLut(glyphInk) {
  const max = Math.max(...glyphInk.flat()) || 1;
  const g = glyphInk.map((v) => v.map((x) => x / max));
  const lut = new Uint8Array(4096);
  for (let i = 0; i < lut.length; i++) {
    let best = 0, bestD = Infinity;
    for (let gi = 0; gi < g.length; gi++) {
      let d = 0;
      for (let k = 0; k < 6; k++) {
        const e = ((i >> (2 * k)) & 3) / 3 - g[gi][k];
        d += e * e;
      }
      if (d < bestD) { bestD = d; best = gi; }
    }
    lut[i] = best;
  }
  return lut;
}

// Character cells in whole device pixels, so the glyph grid fills the
// canvas exactly at any zoom (125%, 150%...), then the CSS size back from that.
export function cellGrid(W, H, dpr, cw, ch) {
  const cwD = Math.max(1, Math.round(cw * dpr)), chD = Math.max(1, Math.round(ch * dpr));
  return { cwD, chD, cw: cwD / dpr, ch: chD / dpr, cols: Math.ceil((W * dpr) / cwD), rows: Math.ceil((H * dpr) / chD) };
}

// ------------------------------------------------------------------- demo
// What the fighter throws when nobody is playing. null is a breath.
export const DEMO = ["jab", "cross", "kick", null, "teep", null, "jab", "jab", "cross", "knee", null, "jab", "kick", null];
