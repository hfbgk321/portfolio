/* A fighter and a long Thai bag under one lamp, drawn in text characters.
 *
 * Each frame:
 *  1. Simulate. The fighter plays his own filmed footage (fighter.json, sprite
 *     sheets), cut from the idle into each strike; without it, a drawn body
 *     plays traced motion (motion.json). The bag is a pendulum that
 *     strikes push and that bounces off the fighter's guard.
 *  2. Paint. A full-colour scene is painted with Canvas 2D at 2x3 samples
 *     per character cell (one paint pixel per sample).
 *  3. Glyph. Each cell's six ink samples (how much darker than the paper),
 *     quantised, index a lookup of the glyph whose own 2x3 ink is nearest,
 *     so edges get edge-shaped glyphs. Glyphs are stamped from an atlas,
 *     then tinted in one pass by the cells' ink colours (source-in).
 */
import {
  clipPose, blendPose, strikeWeight, placed, view, strikePoint, duration, hitTime, reachShift, stepWeight, POWER, DEMO,
  START_X, BAG, bagEnds, touches, backLimit, stepBag, hitBag, buildLut, lutIndex, ink, inkScale, hull, clampX, cellGrid,
} from "./lib.js";

// Real footage of the fighter when it is there (fighter.json + its sprite
// sheet, same joint format), else the traced motion with a drawn body.
const FIGHTER = await fetch("fighter.json").then((r) => (r.ok ? r.json() : null), () => null);
const MOTION = FIGHTER ?? (await (await fetch("motion.json")).json());
const SHEETS = FIGHTER && Object.fromEntries(await Promise.all(
  [...new Set(Object.values(FIGHTER.clips).map((c) => c.sprite.sheet))].map(async (u) => [u, await loadImage(u)])));
const clipOf = (name) => MOTION.clips[name] ?? MOTION.clips.kick; // the drawn fighter has no knee

function loadImage(url) {
  const img = new Image();
  img.src = url;
  return img.decode().then(() => img);
}

const canvas = document.getElementById("scene");
const out = canvas.getContext("2d");
const tally = document.querySelector(".tally");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const MONO = 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace';
const GLYPHS = Array.from({ length: 95 }, (_, k) => String.fromCharCode(32 + k));
const BG = [251, 250, 247]; // paper, matches --bg
const K = 1; // paint pixels per sample, each way: canvas antialiasing already averages edges
const LAMP = [0.5, 2.62];
const YAW = 0.35; // turn the fighter to show a little of his chest
const YC = Math.cos(YAW);

const COL = {
  skin: [178, 116, 74],
  skinHi: [222, 168, 124],
  hair: [18, 14, 12],
  shorts: [34, 30, 27],
  shortsHi: [74, 66, 54],
  gold: [196, 150, 46],
  glove: [206, 28, 34],
  gloveHi: [244, 110, 96],
  leather: [182, 74, 60],
  leatherHi: [222, 130, 108],
  strap: [26, 22, 20],
  steel: [120, 116, 110],
  beam: [150, 124, 100],
  mat: [243, 240, 234],
  matHi: [170, 164, 156],
};
const rgb = (c, a = 1, k = 1) => `rgba(${(c[0] * k) | 0},${(c[1] * k) | 0},${(c[2] * k) | 0},${a})`;

// ------------------------------------------------------------- the grid
let G = null;

function measureGlyphs(fontPx, cw, ch) {
  // Ink of each glyph in a 2x3 grid, measured 4x up for precision.
  // fontPx, cw and ch are in device pixels, like the atlas.
  const s = 4, w = cw * s, h = ch * s;
  const c = document.createElement("canvas");
  c.width = w * GLYPHS.length;
  c.height = h;
  const x = c.getContext("2d", { willReadFrequently: true });
  x.font = `600 ${fontPx * s}px ${MONO}`;
  x.textAlign = "center";
  x.textBaseline = "middle";
  x.fillStyle = "#fff";
  GLYPHS.forEach((g, i) => x.fillText(g, i * w + w / 2, h / 2));
  const px = x.getImageData(0, 0, c.width, h).data;
  return GLYPHS.map((_, i) => {
    const v = [0, 0, 0, 0, 0, 0];
    for (let yy = 0; yy < h; yy++) {
      const row = Math.min(2, Math.floor((yy / h) * 3));
      for (let xx = 0; xx < w; xx++) {
        const col = xx < w / 2 ? 0 : 1;
        v[row * 2 + col] += px[(yy * c.width + i * w + xx) * 4 + 3] / 255;
      }
    }
    const area = (w / 2) * (h / 3);
    return v.map((a) => a / area);
  });
}

function layout() {
  const W = innerWidth, H = innerHeight;
  const dpr = Math.min(devicePixelRatio || 1, 3); // phones report 3; a lower cap blurs the glyphs
  const narrow = W < 640;
  const short = H < 500; // a phone on its side
  // big monitors get bigger glyphs, not more of them: the same picture, and a grid that keeps 60 fps
  const fontPx = short ? 6 : Math.max(7, Math.round(7 * Math.min(W / 1600, H / 1000)));

  const m = document.createElement("canvas").getContext("2d");
  m.font = `600 ${fontPx}px ${MONO}`;
  const { cw, ch, cwD, chD, cols, rows } = cellGrid(W, H, dpr, Math.max(4, Math.round(m.measureText("M").width)), Math.round(fontPx * 1.3));

  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);

  // Glyph atlas, white on clear, one device-pixel cell per glyph.
  const atlas = document.createElement("canvas");
  atlas.width = cwD * GLYPHS.length;
  atlas.height = chD;
  const a = atlas.getContext("2d");
  a.font = `600 ${fontPx * dpr}px ${MONO}`;
  a.textAlign = "center";
  a.textBaseline = "middle";
  a.fillStyle = "#fff";
  GLYPHS.forEach((g, i) => a.fillText(g, i * cwD + cwD / 2, chD / 2));

  const paint = document.createElement("canvas");
  paint.width = cols * 2 * K;
  paint.height = rows * 3 * K;
  const color = document.createElement("canvas");
  color.width = cols;
  color.height = rows;

  // Camera: metres to CSS px. Leave room for the strike pad below the floor.
  const padRoom = short ? 84 : narrow ? 150 : 120;
  const floorY = H - Math.max(padRoom, H * 0.17);
  // Frame the fighter, not the beam: the chain and lamp run off the top edge.
  const scale = Math.min((floorY - (narrow ? 110 : 20)) / 2.4, W / (narrow ? 2.4 : 3.4));
  const cam = { scale, ox: W / 2 - 0.42 * scale, oy: floorY };

  G = {
    W, H, dpr, cw, ch, cols, rows, cwD, chD, atlas, cam,
    paint, pctx: paint.getContext("2d", { willReadFrequently: true }),
    color, cctx: color.getContext("2d"), colorData: new ImageData(cols, rows),
    lut: buildLut(measureGlyphs(fontPx * dpr, cwD, chD)),
    glyph: new Uint8Array(cols * rows),
  };
}

// --------------------------------------------------------------- state
const S = {
  x: START_X,
  hold: 0,
  move: null, // { name, t0, hitDone }
  queued: null,
  bag: { theta: 0, omega: 0, wobble: 0, wobbleV: 0 },
  dust: [],
  shake: 0,
  landed: 0,
  lastInput: -Infinity,
  drawn: null, // the footage clip and frame painted last, to spot a cut
  warp: null, // { t0, sx, sy }: the stretch a cut starts from
  idleFrom: 0, // when the idle loop last restarted, backdated to the idle frame the last strike ended on
  demoStep: 0,
  demoAt: 1600,
  acc: 0,
  last: 0,
};

function strike(name, now, byUser) {
  if (byUser) S.lastInput = now;
  if (!S.move) S.move = { name, t0: now, hitDone: false };
  else S.queued = name;
}

function land(name, now) {
  const clip = clipOf(name);
  const pt = strikePoint(placed(clipPose(MOTION, clip, hitTime(clip)), S.x + reachShift(MOTION, clip, S.x)), clip);
  if (!touches(pt, S.bag.theta)) return;
  const power = POWER[name];
  S.bag = hitBag(S.bag, pt, power);
  S.shake = reduceMotion ? 0 : power * 2.2;
  S.landed++;
  tally.innerHTML = `<b>${S.landed}</b> landed`;
  const at = view(pt, YAW);
  const n = reduceMotion ? 0 : Math.round(6 + power * 8);
  for (let i = 0; i < n; i++) {
    const a = (Math.random() - 0.5) * 2.2;
    const v = 0.5 + Math.random() * 1.4 * power;
    S.dust.push({ x: at[0] - 0.02, y: at[1], vx: -Math.cos(a) * v * 0.6, vy: Math.sin(a) * v + 0.3, t: now, life: 500 + Math.random() * 600 });
  }
}

function update(now, dt) {
  // Demo: when nobody has touched anything for a while, shadow-train.
  const demo = !reduceMotion && !FREEZE && now - S.lastInput > 5000;
  if (demo && !S.move && now >= S.demoAt) {
    const next = DEMO[S.demoStep++ % DEMO.length];
    if (next) strike(next, now, false);
    S.demoAt = now + (next ? duration(clipOf(next)) * 1000 + 150 : 900);
  }
  if (demo) S.x += (START_X - S.x) * Math.min(1, dt * 0.8); // drift back to range, no jump

  S.x = clampX(S.x + S.hold * 0.9 * dt);

  if (S.move) {
    const clip = clipOf(S.move.name);
    const t = (now - S.move.t0) / 1000;
    if (!S.move.hitDone && t >= hitTime(clip)) {
      S.move.hitDone = true;
      land(S.move.name, now);
    }
    if (t >= duration(clip)) {
      S.idleFrom = now - (((clip.sprite?.back ?? -0.5) + 0.5) / MOTION.clips.idle.fps) * 1000; // mid-frame, so rounding never shows the frame before
      S.move = S.queued ? { name: S.queued, t0: now, hitDone: false } : null;
      S.queued = null;
    }
  }

  // Fixed steps keep the swing the same at any frame rate.
  S.acc = Math.min(S.acc + dt, 0.1);
  const limit = backLimit(S.x);
  while (S.acc >= 1 / 240) {
    S.bag = stepBag(S.bag, 1 / 240, limit, reduceMotion ? 2.5 : 0.55);
    S.acc -= 1 / 240;
  }
  S.shake *= Math.pow(0.0005, dt);
  S.dust = S.dust.filter((d) => now - d.t < d.life);
}

// The idle bounce, with the current strike faded in over it.
function currentPose(now) {
  const idle = clipPose(MOTION, MOTION.clips.idle, reduceMotion ? 0 : (now - S.idleFrom) / 1000, true);
  if (!S.move) return placed(idle, S.x);
  const clip = clipOf(S.move.name);
  const t = (now - S.move.t0) / 1000;
  const pose = blendPose(idle, clipPose(MOTION, clip, t), strikeWeight(t, duration(clip)));
  return placed(pose, S.x + reachShift(MOTION, clip, S.x) * stepWeight(t, clip));
}

// ---------------------------------------------------------------- paint
// A capsule w0 wide at a and w1 wide at b: muscle tapers toward the joint.
function capsule(c, a, b, w0, w1) {
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1e-6;
  const nx = -dy / len, ny = dx / len, r0 = w0 / 2, r1 = w1 / 2;
  c.beginPath();
  c.moveTo(a[0] + nx * r0, a[1] + ny * r0);
  c.lineTo(b[0] + nx * r1, b[1] + ny * r1);
  c.lineTo(b[0] - nx * r1, b[1] - ny * r1);
  c.lineTo(a[0] - nx * r0, a[1] - ny * r0);
  c.closePath();
  // End caps wind the same way as the quad, or nonzero fill cuts holes where they overlap.
  c.moveTo(a[0] + r0, a[1]); c.arc(a[0], a[1], r0, 0, Math.PI * 2, true);
  c.moveTo(b[0] + r1, b[1]); c.arc(b[0], b[1], r1, 0, Math.PI * 2, true);
  c.fill("nonzero");
}

function limb(c, a, b, w0, w1, col, hi, k = 1, edge = true) {
  // A dark edge first, so a limb reads against the body behind it.
  if (edge) {
    c.fillStyle = "rgb(14,10,8)";
    capsule(c, a, b, w0 + 0.022, w1 + 0.022);
  }
  c.fillStyle = rgb(col, 1, k);
  capsule(c, a, b, w0, w1);
  // Lamp-side highlight: the lamp hangs up and in front of the fighter.
  const o = (w0 + w1) * 0.1;
  c.fillStyle = rgb(hi, 1, k);
  capsule(c, [a[0] + o, a[1] + o * 1.2], [b[0] + o, b[1] + o * 1.2], w0 * 0.34, w1 * 0.34);
}

function dot(c, p, r, col, k = 1) {
  c.fillStyle = rgb(col, 1, k);
  c.beginPath(); c.arc(p[0], p[1], r, 0, Math.PI * 2); c.fill();
}

function paintBag(c) {
  c.save();
  c.scale(YC, 1); // the bag hangs at z = 0, so the camera turn only narrows its x
  const [top, end] = bagEnds(S.bag.theta);
  const th = S.bag.theta;
  const n = [Math.cos(th), Math.sin(th)]; // across the bag, toward +x
  const r = BAG.radius * (1 + S.bag.wobble * 0.12);
  const wob = S.bag.wobble * 0.03;

  // Chain from the beam hook to a ring, then straps down to the bag's crown.
  const ring = [BAG.pivot[0] + (top[0] - BAG.pivot[0]) * 0.55, BAG.pivot[1] + (top[1] - BAG.pivot[1]) * 0.55];
  c.strokeStyle = rgb(COL.steel);
  c.lineWidth = 0.022;
  c.setLineDash([0.035, 0.02]);
  c.beginPath(); c.moveTo(BAG.pivot[0], BAG.pivot[1]); c.lineTo(ring[0], ring[1]); c.stroke();
  c.setLineDash([]);
  c.strokeStyle = rgb(COL.strap);
  c.lineWidth = 0.025;
  for (const s of [-1, 0, 1]) {
    c.beginPath(); c.moveTo(ring[0], ring[1]); c.lineTo(top[0] + n[0] * r * s * 0.9, top[1] + n[1] * r * s * 0.9); c.stroke();
  }

  // The body: a long leather cylinder, lit on the lamp side.
  const g = c.createLinearGradient(top[0] - n[0] * r, top[1] - n[1] * r, top[0] + n[0] * r, top[1] + n[1] * r);
  g.addColorStop(0, rgb(COL.leather, 1, 0.75));
  g.addColorStop(0.28, rgb(COL.leatherHi));
  g.addColorStop(0.55, rgb(COL.leather));
  g.addColorStop(1, rgb(COL.leather, 1, 0.35));
  c.fillStyle = g;
  c.beginPath();
  c.moveTo(top[0] - n[0] * r + wob, top[1] - n[1] * r);
  c.lineTo(end[0] - n[0] * r - wob, end[1] - n[1] * r);
  c.arc(end[0], end[1], r, th + Math.PI, th + Math.PI * 2, false);
  c.lineTo(top[0] + n[0] * r + wob, top[1] + n[1] * r);
  c.closePath();
  c.fill();

  // Crown cap, seams, and the scuffed band at kicking height.
  const bag = { top, end, n, r };
  bagBand(c, bag, 0.015, 0.05, COL.strap, 1);
  bagBand(c, bag, 0.33, 0.012, COL.strap, 0.8);
  bagBand(c, bag, 0.66, 0.012, COL.strap, 0.8);
  bagBand(c, bag, 0.58, 0.16, COL.leatherHi, 0.22);
  c.restore();
}

// A band around the bag at fraction f of the way down it.
function bagBand(c, { top, end, n, r }, f, w, col, a) {
  const p = [top[0] + (end[0] - top[0]) * f, top[1] + (end[1] - top[1]) * f];
  c.strokeStyle = rgb(col, a);
  c.lineWidth = w;
  c.beginPath(); c.moveTo(p[0] - n[0] * r, p[1] - n[1] * r); c.lineTo(p[0] + n[0] * r, p[1] + n[1] * r); c.stroke();
}

// What the fighter is made of. Limbs: [from, to, widths at from / a third
// down / to, colour], so muscle bulges near the top: delts and biceps,
// forearms, quads, calves. Drawn far to near.
const SEGMENTS = [
  ["lsh", "lel", [0.19, 0.175, 0.105], "skin"], ["lel", "lwr", [0.125, 0.135, 0.082], "skin"], ["lwr", "lfist", [0.09, 0.095, 0.095], "glove"],
  ["rsh", "rel", [0.19, 0.175, 0.105], "skin"], ["rel", "rwr", [0.125, 0.135, 0.082], "skin"], ["rwr", "rfist", [0.09, 0.095, 0.095], "glove"],
  ["lhip", "lknee", [0.21, 0.195, 0.12], "skin"], ["lknee", "lank", [0.115, 0.13, 0.064], "skin"], ["lank", "lball", [0.07, 0.062, 0.055], "skin"], ["lball", "ltoe", [0.05, 0.045, 0.04], "skin"],
  ["rhip", "rknee", [0.21, 0.195, 0.12], "skin"], ["rknee", "rank", [0.115, 0.13, 0.064], "skin"], ["rank", "rball", [0.07, 0.062, 0.055], "skin"], ["rball", "rtoe", [0.05, 0.045, 0.04], "skin"],
  ["neck", "head", [0.145, 0.135, 0.11], "skin"],
];
const HI = { skin: COL.skinHi, glove: COL.gloveHi, shorts: COL.shortsHi, gold: COL.gold };
// The torso as slices up the spine: [height as a fraction of hips to neck,
// half-width, half-depth, shift forward], in metres. Broad lats and a deep
// chest over a narrow waist; the last slice is the base of the neck, so the
// slope up to it reads as traps.
const TORSO = [
  [0, 0.165, 0.12, -0.015], [0.24, 0.145, 0.105, 0], [0.46, 0.19, 0.125, 0],
  [0.68, 0.215, 0.145, 0.03], [0.86, 0.225, 0.12, 0.005], [1, 0.085, 0.075, 0],
];
const SHORTS = [[-0.1, 0.165, 0.125, -0.015], [0.06, 0.15, 0.11, -0.005]];
const BAND = [[0.04, 0.152, 0.112, -0.005], [0.1, 0.148, 0.108, 0]];
const mid = (a, b, t = 0.5) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul3 = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit3 = (a) => mul3(a, 1 / (Math.hypot(...a) || 1));
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// Up the spine, across the body, and out of the chest, from the joints.
function torsoFrame(P) {
  const up = unit3(sub3(P.neck, P.hips));
  const across = add3(sub3(P.rsh, P.lsh), sub3(P.rhip, P.lhip));
  const side = unit3(sub3(across, mul3(up, dot3(across, up))));
  return { o: P.hips, up, side, fwd: cross3(up, side), T: Math.hypot(...sub3(P.neck, P.hips)) };
}

function slice(F, [h, w, d, f], n = 16) {
  const c = add3(F.o, add3(mul3(F.up, h * F.T), mul3(F.fwd, f)));
  return Array.from({ length: n }, (_, i) => {
    const a = (i / n) * 2 * Math.PI;
    return add3(c, add3(mul3(F.side, Math.cos(a) * w), mul3(F.fwd, Math.sin(a) * d)));
  });
}

function fillPath(c, pts) {
  c.beginPath();
  pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
  c.closePath();
}

// Neighbouring slices hulled pairwise: a smooth solid from any camera angle.
// All outlines first, then all fills, so only the outside edge stays dark.
function loft(c, rings, col, k) {
  const hulls = rings.slice(1).map((r, i) => hull([...rings[i], ...r]));
  c.strokeStyle = "rgb(14,10,8)";
  c.lineWidth = 0.025;
  c.lineJoin = "round";
  for (const h of hulls) { fillPath(c, h); c.stroke(); }
  c.fillStyle = rgb(col, 1, k);
  for (const h of hulls) { fillPath(c, h); c.fill(); }
}

// A limb in two tapered pieces, bulging a third of the way down.
function muscle(c, a, b, [w0, w1, w2], col, hi, k) {
  const m = mid(a, b, 0.33);
  c.fillStyle = "rgb(14,10,8)";
  capsule(c, a, m, w0 + 0.022, w1 + 0.022);
  capsule(c, m, b, w1 + 0.022, w2 + 0.022);
  c.fillStyle = rgb(col, 1, k);
  capsule(c, a, m, w0, w1);
  capsule(c, m, b, w1, w2);
  // Lamp-side highlight: the lamp hangs up and in front of the fighter.
  const o = w1 * 0.2;
  c.fillStyle = rgb(hi, 1, k);
  capsule(c, [a[0] + o, a[1] + o], [m[0] + o, m[1] + o], w0 * 0.32, w1 * 0.36);
  capsule(c, [m[0] + o, m[1] + o], [b[0] + o, b[1] + o], w1 * 0.36, w2 * 0.3);
}

function fighterParts(P) {
  const parts = SEGMENTS.map(([a, b, ws, col]) => ({ kind: "limb", a: P[a], b: P[b], ws, col, z: (P[a][2] + P[b][2]) / 2 }));
  const F = torsoFrame(P);
  // Thai shorts: wide legs flaring over each thigh, with a gold hem.
  for (const side of ["l", "r"]) {
    const hip = P[side + "hip"], knee = P[side + "knee"], z = (hip[2] + knee[2]) / 2 + 0.02;
    parts.push({ kind: "limb", a: hip, b: mid(hip, knee, 0.42), ws: [0.22, 0.23, 0.245], col: "gold", z });
    parts.push({ kind: "limb", a: hip, b: mid(hip, knee, 0.37), ws: [0.2, 0.21, 0.225], col: "shorts", z: z + 0.001 });
  }
  parts.push({ kind: "torso", F, z: P.chest[2] });
  parts.push({ kind: "head", F, c: mid(P.head, P.crown, 0.3), z: P.head[2] + 0.02 });
  for (const side of ["l", "r"]) {
    parts.push({ kind: "fist", c: P[side + "fist"], z: P[side + "fist"][2] + 0.01 });
    // Capped delts, rounding the shoulder into the arm.
    parts.push({ kind: "delt", c: mid(P[side + "sh"], P[side + "el"], 0.08), z: P[side + "sh"][2] + 0.004 });
  }
  return parts.sort((a, b) => a.z - b.z);
}

function drawPart(c, part, k) {
  if (part.kind === "limb") return muscle(c, part.a, part.b, part.ws, COL[part.col], HI[part.col], k);
  if (part.kind === "fist") {
    dot(c, part.c, 0.105, [14, 10, 8], k);
    dot(c, part.c, 0.092, COL.glove, k);
    return dot(c, [part.c[0] + 0.026, part.c[1] + 0.03], 0.04, COL.gloveHi, k);
  }
  if (part.kind === "delt") {
    dot(c, part.c, 0.112, [14, 10, 8], k);
    dot(c, part.c, 0.1, COL.skin, k);
    return dot(c, [part.c[0] + 0.03, part.c[1] + 0.03], 0.045, COL.skinHi, k);
  }
  const F = part.F;
  if (part.kind === "head") {
    const jaw = add3(add3(part.c, mul3(F.fwd, 0.035)), mul3(F.up, -0.05));
    dot(c, part.c, 0.1, [14, 10, 8], k);
    dot(c, jaw, 0.078, [14, 10, 8], k);
    dot(c, part.c, 0.088, COL.skin, k);
    dot(c, jaw, 0.066, COL.skin, k);
    dot(c, [part.c[0] + 0.026, part.c[1] + 0.02], 0.04, COL.skinHi, k * 0.95);
    // Short dark hair over the top and back of the head.
    const back = add3(part.c, add3(mul3(F.fwd, -0.012), mul3(F.up, 0.016)));
    c.fillStyle = rgb(COL.hair, 1, k);
    dot(c, back, 0.09, COL.hair, k);
    dot(c, add3(part.c, mul3(F.fwd, 0.02)), 0.07, COL.skin, k);
    return;
  }
  // Torso: lofted slices, lit on the lamp side, then the pec and ab lines on
  // the front, then the shorts' seat and waistband.
  const rings = TORSO.map((s) => slice(F, s));
  loft(c, rings, COL.skin, k);
  const lit = TORSO.slice(1, 5).map(([h, w, d, f]) => slice(F, [h, w * 0.5, d * 0.5, f + d * 0.45]).map((p) => [p[0] + 0.03, p[1] + 0.02, p[2]]));
  c.fillStyle = rgb(COL.skinHi, 1, k);
  for (let i = 1; i < lit.length; i++) { fillPath(c, hull([...lit[i - 1], ...lit[i]])); c.fill(); }
  c.strokeStyle = rgb(COL.skin, 1, k * 0.62);
  c.lineWidth = 0.016;
  c.lineCap = "round";
  const front = (h, w, d, f, a0, a1) => slice(F, [h, w, d, f], 32).slice(a0, a1);
  for (const pec of [front(0.6, 0.17, 0.15, 0.03, 4, 15), [add3(slice(F, [0.12, 0, 0, 0.11], 1)[0], [0, 0, 0]), slice(F, [0.58, 0, 0, 0.17], 1)[0]]]) {
    c.beginPath(); pec.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.stroke();
  }
  loft(c, SHORTS.map((s) => slice(F, s)), COL.shorts, k);
  loft(c, BAND.map((s) => slice(F, s)), COL.gold, k);
}

function paintFighter(c, pose) {
  const P = {};
  for (const n in pose) P[n] = view(pose[n], YAW);
  const zs = Object.values(P).map((p) => p[2]);
  const z0 = Math.min(...zs), z1 = Math.max(...zs);
  // Nearer parts are brighter: closer to the eye and to the lamp.
  for (const part of fighterParts(P)) drawPart(c, part, 0.78 + (0.22 * (part.z - z0)) / (z1 - z0 || 1));
}

// Frame k of a clip from its sprite sheet, feet on the floor, mirrored to face
// the bag, with the hips of the clip's frame `ref` at world x.
function sprite(c, clip, k, ref, x, alpha, wx = 1, wy = 1) {
  const { cell: [cw, ch], cols, mpp, dir, floor } = FIGHTER.sprite;
  const { sheet, cells, hip } = clip.sprite, i = cells[k];
  c.save();
  c.globalAlpha = alpha;
  c.translate(x * YC, 0); // stretch about his hips on the floor (y = 0)
  c.scale(wx, wy);
  c.translate(-x * YC, 0);
  c.translate((x - hip[ref] * mpp * dir) * YC, floor * mpp);
  c.scale(mpp * dir * YC, -mpp);
  c.drawImage(SHEETS[sheet], (i % cols) * cw, Math.floor(i / cols) * ch, cw, ch, 0, 0, cw, ch);
  c.restore();
}

// The idle played forward and back, and the strike cut in like video: a dissolve
// draws two bodies at once, which reads as one mangled body in text.
function paintFootage(c, now) {
  if (FREEZE) return sprite(c, FREEZE.clip, FREEZE.k, FREEZE.k, S.x, 1);
  const idle = MOTION.clips.idle, last = idle.sprite.cells.length - 1;
  const ti = reduceMotion ? 0 : (now - S.idleFrom) / 1000;
  const p = Math.floor(ti * idle.fps) % (2 * last);
  const ki = p <= last ? p : 2 * last - p; // forward, then back
  // each idle frame's own hips sit at x: he bounces on the spot, and the strike,
  // which starts from its first frame's hips, leaves from the same place
  const clip = S.move ? clipOf(S.move.name) : idle;
  const k = S.move ? strikeFrame(clip, (now - S.move.t0) / 1000) : ki;
  // Moves come from different shots: at a cut, draw the new frame stretched to the old
  // frame's size, then let it relax, so the size change slides instead of jumping.
  if (S.drawn && S.drawn.clip !== clip && !reduceMotion) {
    const [w0, h0] = bodySize(S.drawn.clip, S.drawn.k), [w1, h1] = bodySize(clip, k);
    S.warp = { t0: now, sx: clampRatio(w0 / w1), sy: clampRatio(h0 / h1) };
  }
  S.drawn = { clip, k };
  const e = S.warp ? (1 - Math.min(1, (now - S.warp.t0) / WARP_MS)) ** 2 : 0;
  sprite(c, clip, k, k, S.move ? footX(now) : S.x, 1, S.warp ? 1 + (S.warp.sx - 1) * e : 1, S.warp ? 1 + (S.warp.sy - 1) * e : 1);
}

const WARP_MS = 160;
const clampRatio = (r) => Math.min(1.25, Math.max(0.8, r));
// How wide (head, fists, ankles) and tall (crown) he is in a frame, in metres.
function bodySize(clip, k) {
  const f = clip.frames[k];
  let lo = Infinity, hi = -Infinity;
  for (const j of [3, 7, 11, 15, 20]) { lo = Math.min(lo, f[j * 3]); hi = Math.max(hi, f[j * 3]); }
  return [Math.max(0.05, hi - lo), Math.max(0.05, f[4 * 3 + 1])];
}

// For checking frames by eye: ?frame=jab:3 holds that frame of that move, demo off.
const FREEZE = (([name, k] = []) => (SHEETS && MOTION.clips[name]?.sprite?.cells[+k] !== undefined ? { clip: MOTION.clips[name], k: +k } : null))(
  new URLSearchParams(location.search).get("frame")?.split(":"));
const strikeFrame = (clip, t) => Math.min(clip.sprite.cells.length - 1, Math.floor(t * clip.fps));

// Where the footage fighter's hips are drawn. The footage's own step in counts in
// full up to impact, then eases back to x, so the move ends where the idle stands
// (on the idle frame it resumes from).
function footX(now) {
  if (!S.move) return S.x;
  const clip = clipOf(S.move.name), t = (now - S.move.t0) / 1000, k = strikeFrame(clip, t);
  const { hip } = clip.sprite, { mpp, dir } = FIGHTER.sprite, sw = stepWeight(t, clip);
  const travel = (hip[k] - hip[0]) * mpp * dir * (t < hitTime(clip) ? 1 : sw);
  return S.x + reachShift(MOTION, clip, S.x) * sw + travel;
}

function paint(now, j) {
  const c = G.pctx, cam = G.cam;
  const sx = (2 * K) / G.cw, sy = (3 * K) / G.ch;
  const shake = S.shake ? [(Math.random() - 0.5) * S.shake, (Math.random() - 0.5) * S.shake] : [0, 0];

  c.setTransform(1, 0, 0, 1, 0, 0);
  c.globalCompositeOperation = "source-over";
  c.fillStyle = rgb(BG);
  c.fillRect(0, 0, G.paint.width, G.paint.height);
  // World (metres, y up) to paint pixels; cells are not square, so x and y differ.
  c.setTransform(cam.scale * sx, 0, 0, -cam.scale * sy, (cam.ox + shake[0]) * sx, (cam.oy + shake[1]) * sy);

  const mat = c.createLinearGradient(0, 0, 0, -0.6);
  mat.addColorStop(0, rgb(COL.matHi));
  mat.addColorStop(0.1, rgb(COL.mat));
  mat.addColorStop(1, rgb(BG));
  c.fillStyle = mat;
  c.fillRect(-3, -0.6, 7, 0.6);
  c.fillStyle = rgb(COL.beam);
  c.fillRect(-1.4, 3.02, 3.8, 0.12);
  c.fillStyle = rgb(COL.beam, 1, 1.5);
  c.fillRect(-1.4, 3.02, 3.8, 0.025);
  c.strokeStyle = rgb(COL.strap);
  c.lineWidth = 0.012;
  c.beginPath(); c.moveTo(LAMP[0], 3.02); c.lineTo(LAMP[0], LAMP[1] + 0.12); c.stroke();
  c.fillStyle = rgb([40, 44, 42]);
  c.beginPath();
  c.moveTo(LAMP[0] - 0.04, LAMP[1] + 0.13);
  c.lineTo(LAMP[0] + 0.04, LAMP[1] + 0.13);
  c.lineTo(LAMP[0] + 0.17, LAMP[1] - 0.02);
  c.lineTo(LAMP[0] - 0.17, LAMP[1] - 0.02);
  c.closePath();
  c.fill();

  const [, bagEnd] = bagEnds(S.bag.theta);
  c.fillStyle = "rgba(40,30,20,0.3)";
  c.beginPath(); c.ellipse(SHEETS ? footX(now) * YC : view(j.hips, YAW)[0], -0.04, 0.5, 0.05, 0, 0, Math.PI * 2); c.fill();
  c.beginPath(); c.ellipse((bagEnd[0] + (bagEnd[0] - LAMP[0]) * 0.25) * YC, -0.04, 0.22, 0.04, 0, 0, Math.PI * 2); c.fill();

  paintBag(c);
  if (SHEETS) paintFootage(c, now);
  else paintFighter(c, j);

  // Dust knocked off the leather.
  for (const d of S.dust) {
    const t = (now - d.t) / 1000;
    const a = 1 - (now - d.t) / d.life;
    c.fillStyle = `rgba(120,96,70,${a * 0.9})`;
    c.fillRect(d.x + d.vx * t, d.y + d.vy * t - 1.2 * t * t, 0.03, 0.03);
  }

  // Motes drifting in the lamp's cone: each a pure function of time.
  if (!reduceMotion) {
    for (let i = 0; i < 26; i++) {
      const h = Math.sin(i * 91.7) * 0.5 + 0.5, h2 = Math.sin(i * 37.3) * 0.5 + 0.5;
      const y = 2.5 - ((now / 1000) * (0.03 + h2 * 0.04) + h * 2.4) % 2.4;
      const spread = (2.6 - y) * 0.45;
      const x = LAMP[0] + (h2 - 0.5) * 2 * spread + Math.sin(now / 1700 + i) * 0.05;
      c.fillStyle = `rgba(110,96,80,${0.25 + 0.2 * Math.sin(now / 900 + i * 2)})`;
      c.fillRect(x, y, 0.018, 0.018);
    }
  }

  // Everything fades into the paper away from a pool around the lamp.
  const fall = c.createRadialGradient(LAMP[0] + 0.1, 1.45, 0.2, LAMP[0] + 0.1, 1.45, 2.4);
  fall.addColorStop(0, rgb(BG, 0));
  fall.addColorStop(0.7, rgb(BG, 0));
  fall.addColorStop(1, rgb(BG, 1));
  c.fillStyle = fall;
  c.fillRect(-4, -1, 9, 5);
}

// ---------------------------------------------------------------- glyph
const bgL = (0.2126 * BG[0] + 0.7152 * BG[1] + 0.0722 * BG[2]) / 255;
const samples = new Float32Array(6);
const INK = Float32Array.from({ length: 1025 }, (_, i) => ink(i / 1024, bgL)); // pow is the hot spot otherwise

function toGlyphs() {
  const { cols, rows, glyph, colorData, lut } = G;
  const pw = G.paint.width;
  const px = G.pctx.getImageData(0, 0, pw, G.paint.height).data;
  const cd = colorData.data;
  const inv = 1 / (K * K);

  for (let cy = 0; cy < rows; cy++) {
    for (let cx = 0; cx < cols; cx++) {
      let R = 0, Gr = 0, B = 0, wsum = 0, mean = 0;
      for (let s = 0; s < 6; s++) {
        const x0 = (cx * 2 + (s & 1)) * K, y0 = (cy * 3 + (s >> 1)) * K;
        let r = 0, g = 0, b = 0;
        for (let yy = 0; yy < K; yy++) {
          let o = ((y0 + yy) * pw + x0) * 4;
          for (let xx = 0; xx < K; xx++, o += 4) { r += px[o]; g += px[o + 1]; b += px[o + 2]; }
        }
        const l = ((0.2126 * r + 0.7152 * g + 0.0722 * b) * inv) / 255;
        const v = INK[(l * 1024 + 0.5) | 0];
        // Colour comes from the inked samples only, not the paper around them.
        R += r * v; Gr += g * v; B += b * v; wsum += v;
        samples[s] = v;
        mean += v;
      }
      mean /= 6;
      // Sharpen within the cell, so edges choose edge-shaped glyphs.
      for (let s = 0; s < 6; s++) samples[s] = Math.min(1, Math.max(0, mean + (samples[s] - mean) * 1.6));
      const i = cy * cols + cx;
      glyph[i] = mean < 0.04 ? 0 : lut[lutIndex(samples)];

      // Colour: the ink's own hue, darkened if too pale; density carries the shade.
      const n = (wsum || 1) * K * K;
      R /= n; Gr /= n; B /= n;
      const L = (0.2126 * R + 0.7152 * Gr + 0.0722 * B) / 255;
      const k = inkScale(L);
      const o = i * 4;
      cd[o] = Math.min(255, R * k);
      cd[o + 1] = Math.min(255, Gr * k);
      cd[o + 2] = Math.min(255, B * k);
      cd[o + 3] = 255;
    }
  }
  G.cctx.putImageData(colorData, 0, 0);
}

function draw() {
  const { cols, rows, glyph, cwD, chD, atlas } = G;
  out.setTransform(1, 0, 0, 1, 0, 0);
  out.globalCompositeOperation = "source-over";
  out.clearRect(0, 0, canvas.width, canvas.height);
  for (let cy = 0; cy < rows; cy++) {
    for (let cx = 0; cx < cols; cx++) {
      const g = glyph[cy * cols + cx];
      if (g) out.drawImage(atlas, g * cwD, 0, cwD, chD, cx * cwD, cy * chD, cwD, chD);
    }
  }
  out.globalCompositeOperation = "source-in";
  out.imageSmoothingEnabled = false;
  out.drawImage(G.color, 0, 0, cols * cwD, rows * chD);
  out.globalCompositeOperation = "destination-over";
  out.fillStyle = rgb(BG);
  out.fillRect(0, 0, canvas.width, canvas.height);
  out.globalCompositeOperation = "source-over";
}

// ---------------------------------------------------------------- loop
function frame(now) {
  const dt = Math.min(0.05, (now - (S.last || now)) / 1000);
  S.last = now;
  update(now, dt);
  paint(now, currentPose(now));
  toGlyphs();
  draw();
  requestAnimationFrame(frame);
}

// --------------------------------------------------------------- input
const KEYS = { j: "jab", k: "cross", l: "kick", u: "teep", i: "knee" };
const HOLD = { a: -1, arrowleft: -1, d: 1, arrowright: 1 };
const buttons = [...document.querySelectorAll(".pad button")];
const press = (sel, on) => buttons.forEach((b) => b.matches(sel) && b.classList.toggle("on", on));

addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key.toLowerCase();
  if (KEYS[key] && !e.repeat) {
    strike(KEYS[key], performance.now(), true);
    press(`[data-move="${KEYS[key]}"]`, true);
  } else if (HOLD[key]) {
    S.hold = HOLD[key];
    S.lastInput = performance.now();
    press(`[data-hold="${HOLD[key]}"]`, true);
    e.preventDefault();
  }
});
// Switching apps mid-step never delivers the keyup.
addEventListener("blur", () => {
  S.hold = 0;
  buttons.forEach((b) => b.classList.remove("on"));
});
addEventListener("keyup", (e) => {
  const key = e.key.toLowerCase();
  if (KEYS[key]) press(`[data-move="${KEYS[key]}"]`, false);
  if (HOLD[key] && S.hold === HOLD[key]) S.hold = 0;
  if (HOLD[key]) press(`[data-hold="${HOLD[key]}"]`, false);
});

for (const b of buttons) {
  if (b.dataset.move) {
    b.addEventListener("pointerdown", (e) => { e.preventDefault(); b.classList.add("on"); strike(b.dataset.move, performance.now(), true); });
    b.addEventListener("pointerup", () => b.classList.remove("on"));
    b.addEventListener("pointercancel", () => b.classList.remove("on"));
    b.addEventListener("click", (e) => { if (e.detail === 0) strike(b.dataset.move, performance.now(), true); }); // keyboard
  } else {
    const dir = Number(b.dataset.hold);
    const stop = () => { b.classList.remove("on"); if (S.hold === dir) S.hold = 0; };
    b.addEventListener("pointerdown", (e) => { e.preventDefault(); b.classList.add("on"); S.hold = dir; S.lastInput = performance.now(); b.setPointerCapture(e.pointerId); });
    b.addEventListener("click", (e) => { if (e.detail === 0) { S.x = clampX(S.x + dir * 0.25); S.lastInput = performance.now(); } }); // keyboard
    b.addEventListener("pointerup", stop);
    b.addEventListener("pointercancel", stop);
    b.addEventListener("contextmenu", (e) => e.preventDefault());
  }
}

// Tapping the scene throws the next strike of a jab, cross, kick combo.
const COMBO = ["jab", "cross", "kick"];
let comboAt = 0;
canvas.addEventListener("pointerdown", (e) => { if (e.button === 0) strike(COMBO[comboAt++ % COMBO.length], performance.now(), true); });

let resizeTimer = 0;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(layout, 120);
});

layout();
requestAnimationFrame(frame);
