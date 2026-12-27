import { test } from "node:test";
import assert from "node:assert/strict";
import { NAMES, isOtherStance, mirror, removeDrift, strikeWindow, forwardPeak, ik, blendArms, calmGuards, raiseLeg, loopCrossfade, seam, withArms } from "./extract-motion.mjs";


// A frame with every joint at the origin, then the given joints placed.
function frame(placed = {}) {
  return Object.fromEntries(NAMES.map((n) => [n, placed[n] ?? [0, 1, 0]]));
}

function stance(handsX) {
  return frame({ chest: [0, 1.3, 0], lfist: [handsX, 1.4, 0], rfist: [handsX, 1.4, 0], lank: [0.25, 0.1, 0], rank: [-0.25, 0.1, 0] });
}

test("a clip whose hands point back along the stance line is the other stance", () => {
  // given
  const orthodox = stance(0.4), southpaw = stance(-0.4);
  // when
  const flags = [isOtherStance(orthodox), isOtherStance(southpaw)];
  // then
  assert.deepEqual(flags, [false, true]);
});

test("mirroring swaps left and right and flips side to side", () => {
  // given
  const f = frame({ lfist: [0.4, 1.4, 0.2], rfist: [0.1, 1.3, -0.1], hips: [0, 0.9, 0.05] });
  // when
  const [m] = mirror([f]);
  // then
  assert.deepEqual(m.lfist, [0.1, 1.3, 0.1]);
  assert.deepEqual(m.rfist, [0.4, 1.4, -0.2]);
  assert.deepEqual(m.hips, [0, 0.9, -0.05]);
});

test("drift is taken out so a clip ends where it started", () => {
  // given: the hips step 0.5 m forward and 0.2 m across over the clip
  const frames = [0, 1, 2].map((i) => frame({ hips: [0.25 * i, 0.9, 0.1 * i], lfist: [0.25 * i + 0.4, 1.4, 0] }));
  // when
  const out = removeDrift(frames);
  // then
  assert.deepEqual(out[0].hips, [0, 0.9, 0]);
  assert.deepEqual(out[2].hips, [0, 0.9, 0]);
  assert.deepEqual(out[1].lfist, [0.4, 1.4, -0.1]);
});

test("the strike window brackets the moment the fist is furthest out", () => {
  // given: a jab out and back over 12 frames, rest before and after
  const xs = [0, 0, 0, 0, 0.1, 0.3, 0.5, 0.3, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const frames = xs.map((x) => frame({ lfist: [x, 1.4, 0] }));
  // when
  const w = strikeWindow(frames, "lfist", forwardPeak(frames, "lfist"));
  // then
  assert.equal(w.peak, 6);
  assert.ok(w.start <= 3 && w.end >= 9 && w.end <= 15);
  assert.equal(w.reach, 0.5);
});

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

function standing(dx = 0) {
  // A fighter facing +x: his right side toward +z, hands anywhere.
  const f = Object.fromEntries(NAMES.map((n) => [n, [dx, 1, 0]]));
  Object.assign(f, {
    hips: [dx, 1, 0], neck: [dx, 1.5, 0], lsh: [dx, 1.45, -0.2], rsh: [dx, 1.45, 0.2], lhip: [dx, 1, -0.1], rhip: [dx, 1, 0.1],
    lel: [dx, 1.15, -0.25], lwr: [dx, 0.9, -0.25], lfist: [dx, 0.84, -0.25], rel: [dx, 1.15, 0.25], rwr: [dx, 0.9, 0.25], rfist: [dx, 0.84, 0.25],
  });
  return f;
}

test("the arm solver keeps both bones and bends the elbow toward the pole", () => {
  // given
  const shoulder = [0, 1.4, 0], target = [0.4, 1.4, 0], down = [0, -1, 0];
  // when
  const [elbow, end] = ik(shoulder, target, 0.32, 0.3, down);
  // then
  assert.ok(Math.abs(dist(shoulder, elbow) - 0.32) < 1e-9 && Math.abs(dist(elbow, end) - 0.3) < 1e-9);
  assert.ok(dist(end, target) < 1e-9);
  assert.ok(elbow[1] < 1.4, "elbow drops below the line");
});

test("out of reach, the arm points straight at the target", () => {
  // given
  const shoulder = [0, 1.4, 0], far = [2, 1.4, 0];
  // when
  const [elbow, end] = ik(shoulder, far, 0.32, 0.3, [0, -1, 0]);
  // then
  assert.ok(Math.abs(dist(shoulder, end) - 0.62) < 1e-3);
  assert.ok(Math.abs(elbow[1] - 1.4) < 0.02);
});

test("the gloves come up to a high guard, in front of the face, without stretching the arms", () => {
  // given
  const f = standing();
  // when
  const out = withArms(f, {});
  // then
  for (const s of ["l", "r"]) {
    assert.ok(out[s + "fist"][1] > 1.55 && out[s + "fist"][0] > 0.1, `${s} glove at ${out[s + "fist"].map((v) => v.toFixed(2))}`);
    assert.ok(Math.abs(dist(out[s + "sh"], out[s + "el"]) - dist(f[s + "sh"], f[s + "el"])) < 1e-9);
  }
});

test("the idle loops without a jump", () => {
  // given: a sway that does not come back to where it started
  const frames = Array.from({ length: 40 }, (_, i) => standing(i * 0.01));
  // when
  const loop = loopCrossfade(frames, 10);
  // then
  assert.equal(loop.length, 30);
  assert.ok(dist(loop.at(-1).hips, loop[0].hips) < 0.011, "the last frame steps into the first like any other frame");
});

test("a strike starts and ends exactly on the idle pose, relative to the hips", () => {
  // given
  const ref = standing();
  const frames = Array.from({ length: 20 }, (_, i) => standing(i * 0.02)).map((f) => ({ ...f, rfist: [f.hips[0] + 0.5, 1.4, 0] }));
  // when
  const out = seam(frames, ref, 6);
  // then
  for (const f of [out[0], out.at(-1)]) assert.ok(dist(sub3(f.rfist, f.hips), sub3(ref.rfist, ref.hips)) < 1e-9);
  assert.deepEqual(out[10].rfist, frames[10].rfist);
});

const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

test("an arm swinging from guard to behind the hip keeps its bones and never jumps", () => {
  // given: a guard arm with the elbow forward and a swung-back arm with the elbow back
  const s = [0, 1.4, 0], upper = 0.3, reach = 0.33;
  const guardArm = ik(s, [0.2, 1.6, 0], upper, reach, [0, -1, 0]);
  const backArm = ik(s, [-0.3, 0.9, 0.2], upper, reach, [-1, 0, 0.4]);
  // when
  const steps = Array.from({ length: 11 }, (_, i) => blendArms(s, guardArm, backArm, i / 10, upper, reach));
  // then
  assert.deepEqual(steps[10].map((v) => v.map((x) => +x.toFixed(9))), backArm.map((v) => v.map((x) => +x.toFixed(9))));
  for (const [el, fist] of steps) {
    assert.ok(Math.abs(dist(el, s) - upper) < 1e-9 && Math.abs(dist(fist, el) - reach) < 1e-9);
  }
  const moves = steps.slice(1).map((st, i) => dist(st[0], steps[i][0]));
  assert.ok(Math.max(...moves) < 2.5 * (moves.reduce((a, b) => a + b) / moves.length), "the elbow moves at an even rate");
});

test("a raised teep keeps the leg's bones and lifts the toe", () => {
  // given: a leg kicked straight out at hip height
  const f = { ...standing(), lhip: [0, 0.95, 0], lknee: [0.45, 0.95, 0], lank: [0.9, 0.95, 0], lball: [1.0, 0.95, 0], ltoe: [1.05, 0.95, 0] };
  // when
  const up = raiseLeg(f, "l", 0.3, 1);
  // then
  assert.ok(up.ltoe[1] > 1.2);
  assert.ok(Math.abs(dist(up.lknee, up.lhip) - 0.45) < 1e-9 && Math.abs(dist(up.lank, up.lknee) - 0.45) < 1e-9);
  assert.deepEqual(raiseLeg(f, "l", 0.3, 0).ltoe, f.ltoe);
});

test("calmed gloves keep a strike's first and last frame exact", () => {
  // given: a body that twitches sideways every other frame
  const frames = Array.from({ length: 20 }, (_, i) => standing(i % 2 ? 0.03 : 0));
  const raw = withArms(frames[0], {});
  // when
  const g = calmGuards(frames, 3, false);
  // then
  const first = withArms(frames[0], {}, g[0]);
  assert.ok(dist(first.lfist, raw.lfist) < 1e-9 && dist(first.rfist, raw.rfist) < 1e-9);
  const last = withArms(frames[19], {}, g[19]), rawLast = withArms(frames[19], {});
  assert.ok(dist(last.lfist, rawLast.lfist) < 1e-9);
});
