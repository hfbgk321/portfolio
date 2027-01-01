import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import {
  clipPose, blendPose, strikeWeight, placed, view, strikePoint, duration, hitTime, POWER,
  START_X, BAG, reachShift, stepWeight, STEP_MAX, touches, backLimit, stepBag, hitBag, predictBag, canLand, demoTargetX, buildLut, lutIndex, ink, inkScale, hull, cellGrid, clampX,
} from "./lib.js";

const MOTION = JSON.parse(fs.readFileSync(new URL("./motion.json", import.meta.url)));
const STRIKES = Object.keys(POWER).filter((k) => MOTION.clips[k]); // the traced motion has no knee
const REST = { theta: 0, omega: 0, wobble: 0, wobbleV: 0 };

function swing(s, seconds, minTheta) {
  let out = s;
  for (let i = 0; i < seconds * 120; i++) out = stepBag(out, 1 / 120, minTheta);
  return out;
}

function landed(x) {
  return STRIKES.filter((name) => {
    const clip = MOTION.clips[name];
    const pose = placed(clipPose(MOTION, clip, hitTime(clip)), x + reachShift(MOTION, clip, x));
    return touches(strikePoint(pose, clip), 0);
  });
}

test("every strike in the motion file has a clip, a hit frame and a power", () => {
  // given
  const clips = MOTION.clips;
  // when
  const missing = STRIKES.filter((name) => !clips[name]?.hit);
  // then
  assert.deepEqual(missing, []);
  assert.ok(clips.idle && !clips.idle.hit);
  assert.match(MOTION.source, /^https:\/\/www\.youtube\.com\//);
});

test("every clip starts and ends on the spot, feet on the floor", () => {
  // given
  const clips = Object.entries(MOTION.clips);
  // when: the idle sways, so its end only has to stay near the spot
  const ends = clips.flatMap(([name, clip]) => [[clipPose(MOTION, clip, 0), 0.01], [clipPose(MOTION, clip, duration(clip)), name === "idle" ? 0.08 : 0.01]]);
  // then
  for (const [p, near] of ends) {
    assert.ok(Math.abs(p.hips[0]) < near && Math.abs(p.hips[2]) < near);
    assert.ok(Math.min(p.ltoe[1], p.rtoe[1], p.lball[1], p.rball[1]) < 0.06);
    assert.ok(p.crown[1] > 1.5 && p.crown[1] < 1.9);
  }
});

test("a pose between two frames sits between them", () => {
  // given
  const clip = MOTION.clips.jab;
  const a = clipPose(MOTION, clip, 3 / clip.fps), b = clipPose(MOTION, clip, 4 / clip.fps);
  // when
  const mid = clipPose(MOTION, clip, 3.5 / clip.fps);
  // then
  for (const i of [0, 1, 2]) assert.ok(Math.abs(mid.lfist[i] - (a.lfist[i] + b.lfist[i]) / 2) < 1e-9);
});

test("the idle loop wraps instead of stopping", () => {
  // given
  const clip = MOTION.clips.idle;
  // when
  const late = clipPose(MOTION, clip, duration(clip) + 0.5, true);
  const early = clipPose(MOTION, clip, 0.5, true);
  // then
  assert.deepEqual(late, early);
});

test("blending is exact at both ends and a strike fades in and out", () => {
  // given
  const a = clipPose(MOTION, MOTION.clips.idle, 0), b = clipPose(MOTION, MOTION.clips.kick, 0.4);
  // when
  const atA = blendPose(a, b, 0), atB = blendPose(a, b, 1);
  const weights = [0, 0.05, 0.5, duration(MOTION.clips.kick)].map((t) => strikeWeight(t, duration(MOTION.clips.kick)));
  // then
  assert.deepEqual(atA, a);
  assert.deepEqual(atB, b);
  assert.deepEqual(weights.map((w) => Math.round(w * 100) / 100), [0, 0.5, 1, 0]);
});

test("every strike lands from the starting spot", () => {
  // given
  const x = START_X;
  // when
  const hits = landed(x);
  // then
  assert.deepEqual(hits, STRIKES);
});

test("reachShift steps further forward when the bag has swung away", () => {
  // given
  const clip = MOTION.clips.jab;
  // when
  const atRest = reachShift(MOTION, clip, START_X, 0);
  const swung = reachShift(MOTION, clip, START_X, 0.15);
  // then
  assert.ok(swung > atRest, `expected swung ${swung} > atRest ${atRest}`);
  assert.ok(swung <= STEP_MAX);
});

function depthAt(name, x) {
  const clip = MOTION.clips[name];
  const pose = placed(clipPose(MOTION, clip, hitTime(clip)), x + reachShift(MOTION, clip, x));
  return strikePoint(pose, clip)[0] - (BAG.pivot[0] - BAG.radius);
}

test("from the start every strike lands just into the bag's face", () => {
  // given
  const x = START_X;
  // when
  const depths = STRIKES.map((name) => depthAt(name, x));
  // then
  for (const d of depths) assert.ok(d > 0 && d < 0.1, `lands ${d.toFixed(2)} m into the bag`);
});

test("from any spot the fighter can stand on, no strike goes through the bag", () => {
  // given
  const spots = [START_X + 0.34, START_X, START_X - 0.2, START_X - 0.5, START_X - 1.1];
  // when
  const deepest = Math.max(...spots.flatMap((x) => STRIKES.map((name) => depthAt(name, x))));
  // then
  assert.ok(deepest < 0.1, `deepest ${deepest.toFixed(2)} m`);
});

test("a short step back still lets the kick and teep land, and no strike steps more than STEP_MAX", () => {
  // given
  const x = START_X - 0.25;
  // when
  const hits = landed(x);
  const steps = STRIKES.map((name) => reachShift(MOTION, MOTION.clips[name], x));
  // then
  assert.ok(hits.includes("kick") && hits.includes("teep"), `landed ${hits}`);
  assert.ok(steps.every((s) => s <= STEP_MAX));
});

test("at impact the drawn strike is fully in and fully stepped, so it matches the hit check", () => {
  // given
  const clips = STRIKES.map((name) => MOTION.clips[name]);
  // when
  const weights = clips.map((c) => [strikeWeight(hitTime(c), duration(c)), stepWeight(hitTime(c), c), stepWeight(0, c), stepWeight(duration(c), c)]);
  // then
  for (const w of weights) assert.deepEqual(w, [1, 1, 0, 0]);
});

test("every strike misses after a big step back", () => {
  // given
  const x = START_X - 1.1;
  // when
  const hits = landed(x);
  // then
  assert.deepEqual(hits, []);
});

test("a strike wide of the bag or above it misses", () => {
  // given
  const front = BAG.pivot[0] - BAG.radius;
  // when
  const wide = touches([front + 0.05, 1.2, 0.8], 0);
  const above = touches([front + 0.05, BAG.pivot[1], 0], 0);
  const onTheFace = touches([front + 0.02, 1.2, 0.1], 0);
  // then
  assert.equal(wide, false);
  assert.equal(above, false);
  assert.equal(onTheFace, true);
});

test("the camera turn keeps height and turns forward into depth", () => {
  // given
  const p = [1, 1.5, 0];
  // when
  const v = view(p, Math.PI / 6);
  // then
  assert.ok(Math.abs(v[0] - Math.cos(Math.PI / 6)) < 1e-12);
  assert.equal(v[1], 1.5);
  assert.ok(Math.abs(v[2] - 0.5) < 1e-12);
});

test("stepping stops at the bag and a long step back", () => {
  // given
  const tooClose = START_X + 5, tooFar = START_X - 5;
  // when
  const near = clampX(tooClose), far = clampX(tooFar);
  // then
  assert.equal(near, START_X + 0.34);
  assert.equal(far, START_X - 1.1);
});

test("a hit swings the bag away from the fighter, then it settles", () => {
  // given
  const struck = hitBag(REST, [BAG.pivot[0] - BAG.radius, 1.0], POWER.kick);
  // when
  const soon = swing(struck, 0.3);
  const later = swing(struck, 20);
  // then
  assert.ok(struck.omega > 0);
  assert.ok(soon.theta > 0.1);
  assert.ok(Math.abs(later.theta) < 0.01 && Math.abs(later.wobble) < 0.01);
});

test("the bag bounces off the fighter instead of passing through", () => {
  // given
  const limit = backLimit(START_X);
  const coming = { ...REST, theta: limit + 0.01, omega: -2 };
  // when
  const after = stepBag(coming, 1 / 60, limit);
  // then
  assert.equal(after.theta, limit);
  assert.ok(after.omega > 0);
});

test("demo mode walks toward the bag and refuses to throw until the strike will land", () => {
  // given: a jab offset and a fighter standing far back, plus a bag swung far away
  const jab = [0.78, 1.45, 0], knee = [0.38, 1.18, 0];
  const farBag = { theta: 0.45, omega: 0.6, wobble: 0, wobbleV: 0 };
  // when
  const fromFarBack = canLand(REST, START_X - 0.8, jab, 0.13, backLimit(START_X - 0.8));
  const atSwungBag = canLand(farBag, START_X, jab, 0.13, backLimit(START_X));
  const inRange = canLand(REST, START_X, jab, 0.13, backLimit(START_X));
  const kneeTarget = demoTargetX(REST, knee, 0.13, backLimit(START_X));
  const bagLater = predictBag(hitBag(REST, [0.71, 1.0], POWER.teep), 0.25, backLimit(START_X));
  // then
  assert.equal(fromFarBack, false);
  assert.equal(atSwungBag, false);
  assert.equal(inRange, true);
  assert.ok(kneeTarget > START_X + 0.25, `expected knee target near clinch, got ${kneeTarget}`);
  assert.ok(canLand(REST, kneeTarget, knee, 0.13, backLimit(kneeTarget)));
  assert.ok(bagLater.theta > 0.15);
});

test("the lookup picks glyphs by where their ink sits", () => {
  // given: blank, full, top-only and left-only glyphs
  const glyphInk = [
    [0, 0, 0, 0, 0, 0],
    [0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
    [0.8, 0.8, 0, 0, 0, 0],
    [0.8, 0, 0.8, 0, 0.8, 0],
  ];
  // when
  const lut = buildLut(glyphInk);
  // then
  assert.equal(lut[lutIndex([0, 0, 0, 0, 0, 0])], 0);
  assert.equal(lut[lutIndex([1, 1, 1, 1, 1, 1])], 1);
  assert.equal(lut[lutIndex([1, 1, 0, 0, 0, 0])], 2);
  assert.equal(lut[lutIndex([1, 0, 1, 0, 0.9, 0.1])], 3);
});

test("the glyph grid fills the canvas exactly at every browser zoom", () => {
  // given: a laptop at 100% to 200% zoom, 5x10 px cells
  const zooms = [1, 1.25, 1.5, 1.75, 2];
  // when
  const grids = zooms.map((dpr) => ({ dpr, g: cellGrid(1440, 900, dpr, 5, 10) }));
  // then: whole device-pixel cells that cover the canvas, overshooting by less than one cell
  for (const { dpr, g } of grids) {
    assert.ok(Number.isInteger(g.cwD) && Number.isInteger(g.chD));
    const w = 1440 * dpr, h = 900 * dpr;
    assert.ok(g.cols * g.cwD >= w && g.cols * g.cwD - w < g.cwD, `width at ${dpr}`);
    assert.ok(g.rows * g.chD >= h && g.rows * g.chD - h < g.chD, `height at ${dpr}`);
    assert.equal(g.cw * dpr, g.cwD);
  }
});

test("on white paper, paper has no ink, black is full ink, and pale ink is darkened", () => {
  // given
  const paper = 0.98;
  // when
  const onPaper = ink(paper, paper);
  const black = ink(0, paper);
  const skin = ink(0.5, paper);
  const paleL = 0.8 * inkScale(0.8);
  // then
  assert.equal(onPaper, 0);
  assert.equal(black, 1);
  assert.ok(skin > 0.2 && skin < 0.5, `mid tone ink ${skin.toFixed(2)} stays light`);
  assert.ok(Math.abs(paleL - 0.5) < 1e-9);
  assert.equal(inkScale(0.3), 1);
});

test("the hull of a square with points inside is just its corners", () => {
  // given
  const pts = [[0, 0, 9], [1, 0, 9], [1, 1, 9], [0, 1, 9], [0.5, 0.5, 9], [0.2, 0.7, 9], [0.5, 0, 9]];
  // when
  const h = hull(pts);
  // then
  assert.deepEqual(h.map((p) => [p[0], p[1]]), [[0, 0], [1, 0], [1, 1], [0, 1]]);
  assert.ok(h.every((p) => p[2] === 9));
});
