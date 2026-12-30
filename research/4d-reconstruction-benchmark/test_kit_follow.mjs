import assert from "node:assert/strict";
import test from "node:test";
import { followCamera } from "./kit_follow.mjs";
const make = (yaw, slot = 1) => {
	const x = 180 * Math.cos(yaw),
		z = -180 * Math.sin(yaw);
	const row = Array(54).fill(0);
	row[0] = slot;
	row.splice(6, 6, x, z, 1400, -x, -z, 1400);
	row[26] = row[29] = 900;
	return row;
};
test("shoulder oscillation is suppressed at the same instant", () => {
	const frames = Array.from({ length: 31 }, (_, i) => ({
		people: [make(i % 2 ? 0.32 : -0.32)],
	}));
	const follow = followCamera({
		frames,
		apparel: btoa("a".repeat(31)),
		fps: 30,
	});
	assert.ok(Math.abs(follow(1, 15).x) < 0.02);
	assert.ok(follow(1, 15.5).z > 0.98);
	assert.deepEqual(follow(1, 7), follow(1, 7));
});
test("camera does not follow a replacement or a gap", () => {
	const frames = [0, 0, Math.PI / 2, 0].map((r, i) => ({
		people: i === 3 ? [] : [make(r)],
	}));
	const follow = followCamera({ frames, apparel: btoa("aab"), fps: 25 });
	assert.equal(follow(1, 1.9).z, 1);
	assert.ok(follow(1, 2).x > 0.99);
	assert.equal(follow(1, 3), null);
});

test("two linked players keep their cameras without transferring labels", async () => {
	const { playbackFrames } = await import("./kit_follow.mjs");
	const frames = [
		{ people: [make(0, 1), make(0.5, 2)], tags: { 1: 9 } },
		{ people: [make(0.5, 1), make(0, 2)], tags: { 1: 4, 2: 9 } },
	];
	const result = playbackFrames({ frames, apparel: btoa("abba"), muted: [98] });
	assert.deepEqual(
		result[1].people.map((row) => row[0]),
		[2, 1],
	);
	assert.deepEqual(result[1].tags, { 1: 9 });
	assert.deepEqual(frames[1].tags, { 1: 4, 2: 9 });
});
