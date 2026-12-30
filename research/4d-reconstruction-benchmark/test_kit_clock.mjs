import assert from "node:assert/strict";
import test from "node:test";
import { reading } from "./kit_clock.mjs";

const changes = [
	[2, 1, 1, 2, 1499],
	[29, 1, 1, 2, 1500],
	[37, 1, 2, 2, 1500],
	[81, 2, 2, 2, 1501],
];
test("no reading before first evidence or for a missing feed", () => {
	for (const events of [changes, [], null, undefined])
		assert.equal(reading(events, 0), null);
	assert.equal(reading(changes, Infinity), null);
});
test("a goal during a stoppage does not advance the timer", () => {
	assert.equal(reading(changes, 36.98), changes[1]);
	assert.equal(reading(changes, 37), changes[2]);
	assert.equal(reading(changes, 80.99), changes[2]);
});
test("frame boundaries survive the seconds round trip and backwards seeks", () => {
	for (const fps of [25, 30]) {
		for (const i of [3, 0, 2, 1, 0]) {
			const frame = changes[i][0];
			assert.equal(reading(changes, (frame / fps) * fps), changes[i]);
			assert.equal(reading(changes, frame - 0.01), changes[i - 1] ?? null);
		}
	}
});
