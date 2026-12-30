import assert from "node:assert/strict";
import test from "node:test";
import { PerspectiveCamera } from "three";
import { frameLabels, layout } from "./labels.mjs";

const camera = new PerspectiveCamera(44, 2, 0.045, 125);
camera.position.set(0, 0, 10);
camera.updateMatrixWorld();
const row = (id, x = 0, y = 0, z = 0) => [id, id % 3, 0, x, y, z];

test("labels use head coordinates and exclude the POV owner and out-of-frame actors", () => {
	const people = [row(3, -3000), row(2), row(4, 0, 11000), row(5, 15000)];
	const labels = layout({ people }, camera, people[0], 1000, 500);
	assert.deepEqual(
		labels.map((p) => [p.id, p.team, p.x]),
		[[2, 2, 500]],
	);
	assert.ok(labels[0].y < 250);
	assert.equal(labels[0].width, 94);
	assert.equal(layout({ people }, camera, people[0], 390, 195)[0].width, 38);
});

test("players close together have separate, consistently ordered labels", () => {
	const people = [row(7), row(3), row(1)];
	const labels = layout({ people }, camera, null, 1000, 500);
	assert.deepEqual(
		labels.map((p) => p.id),
		[1, 3, 7],
	);
	assert.deepEqual(
		labels,
		layout({ people: people.reverse() }, camera, null, 1000, 500),
	);
	for (const [i, p] of labels.entries()) {
		for (const q of labels.slice(i + 1)) assert.ok(Math.abs(p.y - q.y) >= 24);
	}
});

test("a ball above the head keeps priority over the label", () => {
	const people = [row(0)];
	const [a] = layout({ people }, camera, null, 1000, 500);
	const [b] = layout({ people, b: [0, 0, 0.46] }, camera, null, 1000, 500);
	assert.equal(a.lift, 0);
	assert.ok(b.lift >= 25);
});

test("shirt numbers follow the roster row in the current frame and never a guess", () => {
	const clip = {
		roster: [
			{ number: "07", surname: "Иванов" },
			{ number: "14", surname: "Петров", guess: true },
		],
		frames: [{ tags: { 2: 0, 3: 1 } }, { tags: { 3: 0 } }, {}],
	};
	const start = frameLabels(clip, 0.99);
	assert.equal(start.get(2).name, "№07 Иванов");
	assert.equal(start.get(2).number, "07");
	assert.equal(start.get(2).surname, null);
	clip.backText = true;
	assert.equal(frameLabels(clip, 0).get(2).surname, "Иванов");
	assert.ok(!start.has(3));
	const guess = frameLabels(clip, 0, true).get(3);
	assert.equal(guess.name, "≈ №14 Петров");
	assert.equal(guess.number, null);
	assert.equal(guess.surname, null);
	const next = frameLabels(clip, 1);
	assert.ok(!next.has(2));
	assert.equal(next.get(3).number, "07");
	assert.equal(frameLabels(clip, 2), null);
	assert.equal(frameLabels({ frames: [{}] }, 0), null);
});

test("named-only scenes omit fallback IDs without hiding other scenes or numbering unknown shirts", () => {
	const people = [row(3, -3000), row(4), row(5, 3000)];
	const clip = {
		namedOnly: true,
		roster: [
			{ surname: "Первый", number: "10" },
			{ surname: "Второй", number: "31" },
		],
		frames: [{ people, tags: { 3: 0, 5: 1 } }, { people }],
	};
	const badges = frameLabels(clip, 0);
	const ids = (only, tags) =>
		layout({ people }, camera, null, 1000, 500, tags, only).map((p) => p.id);
	assert.deepEqual(ids(clip.namedOnly, badges), [3, 5]);
	assert.deepEqual(
		people.map(([id]) => badges.get(id)?.number),
		["10", undefined, "31"],
	);
	assert.deepEqual(ids(clip.namedOnly, frameLabels(clip, 1)), []);
	assert.deepEqual(ids(undefined, badges), [3, 4, 5]);
	assert.deepEqual(
		layout({ people }, camera, people[0], 1000, 500, badges, true).map(
			(p) => p.id,
		),
		[5],
	);
});

test("shirt details are cleared across a gap, a number-only assignment and a new player", () => {
	const clip = {
		namedOnly: true,
		backText: true,
		roster: [
			{ number: "08", surname: "Игнатов" },
			{ number: "17", surname: null },
			{ number: "9", surname: "Орлов" },
		],
		frames: [
			{ tags: { 1: 0 } },
			{ tags: { 2: 2 } },
			{ tags: { 1: 1 } },
			{ tags: { 1: 2 } },
		],
	};
	const tags = clip.frames.map((_, j) => frameLabels(clip, j).get(1));
	assert.equal(tags[0].surname, "Игнатов");
	assert.equal(tags[1], undefined);
	assert.equal(tags[2].name, "№17");
	assert.equal(tags[2].surname, null);
	assert.equal(tags[2].number, "17");
	assert.equal(tags[3].surname, "Орлов");
	assert.equal(tags[3].number, "9");
});
