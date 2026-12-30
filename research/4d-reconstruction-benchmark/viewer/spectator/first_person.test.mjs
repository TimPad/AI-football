import test from "node:test";
import assert from "node:assert/strict";
import { PerspectiveCamera } from "three";
import {
	firstPerson,
	subjectKey,
	subjectActor,
	nearest,
	playerList,
	pick,
	proximity,
} from "./first_person.mjs";

const keeper = [
	0,
	2,
	0,
	0,
	0,
	1700,
	0,
	-200,
	1400,
	0,
	200,
	1400,
	...Array(12).fill(0),
	0,
	-110,
	940,
	0,
	110,
	940,
	...Array(24).fill(0),
];
const outfield = [1, 1, ...keeper.slice(2)];
const frame = { people: [keeper], b: [2, 0, 0.12], st: 2, focus: [1, 0, 0.8] };
const other = { ...frame, people: [outfield] };
const clip = { frames: [frame, other, frame, frame], fps: 25 };
test("POV follows the selected head across an absence without borrowing another actor", () => {
	const camera = new PerspectiveCamera();
	const view = firstPerson(camera, clip);
	assert.equal(view(frame, 0, 0, 1.8, 112), keeper);
	assert.ok(camera.position.y > 1.6);
	assert.equal(view(other, 1, 0, 1.8, 112), null);
	assert.equal(view(frame, 2, 0, 0.9, 95), keeper);
	assert.equal(camera.aspect, 0.9);
	const players = playerList(clip);
	assert.equal(players[0].team, 2);
	assert.equal(Math.floor(players[0].start * 25), 2);
	assert.equal(nearest({ people: [] }, players), 0);
});
test("a pointer on an actor selects their view, empty court does not", () => {
	const camera = new PerspectiveCamera(45, 2, 0.05, 120);
	camera.position.set(0, 1, 7);
	camera.lookAt(0, 1, 0);
	camera.updateMatrixWorld();
	const box = { width: 800, height: 400 };
	assert.equal(pick(frame, camera, box, 400, 200), 0);
	assert.equal(pick(frame, camera, box, 30, 120), null);
	assert.deepEqual(proximity(clip), []);
});

test("camera follows verified fragments and drops a reassigned or untagged figure", () => {
	const clip = {
		fps: 25,
		roster: [
			{ number: "07", surname: "Иванова" },
			{ number: "14", surname: null },
		],
		frames: [
			{ people: [[3, 0]], tags: { 3: 0 } },
			{ people: [[5, 0]], tags: { 5: 0 } },
			{ people: [[5, 0]] },
			{ people: [[5, 0]], tags: { 5: 1 } },
		],
	};
	const id = subjectKey(clip.frames[0], 3);
	assert.deepEqual(
		clip.frames.map((f) => subjectActor(f, id)),
		[3, 5, null, null],
	);
	assert.equal(subjectActor(clip.frames[3], 5), null);
	assert.equal(subjectActor(clip.frames[2], 5), 5);
	const list = playerList(clip, true);
	assert.equal(list.length, 3);
	assert.equal(list.find((x) => x.id === id).label, "№07 Иванова");
	assert.equal(list.find((x) => x.id === id).length, 2);
	assert.equal(list.find((x) => x.id === -2).label, "№14");
});
