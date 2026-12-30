import { MathUtils } from "three";
import { throughEyes, viewpoint } from "../eyes.mjs";
import { sightAt, sightTrack } from "../sight.mjs";
import { V } from "../geometry.mjs";

const names = ["Голубые", "Красные", "Вратарь"];
const point = (row, joint) =>
	V(...row.slice(3 + joint * 3, 6 + joint * 3).map((n) => n / 1000));

// Nonnegative keys select anonymous figures. A negative key follows a confirmed
// roster entry across fragments, but only on the frames where it has a tag.
export function subjectKey(frame, actor) {
	const tag = frame.tags?.[actor];
	return Number.isInteger(tag) ? -tag - 1 : actor;
}
export function subjectActor(frame, key) {
	return (
		frame.people.find(([actor]) => subjectKey(frame, actor) === key)?.[0] ??
		null
	);
}
export function playerList(clip, byPerson = false) {
	const all = new Map();
	for (const [j, frame] of clip.frames.entries()) {
		for (const [actor, team] of frame.people) {
			const id = byPerson ? subjectKey(frame, actor) : actor;
			if (!all.has(id))
				all.set(id, {
					id,
					counts: [0, 0, 0],
					start: j,
					length: 0,
					last: -2,
					run: 0,
				});
			const p = all.get(id);
			p.counts[team]++;
			p.run = p.last === j - 1 ? p.run + 1 : 1;
			p.last = j;
			if (p.run > p.length) {
				p.start = j + 1 - p.run;
				p.length = p.run;
			}
		}
	}
	return [...all.values()]
		.map(({ id, counts, start, length }) => {
			const team = counts.indexOf(Math.max(...counts));
			const person = id < 0 ? clip.roster[-id - 1] : null;
			return {
				id,
				team,
				start: (start + 0.00001) / clip.fps,
				length,
				label: person
					? [person.number ? "№" + person.number : "", person.surname]
							.filter(Boolean)
							.join(" ")
					: names[team] + (byPerson ? " · ID " : " · ") + (id + 1),
			};
		})
		.sort(
			(a, b) =>
				Number(b.id < 0) - Number(a.id < 0) ||
				b.team - a.team ||
				b.length - a.length,
		);
}

// Local camera cues only, not a goal, player identity or a published shot attribution.
export function proximity(clip) {
	const candidates = [];
	for (const [j, f] of clip.frames.entries()) {
		if (!f.b || !f.st) continue;
		const ball = V(...f.b);
		for (const row of f.people) {
			const keeper = row[1] === 2;
			const joints = keeper ? [0, 5, 6, 13, 14, 15, 16] : [0, 13, 14, 15, 16];
			const d = Math.min(...joints.map((i) => point(row, i).distanceTo(ball)));
			if (d < (keeper ? 0.65 : 0.38))
				candidates.push({
					j,
					k: row[0],
					d,
					kind: keeper ? "keeper" : "attempt",
				});
		}
	}
	const picks = [];
	for (const p of candidates.sort((a, b) => a.d - b.d)) {
		if (picks.every((q) => Math.abs(p.j - q.j) > clip.fps * 0.32))
			picks.push(p);
	}
	return picks;
}

export function nearest(frame, players) {
	if (!frame.people.length)
		return players.reduce((a, b) => (a.length > b.length ? a : b)).id;
	const focus = V(...(frame.b ?? frame.focus));
	const score = (r) => point(r, 7).distanceTo(focus);
	return frame.people.reduce((a, b) => (score(a) < score(b) ? a : b))[0];
}

export function pick(frame, camera, box, x, y) {
	let best = Infinity,
		chosen = null;
	function project(row, i) {
		const v = point(row, i).project(camera);
		if (v.z > 1 || v.z < -1) return null;
		return [((1 + v.x) * box.width) / 2, ((1 - v.y) * box.height) / 2];
	}
	for (const row of frame.people) {
		const head = project(row, 0),
			hip = project(row, 7);
		if (!head || !hip) continue;
		const dx = hip[0] - head[0],
			dy = hip[1] - head[1];
		const t = MathUtils.clamp(
			((x - head[0]) * dx + (y - head[1]) * dy) /
				Math.max(dx * dx + dy * dy, 1),
			0,
			1.96,
		);
		const d = Math.hypot(x - head[0] - dx * t, y - head[1] - dy * t);
		if (d < best && d < Math.max(14, 0.46 * Math.hypot(dx, dy))) {
			best = d;
			chosen = row[0];
		}
	}
	return chosen;
}

export function firstPerson(camera, clip) {
	let cache;
	return (frame, index, id, aspect, angle) => {
		const owner = frame.people.find((row) => row[0] === id);
		const raw = owner && viewpoint(owner, clip.upper);
		if (!raw) return null;
		if (
			!cache ||
			cache.id !== id ||
			cache.aspect !== aspect ||
			cache.angle !== angle
		) {
			cache = {
				id,
				aspect,
				angle,
				track: sightTrack(clip, id, null, true, { fov: angle, aspect }),
			};
		}
		const pose = sightAt(raw, cache.track, index);
		throughEyes(camera, pose, aspect, angle);
		return owner;
	};
}
