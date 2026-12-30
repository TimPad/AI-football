import { MathUtils, Matrix4, Vector3 } from "three";
import { pts, V } from "./geometry.mjs";
import { headCenter, headRotation } from "./kit_rig.mjs";

export const defaultFov = 112;
export const actorOf = (clip, k) => clip.motion?.actors?.[k] ?? k;

export function viewpoint(row, upperBody) {
	const p = pts(row).map((a) => V(...a));
	if (!p.slice(0, 9).every((v) => [v.x, v.y, v.z].every(Number.isFinite)))
		return null;
	const shoulders = p[1].clone().sub(p[2]),
		neck = p[0].clone().sub(p[1].clone().lerp(p[2], 0.5));
	if (shoulders.lengthSq() < 1e-6 || neck.lengthSq() < 1e-6) return null;
	const rotation = headRotation(p, upperBody);
	// Midpoint of the two eyes of the Standard kit in bind space. Units are
	// metres, relative to the skull base. Rotate the offset with the head.
	const position = new Vector3(0, 0.136 - headCenter, 0.104)
		.applyMatrix4(rotation)
		.add(p[0]);
	const front = new Vector3().setFromMatrixColumn(rotation, 2);
	const up = new Vector3().setFromMatrixColumn(rotation, 1);
	if (front.lengthSq() < 0.99 || up.lengthSq() < 0.99 || position.y <= 0)
		return null;
	return describe(position, rotation, front, up);
}

export function describe(position, rotation, front, up) {
	const yaw = Math.atan2(front.z, front.x);
	const pitch = Math.atan2(front.y, Math.hypot(front.x, front.z));
	return { position, rotation, front, up, yaw, pitch };
}

export function throughEyes(camera, pose, aspect, fov = defaultFov) {
	// Three's camera looks down -Z. Rotate about head-local Y to preserve
	// roll and the player's left and right, including when diving.
	camera.position.copy(pose.position);
	camera.quaternion.setFromRotationMatrix(pose.rotation);
	camera.rotateY(Math.PI);
	camera.aspect = aspect;
	camera.fov = MathUtils.radToDeg(
		2 * Math.atan(Math.tan(MathUtils.degToRad(fov) / 2) / aspect),
	);
	camera.updateProjectionMatrix();
	camera.updateMatrixWorld();
}

export function roster(clip) {
	const players = new Map();
	const actions = [...(clip.chain ?? []), ...(clip.actions ?? [])];
	for (const [j, frame] of clip.frames.entries()) {
		for (const row of frame.people) {
			const id = actorOf(clip, row[0]);
			if (!players.has(id)) {
				const act = actions.find((a) => actorOf(clip, a.k) === id && a.tag);
				const tag =
					act?.tag ?? (row[1] === 2 ? "ВР" : row[1] ? "B" : "A") + (id + 1);
				players.set(id, { id, tag, team: row[1], times: [] });
			}
			players.get(id).times.push(j);
		}
	}
	return players;
}

export function moments(clip, players) {
	const seen = new Set(),
		list = [];
	// Prefer typed events when both the possession chain and action log
	// represent the same touch. Only the latter identifies the shooter.
	for (const a of [...(clip.actions ?? []), ...(clip.chain ?? [])]) {
		const id = actorOf(clip, a.k);
		const person = players.get(id);
		const key = `${id}-${a.j}`;
		if (!person?.times.includes(a.j) || seen.has(key)) continue;
		seen.add(key);
		let start = a.j,
			stop = a.j + 1;
		while (
			person.times.includes(start - 1) &&
			a.j - start < Math.round(1.3 * clip.fps)
		)
			start--;
		while (
			person.times.includes(stop) &&
			stop - a.j < Math.round(0.85 * clip.fps)
		)
			stop++;
		list.push({
			id,
			tag: person.tag,
			kind: a.kind,
			j: a.j,
			label: a.label + (a.uncertain ? " ?" : ""),
			start,
			stop,
		});
	}
	return list.sort((a, b) => a.j - b.j);
}

// Optional estimate, expressed on the tangent plane of the face. Keep the
// unmodified head transform as the origin and default optical axis.
export const gazeLimit = MathUtils.degToRad(32);
function estimate(pose, ball) {
	if (!ball) return new Vector3();
	const d = V(...ball)
		.sub(pose.position)
		.normalize()
		.applyMatrix4(pose.rotation.clone().transpose());
	const separation = Math.acos(MathUtils.clamp(d.z, -1, 1));
	// Lose interest smoothly when the ball moves behind the player.
	const a =
		Math.min(gazeLimit, separation) * MathUtils.smoothstep(d.z, -0.4, 0.15);
	return new Vector3(d.x, d.y, 0).setLength(a);
}

export function gazeTrack(clip, id, before = false) {
	const raw = clip.frames.map((f) => {
		const q = before && clip.before ? f.before : f;
		const people = before && clip.dynamics ? f.baseline : q.people;
		const row = people.find((r) => actorOf(clip, r[0]) === id);
		const pose = row && viewpoint(row, !!clip.upper && !before);
		return pose ? estimate(pose, q.b) : null;
	});
	// Compute at source timestamps, independently of playback, seek and FPS.
	const sigma = Math.max(0.5, clip.fps * 0.072);
	return raw.map((v, j) => {
		if (!v) return null;
		let weight = 1;
		const sum = v.clone();
		for (const sign of [-1, 1]) {
			for (let t = 1; t <= Math.ceil(3 * sigma); t++) {
				const other = raw[j + t * sign];
				if (!other) break;
				const w = Math.exp(-0.5 * (t / sigma) ** 2);
				weight += w;
				sum.addScaledVector(other, w);
			}
		}
		return sum.divideScalar(weight);
	});
}

export function aim(pose, track, index) {
	const j = Math.floor(index),
		v = track?.[j];
	if (!v) return pose;
	const { x, y } = v.clone().lerp(track[j + 1] ?? v, index - j);
	const angle = Math.hypot(x, y);
	if (angle < 1e-7) return pose;
	const turn = new Matrix4().makeRotationAxis(
		new Vector3(-y, x, 0).normalize(),
		Math.min(angle, gazeLimit),
	);
	const rotation = pose.rotation.clone().multiply(turn);
	return describe(
		pose.position,
		rotation,
		new Vector3().setFromMatrixColumn(rotation, 2),
		new Vector3().setFromMatrixColumn(rotation, 1),
	);
}
