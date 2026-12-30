// World-space optical axes. No integration at display FPS and no wrapping Euler angles.
import { MathUtils, Matrix4, Quaternion, Vector3 } from "three";
import { actorOf, describe, viewpoint } from "./eyes.mjs";
import { V } from "./geometry.mjs";
import { followSave, followShot } from "./keeper_sight.mjs";

const Y = new Vector3(0, 1, 0);
const { smoothstep, degToRad: rad } = MathUtils;
function turn(a, b, weight, limit) {
	const angle = a.angleTo(b);
	const axis = a.clone().cross(b);
	if (axis.lengthSq() < 1e-12) return a.clone();
	return a
		.clone()
		.applyAxisAngle(axis.normalize(), Math.min(angle * weight, rad(limit)));
}

// Symmetric kernels are evaluated only within one continuous actor segment.
// Keep the coherent turn while downweighting single-frame pose reversals.
function mean(path, j, width, reference = null, robust = false) {
	const sum = new Vector3();
	let mass = 0,
		possible = 0;
	const radius = Math.ceil(width * 2.7);
	for (
		let i = Math.max(0, j - radius);
		i <= Math.min(path.length - 1, j + radius);
		i++
	) {
		const w = Math.exp(-0.5 * ((i - j) / width) ** 2);
		possible += w;
		const item = path[i];
		if (!item) continue;
		const agreement = reference
			? 1 - smoothstep(reference.angleTo(item.v), rad(35), rad(100))
			: 1;
		const weight = w * item.w * agreement;
		sum.addScaledVector(item.v, weight);
		mass += weight;
	}
	if (sum.length() < 1e-6) return null;
	const trust = sum.length() / possible;
	const v = sum.normalize();
	if (robust && !reference) return mean(path, j, width, v) ?? { v, trust };
	return { v, trust: Math.min(trust, mass / possible) };
}

function smoothAxes(path, fps, seconds) {
	const entries = path.map((v) => ({ v, w: 1 }));
	return path.map(
		(v, j) => mean(entries, j, seconds * fps, null, true)?.v ?? v,
	);
}

// Angular speed limits in both time directions keep a cut in detector
// orientation from producing a whip pan. Forward and reverse have equal weight.
function bounded(path, fps, speed) {
	const sweep = (points) => {
		const seq = [points[0]];
		for (const p of points.slice(1))
			seq.push(turn(seq.at(-1), p, 1, speed / fps));
		return seq;
	};
	const left = sweep(path),
		right = sweep([...path].reverse()).reverse();
	return left.map((p, i) => turn(p, right[i], 0.5, 90));
}
function solve(run, fps, attention) {
	const base = smoothAxes(
		run.map((r) => r.eye.front),
		fps,
		0.103,
	);
	const up = smoothAxes(
		run.map((r) => r.eye.up),
		fps,
		0.122,
	);
	const faces = run.map((r) => r.face);
	const ball = run.map((r) => {
		if (!r.ball || !r.status) return null;
		const ray = r.ball.clone().sub(r.eye.position);
		if (ray.length() < 0.14) return null;
		return { v: ray.normalize(), w: r.status === 2 ? 1 : 0.43 };
	});
	const targets = run.map((r, j) => {
		const face = mean(faces, j, 0.115 * fps, null, true);
		const v = base[j];
		// A bent torso (especially the keeper's crouch) biases the old pitch down.
		const flat = v.clone().setY(0).normalize();
		let head = turn(v, flat, 0.32, 21);
		const agreement = face
			? 1 - smoothstep(face.v.angleTo(head), rad(78), rad(136))
			: 0;
		const trust = face ? smoothstep(face.trust, 0.04, 0.72) * agreement : 0;
		if (trust) head = turn(head, face.v, 0.82 * trust, 56);
		r.faceWeight = trust;
		r.ballWeight = 0;
		if (!attention || !ball[j]) return head;
		// A short look-ahead is limited to the uninterrupted incoming flight.
		// Suppress it near impacts, where the ball may reverse in one frame.
		const distance = r.eye.position.distanceTo(r.ball);
		const horizon = Math.round(0.06 * fps);
		let look = ball[j].v;
		for (
			let k = 1;
			k <= horizon && ball[j + k] && !run[j + k - 1].contact;
			k++
		) {
			if (look.angleTo(ball[j + k].v) > rad(16)) break;
			look = turn(look, ball[j + k].v, 0.45 * smoothstep(distance, 1.3, 4), 4);
		}
		const forward = look.dot(head);
		const close = 1 - smoothstep(distance, 1.6, 3.8);
		const relevant = Math.max(close, r.involved);
		const confidence = ball[j].w * (1 - smoothstep(-forward, 0.05, 0.56));
		// Leave room for the pitch above the ball when it is at the feet.
		// At very close range aiming at the centre would turn a small lateral
		// change into a large roll around the vertical axis.
		const ground = smoothstep(-look.y, 0.64, 1);
		look = turn(look, Y, 0.081 * ground, 13);
		const interest =
			(0.54 + 0.32 * relevant - 0.18 * trust * (1 - relevant)) * confidence;
		r.ballWeight = interest;
		// Split attention between a modest neck turn and the faster eyes.
		const neck = turn(head, look, interest * 0.49, 18 + 10 * relevant);
		return turn(neck, look, interest, 32);
	});
	// During a fast release the player can still be looking at the contact
	// point. Hold in world space briefly rather than chase the departing ball.
	const fixation = targets.slice();
	for (const [j, r] of run.entries()) {
		if (
			!attention ||
			!r.touch ||
			!ball[j] ||
			r.eye.position.distanceTo(r.ball) > 2.35
		)
			continue;
		for (
			let k = j + 1;
			k < Math.min(run.length, j + 0.155 * fps) && ball[k] && !run[k].contact;
			k++
		) {
			const dt = (k - j) / fps;
			const hold = 1 - smoothstep(dt, 0.02, 0.155);
			const fixationRay = r.ball.clone().sub(run[k].eye.position).normalize();
			const point = turn(targets[j], fixationRay, 0.55, 9);
			fixation[k] = turn(targets[k], point, hold, 52);
		}
	}
	const front = smoothAxes(
		bounded(smoothAxes(fixation, fps, 0.103), fps, 171),
		fps,
		0.109,
	);
	return run.map((r, j) => {
		// Compensate most of the roll, retaining some of a real lean or fall.
		const z = front[j];
		const upright = Y.clone().lerp(up[j], 0.15);
		const x = upright.cross(z).normalize();
		if (x.lengthSq() < 1e-8)
			x.setFromMatrixColumn(r.eye.rotation, 0).projectOnPlane(z).normalize();
		const y = z.clone().cross(x).normalize();
		const q = new Quaternion().setFromRotationMatrix(
			new Matrix4().makeBasis(x, y, z),
		);
		return { q, faceWeight: r.faceWeight, ballWeight: r.ballWeight };
	});
}

export function sightTrack(clip, id, cues, attention = true, options = {}) {
	const out = new Array(clip.frames.length).fill(null);
	const actions = [...(clip.chain ?? []), ...(clip.actions ?? [])];
	const contacts = new Set(actions.map((a) => a.j));
	const related = actions.filter(
		(a) =>
			actorOf(clip, a.k) === id || (a.to != null && actorOf(clip, a.to) === id),
	);
	let run = [];
	function flush() {
		if (!run.length) return;
		const base = solve(run, clip.fps, attention);
		const saved =
			attention && options.keeper !== false
				? followSave(run, base, clip.fps, options.fov, options.aspect)
				: base;
		const data =
			attention && options.shot !== false
				? followShot(run, saved, clip.fps, options.fov, options.aspect)
				: saved;
		for (const [i, t] of run.entries()) out[t.j] = data[i];
		run = [];
	}
	for (const [j, f] of clip.frames.entries()) {
		const row = f.people.find((r) => actorOf(clip, r[0]) === id);
		const eye = row && viewpoint(row, !!clip.upper);
		if (!eye) {
			flush();
			continue;
		}
		const points = cues?.[j]?.[row[0]];
		const face = points && { v: V(...points).normalize(), w: points[3] };
		const involved = related.reduce(
			(w, a) =>
				Math.max(w, Math.exp(-0.5 * ((a.j - j) / (0.46 * clip.fps)) ** 2)),
			0,
		);
		run.push({
			j,
			eye,
			face,
			contact: contacts.has(j),
			strike: related.some(
				(a) =>
					a.j === j &&
					actorOf(clip, a.k) === id &&
					(a.kind === "shot" || a.kind === "attempt"),
			),
			keeperAction:
				row[1] === 2 &&
				related.some(
					(a) =>
						a.j === j &&
						actorOf(clip, a.k) === id &&
						["save", "keeper"].includes(a.kind),
				),
			touch: related.some(
				(a) =>
					a.j === j &&
					actorOf(clip, a.k) === id &&
					["pass", "attempt", "shot", "pickup", "save", "back"].includes(
						a.kind,
					),
			),
			involved,
			ball: f.b && V(...f.b),
			status: f.st,
		});
	}
	flush();
	return out;
}

export function sightAt(raw, track, index) {
	if (!raw) return null;
	const j = Math.floor(index),
		a = track[j],
		b = track[j + 1];
	if (!a) return raw;
	const q = a.q.clone();
	if (b) q.slerp(b.q, index - j);
	const rot = new Matrix4().makeRotationFromQuaternion(q);
	return describe(
		raw.position,
		rot,
		new Vector3().setFromMatrixColumn(rot, 2),
		new Vector3().setFromMatrixColumn(rot, 1),
	);
}
