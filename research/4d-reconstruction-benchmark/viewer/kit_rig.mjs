import { Matrix4, Quaternion, Vector3 } from "three";
import { pts, V } from "./geometry.mjs";

const vector = (...v) => new Vector3(...v);
const midpoint = (a, b) => a.clone().lerp(b, 0.5);
const sub = (a, b) => a.clone().sub(b);
const Y = vector(0, 1, 0);
function basis(across, up) {
	const y = up.clone().normalize();
	const z = across.clone().cross(y).normalize();
	if (z.lengthSq() < 1e-8)
		z.copy(Math.abs(y.z) < 0.9 ? vector(0, 0, 1) : vector(1, 0, 0));
	const x = y.clone().cross(z).normalize();
	return new Matrix4().makeBasis(x, y, x.clone().cross(y));
}
function at(rest, world, rotation, scale = vector(1, 1, 1)) {
	const mat = rotation.clone().scale(scale);
	return mat.setPosition(sub(world, rest.clone().applyMatrix4(mat)));
}
// A pair of landmarks determines swing but leaves axial rotation ambiguous.
// Transport the previous orientation to the current axis and relax its roll.
// Cache this in source-frame order so scrubbing never depends on play history.
function orient(matrix, local, target, pose, key) {
	if (!pose) return matrix;
	const previous = pose.from?.[key],
		next = pose.to?.[key];
	let turn = new Quaternion().setFromRotationMatrix(matrix);
	if (previous) {
		const carry = previous.clone();
		if (next) carry.slerp(next, pose.mix);
		const old = local.clone().applyQuaternion(carry);
		carry.premultiply(new Quaternion().setFromUnitVectors(old, target));
		if (pose.save) {
			const roll = carry.angleTo(turn);
			const step = Math.min(
				1 - Math.exp(-12 / pose.fps),
				5.2 / (pose.fps * Math.max(roll, 1e-6)),
			);
			turn = carry.slerp(turn, step);
		} else turn = carry;
	}
	if (pose.save) pose.save[key] = turn;
	return matrix.makeRotationFromQuaternion(turn);
}

export function rollTrack(skin, clip) {
	const cache = [];
	for (const frame of clip.frames) {
		const last = cache.at(-1),
			current = new Map();
		for (const row of frame.people) {
			const prior = last?.get(row[0]),
				save = {};
			const from = prior?.team === row[1] ? prior.save : null;
			skin(row, !!clip.upper, { from, save, fps: clip.fps });
			current.set(row[0], { team: row[1], save });
		}
		cache.push(current);
	}
	return (row, index) => {
		const j = Math.floor(index),
			prev = cache[j]?.get(row[0]),
			next = cache[j + 1]?.get(row[0]);
		if (!prev || prev.team !== row[1]) return null;
		return {
			from: prev.save,
			to: next?.team === prev.team ? next.save : null,
			mix: index - j,
		};
	};
}

function limb(a, b, p, q, base, pose, key) {
	const raw = sub(b, a),
		span = sub(q, p),
		ratio = span.length() / raw.length();
	const dir = raw.normalize();
	// Swing the limb with the torso. Scale only its longitudinal axis to match the measured segment.
	const swing = new Quaternion().setFromUnitVectors(
		dir.clone().transformDirection(base),
		span.normalize(),
	);
	const matrix = new Matrix4().makeRotationFromQuaternion(swing).multiply(base);
	orient(matrix, dir, span, pose, key);
	const stretch = new Matrix4();
	for (let i = 0; i < 3; i++)
		for (let j = 0; j < 3; j++)
			stretch.elements[4 * i + j] +=
				(ratio - 1) * dir.getComponent(i) * dir.getComponent(j);
	return at(a, p, matrix.multiply(stretch));
}

// Shared by the character and the eye camera. Local +Z points out of the
// face, +Y towards the crown. The tracked landmark is the skull centre.
export const headCenter = 0.119;
export function headRotation(
	p,
	upperBody,
	shoulder = midpoint(p[1], p[2]),
	body = sub(shoulder, midpoint(p[7], p[8])),
	chest = basis(sub(p[1], p[2]), body),
) {
	const neckDir = sub(p[0], shoulder);
	// A tracked head represents its centre, whereas the kit head joint lies at the skull base.
	const upright = neckDir
		.clone()
		.normalize()
		.lerp(body.clone().normalize(), 0.4)
		.normalize();
	if (upperBody) {
		// A backwards-leaning torso need not pull the gaze above the horizon.
		const front = vector().setFromMatrixColumn(chest, 2);
		upright.lerp(Y, 0.32);
		upright
			.addScaledVector(front, Math.max(0, 0.13 - upright.dot(front)))
			.normalize();
	}
	return basis(sub(p[1], p[2]), upright);
}

// The detector has no finger landmarks. Use the elbow plane to estimate
// forearm roll, spread it across the twist bones and keep the wrist fixed.
function relaxHand(map, bind, side, shoulder, elbow, wrist, chest) {
	const key = `hand_${side}`;
	const thumb = bind[`thumb_${side}`];
	if (!thumb) return;
	const axis = sub(wrist, elbow).normalize();
	const front = vector().setFromMatrixColumn(chest, 2);
	const flex = sub(shoulder, elbow).normalize().projectOnPlane(axis);
	const radial = sub(thumb, bind[key])
		.transformDirection(map[key])
		.projectOnPlane(axis)
		.normalize();
	// As the arm extends, rely more on the torso than on the unstable pole.
	const target = front.projectOnPlane(axis).multiplyScalar(0.55).add(flex);
	const sine = axis.dot(radial.cross(target)) / Math.max(0.42, target.length());
	const angle = 1.03 * sine;
	const origin = map[key];
	for (const [part, weight] of [
		["twist2", 0.3],
		["twist", 0.67],
		["hand", 1],
	]) {
		const turn = new Matrix4().makeRotationAxis(axis, weight * angle);
		map[`${part}_${side}`] = at(wrist, wrist, turn).multiply(origin);
	}
}

export function bindRig({ names, rest }) {
	const bind = Object.fromEntries(names.map((n, i) => [n, vector(...rest[i])]));
	const hand = /^(?:thumb2?|index2?|fingers|tips|prop|twist2?)_([LR])$/;
	const parts = names.map((n) => n.replace(hand, "forearm_$1"));
	const articulated = names.map((n) =>
		n.startsWith("twist") ? n : n.replace(hand, "hand_$1"),
	);
	return function matrices(row, upperBody = false, pose = null) {
		const p = pts(row).map((a) => V(...a));
		const root = midpoint(p[7], p[8]),
			shoulder = midpoint(p[1], p[2]),
			body = sub(shoulder, root);
		const hips = basis(sub(p[7], p[8]), body),
			chest = basis(sub(p[1], p[2]), body);
		const base = midpoint(bind.thigh_L, bind.thigh_R);
		const top = midpoint(bind.upperarm_L, bind.upperarm_R);
		const height = body.length() / (top.y - base.y);
		const pelvis = at(
			base,
			root,
			hips,
			vector(p[7].distanceTo(p[8]) / (2 * bind.thigh_L.x), height, 1),
		);
		const spine = at(
			top,
			shoulder,
			chest,
			vector(p[1].distanceTo(p[2]) / (2 * bind.upperarm_L.x), height, 1),
		);
		const headFrame = headRotation(p, upperBody, shoulder, body, chest);
		const head = at(
			bind.head.clone().addScaledVector(Y, headCenter),
			p[0],
			headFrame,
		);
		const neck = limb(
			bind.neck,
			bind.head,
			bind.neck.clone().applyMatrix4(spine),
			bind.head.clone().applyMatrix4(head),
			chest,
		);
		const map = { root: pelvis, pelvis, waist: pelvis, spine, neck, head };
		if (upperBody && bind.waist) {
			const turn = new Quaternion()
				.setFromRotationMatrix(hips)
				.slerp(new Quaternion().setFromRotationMatrix(chest), 0.38);
			map.waist = at(
				base,
				root,
				new Matrix4().makeRotationFromQuaternion(turn),
				vector(1, height, 1),
			);
		}
		for (const [i, s] of ["L", "R"].entries()) {
			const upper = `upperarm_${s}`,
				lower = `forearm_${s}`,
				wrist = `hand_${s}`;
			const thigh = `thigh_${s}`,
				shin = `shin_${s}`,
				foot = `foot_${s}`;
			map[`clavicle_${s}`] = spine;
			map[upper] = limb(
				bind[upper],
				bind[lower],
				p[1 + i],
				p[3 + i],
				chest,
				pose,
				upper,
			);
			map[lower] = limb(
				bind[lower],
				bind[wrist],
				p[3 + i],
				p[5 + i],
				chest,
				pose,
				lower,
			);
			map[wrist] = map[lower];
			if (upperBody)
				relaxHand(map, bind, s, p[1 + i], p[3 + i], p[5 + i], chest);
			map[thigh] = limb(
				bind[thigh],
				bind[shin],
				p[7 + i],
				p[9 + i],
				hips,
				pose,
				thigh,
			);
			map[shin] = limb(
				bind[shin],
				bind[foot],
				p[9 + i],
				p[11 + i],
				hips,
				pose,
				shin,
			);
			const heel = p[13 + i],
				toe = p[15 + i],
				dir = sub(toe, heel).normalize();
			const side = Y.clone().cross(dir);
			if (side.lengthSq() < 1e-7) side.setFromMatrixColumn(hips, 0);
			side.normalize();
			const vertical = dir.clone().cross(side).normalize();
			const boot = new Matrix4().makeBasis(side, vertical, dir);
			orient(boot, vector(0, 0, 1), dir, pose, foot);
			// Rest-space sole centre and length, including the front and back caps of the boot.
			const sole = vector(bind[foot].x, 0.052, 0.069);
			map[foot] = at(
				sole,
				midpoint(heel, toe),
				boot,
				vector(1, 1, (toe.distanceTo(heel) + 0.094) / 0.33),
			);
			map[`toe_${s}`] = map[foot];
		}
		if (pose?.save) return;
		const values = new Float32Array(names.length * 16);
		(upperBody ? articulated : parts).forEach((key, i) => {
			map[key].toArray(values, i * 16);
		});
		return values;
	};
}
