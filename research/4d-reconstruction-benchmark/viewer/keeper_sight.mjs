import { MathUtils, Quaternion, Vector3 } from "three";
import { defaultFov } from "./eyes.mjs";

const { degToRad: rad, clamp } = MathUtils;
const UP = new Vector3(0, 1, 0);
const FORWARD = new Vector3(0, 0, 1);
const radius = 0.105;

// Signed clearance from the two nearest frustum planes, including the
// angular radius of the ball. Work on the unit sphere, even at grazing angles.
function clearance(target, pan, tilt, planes) {
	const { yaw, pitch, ray, cr, sr } = target;
	const a = yaw + pan,
		b = pitch + tilt;
	const h = Math.cos(a) * ray.x + Math.sin(a) * ray.z;
	const right = Math.cos(a) * ray.z - Math.sin(a) * ray.x;
	const top = Math.cos(b) * ray.y - Math.sin(b) * h;
	const depth = Math.sin(b) * ray.y + Math.cos(b) * h;
	const side = right * cr - top * sr;
	const high = right * sr + top * cr;
	return Math.min(
		planes.sinX * depth - planes.cosX * Math.abs(side),
		planes.sinY * depth - planes.cosY * Math.abs(high),
	);
}

function measure(row, entry, shot = false) {
	const { ball, eye, status } = row;
	if (!ball || !status) return null;
	const ray = ball.clone().sub(eye.position);
	const distance = ray.length();
	if (distance <= radius + 0.06 || distance > 6) return null;
	ray.normalize();
	const v = FORWARD.clone().applyQuaternion(entry.q);
	const up = UP.clone().applyQuaternion(entry.q);
	const right = v.clone().cross(UP).normalize();
	if (right.lengthSq() < 0.99 || v.dot(ray) < -0.64) return null;
	const yaw = Math.atan2(v.z, v.x),
		pitch = Math.asin(clamp(v.y, -1, 1));
	const sr = up.dot(right),
		cr = up.dot(right.cross(v));
	// Leave spare room for the rebound and between-frame motion. Predictions
	// have lower influence than detections and use less headroom.
	// Keep more turf visible below a shot, including its projected radius.
	const padding = shot ? (status === 2 ? 12 : 10) : status === 2 ? 8 : 6;
	const margin = Math.sin(Math.asin(radius / distance) + rad(padding));
	return { yaw, pitch, sr, cr, ray, margin, weight: status === 2 ? 1 : 0.72 };
}

export function followSave(run, track, fps, fov = defaultFov, aspect = 16 / 9) {
	const events = run.flatMap((r, j) => (r.keeperAction ? [j] : []));
	return fitView(run, track, fps, fov, aspect, events, false);
}

export function followShot(run, track, fps, fov = defaultFov, aspect = 16 / 9) {
	// A faraway or missing ball cannot anchor a kick. Do not borrow the
	// nearest detected player, or bridge a cut to the next possession.
	const events = run.flatMap((r, j) =>
		r.strike &&
		r.ball &&
		r.status &&
		r.eye.position.distanceTo(r.ball) <= 3 &&
		measure(r, track[j], true)
			? [j]
			: [],
	);
	return fitView(run, track, fps, fov, aspect, events, true);
}

// Spread a violated frustum constraint over one uninterrupted actor run.
// Only rotation changes. No translation, zoom or ball displacement.
function fitView(run, track, fps, fov, aspect, events, shot) {
	if (!events.length) return track;
	const ax = rad(fov * 0.5),
		ay = Math.atan(Math.tan(ax) / aspect);
	const planes = {
		sinX: Math.sin(ax),
		cosX: Math.cos(ax),
		sinY: Math.sin(ay),
		cosY: Math.cos(ay),
	};
	const active = [];
	for (let j = 0; j < run.length; j++) {
		if (
			!events.some((k) => {
				if (!shot) return j >= k - 0.72 * fps && j <= k + 1.05 * fps;
				// Carry the gaze through the approach and early flight, not a
				// subsequent touch, missing observation or another ball segment.
				if (j < k - 0.32 * fps || j > k + 0.24 * fps) return false;
				const step = Math.sign(j - k);
				for (let i = k; i !== j; ) {
					i += step;
					if (run[i].contact || !run[i].ball || !run[i].status) return false;
				}
				return true;
			})
		)
			continue;
		const target = measure(run[j], track[j], shot);
		if (target) active.push({ j, target });
	}
	if (!active.length) return track;
	const n = run.length;
	const pan = new Float64Array(n),
		tilt = new Float64Array(n);
	const tight = MathUtils.smoothstep(rad(40) - ay, 0, rad(17));
	const sigma = (shot ? 0.165 - 0.065 * tight : 0.25 - 0.15 * tight) * fps;
	const kernel = Array.from({ length: Math.ceil(sigma * 3.5) }, (_, i) =>
		Math.exp(-0.5 * (i / sigma) ** 2),
	);
	const gradient = (j, t) => {
		const x = pan[j],
			y = tilt[j],
			eps = 0.001;
		const slack = clearance(t, x, y, planes);
		if (slack >= t.margin) return null;
		const dx =
			(clearance(t, x + eps, y, planes) - clearance(t, x - eps, y, planes)) /
			(2 * eps);
		const dy =
			(clearance(t, x, y + eps, planes) - clearance(t, x, y - eps, planes)) /
			(2 * eps);
		const magnitude =
			((t.margin - slack) * t.weight) / Math.max(0.25, dx * dx + dy * dy);
		return [dx * magnitude, dy * magnitude];
	};
	for (let pass = 0; pass < 36; pass++) {
		const changes = [];
		for (const { j, target } of active) {
			const delta = gradient(j, target);
			if (delta && Math.hypot(...delta) > 0.001) changes.push({ j, delta });
		}
		if (!changes.length) break;
		const norm = new Float64Array(n);
		for (const { j } of changes) {
			for (
				let i = Math.max(0, j - kernel.length + 1);
				i < Math.min(n, j + kernel.length);
				i++
			)
				norm[i] += kernel[Math.abs(i - j)];
		}
		for (const { j, delta } of changes) {
			for (
				let i = Math.max(0, j - kernel.length + 1);
				i < Math.min(n, j + kernel.length);
				i++
			) {
				const influence = (0.75 * kernel[Math.abs(i - j)]) / norm[j];
				pan[i] = clamp(pan[i] + influence * delta[0], -rad(80), rad(80));
				tilt[i] = clamp(tilt[i] + influence * delta[1], -rad(50), rad(50));
			}
		}
	}
	const result = track.map((entry, j) => {
		if (!pan[j] && !tilt[j]) return entry;
		const axis = FORWARD.clone().applyQuaternion(entry.q);
		const right = axis.clone().cross(UP).normalize();
		if (right.lengthSq() < 0.99) return entry;
		const pitch = Math.asin(clamp(axis.y, -1, 1));
		const rise = clamp(pitch + tilt[j], -rad(79), rad(66)) - pitch;
		const q = new Quaternion()
			.setFromAxisAngle(UP, -pan[j])
			.multiply(new Quaternion().setFromAxisAngle(right, rise))
			.multiply(entry.q)
			.normalize();
		return { ...entry, q };
	});

	// Project excess angular velocity onto both sides of each interval. This
	// also limits roll at steep viewing angles without wrapping yaw at +/-pi.
	const limit = rad(180 + 150 * tight) / fps;
	for (let pass = 0; pass < (shot ? 320 : 100); pass++) {
		let peak = 0;
		for (let k = 1; k < n; k++) {
			const j = pass % 2 ? n - k : k;
			// Moving either endpoint can activate the next interval past the
			// support of the initial kernel. Keep following that boundary.
			if (
				shot
					? result[j] === track[j] && result[j - 1] === track[j - 1]
					: !pan[j] && !tilt[j] && !pan[j - 1] && !tilt[j - 1]
			)
				continue;
			const a = result[j - 1].q,
				b = result[j].q;
			const distance = a.angleTo(b);
			if (distance <= limit) continue;
			const shift = (0.5 * (distance - limit)) / distance;
			peak = Math.max(peak, distance - limit);
			result[j - 1] = { ...result[j - 1], q: a.clone().slerp(b, shift) };
			result[j] = { ...result[j], q: b.clone().slerp(a, shift) };
		}
		if (peak < 1e-5) break;
	}
	return result;
}
