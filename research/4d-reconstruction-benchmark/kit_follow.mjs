// A trailing camera should follow the run, without copying each shoulder swing.
// The window is symmetric and bounded by continuous observations of this actor.
export function followCamera(clip) {
	const ids = atob(clip.apparel);
	let pos = 0;
	const tracks = clip.frames.map((frame) => {
		const people = new Map();
		for (const row of frame.people) {
			const centre = [0, 1, 2].map(
				(j) => (row[j + 6] + row[j + 9] + row[j + 24] + row[j + 27]) * 0.00025,
			);
			const dx = row[6] - row[9],
				dz = row[7] - row[10];
			const length = Math.max(1, Math.hypot(dx, dz));
			people.set(row[0], {
				centre,
				dx: -dz / length,
				dz: dx / length,
				id: ids.charCodeAt(pos++),
			});
		}
		return people;
	});
	const radius = Math.ceil(0.25 * clip.fps);
	function anchor(at, slot) {
		const ref = tracks[at]?.get(slot);
		if (!ref) return null;
		if (ref.cached) return ref.cached;
		let vx = ref.dx,
			vz = ref.dz,
			weight = 1;
		const c = ref.centre.slice();
		for (const sign of [-1, 1]) {
			let prev = ref;
			for (let i = 1; i <= radius; i++) {
				const item = tracks[at + sign * i]?.get(slot);
				if (
					!item ||
					item.id !== ref.id ||
					Math.hypot(...item.centre.map((x, j) => x - prev.centre[j])) > 0.72
				)
					break;
				const t = i / clip.fps,
					w = Math.exp(-0.5 * (t / 0.111) ** 2),
					u = Math.exp(-0.5 * (t / 0.058) ** 2);
				vx += item.dx * w;
				vz += item.dz * w;
				for (let j = 0; j < 3; j++) c[j] += item.centre[j] * u;
				weight += u;
				prev = item;
			}
		}
		const l = Math.hypot(vx, vz);
		ref.cached = {
			x: l > 0.15 ? vx / l : ref.dx,
			z: l > 0.15 ? vz / l : ref.dz,
			y: c[2] / weight,
			id: ref.id,
		};
		return ref.cached;
	}
	return (slot, index) => {
		const at = Math.floor(index),
			t = index - at;
		const a = anchor(at, slot),
			b = anchor(at + 1, slot);
		if (!a || !b || a.id !== b.id) return a;
		return {
			x: a.x + (b.x - a.x) * t,
			z: a.z + (b.z - a.z) * t,
			y: a.y + (b.y - a.y) * t,
		};
	};
}

// A profile is local to one linked track, even for visually identical kits.
// Keep its first available playback ID through a slot exchange. Split profiles
// sharing one slot take distinct IDs. The source rows and tags stay untouched.
export function playbackFrames(data) {
	const slots = atob(data.apparel),
		muted = new Set(data.muted);
	const assigned = new Map(),
		reserved = new Set();
	let pos = 0,
		spare = 0;
	for (const frame of data.frames)
		for (const row of frame.people) spare = Math.max(spare, row[0] + 1);
	return data.frames.map((frame) => {
		const tags = {},
			seen = new Set();
		const people = frame.people.map((row) => {
			const key = slots.charCodeAt(pos++);
			if (!assigned.has(key)) {
				const actor = reserved.has(row[0]) ? spare++ : row[0];
				assigned.set(key, actor);
				reserved.add(actor);
			}
			const actor = assigned.get(key);
			if (seen.has(actor)) throw Error("Non-unique linked track");
			seen.add(actor);
			const tag = frame.tags?.[row[0]];
			if (Number.isInteger(tag) && !muted.has(key)) tags[actor] = tag;
			return actor === row[0] ? row : [actor, ...row.slice(1)];
		});
		return { ...frame, people, tags };
	});
}
