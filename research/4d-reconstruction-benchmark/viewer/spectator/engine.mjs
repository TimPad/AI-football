import rig from "kit-skeleton";
import triangles from "kit-triangles";
import vertices from "kit-vertices";
import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { makeModel, V } from "../geometry.mjs";
import shader from "../kit.glsl";
import { makePlayers } from "../kit_view.mjs";
import { addPitch } from "../pitch.mjs";
import { frameLabels, playerLabels } from "./labels.mjs";
import {
	firstPerson,
	subjectKey,
	subjectActor,
	nearest,
	pick,
	playerList,
	proximity,
} from "./first_person.mjs";

const clamp = T.MathUtils.clamp;
const lerp = T.MathUtils.lerp;
function at(clip, time) {
	const pos = Math.min(time * clip.fps, clip.frames.length - 1);
	const a = clip.frames[Math.floor(pos)],
		b = clip.frames[Math.ceil(pos)],
		t = pos % 1;
	if (!t) return a;
	// Only bridge consecutive observations of the same anonymous actor.
	const next = new Map(b.people.map((row) => [row[0], row]));
	const people = a.people.map((row) => {
		const end = next.get(row[0]);
		if (!end || row[1] !== end[1]) return row;
		return row.map((x, i) => (i < 3 ? x : lerp(x, end[i], t)));
	});
	return {
		people,
		focus: a.focus.map((x, i) => lerp(x, b.focus[i], t)),
		b: a.b && b.b ? a.b.map((x, i) => lerp(x, b.b[i], t)) : a.b,
	};
}

export function create(
	canvas,
	onFree,
	onPick,
	onHeight,
	layer,
	byPerson = false,
) {
	function pickActor(id) {
		onPick(byPerson ? subjectKey(clip.frames[Math.floor(index)], id) : id);
	}
	const labels = layer && playerLabels(layer, pickActor, byPerson);
	let guesses = false;
	let width = 0,
		heightPx = 0;
	const renderer = new T.WebGLRenderer({
		canvas,
		antialias: true,
		alpha: false,
	});
	const scene = new T.Scene();
	scene.background = new T.Color(0x10232b);
	const camera = new T.PerspectiveCamera(42, 1, 0.045, 125);
	const pov = new T.PerspectiveCamera(70, 1, 0.045, 125);
	let look,
		players,
		selected,
		index,
		angle = 112,
		lastHeight;
	const controls = new OrbitControls(camera, canvas);
	controls.minDistance = 0.55;
	controls.maxDistance = 60;
	controls.maxPolarAngle = Math.PI / 2 - 0.001;
	controls.screenSpacePanning = false;
	controls.panSpeed = 0.85;
	controls.zoomSpeed = 1.35;
	controls.rotateSpeed = 0.75;
	const sun = new T.DirectionalLight(0xfff9e9, 2.1);
	sun.position.set(-5, 12, 6);
	scene.add(sun, new T.HemisphereLight(0xfffffa, 0xb7d2ef, 1.9));
	addPitch(scene, 2048);
	const { spheres, rods, shadows, rod, player, nets } = makeModel(
		scene,
		camera,
		canvas,
		[],
	);
	for (const x of [0, 40.07]) {
		for (const y of [8.395, 11.395]) rod(V(x, y), V(x, y, 2), 0.045, 0xe6f8fc);
		rod(V(x, 8.35, 2), V(x, 11.44, 2), 0.045, 0xe6f8fc);
	}
	spheres.visible = false;
	const actors = makePlayers(scene, rig, vertices, triangles, shader);
	const ball = new T.Mesh(
		new T.SphereGeometry(0.135, 24, 16),
		new T.MeshStandardMaterial({ color: 0xffe665, emissive: 0x624311 }),
	);
	const marker = new T.Mesh(
		new T.RingGeometry(0.239, 0.275, 40),
		new T.MeshBasicMaterial({ color: 0xffed87 }),
	);
	marker.rotation.x = -Math.PI / 2;
	scene.add(ball, marker);
	let clip,
		frame,
		mode = "follow",
		busy = false;
	const target = controls.target;
	const eye = camera.position;
	function paint() {
		if (!frame || busy) return;
		busy = true;
		const wide = clamp(1.48 / camera.aspect, 1, 1.6);
		const [x, y, z] = frame.focus;
		const sign = clip.side ? 1 : -1;
		controls.enabled = mode !== "eyes";
		const visibleId = byPerson
			? subjectActor(clip.frames[Math.floor(index)], selected)
			: selected;
		const owner =
			mode === "eyes"
				? look(frame, index, visibleId, camera.aspect, angle)
				: null;
		const height = owner ? Math.round(pov.position.y * 20) / 20 : null;
		if (mode !== "back" && height !== lastHeight) {
			onHeight(height);
			lastHeight = height;
		}
		const badges = frameLabels(clip, index, guesses);
		const shirts =
			badges && frame.people.map((row) => badges.get(row[0])?.number);
		const surnames =
			clip.backText && badges
				? frame.people.map((row) => badges.get(row[0])?.surname)
				: null;
		actors(frame.people, clip.upper, owner, shirts, index, surnames);
		marker.visible = !!frame.b && !owner;
		ball.scale.setScalar(owner ? 0.105 / 0.135 : 1);
		if (owner) {
			for (const grid of nets) grid.material.opacity = 0.19;
			renderer.render(scene, pov);
			labels?.draw(frame, pov, owner, width, heightPx, badges, clip.namedOnly);
			busy = false;
			return;
		}
		if (mode !== "free") {
			target.copy(V(x, y, z));
			if (mode === "back") {
				const row = frame.people.find((r) => r[0] === visibleId);
				if (row) {
					const joint = (i) =>
						V(...row.slice(3 + i * 3, 6 + i * 3).map((v) => v / 1000));
					const shoulders = joint(1).lerp(joint(2), 0.5);
					const up = shoulders.clone().sub(joint(7).lerp(joint(8), 0.5));
					const front = joint(1).sub(joint(2)).cross(up).normalize();
					target.copy(shoulders).addScaledVector(up, -0.45);
					eye.copy(target).addScaledVector(front, -2.5 * wide);
					eye.y = Math.max(target.y + 0.12, eye.y);
				} else
					eye.copy(V(x - sign * 6 * wide, y + 10.4 * wide, z + 6.2 * wide));
			}
			if (mode === "top") eye.copy(V(x, y + 0.07, 21 * wide));
			if (mode === "follow" || mode === "eyes")
				eye.copy(V(x - sign * 6 * wide, y + 10.4 * wide, z + 6.2 * wide));
			if (mode === "goal") {
				eye.copy(V(clip.side ? 44 : -4, 9.895, 3.35));
			}
			camera.fov = mode === "goal" ? 64 : 44;
			camera.updateProjectionMatrix();
		}
		const before = target.clone();
		target.clamp(V(-3, -3, 0), V(43, 23, 6));
		eye.add(target.clone().sub(before));
		eye.y = Math.max(eye.y, 0.14);
		target.y = Math.min(target.y, eye.y - 0.07);
		controls.update();
		for (const grid of nets)
			grid.material.opacity = mode === "goal" ? 0.105 : 0.23;
		if (mode === "back") {
			const h = visibleId === null ? null : Math.round(eye.y * 20) / 20;
			if (h !== lastHeight) {
				onHeight(h);
				lastHeight = h;
			}
		}
		renderer.render(scene, camera);
		labels?.draw(frame, camera, null, width, heightPx, badges, clip.namedOnly);
		busy = false;
	}
	function free() {
		mode = "free";
		onFree([eye.x, eye.z, eye.y]);
	}
	function resize() {
		const w = canvas.clientWidth,
			h = canvas.clientHeight;
		if (!w || !h) return;
		width = w;
		heightPx = h;
		renderer.setPixelRatio(
			Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(2300000 / (w * h))),
		);
		renderer.setSize(w, h, false);
		camera.aspect = w / h;
		camera.updateProjectionMatrix();
		paint();
	}
	function seek(t) {
		frame = at(clip, t);
		index = Math.min(t * clip.fps, clip.frames.length - 1);
		shadows.count = 0;

		for (const row of frame.people) player(row, true);
		shadows.instanceMatrix.needsUpdate = true;
		if (shadows.instanceColor) shadows.instanceColor.needsUpdate = true;
		ball.visible = marker.visible = !!frame.b;
		if (frame.b) {
			ball.position.copy(V(...frame.b));
			marker.position.copy(V(frame.b[0], frame.b[1], 0.018));
		}
		paint();
	}
	function key(e) {
		if (mode === "eyes") return;
		const shift = e.shiftKey ? 1.5 : 0.4;
		const dir = target.clone().sub(eye);
		dir.y = 0;
		dir.normalize();
		const right = V(-dir.z, dir.x);
		const delta = {
			w: dir,
			s: dir.clone().negate(),
			a: right.clone().negate(),
			d: right,
			q: V(0, 0, -1),
			e: V(0, 0, 1),
		}[e.code.replace("Key", "").toLowerCase()];
		if (!delta || e.ctrlKey || e.metaKey || e.altKey) return;
		e.preventDefault();
		free();
		eye.addScaledVector(delta, shift);
		if (!delta.y) target.addScaledVector(delta, shift);
		paint();
		free();
	}
	let tap;
	function down(e) {
		if (!e.isPrimary) {
			tap = null;
			return;
		}
		tap = e.button === 0 ? [e.clientX, e.clientY] : null;
		canvas.focus({ preventScroll: true });
	}
	function click(e) {
		if (
			!tap ||
			!frame ||
			mode === "eyes" ||
			Math.hypot(e.clientX - tap[0], e.clientY - tap[1]) > 5
		)
			return;
		const box = canvas.getBoundingClientRect();
		const id = pick(
			frame,
			camera,
			box,
			e.clientX - box.left,
			e.clientY - box.top,
		);
		tap = null;
		if (id !== null) pickActor(id);
	}
	canvas.addEventListener("pointerdown", down);
	canvas.addEventListener("click", click);
	function moved() {
		if (busy) return;
		free();
		queueMicrotask(() => {
			if (frame) paint();
		});
	}
	controls.addEventListener("change", moved);
	canvas.addEventListener("keydown", key);
	const observer = new ResizeObserver(resize);
	observer.observe(canvas);
	resize();
	return {
		load(data) {
			labels?.reset();
			clip = { ...data, actions: proximity(data) };
			actors.prepare(clip);
			players = playerList(clip, byPerson);
			look = firstPerson(pov, clip);
			selected = null;
			mode = "follow";
			seek(0);
			return players;
		},
		watch(value, id, fov, legacy = false) {
			const source = clip.frames[Math.floor(index)];
			if (legacy && id !== null) {
				const original = playerList(clip).find((a) => a.id === id);
				if (!original) return null;
				id = subjectKey(clip.frames[Math.floor(original.start * clip.fps)], id);
			}
			if (id === null) {
				const named = frame.people.filter(
					([actor]) => subjectKey(source, actor) < 0,
				);
				const active =
					value === "back" && named.length
						? { ...frame, people: named }
						: frame;
				id = active.people.length
					? subjectKey(source, nearest(active, players))
					: players[0]?.id;
			}
			const person = players.find((p) => p.id === id);
			if (!person) return null;
			selected = id;
			mode = value;
			angle = fov;
			const start = subjectActor(source, id) === null ? person.start : null;
			if (start !== null) seek(start);
			else paint();
			return { id, start };
		},
		eyes(id, fov) {
			selected = id ?? nearest(frame, players);
			mode = "eyes";
			angle = fov;
			paint();
			return selected;
		},
		seek,
		guesses(value) {
			guesses = value;
			paint();
		},
		back(id) {
			selected = id;
			mode = "back";
			paint();
		},
		preset(value) {
			mode = value;
			paint();
			if (value === "free") free();
		},
		move(index, metres) {
			eye.setComponent([0, 2, 1][index], metres);
			mode = "free";
			paint();
			free();
		},
		destroy() {
			actors.dispose();
			labels?.reset();
			frame = null;
			observer.disconnect();
			controls.dispose();
			canvas.removeEventListener("keydown", key);
			canvas.removeEventListener("pointerdown", down);
			canvas.removeEventListener("click", click);
			const resources = new Set();
			scene.traverse((obj) => {
				if (obj.isInstancedMesh) resources.add(obj);
				if (obj.geometry) resources.add(obj.geometry);
				if (obj.material) resources.add(obj.material);
				if (obj.material?.map) resources.add(obj.material.map);
			});
			for (const res of resources) res.dispose();
			renderer.dispose();
		},
	};
}
