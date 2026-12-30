import * as T from "three";
import { poster, roundel, surface } from "./kit_boards.mjs";
import { parquet, randomSequence } from "./kit_parquet.mjs";
import { scoreDisplays } from "./kit_score.mjs";

const X = 20.035,
	Z = 9.895,
	radius = Z + 2,
	base = 2.7,
	rise = 7.8;
export function stripedGoal(x, rod) {
	const white = 0xefece3,
		black = 0x20242b;
	for (const z of [8.395, 11.395]) {
		for (let i = 0; i < 10; i++)
			rod(
				new T.Vector3(x, i / 5, z),
				new T.Vector3(x, (i + 1) / 5, z),
				0.045,
				i % 2 ? black : white,
			);
	}
	for (let i = 0; i < 15; i++)
		rod(
			new T.Vector3(x, 2, 8.35 + i * 0.206),
			new T.Vector3(x, 2, 8.35 + (i + 1) * 0.206),
			0.045,
			i % 2 ? white : black,
		);
}
function glow(g, x, y, w, h, core, edge) {
	g.save();
	g.translate(x, y);
	g.scale(w, h);
	const fall = g.createRadialGradient(0, 0, 0, 0, 0, 1);
	fall.addColorStop(0, core);
	fall.addColorStop(1, edge);
	g.fillStyle = fall;
	g.fillRect(-1, -1, 2, 2);
	g.restore();
}
function fixture(g, x, y) {
	glow(g, x, y + 36, 192, 199, "#25cfd37a", "#25cfd300");
	glow(g, x, y, 93, 76, "#c5f8ff8a", "#367f9c00");
	g.fillStyle = "#233846";
	g.fillRect(x - 19, y - 7, 38, 10);
	g.fillStyle = "#fff";
	g.shadowBlur = 18;
	g.shadowColor = "#bafcff";
	g.beginPath();
	g.ellipse(x, y + 3, 15, 4, 0, 0, Math.PI * 2);
	g.fill();
	g.shadowBlur = 0;
}
function membrane(end) {
	const w = 2048,
		h = 1024;
	const { g, map } = surface(w, h);
	const rand = randomSequence(end ? 238 : 555),
		seams = end ? 12 : 21;
	const grad = g.createLinearGradient(0, 0, 0, h);
	for (const [t, col] of [
		[0, "#a69882"],
		[0.28, "#d1bda0"],
		[0.419, "#d1bda7"],
		[0.425, "#0a3f44"],
		[0.46, "#06494e"],
		[0.676, "#00444a"],
		[0.73, "#003337"],
		[0.746, "#00282f"],
		[0.758, "#035459"],
		[0.9, "#034349"],
		[0.982, "#002226"],
		[0.987, "#87908c"],
		[1, "#57544a"],
	])
		grad.addColorStop(t, col);
	g.fillStyle = grad;
	g.fillRect(0, 0, w, h);
	for (let i = 0; i < seams; i++) {
		const step = w / seams,
			x = i * step;
		const seam = g.createLinearGradient(x, 0, x + step, 0);
		for (const [u, c] of [
			[0, "#031e2270"],
			[0.012, "#00051150"],
			[0.025, "#10272b32"],
			[0.12, "#2528191d"],
			[0.38, "#c3d4c50c"],
			[0.82, "#0d232709"],
			[0.97, "#000b1819"],
			[0.99, "#d2f2ef1c"],
			[1, "#02101d50"],
		])
			seam.addColorStop(u, c);
		g.fillStyle = seam;
		g.fillRect(x, 0, step + 1, h);
		for (let j = 0; j < 52; j++) {
			const along = x + step * rand(),
				sign = rand() > 0.5 ? 1 : -1;
			const y = j % 3 === 0 ? 435 : j % 3 === 1 ? 768 : 1003;
			const len = sign * (16 + rand() * 112);
			g.fillStyle = j % 2 ? "#001b2719" : "#d6f1f00b";
			g.beginPath();
			g.moveTo(along, y);
			g.quadraticCurveTo(
				along + 1,
				y + len * 0.6,
				along + rand() * 16 - 8,
				y + len,
			);
			g.lineTo(along + rand() * 6, y);
			g.fill();
		}
	}
	for (const x of [0, w]) glow(g, x, 820, 215, 872, "#000914bf", "#00091400");
	if (end) {
		for (const x of [432, 1616]) fixture(g, x, 493);
		g.fillStyle = "#204446";
		g.fillRect(1000, 628, 48, 53);
		g.fillStyle = "#0c1f24";
		g.fillRect(1003, 631, 42, 47);
		glow(g, w / 2, 995, 230, 130, "#000b12aa", "#000b1200");
	} else {
		for (let i = -3; i < 3; i++) {
			const x = 1024 + (6.6 * i * 2048) / 44.07;
			g.strokeStyle = "#202428aa";
			g.lineWidth = 1.6;
			g.beginPath();
			g.moveTo(x, 491);
			g.quadraticCurveTo(x + 136, 525, x + 307, 491);
			g.stroke();
		}
		for (let i = -3; i <= 3; i++) fixture(g, 1024 + (i * 6.6 * w) / 44.07, 491);
		for (const x of [558, 1490]) {
			glow(g, x, 927, 84, 160, "#001316fb", "#00131600");
			g.fillStyle = "#002730";
			g.beginPath();
			g.roundRect(x - 52, 789, 104, 224, [52, 52, 1, 1]);
			g.fill();
			g.fillStyle = "#137276";
			g.fillRect(x - 30, 830, 60, 172);
			g.fillStyle = "#065556";
			g.fillRect(x - 28, 838, 56, 159);
			g.fillStyle = "#042d34";
			g.fillRect(x - 20, 870, 40, 26);
			g.fillStyle = "#c6f7e8";
			g.fillRect(x - 13, 839, 26, 10);
			g.fillRect(x + 10, 923, 14, 4);
		}
	}
	return new T.MeshBasicMaterial({ map });
}
// Inside faces only. Behind-goal and overhead cameras pass through the shell.
function shell(scene) {
	const longitudinal = membrane(false),
		short = membrane(true);
	for (const i of [0, 1]) {
		const geometry = new T.PlaneGeometry(44.07, 1, 1, 48);
		const { position, uv } = geometry.attributes;
		for (let j = 0; j < position.count; j++) {
			const v = uv.getY(j);
			const theta = (Math.max(0, (v - 0.25) / 0.75) * Math.PI) / 2;
			const y =
				v <= 0.25
					? -0.024 + ((base + 0.024) * v) / 0.25
					: base + rise * Math.sin(theta);
			position.setY(j, y);
			position.setZ(j, radius * (1 - Math.cos(theta)));
		}
		const side = new T.Mesh(geometry, longitudinal);
		side.position.set(X, 0, i ? 21.79 : -2);
		side.rotation.y = i * Math.PI;
		scene.add(side);
		const cap = new T.PlaneGeometry(2 * radius, 1, 96, 1);
		const p = cap.attributes.position,
			tex = cap.attributes.uv;
		for (let j = 0; j < p.count; j++) {
			const h =
				base + rise * Math.sqrt(Math.max(0, 1 - (p.getX(j) / radius) ** 2));
			const y = tex.getY(j) ? h : -0.024;
			p.setY(j, y);
			tex.setY(j, Math.max(0, y) / (base + rise));
		}
		const end = new T.Mesh(cap, short);
		end.position.set(i ? 42.07 : -2, 0, Z);
		end.rotation.y = i ? -Math.PI / 2 : Math.PI / 2;
		scene.add(end);
	}
}
export function createHall(scene) {
	parquet(scene);
	roundel(scene);
	shell(scene);
	const { score, setScore } = scoreDisplays(scene);
	const fixture = surface(2048, 512);
	const plane = new T.PlaneGeometry(1, 1);
	const ink = new T.MeshBasicMaterial({ map: fixture.map });
	const frame = new T.MeshBasicMaterial({ color: 0x101a22 });
	const trim = new T.MeshBasicMaterial({ color: 0xadbab6 });
	const shade = new T.MeshBasicMaterial({ color: 0x001d22 });
	function boards(x, z, rotation, end) {
		const group = new T.Group();
		group.position.set(x, 0, z);
		group.rotation.y = rotation;
		scene.add(group);
		function face(material, width, height, along, y, depth) {
			const object = new T.Mesh(plane, material);
			object.scale.set(width, height, 1);
			object.position.set(along, y, depth);
			group.add(object);
		}
		function sign(mat, a, y, w, h, depth) {
			face(shade, w + 0.22, h + 0.18, a + 0.05, y - 0.085, depth - 0.055);
			face(trim, w + 0.1, h + 0.1, a, y, depth - 0.034);
			face(frame, w + 0.064, h + 0.064, a, y, depth - 0.012);
			face(mat, w, h, a, y, depth);
		}
		if (end) {
			for (const a of [-6.1, 6.1]) sign(ink, a, 0.86, 6.32, 1.58, 0.14);
		} else {
			for (const a of [-15.95, 15.95]) sign(ink, a, 1.26, 9.28, 2.32, 0.14);
			sign(ink, 0, 1.38, 10.12, 2.53, 0.14);
			sign(score, 0, 4.0, 5.6, 2.45, 0.82);
		}
	}
	boards(X, -2, 0, false);
	boards(X, 21.79, Math.PI, false);
	boards(-2, Z, Math.PI / 2, true);
	boards(42.07, Z, -Math.PI / 2, true);
	let last;
	function setFixture(data) {
		const key = JSON.stringify(data ?? null);
		if (key === last) return;
		poster(fixture.g, data);
		fixture.map.needsUpdate = true;
		last = key;
	}
	return { setFixture, setScore };
}
