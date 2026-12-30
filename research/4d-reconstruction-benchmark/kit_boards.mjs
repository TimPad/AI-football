import * as T from "three";
import artwork from "tournament-logo";

// The mark is part of the engine. A replay has no dependency on an image host.
const logo = new Image();
logo.src = artwork;
await logo.decode();

export function surface(w, h) {
	const canvas = document.createElement("canvas");
	canvas.width = w;
	canvas.height = h;
	const g = canvas.getContext("2d");
	const map = new T.CanvasTexture(canvas);
	map.colorSpace = T.SRGBColorSpace;
	map.anisotropy = 8;
	return { g, map };
}

export function text(g, label, x, y, size, max, color) {
	g.font = `bold ${size}px Arial, sans-serif`;
	const fitted = Math.min(
		size,
		(size * max) / Math.max(g.measureText(label).width, 1),
	);
	g.font = `bold ${fitted}px Arial, sans-serif`;
	g.fillStyle = color;
	g.textAlign = "center";
	g.textBaseline = "middle";
	g.fillText(label, x, y);
}

function line(g, color, x1, y1, x2, y2, width) {
	g.strokeStyle = color;
	g.lineWidth = width;
	g.beginPath();
	g.moveTo(x1, y1);
	g.lineTo(x2, y2);
	g.stroke();
}

export function poster(g, data) {
	const gradient = g.createLinearGradient(0, 0, 2048, 512);
	gradient.addColorStop(0, "#033ec4");
	gradient.addColorStop(0.4, "#082563");
	gradient.addColorStop(0.65, "#091d46");
	gradient.addColorStop(1, "#08516a");
	g.fillStyle = gradient;
	g.fillRect(0, 0, 2048, 512);
	// Abstract halves of the pitch behind the two clubs.
	for (const i of [0, 1]) {
		g.save();
		if (i) {
			g.translate(2048, 512);
			g.rotate(Math.PI);
		}
		for (let r = 200; r <= 860; r += 88) {
			g.strokeStyle = "#b7eaff22";
			g.lineWidth = 3;
			g.beginPath();
			g.arc(-110, 0, r, 0, Math.PI / 2);
			g.stroke();
		}
		line(g, i ? "#59f2cc" : "#66b4ff", 0, 6, 1024, 6, 12);
		for (let n = 0; n < 3; n++)
			line(g, "#ffffff28", 12 + n * 34, 512, 202 + n * 34, 0, 12);
		g.restore();
	}
	if (!data) {
		g.drawImage(logo, 448, 64, 1152, 384);
		return;
	}
	const white = "#ffffff",
		aqua = "#8ef9dd";
	const top = `ПЕРВЕНСТВО НИУ ВШЭ ПО ФУТЗАЛУ   /   ${data.season}`;
	text(g, top, 1024, 82, 52, 1700, "#b8ddff");
	const home = data.home.toLocaleUpperCase("ru");
	const away = data.away.toLocaleUpperCase("ru");
	const size = 142;
	g.font = `bold ${size}px Arial, sans-serif`;
	const scale = Math.min(
		1,
		856 / Math.max(g.measureText(home).width, g.measureText(away).width),
	);
	text(g, home, 506, 245, size * scale, 856, white);
	text(g, away, 1542, 245, size * scale, 856, white);
	line(g, aqua, 984, 199, 1064, 279, 15);
	line(g, aqua, 1064, 199, 984, 279, 15);
	const date = `${data.date}   ·   ${data.time}`;
	text(g, date, 1024, 418, 84, 1510, aqua);
	const edge = Math.min(790, g.measureText(date).width / 2 + 68);
	line(g, "#91ddff88", 76, 414, 1024 - edge, 414, 4);
	line(g, "#91ddff88", 1024 + edge, 414, 1972, 414, 4);
}

function panel() {
	const { g, map } = surface(512, 512);
	const bg = g.createLinearGradient(0, 0, 0, 512);
	for (const [y, color] of [
		[0, "#152432"],
		[0.11, "#33495a"],
		[0.48, "#243c4e"],
		[0.78, "#1b3142"],
		[0.8, "#0b1722"],
		[1, "#101f2a"],
	])
		bg.addColorStop(y, color);
	g.fillStyle = bg;
	g.fillRect(0, 0, 512, 512);
	for (let i = 0; i < 512; i += 128) {
		g.fillStyle = "#091724a6";
		g.fillRect(i, 0, 4, 512);
		g.fillStyle = "#b4d2ec1f";
		g.fillRect(i + 4, 0, 3, 512);
		for (let j = 0; j < 128; j += 8) g.fillRect(i + j, 0, 1, 396);
		for (const y of [65, 379]) {
			g.fillStyle = "#78909c";
			g.fillRect(i + 12, y, 3, 3);
		}
	}
	for (const [y, h, fill] of [
		[12, 7, "#7da2aa"],
		[24, 5, "#c0f5ff"],
		[395, 10, "#142531"],
		[406, 3, "#36758a"],
		[492, 3, "#4f8589"],
		[502, 10, "#091722"],
	]) {
		g.fillStyle = fill;
		g.fillRect(0, y, 512, h);
	}
	map.wrapS = T.RepeatWrapping;
	return map;
}

export function roundel(scene) {
	const { g, map } = surface(1024, 1024);
	g.fillStyle = "#01267e";
	g.fillRect(0, 0, 1024, 1024);
	for (const [r, color, stroke] of [
		[502, "#bae1de", 12],
		[476, "#598ad8", 4],
	]) {
		g.beginPath();
		g.arc(512, 512, r, 0, Math.PI * 2);
		g.strokeStyle = color;
		g.lineWidth = stroke;
		g.stroke();
	}
	g.drawImage(logo, 80, 368, 864, 288);
	for (const sign of [-1, 1]) {
		const y = 512 + sign * 275;
		for (const i of [-1, 0, 1]) {
			const w = i === 0 ? 22 : 14;
			line(
				g,
				i === 0 ? "#bcfff1" : "#568be7",
				512 + 72 * i - 15,
				y + 25,
				512 + 72 * i + 15,
				y - 25,
				w,
			);
		}
	}
	const badge = new T.Mesh(
		new T.CircleGeometry(2.64, 128),
		new T.MeshBasicMaterial({
			map,
			polygonOffset: true,
			polygonOffsetFactor: -1,
			polygonOffsetUnits: -1,
		}),
	);
	badge.rotation.x = -Math.PI / 2;
	badge.position.set(20.035, -0.011, 9.895);
	scene.add(badge);
}

export function createArena(scene) {
	roundel(scene);
	const fixture = surface(2048, 512);
	const padding = panel();
	const league = surface(1024, 342);
	league.g.fillStyle = "#01267e";
	league.g.fillRect(0, 0, 1024, 342);
	league.g.drawImage(logo, 62, 21, 900, 300);
	const plane = new T.PlaneGeometry(1, 1);
	const frame = new T.MeshBasicMaterial({ color: 0x09131f });
	const ink = new T.MeshBasicMaterial({ map: fixture.map });
	const mark = new T.MeshBasicMaterial({ map: league.map });
	function wall(x, z, rotation, length, isEnd) {
		const group = new T.Group();
		group.position.set(x, 0, z);
		group.rotation.y = rotation;
		scene.add(group);
		// All faces point inward. A camera behind a goal can see through the near wall.
		function face(material, width, height, along, y, depth) {
			const object = new T.Mesh(plane, material);
			object.scale.set(width, height, 1);
			object.position.set(along, y, depth);
			group.add(object);
		}
		const texture = padding.clone();
		texture.repeat.x = isEnd ? 5 : 9;
		face(new T.MeshBasicMaterial({ map: texture }), length, 5.6, 0, 2.77, 0);
		function board(material, along, y, w, h) {
			face(frame, w + 0.18, h + 0.18, along, y, 0.042);
			face(material, w, h, along, y, 0.084);
		}
		if (isEnd) {
			board(ink, 0, 3.8, 11.0, 2.75);
		} else {
			for (const a of [-13.9, 13.9]) board(ink, a, 2.9, 13.6, 3.4);
			board(mark, 0, 2.9, 9.9, 3.3);
		}
	}
	wall(20.035, -2, 0, 44.07, false);
	wall(20.035, 21.79, Math.PI, 44.07, false);
	wall(-2, 9.895, Math.PI / 2, 23.79, true);
	wall(42.07, 9.895, -Math.PI / 2, 23.79, true);
	let last;
	return (data) => {
		const key = JSON.stringify(data ?? null);
		if (last === key) return;
		poster(fixture.g, data);
		fixture.map.needsUpdate = true;
		last = key;
	};
}
