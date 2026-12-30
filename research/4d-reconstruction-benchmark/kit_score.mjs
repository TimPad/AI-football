import * as T from "three";
import { surface, text } from "./kit_boards.mjs";

import { reading } from "./kit_clock.mjs";

function abbreviate(team) {
	return (team ?? "")
		.replace(/^ФК «(.+)»$/u, "$1")
		.replace("Reservoir Dogs", "R. Dogs")
		.toLocaleUpperCase("ru");
}
function led(g, str, x, y, height, color) {
	const digits = [
		"abcdef",
		"bc",
		"abged",
		"abgcd",
		"fgbc",
		"afgcd",
		"afgecd",
		"abc",
		"abcdefg",
		"abcdfg",
	];
	g.save();
	g.translate(x, y);
	g.scale(height / 100, height / 100);
	g.translate(
		-[...str].reduce((w, v) => w + (v === ":" ? 22 : 66), -10) / 2,
		-50,
	);
	const bar = (on, x, y, vertical) => {
		g.save();
		g.translate(x, y);
		if (vertical) g.rotate(Math.PI / 2);
		g.fillStyle = on ? color : "#35262a";
		g.shadowColor = color;
		g.shadowBlur = on ? 12 : 0;
		g.beginPath();
		g.moveTo(-22, 0);
		g.lineTo(-16, -5.7);
		g.lineTo(16, -5.7);
		g.lineTo(22, 0);
		g.lineTo(16, 5.7);
		g.lineTo(-16, 5.7);
		g.closePath();
		g.fill();
		g.restore();
	};
	for (const c of str) {
		if (c === ":") {
			g.fillStyle = color;
			for (const top of [23, 65]) g.fillRect(0, top, 12, 12);
			g.translate(22, 0);
		} else {
			for (const [id, s, t, vert] of [
				["a", 28, 3, false],
				["b", 52, 26, true],
				["c", 52, 74, true],
				["d", 28, 97, false],
				["e", 4, 74, true],
				["f", 4, 26, true],
				["g", 28, 50, false],
			])
				bar(digits[Number(c)].includes(id), s, t, vert);
			g.translate(66, 0);
		}
	}
	g.restore();
}
function renderPanel(g, clubs, half, home, away, clock) {
	const shade = g.createLinearGradient(0, 0, 120, 448);
	shade.addColorStop(0, "#25303e");
	shade.addColorStop(0.55, "#090d19");
	shade.addColorStop(1, "#141d2a");
	g.fillStyle = shade;
	g.fillRect(0, 0, 1024, 448);
	g.strokeStyle = "#79878d";
	g.lineWidth = 7;
	g.strokeRect(6, 6, 1012, 436);
	g.strokeStyle = "#71838e";
	g.lineWidth = 2;
	g.strokeRect(21, 21, 982, 406);
	g.beginPath();
	g.moveTo(348, 22);
	g.lineTo(348, 426);
	g.moveTo(676, 22);
	g.lineTo(676, 426);
	g.stroke();
	if (!clock) {
		text(g, "ФУТЗАЛ", 512, 212, 80, 600, "white");
		return;
	}
	for (const i of [0, 1]) {
		const x = i ? 839 : 185;
		text(g, clubs[i], x, 77, 52, 288, "#f2f7ff");
		led(g, String(i ? away : home), x, 258, 185, "#ff4a38");
	}
	text(g, "ТАЙМ", 512, 78, 43, 265, "#f2f7ff");
	led(g, String(half), 512, 178, 98, "#ff5935");
	led(g, clock, 512, 328, 93, "#ffbb48");
}
// A compact score graphic stays in the camera when the wall is out of frame.
// Render in the same pass, after players. No changes to camera or picking.
function liveStrip(scene) {
	const sheet = surface(1120, 152);
	const material = new T.MeshBasicMaterial({
		map: sheet.map,
		transparent: true,
		depthTest: false,
		depthWrite: false,
	});
	const area = new T.Vector2();
	material.onBeforeCompile = (shader) => {
		shader.uniforms.stripSize = { value: area };
		shader.vertexShader =
			"uniform vec2 stripSize;\n" +
			shader.vertexShader.replace(
				"#include <project_vertex>",
				`
            gl_Position=vec4(vec2(-.96,.935)+vec2(uv.x,uv.y-1.)*stripSize,0.,1.);
        `,
			);
	};
	const screen = new T.Mesh(new T.PlaneGeometry(1, 1), material);
	screen.frustumCulled = false;
	screen.renderOrder = 999;
	screen.onBeforeRender = (renderer) => {
		renderer.getSize(area);
		const ratio = Math.min(0.91, Math.max(0.31, 229 / area.x));
		area.set(2 * ratio, (((2 * ratio * area.x) / area.y) * 152) / 1120);
	};
	scene.add(screen);
	return { screen, ...sheet };
}
function drawStrip(g, clubs, half, home, away, clock) {
	g.clearRect(0, 0, 1120, 152);
	g.fillStyle = "rgba(6,18,31,.94)";
	g.beginPath();
	g.roundRect(0, 0, 1120, 152, 20);
	g.fill();
	g.fillStyle = "#113a58";
	g.beginPath();
	g.roundRect(772, 0, 348, 152, [0, 20, 20, 0]);
	g.fill();
	g.fillStyle = "#f1faf9";
	g.beginPath();
	g.roundRect(272, 14, 230, 124, 11);
	g.fill();
	text(g, clubs[0], 136, 81, 62, 233, "white");
	text(g, clubs[1], 637, 81, 62, 233, "white");
	text(g, `${home}:${away}`, 387, 82, 83, 205, "#09182a");
	text(g, half === 1 ? "I" : "II", 821, 81, 60, 67, "#83dfd5");
	g.textAlign = "center";
	g.textBaseline = "middle";
	g.font = "bold 80px monospace";
	g.fillStyle = "#fff";
	g.fillText(clock, 979, 80);
}
export function scoreDisplays(scene) {
	const panel = surface(1024, 448),
		strip = liveStrip(scene);
	let previous, match;
	function setScore(clip, index) {
		const event = reading(clip.scoreboard, index);
		if (event === previous && clip === match) return;
		previous = event;
		match = clip;
		strip.screen.visible = !!event;
		if (event) {
			const [, half, h, a, seconds] = event;
			const clocks = [Math.floor(seconds / 60), seconds % 60]
				.map((t) => String(t).padStart(2, "0"))
				.join(":");
			const clubs = [clip.matchBoard?.home, clip.matchBoard?.away].map(
				abbreviate,
			);
			renderPanel(panel.g, clubs, half, h, a, clocks);
			drawStrip(strip.g, clubs, half, h, a, clocks);
			strip.map.needsUpdate = true;
		} else renderPanel(panel.g, []);
		panel.map.needsUpdate = true;
	}
	return { score: new T.MeshBasicMaterial({ map: panel.map }), setScore };
}
