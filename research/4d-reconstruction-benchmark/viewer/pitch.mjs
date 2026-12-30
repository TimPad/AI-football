import * as T from "three";
import { V } from "./geometry.mjs";

export function addPitch(scene, width = 4096) {
	const floorTex = document.createElement("canvas");
	floorTex.width = width;
	floorTex.height = width / 2;
	const fl = floorTex.getContext("2d");
	fl.scale(width / 44.07, width / 2 / 23.79);
	fl.translate(2, 2);
	fl.fillStyle = "#101e2b";
	fl.fillRect(-2, -2, 44.07, 23.79);
	for (let i = 0; i < 40; i++) {
		fl.fillStyle = i % 2 ? "#205057" : "#214e57";
		fl.fillRect((i * 40.07) / 40, 0, 40.07 / 40 + 0.01, 19.79);
	}
	fl.lineWidth = 0.014;
	fl.strokeStyle = "#ffffff16";
	for (let i = 1; i < 40; i++) {
		fl.beginPath();
		fl.moveTo(i, 0);
		fl.lineTo(i, 19.79);
		fl.stroke();
	}
	for (let i = 1; i < 20; i++) {
		fl.beginPath();
		fl.moveTo(0, i);
		fl.lineTo(40.07, i);
		fl.stroke();
	}
	fl.lineWidth = 0.071;
	fl.strokeStyle = "#bae1de";
	fl.strokeRect(0, 0, 40.07, 19.79);
	function circle(x, y, r) {
		fl.beginPath();
		fl.arc(x, y, r, 0, Math.PI * 2);
		fl.stroke();
	}
	fl.beginPath();
	fl.moveTo(20.035, 0);
	fl.lineTo(20.035, 19.79);
	fl.stroke();
	circle(20.035, 9.895, 3);
	circle(20.035, 9.895, 0.09);
	for (let i = 0; i < 2; i++) {
		fl.save();
		if (i) {
			fl.translate(40.07, 0);
			fl.scale(-1, 1);
		}
		fl.beginPath();
		fl.arc(0, 8.395, 6, -Math.PI / 2, 0);
		fl.lineTo(6, 11.395);
		fl.arc(0, 11.395, 6, 0, Math.PI / 2);
		fl.stroke();
		circle(6, 9.895, 0.085);
		circle(10, 9.895, 0.075);
		fl.restore();
	}
	const tex = new T.CanvasTexture(floorTex);
	tex.colorSpace = T.SRGBColorSpace;
	tex.anisotropy = 4;
	const field = new T.Mesh(
		new T.PlaneGeometry(44.07, 23.79),
		new T.MeshBasicMaterial({ map: tex }),
	);
	field.rotation.x = -Math.PI / 2;
	field.position.copy(V(20.035, 9.895, -0.012));
	scene.add(field);
}
