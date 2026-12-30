import jersey from "replay/jersey.glsl";
import * as T from "three";
import surface from "./kit_appearance.glsl";
import portrait from "./kit_face.glsl";

const vertex = `
attribute vec3 original;
attribute vec4 joints,weights;
attribute vec3 flex0,flex1,flex2,flex3;
uniform mat4 bones[24];
uniform vec4 bends;
uniform float style,beard;
uniform bool cap;
varying vec3 rest, vN, albedo;
void main() {
  mat4 m=bones[int(joints.x)]*weights.x+bones[int(joints.y)]*weights.y+
         bones[int(joints.z)]*weights.z+bones[int(joints.w)]*weights.w;
  vec3 p=position+flex0*bends.x+flex1*bends.y+flex2*bends.z+flex3*bends.w;
  rest=position;albedo=original;vN=mat3(m)*normal;
  if(position.y>1.615) {
     float crown=smoothstep(1.666,1.793,position.y);
     if(style<1.5){
        vec3 h=p-vec3(0.,1.682,-.01);
        vec3 r=vec3(.081,.099,.098);
        vec3 scalp=normalize(h/r)*r;
        p+=crown*(scalp-h);
     }else if(style<2.5&&!cap){
        vec3 h=p-vec3(0.,1.684,-.011);
        vec3 r=vec3(.084,.111,.103);
        p+=.74*crown*(normalize(h/r)*r-h);
     }else if(style>2.5||cap){
        p+=normal*(cap?.009:.005)*smoothstep(1.65,1.74,position.y);
     }
  }
  if(beard>1.5 && p.y>1.54 && p.y<1.65 && p.z>0.){
    float chin=smoothstep(.018,.069,p.z)*(1.-smoothstep(1.575,1.611,p.y));
    float size=beard>2.5?.012:.004;
    p+=size*chin*vec3(normal.x*.52,-.72,.59);
  }
  gl_Position=projectionMatrix*modelViewMatrix*m*vec4(p,1.);
}`;

function bytes(str) {
	const input = atob(str);
	const arr = new Uint8Array(input.length);
	for (let i = 0; i < arr.length; i++) arr[i] = input.charCodeAt(i);
	return arr;
}
const rgb = (target, value) =>
	target.setRGB(
		((value >> 16) & 255) / 255,
		((value >> 8) & 255) / 255,
		(value & 255) / 255,
	);
const fields = [
	"jerseyColor",
	"sleeveColor",
	"shortsColor",
	"sockColor",
	"tights",
	"hairColor",
];
const stride = 24 * 12;

export function decode(data) {
	const slots = bytes(data.apparel),
		raw = bytes(data.motion),
		flex = bytes(data.flex),
		n = slots.length;
	if (raw.length !== n * stride * 2 || flex.length !== 4 * n)
		throw Error("Incomplete motion");
	const matrices = new Float32Array(n * stride);
	const frames = [];
	let l = 0;
	for (const frame of data.frames) {
		const map = new Map();
		for (const row of frame.people) {
			if (!data.looks[slots[l]]) throw Error("Missing style");
			map.set(row[0], l);
			const origin = [24, 26, 25].map((j) => (row[j] + row[j + 3]) * 0.0005);
			for (let j = 0; j < stride; j++) {
				const k = 2 * j * n + l;
				const signed = raw[k] | ((raw[k + n] << 24) >> 16);
				matrices[l * stride + j] =
					signed / 8192 + (j % 4 === 3 ? origin[(j >> 2) % 3] : 0);
			}
			l++;
		}
		frames.push(map);
	}
	if (l !== n) throw Error("Pose count mismatch");
	return { slots, frames, matrices, flex, looks: data.looks };
}

export function makePlayers(scene, _rig, vertices, indices) {
	const geometry = new T.BufferGeometry();
	const buffer = new T.InterleavedBuffer(
		new Float32Array(vertices.slice().buffer),
		29,
	);
	for (const [key, n, off] of [
		["position", 3, 0],
		["normal", 3, 3],
		["original", 3, 6],
		["joints", 4, 9],
		["weights", 4, 13],
		["flex0", 3, 17],
		["flex1", 3, 20],
		["flex2", 3, 23],
		["flex3", 3, 26],
	]) {
		geometry.setAttribute(
			key,
			new T.InterleavedBufferAttribute(buffer, n, off),
		);
	}
	geometry.setIndex(
		new T.BufferAttribute(new Uint16Array(indices.slice().buffer), 1),
	);
	const prints = new Map();
	function lettering(name) {
		if (!name) return null;
		if (!prints.has(name)) {
			const c = document.createElement("canvas");
			c.width = 512;
			c.height = 96;
			const ctx = c.getContext("2d");
			ctx.font = "900 81px Arial, sans-serif";
			ctx.textAlign = "center";
			ctx.textBaseline = "middle";
			ctx.lineJoin = "round";
			ctx.lineWidth = 11;
			ctx.strokeStyle = "#121829";
			ctx.fillStyle = "#fff";
			ctx.strokeText(name.toUpperCase(), 256, 53, 484);
			ctx.fillText(name.toUpperCase(), 256, 53, 484);
			const tex = new T.CanvasTexture(c);
			tex.premultiplyAlpha = true;
			prints.set(name, tex);
		}
		return prints.get(name);
	}
	const players = [];
	const ball = new T.SphereGeometry(1, 18, 14);
	function make() {
		const uniforms = {
			bones: { value: Array.from({ length: 24 }, () => new T.Matrix4()) },
			bends: { value: new T.Vector4() },
			style: { value: 2 },
			beard: { value: 0 },
			moustache: { value: 0 },
			cap: { value: false },
			shoulderPanel: { value: false },
			highSock: { value: true },
			ownView: { value: false },
			shirt: { value: 0 },
			shirtName: { value: null },
			hasName: { value: false },
		};
		for (const key of fields) uniforms[key] = { value: new T.Color() };
		const mat = new T.ShaderMaterial({
			uniforms,
			side: T.DoubleSide,
			vertexShader: vertex,
			fragmentShader: `${jersey}\n${portrait}\n${surface}`,
		});
		const mesh = new T.Mesh(geometry, mat);
		mesh.frustumCulled = false;
		const tuft = new T.Group();
		tuft.matrixAutoUpdate = false;
		const dark = new T.MeshStandardMaterial({ roughness: 0.89 });
		for (const [x, y, z, rx, ry, rz] of [
			[0, 1.732, -0.092, 0.074, 0.07, 0.053],
			[0, 1.768, -0.137, 0.062, 0.06, 0.064],
			[0, 1.734, -0.153, 0.049, 0.043, 0.05],
		]) {
			const lock = new T.Mesh(ball, dark);
			lock.scale.set(rx, ry, rz);
			lock.position.set(x, y, z);
			tuft.add(lock);
		}
		mesh.add(tuft);
		scene.add(mesh);
		return { mesh, uniforms, tuft, dark };
	}
	let data;
	function render(rows, _upper, owner, shirts, index, surnames) {
		for (const item of players) item.mesh.visible = false;
		const f = Math.floor(index),
			t = index - f;
		const { matrices, frames, looks, slots, flex } = data;
		rows.forEach((row, i) => {
			players[i] ??= make();
			const { mesh, uniforms: u, tuft, dark } = players[i];
			const curr = frames[f].get(row[0]),
				next = frames[f + 1]?.get(row[0]);
			const dest =
				next !== undefined && slots[next] === slots[curr] ? next : curr;
			const a = curr * stride,
				b = dest * stride;
			for (let j = 0; j < 24; j++) {
				const e = u.bones.value[j].elements;
				for (let q = 0; q < 12; q++) {
					const l = j * 12 + q;
					e[(q % 4) * 4 + (q >> 2)] =
						matrices[a + l] * (1 - t) + matrices[b + l] * t;
				}
			}
			for (let j = 0; j < 4; j++)
				u.bends.value.setComponent(
					j,
					(flex[curr * 4 + j] * (1 - t) + flex[dest * 4 + j] * t) / 255,
				);
			const [
				style,
				shirt,
				arm,
				shorts,
				socks,
				high,
				tights,
				hair,
				cap,
				panel,
				beard = 0,
				moustache = 0,
			] = looks[slots[curr]];
			u.style.value = style;
			u.beard.value = beard;
			u.moustache.value = moustache;
			u.highSock.value = !!high;
			u.cap.value = !!cap;
			u.shoulderPanel.value = !!panel;
			[shirt, arm, shorts, socks, tights, hair].forEach((value, k) => {
				rgb(u[fields[k]].value, value);
			});
			tuft.visible = style === 3 && row !== owner;
			if (tuft.visible) {
				tuft.matrix.copy(u.bones.value[17]);
				tuft.matrixWorldNeedsUpdate = true;
				dark.color.setHex(hair);
			}
			u.ownView.value = row === owner;
			const number = shirts?.[i];
			u.shirt.value = number == null ? 0 : Number(`1${number}`);
			const print = number == null ? null : lettering(surnames?.[i]);
			u.shirtName.value = print;
			u.hasName.value = !!print;
			mesh.visible = true;
		});
	}
	render.dispose = () => {
		for (const t of prints.values()) t.dispose();
		prints.clear();
		data = null;
	};
	render.prepare = (clip) => {
		render.dispose();
		data = decode(clip);
	};
	return render;
}
