import * as T from "three";
import { surface } from "./kit_boards.mjs";

const X = 20.035,
	Z = 9.895;
export function randomSequence(seed) {
	let state = seed;
	return () => {
		state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
		return state / 4294967296;
	};
}
// Staggered maple strips in court coordinates. Bake pores and fibres once;
// sampling the mip chain avoids temporal noise on the thin board joints.
function strips(g, width, height) {
	const rand = randomSequence(839313);
	const pixels = g.createImageData(width, height);
	for (let y = 0; y < height; y += 8) {
		for (let x = -Math.floor(rand() * 92); x < width; ) {
			const len = 41 + Math.floor(rand() * 124);
			const base = (rand() + rand() - 1) * 21,
				warm = (rand() - 0.5) * 8;
			const knot = rand() < 0.11 ? rand() * len : -40,
				offset = rand() * 50,
				curve = rand() * 0.07;
			for (let u = Math.max(0, -x); u < Math.min(len, width - x); u++) {
				const w = offset + Math.sin(u * curve) * 1.5;
				const m = Math.exp(-0.023 * (u - knot) ** 2);
				for (let v = 0; v < 8; v++) {
					const d = v - 3.5;
					const grain =
						Math.sin((v + w + d * m) * 3) + 0.6 * Math.cos(2.4 * v + u * 0.14);
					const value =
						base +
						grain * 3.1 +
						(rand() - 0.5) * 12 +
						(v === 0 ? -12 : 0) +
						(u === 0 ? -17 : 0) -
						m * Math.exp(-0.34 * d * d) * 55;
					const i = ((y + v) * width + x + u) * 4;
					pixels.data[i] = 205 + value + warm;
					pixels.data[i + 1] = 170 + value;
					pixels.data[i + 2] = 119 + value - warm;
					pixels.data[i + 3] = 255;
				}
			}
			x += len;
		}
	}
	g.putImageData(pixels, 0, 0);
}
function markings(g) {
	function stroke(color, width) {
		g.strokeStyle = color;
		g.lineWidth = width;
		g.setLineDash([]);
	}
	function line(x, y, u, v) {
		g.beginPath();
		g.moveTo(x, y);
		g.lineTo(u, v);
		g.stroke();
	}
	function arc(x, y, r, a = 0, b = Math.PI * 2) {
		g.beginPath();
		g.arc(x, y, r, a, b);
		g.stroke();
	}
	g.save();
	g.translate(X, Z);
	const blue = "#1857b9d8",
		red = "#a73023eb",
		green = "#006848ea",
		black = "#1d1822";
	// Shared gym markings, under the black futsal lines.
	stroke(blue, 0.052);
	g.strokeRect(-9, -4.5, 18, 9);
	stroke(red, 0.048);
	arc(0, 0, 1.8);
	for (let s = 0; s < 2; s++) {
		g.save();
		if (s) g.rotate(Math.PI);
		stroke(blue, 0.05);
		line(3, -4.5, 3, 4.5);
		g.setLineDash([0.15, 0.18]);
		for (const z of [-1, 1]) line(3, z * 4.68, 3, z * 6.28);
		stroke(red, 0.046);
		g.strokeRect(0, -7.5, 14, 15);
		g.strokeRect(8.2, -2.45, 5.8, 4.9);
		arc(8.2, 0, 1.8, Math.PI * 0.5, Math.PI * 1.5);
		arc(12.425, 0, 6.75, Math.PI * 0.56, Math.PI * 1.44);
		for (const z of [-1, 1]) {
			line(11.16, z * 6.63, 14, z * 6.63);
			for (const x of [9.4, 10.38, 11.27, 12.2]) line(x, z * 2.45, x, z * 2.6);
		}
		stroke(green, 0.038);
		for (const cx of [4.1, 11.45]) {
			g.strokeRect(cx - 3.05, -6.7, 6.1, 13.4);
			for (const z of [-1, 1]) {
				for (const shift of [1.98, 5.94])
					line(cx - 3.05, z * shift, cx + 3.05, z * shift);
				line(cx, 1.98 * z, cx, 6.7 * z);
			}
			for (const dx of [-2.59, 2.59]) line(cx + dx, -6.7, cx + dx, 6.7);
		}
		g.restore();
	}
	stroke(black, 0.086);
	g.strokeRect(-X, -Z, 2 * X, 2 * Z);
	line(0, -Z, 0, Z);
	arc(0, 0, 3);
	for (let s = 0; s < 2; s++) {
		g.save();
		if (s) g.rotate(Math.PI);
		g.translate(-X, 0);
		g.beginPath();
		g.arc(0, -1.5, 6, -Math.PI / 2, 0);
		g.lineTo(6, 1.5);
		g.arc(0, 1.5, 6, 0, Math.PI / 2);
		g.stroke();
		arc(0, -Z, 0.25, 0, Math.PI / 2);
		arc(0, Z, 0.25, -Math.PI / 2, 0);
		arc(6, 0, 0.06);
		arc(10, 0, 0.06);
		for (const z of [-1, 1]) line(10, 5 * z - 0.13, 10, 5 * z + 0.13);
		g.restore();
	}
	g.restore();
}

// Draw only the fitted bodies into a small colour buffer. Reflect across
// the court plane, then blur in screen space in the lacquer shader.
// Geometry, bone uniforms and materials remain owned by the player renderer.
function reflections(scene, material) {
	const target = new T.WebGLRenderTarget(480, 270);
	const reflected = new T.Scene(),
		copies = new Map(),
		size = new T.Vector2();
	const clear = new T.Color();
	scene.onBeforeRender = (renderer, source, view) => {
		renderer.getDrawingBufferSize(size);
		for (const actor of source.children) {
			if (!actor.material?.uniforms?.bones) continue;
			if (!copies.has(actor)) {
				const mirror = new T.Mesh(actor.geometry, actor.material);
				mirror.position.y = -0.024;
				mirror.scale.y = -1;
				mirror.frustumCulled = false;
				reflected.add(mirror);
				copies.set(actor, mirror);
			}
			copies.get(actor).visible = actor.visible;
		}
		const oldTarget = renderer.getRenderTarget();
		const alpha = renderer.getClearAlpha();
		renderer.getClearColor(clear);
		try {
			renderer.setRenderTarget(target);
			renderer.setClearColor(0, 0);
			renderer.render(reflected, view);
		} finally {
			renderer.setRenderTarget(oldTarget);
			renderer.setClearColor(clear, alpha);
		}
	};
	material.addEventListener("dispose", () => {
		target.dispose();
		reflected.clear();
		copies.clear();
		scene.onBeforeRender = () => {};
	});
	return { size, texture: target.texture };
}

// Reflect the two rows of roof lights in the lacquer. Reflections follow
// the eye, including in the low player cameras, without a second scene pass.
export function parquet(scene) {
	const w = 4096,
		h = 2048;
	const { g, map } = surface(w, h);
	strips(g, w, h);
	g.scale(w / 44.07, h / 23.79);
	g.translate(2, 2);
	markings(g);
	const material = new T.MeshBasicMaterial({ map });
	const mirror = reflections(scene, material);
	material.onBeforeCompile = (shader) => {
		shader.uniforms.viewSize = { value: mirror.size };
		shader.uniforms.reflectedBodies = { value: mirror.texture };
		shader.fragmentShader =
			"uniform vec2 viewSize; uniform sampler2D reflectedBodies;\n" +
			shader.fragmentShader;
		shader.fragmentShader = shader.fragmentShader.replace(
			"#include <map_fragment>",
			`
        #include <map_fragment>
        vec2 p = (vMapUv - 0.5) * vec2(44.07, -23.79);
        vec2 edge = vec2(22.035,11.895)-abs(p);
        float nearWall = min(edge.x,edge.y);
        vec2 toLight = vec2(mod(p.x+3.3,6.6)-3.3, abs(p.y)-8.25);
        float pool=exp(-0.057*dot(toLight,toLight));
        vec3 timber=diffuseColor.rgb;
        vec3 ambient=mix(vec3(.32,.54,.56),vec3(.92,.93,.97),smoothstep(.0,3.8,nearWall));
        ambient *= .81+.135*cos(p.x*.22)+.38*pool;
        ambient *= 1.-.44*exp(-nearWall*3.3);
        vec3 eye = cameraPosition-vec3(p.x+20.035,-.012,p.y+9.895);
        float vy=max(.13,eye.y);
        vec2 hit=p-eye.xz*(5.65/vy);
        float viewAngle=vy/max(.001,length(eye));
        float smear=1.-viewAngle;
        float fibre=timber.g-.38;
        hit+=vec2(.36,.6)*fibre;
        vec2 dist=vec2(mod(hit.x+3.3,6.6)-3.3,abs(hit.y)-10.85);
        vec2 axis=eye.xz/max(length(eye.xz),.01);
        float parallel=dot(dist,axis);
        vec2 across=dist-axis*parallel;
        float r=dot(across,across)*2.7+parallel*parallel/(.83+3.45*smear);
        float glare=(.72*exp(-3.4*r)+.28*exp(-.46*r)+.068*exp(-.08*r))* (1.-smoothstep(20.,23.,abs(hit.x)));
        vec3 sheen=vec3(.80,.91,1.)*(glare*(.55+smear)*clamp(1.+fibre,.45,1.45)+.025*smear);
        vec2 uv=gl_FragCoord.xy/viewSize+vec2(.004,.006)*fibre;
        vec2 dx=vec2(1./550.,0.);
        vec2 dy=vec2(0.,1./330.);
        vec4 mirror=.32*texture2D(reflectedBodies,uv)
            +.17*(texture2D(reflectedBodies,uv+dx)+texture2D(reflectedBodies,uv-dx)
                +texture2D(reflectedBodies,uv+dy)+texture2D(reflectedBodies,uv-dy));
        float strength=(.09+.18*smear+.25*clamp(glare,0.,1.))*smoothstep(.0,.6,nearWall);
        diffuseColor.rgb=(timber*ambient+sheen)*(1.-mirror.a*strength)+strength*mirror.rgb*mirror.rgb;
        `,
		);
	};
	const field = new T.Mesh(new T.PlaneGeometry(44.07, 23.79), material);
	field.rotation.x = -Math.PI / 2;
	field.position.set(X, -0.012, Z);
	scene.add(field);
}
