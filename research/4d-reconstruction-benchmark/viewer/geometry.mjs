import * as T from "three";
export const V = (x, y, z = 0) => new T.Vector3(x, z, y);
const clamp = (x, l, h) => Math.max(l, Math.min(x, h));
export function pts(a) {
	return Array.from({ length: 17 }, (_, j) =>
		a.slice(3 * j + 3, 3 * j + 6).map((x) => x / 1000),
	);
}
export function makeModel(scene, camera, canvas, palette) {
	const geo = new T.SphereGeometry(1, 16, 12),
		cyl = new T.CylinderGeometry(1, 1, 1, 12),
		mat = new T.MeshStandardMaterial({ roughness: 0.72 });
	const unit = new T.Vector3(0, 1, 0),
		tmp = new T.Object3D(),
		col = new T.Color();
	function inst(g, m, max) {
		const batch = new T.InstancedMesh(g, m, max);
		batch.frustumCulled = false;
		batch.count = 0;
		scene.add(batch);
		return batch;
	}
	const spheres = inst(geo, mat, 1152),
		rods = inst(cyl, mat, 780),
		shadows = inst(
			geo,
			new T.MeshBasicMaterial({
				transparent: true,
				opacity: 0.32,
				depthWrite: false,
			}),
			// Up to 32 actors, each with a body and two contact shadows, plus the ball.
			32 * 3 + 1,
		);
	function send(b, c) {
		tmp.updateMatrix();
		b.setMatrixAt(b.count, tmp.matrix);
		b.setColorAt(b.count++, col.set(c));
	}
	function orb(p, r, c, h = r, d = r, b = spheres) {
		tmp.position.copy(p);
		tmp.rotation.set(0, 0, 0);
		tmp.scale.set(r, h, d);
		send(b, c);
	}
	function rod(a, b, r, c, rr = r) {
		const dir = b.clone().sub(a);
		tmp.position.copy(a).lerp(b, 0.5);
		tmp.scale.set(r, dir.length() + 0.01, rr);
		tmp.quaternion.setFromUnitVectors(unit, dir.normalize());
		send(rods, c);
	}
	const mix = (a, b, t = 0.5) => a.clone().lerp(b, t);
	function cap(a, b, r, c) {
		rod(a, b, r, c);
		orb(a, r, c);
		orb(b, r, c);
	}
	function muscle(a, b, r, c, aspect = 1) {
		const dir = b.clone().sub(a);
		tmp.position.copy(mix(a, b));
		tmp.scale.set(r, dir.length() * 0.54, r * aspect);
		tmp.quaternion.setFromUnitVectors(unit, dir.normalize());
		send(spheres, c);
	}
	const nets = [];
	for (const s of [0, 1]) {
		const x = s * 40.07,
			sign = s ? 1 : -1,
			back = x + sign * 1.16,
			top = x + sign * 0.86,
			L = 8.395,
			R = 11.395;
		const net = [],
			seg = (a, b) => {
				net.push(a, b);
			};
		for (const y of [L, R]) {
			seg(V(x, y, 0), V(back, y, 0));
			seg(V(back, y), V(top, y, 2));
			seg(V(x, y, 2), V(top, y, 2));
		}
		for (let j = 0; j <= 18; j++) {
			const y = L + j / 6;
			seg(V(back, y), V(top, y, 2));
			seg(V(top, y, 2), V(x, y, 2));
		}
		for (let j = 0; j <= 12; j++) {
			const z = j / 6,
				u = back + ((top - back) * z) / 2;
			seg(V(u, L, z), V(u, R, z));
			for (const y of [L, R]) seg(V(x, y, z), V(u, y, z));
		}
		const grid = new T.LineSegments(
			new T.BufferGeometry().setFromPoints(net),
			new T.LineBasicMaterial({
				color: 0xc2dade,
				transparent: true,
				opacity: 0.26,
			}),
		);
		scene.add(grid);
		nets.push(grid);
	}
	function footShadow(heel, toe) {
		const load = clamp((0.16 - Math.min(heel.y, toe.y)) / 0.108, 0, 1);
		if (!load) return;
		// Move the footprint onto the lower end of the shoe as it rolls off the court.
		const pivot = clamp((heel.y - toe.y) / 0.25, -0.5, 0.5);
		tmp.position.copy(mix(heel, toe, 0.5 + pivot));
		tmp.position.y = 0.004;
		tmp.rotation.set(0, Math.atan2(toe.x - heel.x, toe.z - heel.z), 0);
		tmp.scale.set(0.083 * load, 0.007, (0.193 - 0.2 * Math.abs(pivot)) * load);
		send(shadows, "#01060b");
	}
	function player(a, shadowOnly = false, ownView = false) {
		const p = pts(a).map((q) => V(...q)),
			kit = palette[a[1]],
			socks = kit,
			shorts = a[1] === 0 ? "#0c4273" : a[1] === 1 ? "#681e29" : "#463a6d",
			skin = "#d8bb9f",
			boots = "#ecf1f8";
		const hip = mix(p[7], p[8]),
			shoulder = mix(p[1], p[2]),
			neck = mix(shoulder, p[0], 0.48);
		orb(V(hip.x, hip.z, 0.002), 0.385, "#050b14", 0.008, 0.255, shadows);
		footShadow(p[13], p[15]);
		footShadow(p[14], p[16]);
		if (shadowOnly === true) return;
		if (!ownView) {
			cap(shoulder, neck, 0.077, skin);
			const head = mix(p[0], shoulder, 0.045);
			const across = p[1].clone().sub(p[2]);
			across.y = 0;
			across.normalize();
			const face = new T.Vector3(-across.z, 0, across.x);
			orb(head.clone().addScaledVector(face, 0.105), 0.023, skin, 0.03, 0.021);
			orb(head, 0.114, skin, 0.145, 0.116);
			orb(
				head.clone().add(new T.Vector3(0, 0.071, 0)),
				0.119,
				"#242b3c",
				0.098,
				0.124,
			);
		}
		cap(mix(p[1], p[2], 0.14), mix(p[1], p[2], 0.86), 0.101, kit);
		cap(mix(hip, shoulder, 0.15), mix(hip, shoulder, 0.85), 0.129, kit);
		cap(
			mix(p[1], p[2], 0.24).lerp(hip, 0.23),
			mix(p[1], p[2], 0.76).lerp(hip, 0.23),
			0.129,
			kit,
		);
		cap(mix(hip, p[7], 0.78), mix(hip, p[8], 0.78), 0.115, shorts);
		cap(p[7], p[8], 0.107, shorts);
		for (let k = 0; k < 2; k++) {
			const a = p[1 + k],
				b = p[3 + k],
				hand = p[5 + k],
				thigh = p[7 + k],
				knee = p[9 + k],
				ankle = p[11 + k],
				heel = p[13 + k],
				toe = p[15 + k];
			cap(mix(hip, thigh, 0.61), mix(shoulder, a, 0.53), 0.1, kit);
			cap(a, b, 0.046, skin);
			muscle(a, b, 0.055, skin);
			cap(a, mix(a, b, 0.49), 0.079, kit);
			cap(b, hand, 0.035, skin);
			muscle(b, mix(b, hand, 0.89), 0.047, skin);
			orb(hand, 0.044, skin, 0.065, 0.044);
			cap(thigh, knee, 0.077, skin);
			cap(thigh, mix(thigh, knee, 0.51), 0.104, shorts);
			cap(knee, mix(knee, ankle, 0.14), 0.069, skin);
			cap(mix(knee, ankle, 0.15), ankle, 0.048, socks);
			muscle(mix(knee, ankle, 0.03), mix(knee, ankle, 0.85), 0.071, socks);
			cap(mix(knee, ankle, 0.14), mix(knee, ankle, 0.18), 0.064, boots);
			cap(ankle, heel, 0.052, boots);
			cap(heel, toe, 0.052, boots);
			cap(ankle, mix(heel, toe, 0.45), 0.06, boots);
			cap(heel, mix(heel, toe, 0.12), 0.054, shorts);
			cap(mix(heel, toe, 0.78), toe, 0.054, shorts);
		}
	}
	function angle(f, c, mode, turned = 0, pitch = 0, radius = 1) {
		const aspect = canvas.clientWidth / canvas.clientHeight;

		if (mode === "match") {
			camera.position.set(0, 0, 0);
			camera.rotation.set(0, 0, 0);
			const a = f.p,
				ar = 16 / 9,
				xx = Math.min(1, ar / aspect),
				yy = Math.min(1, aspect / ar);
			const row = (i, s, v) =>
				[0, 2, 1, 3].map((j) => s * a[i + j] + a[8 + j] * v);
			const w = row(8, 1, 0),
				z = w.slice();
			z[3] -= 0.0003;
			camera.projectionMatrix.set(
				...row(0, xx / 960, -xx),
				...row(4, -yy / 540, yy),
				...z,
				...w,
			);
			camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
		} else {
			camera.aspect = aspect;
			camera.fov = 38;
			camera.updateProjectionMatrix();
			const close = mode === "close",
				end = c.side ? 40.07 : 0,
				sgn = c.side ? -1 : 1,
				top = mode === "top";
			let [x, y] = close ? f.follow : f.focus,
				ang = Math.PI * 0.5 - (close ? 0.6 : 0.36) * sgn,
				elev = close ? 0.4 : 0.62,
				d = close ? 5.4 : 16.5;
			if (mode === "goal") {
				x = end + sgn * 3.1;
				y = 9.895;
				ang = sgn > 0 ? Math.PI - 0.13 : 0.13;
				elev = 0.32;
				d = 10.4;
			}
			if (top) {
				x = f.focus[0];
				y = 9.895;
				ang = Math.PI / 2;
				elev = 1.568;
				d = 30.5;
			}
			if (mode === "follow") {
				const m = Math.abs(x - end);
				d = 14.9 + Math.min(5, m * 0.33);
				const blend = clamp((11 - m) / 5, 0, 1);
				x += (end + sgn * 5.7 - x) * blend;
				y += (9.895 - y) * 0.4 * blend;
			}
			let anchor = top ? 0 : close ? 0.62 : 0.57;
			if (mode === "close") {
				anchor =
					f.height ?? Math.max(0.68, Math.min(2.6, f.b ? f.b[2] * 0.74 : 0.68));
			}
			if (mode === "side") {
				// Touchline camera looking perpendicular to the long axis.
				[x, y] = f.follow;
				x += sgn * Math.max(0, 2.25 - Math.abs(x - end));
				ang = ((c.motion?.touchline ?? 1) * Math.PI) / 2;
				elev = 0.24;
				d = 8.5;
				anchor = 0.86;
			}
			if (mode === "keeper") {
				// Fixed diagonal from inside the court. Both versions use the same camera.
				[x, y] = c.dynamics.keeper;
				ang = sgn > 0 ? 0.49 : Math.PI - 0.49;
				elev = 0.21;
				d = 5.45;
				anchor = 0.82;
			}
			if (mode === "gloves") {
				[x, y] = c.dynamics.keeper;
				ang = sgn > 0 ? 0 : Math.PI;
				elev = 0.16;
				d = 5.1;
				anchor = 0.86;
			}
			if (f.detail) {
				[x, y] = f.detail.center;
				ang = f.detail.angle;
				elev = 0.18;
				d = 3.48;
				anchor = 0.88;
			}
			d *= radius;
			ang += turned;
			elev = clamp(elev + pitch, 0.087, 1.569);
			const target = V(x, y, anchor);
			camera.position
				.copy(target)
				.add(
					V(
						Math.cos(ang) * Math.cos(elev) * d,
						Math.sin(ang) * Math.cos(elev) * d,
						Math.sin(elev) * d,
					),
				);
			camera.lookAt(target);
		}
		camera.updateMatrixWorld();
	}

	return { geo, cyl, rods, spheres, shadows, rod, orb, nets, player, angle };
}
