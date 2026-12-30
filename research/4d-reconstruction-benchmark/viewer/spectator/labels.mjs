import { V } from "../geometry.mjs";

// Use the same one-based, episode-local number as playerList and shared POV links.
// Public packs carry only frame-local confirmed labels. Local reviews can opt into suggestions.
export function frameLabels(clip, index, guesses = false) {
	const tags = clip.frames[Math.floor(index)]?.tags;
	if (!tags || !clip.roster) return null;
	const badges = new Map();
	for (const [id, key] of Object.entries(tags)) {
		const value = clip.roster[key];
		if (!value || (value.guess && !guesses)) continue;
		const number = /^[0-9]{1,3}$/.test(value.number ?? "")
			? value.number
			: null;
		const name = [number ? "№" + number : "", value.surname]
			.filter(Boolean)
			.join(" ");
		if (!name) continue;
		const prefix = value.guess ? "≈ " : "";
		// A speculative identity must never be printed on the shirt.
		badges.set(Number(id), {
			name: prefix + name,
			short: prefix + (number ? "№" + number : name),
			number: value.guess ? null : number,
			surname: clip.backText && !value.guess && number ? value.surname : null,
		});
	}
	return badges;
}

function screen(point, camera, w, h) {
	const p = point.project(camera);
	if (!(Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1 && Math.abs(p.z) <= 1))
		return null;
	return { x: ((1 + p.x) * w) / 2, y: ((1 - p.y) * h) / 2 };
}

export function layout(frame, camera, owner, w, h, badges, namedOnly = false) {
	const heads = [];
	for (const row of frame.people) {
		if (row[0] === owner?.[0]) continue;
		const head = V(row[3] / 1000, row[4] / 1000, row[5] / 1000);
		const depth = -head.clone().applyMatrix4(camera.matrixWorldInverse).z;
		if (depth <= camera.near) continue;
		const pt = screen(head, camera, w, h);
		if (!pt) continue;
		const radius = (0.1 * h * camera.projectionMatrix.elements[5]) / depth;
		heads.push({ ...pt, id: row[0], team: row[1], r: Math.max(5, radius) });
	}
	const reserved = [...heads];
	const ball = frame.b && screen(V(...frame.b), camera, w, h);
	if (ball) reserved.push({ ...ball, r: 12 });
	const placed = [];
	// Consistent ordering prevents labels trading places as players pass each other.
	for (const p of heads.sort((a, b) => a.id - b.id)) {
		const bottom = p.y - p.r - 5;
		const badge = badges?.get(p.id);
		if (namedOnly && !badge) continue;
		const narrow = badge ? Math.max(52, 26 + badge.short.length * 9) : 38;
		const full = badge
			? Math.max(narrow, 32 + badge.name.length * 8.6)
			: p.team === 2
				? 94
				: 78;
		const widths = w < 600 ? [narrow] : [full, narrow];
		outer: for (const width of widths) {
			const x = Math.max(width / 2 + 3, Math.min(w - width / 2 - 3, p.x));
			if (Math.abs(x - p.x) > width / 2 - 2) continue;
			for (const lift of [0, 25, 50]) {
				const y = bottom - lift - 11;
				if (
					y < 14 ||
					(y < 57 &&
						(x - width / 2 < (owner ? 193 : 165) || x + width / 2 > w - 76))
				)
					continue;
				if (
					reserved.some(
						(q) =>
							Math.abs(x - q.x) < width / 2 + q.r &&
							Math.abs(y - q.y) < 11 + q.r,
					)
				)
					continue;
				if (
					placed.some(
						(q) =>
							Math.abs(x - q.x) < (width + q.width) / 2 + 3 &&
							Math.abs(y - q.y) < 24,
					)
				)
					continue;
				placed.push({
					...p,
					x,
					y,
					width,
					lift,
					offset: p.x - x,
					compact: width === narrow,
				});
				break outer;
			}
		}
	}
	return placed;
}

export function playerLabels(layer, onPick, byPerson = false) {
	const nodes = new Map();
	function reset() {
		layer.replaceChildren();
		nodes.clear();
	}
	function draw(frame, camera, owner, w, h, badges, namedOnly) {
		const visible = new Set();
		for (const { id, team, x, y, width, lift, offset, compact } of layout(
			frame,
			camera,
			owner,
			w,
			h,
			badges,
			namedOnly,
		)) {
			let node = nodes.get(id);
			if (!node) {
				node = document.createElement("button");
				node.type = "button";
				node.className = "vr-player-label";
				node.onclick = () => onPick(id);
				layer.append(node);
				nodes.set(id, node);
			}
			visible.add(id);
			const role = team === 2 ? "Вратарь" : "Игрок";
			const badge = badges?.get(id);
			const title =
				badge?.name ??
				(byPerson ? (team === 2 ? "ВР · ID " : "ID ") : role + " ") + (id + 1);
			const text = compact
				? (badge?.short ?? (byPerson ? "ID" : "") + String(id + 1))
				: title;
			if (
				node.textContent !== text ||
				node.dataset.team !== String(team) ||
				node.title !== title + " · от первого лица"
			) {
				node.textContent = text;
				node.dataset.team = String(team);
				node.title = title + " · от первого лица";
				node.setAttribute("aria-label", node.title);
			}
			node.style.width = width + "px";
			node.hidden = false;
			node.style.transform =
				"translate3d(" + (x - width / 2) + "px," + (y - 11) + "px,0)";
			// A raised label's leader must pass behind any lower label.
			node.style.zIndex = String(Math.round(y));
			node.style.setProperty("--stem", lift + 3 + "px");
			node.style.setProperty("--anchor", offset + "px");
		}
		for (const [id, node] of nodes) if (!visible.has(id)) node.hidden = true;
	}
	return { draw, reset };
}
