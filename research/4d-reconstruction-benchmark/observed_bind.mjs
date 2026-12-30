import fs from "node:fs";
import { pathToFileURL } from "node:url";

const { bindRig } = await import(pathToFileURL(`${process.env.R}/kit_rig.mjs`));
const read = (f) => JSON.parse(fs.readFileSync(f));
const rig = read(`${process.env.G}/event-review/release/work/rig.json`),
	skin = bindRig(rig);
function typed(f, Type = Float32Array) {
	const b = fs.readFileSync(f);
	return new Type(b.buffer, b.byteOffset, b.byteLength / 4);
}
const list = read("../kitlite/list.json");
function convert(k) {
	const fps = list[k][1],
		meta = read(`baseline/${k}.json`),
		out = typed(`baseline/${k}.bin`),
		p = typed(`candidate/${k}.pose`),
		indices = typed(`candidate/${k}.idx`, Uint32Array);
	if (out.length !== meta.length * 652 || p.length !== indices.length * 51)
		throw Error("Size");
	const prev = new Map();
	for (const [j, l] of indices.entries()) {
		const [i, slot, a, t] = meta[l];
		const row = [
			slot,
			t,
			0,
			...Array.from(p.subarray(j * 51, j * 51 + 51), (x) => x * 1000),
		];
		const old = prev.get(slot),
			save = {},
			from = old?.i === i - 1 && old.t === t && old.a === a ? old.save : null;
		skin(row, true, { from, save, fps });
		const m = skin(row, true, { from: save, mix: 0 });
		out.set(m, l * 652);
		out.fill(0, l * 652 + 640, l * 652 + 652);
		prev.set(slot, { a, t, i, save });
	}
	if (!out.every(Number.isFinite)) throw Error(`nonfinite ${k}`);
	fs.writeFileSync(`candidate/${k}.raw`, out);
	console.log(k);
}
for (const k of process.argv.slice(2)) convert(k);
