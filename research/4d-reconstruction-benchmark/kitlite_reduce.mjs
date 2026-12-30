// Offline helper. Only return original indices so rig weights, UVs and modes stay aligned.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const { MeshoptSimplifier: reducer } = await import(
	pathToFileURL(process.argv[2]).href
);
await reducer.ready;
const decode = (b64, Type = Float32Array) => {
	const b = Buffer.from(b64, "base64");
	return new Type(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const output = JSON.parse(readFileSync(0, "utf8")).map(
	({ positions, faces, attr, weights, lock, goals }) => {
		const p = decode(positions),
			t = decode(faces, Uint32Array),
			a = decode(attr);
		return goals.map((goal) => {
			const [idx] = reducer.simplifyWithAttributes(
				t,
				p,
				3,
				a,
				weights.length,
				weights,
				lock ? decode(lock, Uint8Array) : null,
				Math.min(goal * 3, t.length),
				0.25,
				["Regularize", "Permissive", "PreserveFolds"],
			);
			return Buffer.from(idx.buffer, idx.byteOffset, idx.byteLength).toString(
				"base64",
			);
		});
	},
);
process.stdout.write(JSON.stringify(output));
