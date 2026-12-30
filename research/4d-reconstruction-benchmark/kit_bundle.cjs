// Bundle the current spectator controls and POV with the matching fitted avatar.
const fs = require("node:fs"),
	path = require("node:path");
const replay = path.resolve(process.env.R || path.join(__dirname, "viewer"));
const es = require(require.resolve("esbuild", { paths: [replay] }));
const pack = path.resolve("pack");
const read = (file) => fs.readFileSync(file, "utf8");
function credits() {
	if (process.env.KIT_CREDITS) return read(process.env.KIT_CREDITS);
	const { name } = JSON.parse(read("live.json"));
	const old = path.join(
		process.env.G,
		"back-names57",
		"release",
		"assets",
		process.env.CREDIT_PACK || name,
	);
	return (
		"Player surface: Man Base Character (Grab3D). Adapted silhouette, fitted motion, sportswear, hairstyles and facial hair.\n" +
		read(path.join(__dirname, "private/native-rig-pilot/LICENSE.txt")) +
		"\nEarlier motion and kit sources:\n" +
		read(path.join(old, "credits.txt"))
	);
}
const engine = path.join(replay, "spectator", "engine.mjs");
let source = read(engine);
function replace(a, b) {
	if (!source.includes(a)) throw Error(`Changed player API: ${a}`);
	source = source.replace(a, b);
}
replace('import rig from "kit-skeleton";', "const rig=null;");
replace('import shader from "../kit.glsl";', "const shader=null;");
replace('from "../kit_view.mjs"', 'from "track-kit"');
replace(
	'import * as T from "three";',
	'import * as T from "three"; import {followCamera,playbackFrames} from "kit-follow";',
);
replace("let look,", "let backAnchor, look,");
replace(
	"actors.prepare(clip);",
	"actors.prepare(clip); backAnchor=followCamera(clip);",
);
replace("actors.dispose();", "actors.dispose(); backAnchor=null;");
replace(
	"eye.copy(target).addScaledVector(front, -2.5 * wide);",
	`
const stable=backAnchor(visibleId,index);
if(stable&&Math.hypot(stable.x,stable.z)>.45){
  front.set(stable.x,0,stable.z).normalize();
  target.y=stable.y-.018;
}
eye.copy(target).addScaledVector(front, -2.74 * wide);
eye.y=target.y+.34;
`,
);
replace(
	"clip = { ...data, actions: proximity(data) };",
	`
 const frames=playbackFrames(data);
 clip={...data,frames,actions:proximity({...data,frames})};
`,
);
// The arena is opt-in so older, unbranded releases can still be reproduced.
const emblem = process.env.KIT_TOURNAMENT_LOGO;
const hall = process.env.KIT_HALL === "1";
if (hall && !emblem) throw Error("Set KIT_TOURNAMENT_LOGO for the hall");
if (emblem) {
	replace(
		'import { addPitch } from "../pitch.mjs";',
		hall
			? 'import {createHall, stripedGoal} from "kit-hall";'
			: 'import { addPitch } from "../pitch.mjs"; import { createArena } from "kit-boards";',
	);
	replace(
		"addPitch(scene, 2048);",
		hall
			? "const {setFixture,setScore}=createHall(scene);"
			: "addPitch(scene, 2048); const setFixture=createArena(scene);",
	);
	replace(
		"actors.prepare(clip);",
		"setFixture(clip.matchBoard); actors.prepare(clip);",
	);
	if (hall) {
		replace("shadows.count = 0;", "setScore(clip, index); shadows.count = 0;");
		replace(
			"for (const y of [8.395, 11.395]) rod(V(x, y), V(x, y, 2), 0.045, 0xe6f8fc);",
			"stripedGoal(x,rod);",
		);
		replace("rod(V(x, 8.35, 2), V(x, 11.44, 2), 0.045, 0xe6f8fc);", "");
	}
	// The fitter measures clearance against a 105 mm ball in every camera.
	replace(
		"new T.SphereGeometry(0.135, 24, 16)",
		"new T.SphereGeometry(0.105, 24, 16)",
	);
	replace("ball.scale.setScalar(owner ? 0.105 / 0.135 : 1);", "");
}
es.build({
	stdin: {
		contents: source,
		sourcefile: "spectator.mjs",
		resolveDir: path.dirname(engine),
	},
	outfile: path.join(pack, "engine.js"),
	bundle: true,
	minify: true,
	format: "esm",
	platform: "browser",
	nodePaths: [path.join(replay, "node_modules")],
	alias: {
		"kit-triangles": path.resolve("mesh/faces.bin"),
		"kit-vertices": path.resolve("mesh/surface.bin"),
		"track-kit": path.join(__dirname, "kit_appearance.mjs"),
		"kit-follow": path.join(__dirname, "kit_follow.mjs"),
		...(emblem
			? {
					"kit-hall": path.join(__dirname, "kit_hall.mjs"),
					"kit-boards": path.join(__dirname, "kit_boards.mjs"),
					"tournament-logo": path.resolve(emblem),
				}
			: {}),
		replay,
	},
	loader: { ".glsl": "text", ".bin": "binary", ".png": "dataurl" },
	plugins: [
		{
			name: "neutral-labels",
			setup(build) {
				build.onLoad({ filter: /first_person\.mjs$/ }, (args) => ({
					loader: "js",
					contents: read(args.path).replace(
						'["Голубые", "Красные", "Вратарь"]',
						'["Игрок", "Игрок", "Вратарь"]',
					),
				}));
			},
		},
	],
})
	.then(() => {
		fs.writeFileSync(path.join(pack, "credits.txt"), credits());
	})
	.catch((e) => {
		console.error(e);
		process.exitCode = 1;
	});
