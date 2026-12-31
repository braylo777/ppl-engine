// Node test: the JS stance score matches the Python score on 900 texts: 400 pair sentences and 500 KJV verses.
// The Python side is run live: scripts/stance_eval.py --fixture prints text, score and denied as JSON.
const path = require("path"), { execFileSync } = require("child_process");
const S = require("./ppl-stance.js"), root = path.join(__dirname, "..");
const W = require("../data/belief_weights.json").weights;
const rows = JSON.parse(execFileSync("python3", [path.join(root, "scripts", "stance_eval.py"), "--fixture"], { maxBuffer: 1 << 26 }));
let ok = 0, denied = 0;
rows.forEach((r, i) => {
  const o = S.stanceScore(r.text, W);
  denied += r.denied;
  if (Math.abs(o.score - r.score) <= 1e-12 && o.denied === r.denied) ok++;
  else if (i - ok < 5) console.log("FAIL text", i, o, "vs", r.score, r.denied, r.text.slice(0, 60));
});
const extra = [
  ["I am not afraid", (o) => o.denied && o.score > 0.5],
  ["I have no fear of the storm", (o) => o.denied && o.score > 0.5],
  ["He isn\u2019t scared of the ladder", (o) => o.denied && o.score > 0.5],
  ["They feared him not", (o) => o.denied && o.score > 0.5],
  ["No doubt I fear the storm", (o) => !o.denied && o.score < 0.5],
  ["They feared not God", (o) => !o.denied],
  ["Fear ye not, neither be afraid", (o) => !o.denied],
  ["I can't trust the map", (o) => o.denied && o.score < 0.5],
  ["", (o) => !o.denied && o.score === 0.5],
];
const extraOk = extra.filter(([t, f]) => f(S.stanceScore(t, W))).length;
console.log(`${ok} of ${rows.length} texts equal Python within 1e-12 (${denied} with a denial); ${extraOk}/${extra.length} rule checks`);
process.exit(ok === 900 && rows.length === 900 && denied > 100 && extraOk === extra.length ? 0 : 1);
