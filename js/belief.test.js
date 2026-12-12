// Node test: the JS Belief score matches the Python score on 500 KJV verses (every 62nd verse).
// The Python side is run live: scripts/build_belief_weights.py --fixture prints text + score as JSON.
const path = require("path"), { execFileSync } = require("child_process");
const B = require("./ppl-belief.js"), root = path.join(__dirname, "..");
const W = require("../data/belief_weights.json").weights;
const rows = JSON.parse(execFileSync("python3", [path.join(root, "scripts", "build_belief_weights.py"), "--fixture"], { maxBuffer: 1 << 26 }));
let ok = 0;
rows.forEach((r, i) => {
  const o = B.beliefScore(r.text, W);
  const same = Math.abs(o.score - r.score) <= 1e-12 && o.words === r.words && o.known === r.known && JSON.stringify(o.top) === JSON.stringify(r.top);
  if (same) ok++; else if (rows.length - ok < 6) console.log("FAIL verse", i, o.score, "vs", r.score, r.text.slice(0, 60));
});
const extra = [["Fear not: believe only", (s) => s > 0.5], ["I am afraid and I doubt", (s) => s < 0.5], ["", (s) => s === 0.5]];
const extraOk = extra.filter(([t, f]) => f(B.beliefScore(t, W).score)).length;
console.log(`${ok}/${rows.length} verses match Python within 1e-12; ${extraOk}/${extra.length} sanity checks`);
process.exit(ok === rows.length && rows.length === 500 && extraOk === extra.length ? 0 : 1);
