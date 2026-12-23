// Node test: the JS engine matches the Python engine on every row of rust/tests/fixtures/parity.json.
const E = require("./ppl-engine.js"), F = require("../rust/tests/fixtures/parity.json");
let fails = 0, checks = 0; const eq = (a, b, tol = 1e-12) => (typeof a === "number" ? Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)) : a === b);
const tests = {
  "residues match": () => Object.entries(F.residues).forEach(([p, r]) => { checks++; if (E.violationResidue(+p) !== r) throw p; }),
  "1,800 rows: T, S, N, gate, V, verdict": () => F.rows.forEach((r, i) => { const o = E.evaluate(r);
    for (const k of ["T", "S", "V"]) { checks++; if (!eq(o[k], r[k])) throw `row ${i} ${k} ${o[k]} vs ${r[k]}`; }
    for (const [k, v] of [["N", r.N], ["clear", r.clear], ["veto", r.veto], ["pass", r.pass]]) { checks++; if (o[k] !== v) throw `row ${i} ${k} ${o[k]} vs ${v}`; } }),
  "alignment A_ij(t)": () => F.alignment.forEach((c, i) => { checks++; const a = E.alignmentA(c.history, c.t, c.P_ij, c.F, c.snn, 0.45, 0.35, 0.20, c.current_trust ?? 1.0); if (!eq(a, c.A)) throw `align ${i}`; }),
  "SNN placeholder": () => F.snn.forEach((c, i) => { checks++; if (!eq(E.snn(c[0], c[1], c[2], c[3]), c[4])) throw `snn ${i}`; }),
  "Wilson CI": () => F.wilson.forEach(([k, n, w], i) => { const o = E.wilson(k, n); for (const f of ["p", "lo", "hi"]) { checks++; if (!eq(o[f], w[f], 1e-9)) throw `wilson ${i} ${f}`; } }),
  "Wilson CI contains p for all k <= n <= 300": () => { checks++; for (let n = 1; n <= 300; n++) for (let k = 0; k <= n; k++) { const o = E.wilson(k, n); if (!(0 <= o.lo && o.lo <= o.p && o.p <= o.hi && o.hi <= 1)) throw `wilson(${k}, ${n}) p ${o.p} lo ${o.lo} hi ${o.hi}`; } },
  "Wilson CI is NaN for n = 0": () => { const o = E.wilson(0, 0); for (const f of ["p", "lo", "hi"]) { checks++; if (!Number.isNaN(o[f])) throw `${f} ${o[f]}`; } },
  "demo engine is equal to the js engine": () => { checks++; const fs = require("fs"), r = f => fs.readFileSync(`${__dirname}/${f}`, "utf8"); if (r("ppl-engine.js") !== r("../demo/ppl-engine.js")) throw "copies differ"; },
  "S = 0 gives 0 debate rounds": () => { checks++; if (E.debateRounds(0) !== 0) throw "N0"; },
  "S = NaN gives 5 debate rounds": () => { checks++; const N = E.debateRounds(E.fibS(0, 0)); if (N !== 5) throw `N ${N}`; },
  "pass needs prime clear": () => { checks++; if (E.verdictPass(0.99, 0) !== false) throw "gate"; },
  "SHA-256 known vector": () => { checks++; if (E.sha256("abc") !== "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") throw "sha"; },
};
let passed = 0; for (const [n, f] of Object.entries(tests)) { try { f(); passed++; console.log("ok  ", n); } catch (e) { fails++; console.log("FAIL", n, e); } }
console.log(`${passed}/${Object.keys(tests).length} tests, ${checks.toLocaleString()} checks`); process.exit(fails ? 1 : 0);
