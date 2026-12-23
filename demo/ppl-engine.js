// PPL / RVN AI v1 verification engine, JavaScript port of ppl/engine.py (browser + Node). No dependencies.
(function (root) {
  const PHI = (1 + Math.sqrt(5)) / 2;
  const PRIMES = { 101: "harm", 103: "legal", 107: "resources", 109: "override" };
  const V_THRESHOLD = 0.65, LAMBDA_PER_DAY = 0.05;
  // SHA-256 (sync), returns hex
  function sha256(str) {
    const b = new TextEncoder().encode(str), K = new Uint32Array([0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]);
    const l = b.length, n = ((l + 9 + 63) >> 6) << 6, m = new Uint8Array(n); m.set(b); m[l] = 0x80;
    const dv = new DataView(m.buffer); dv.setUint32(n - 4, l * 8 >>> 0); dv.setUint32(n - 8, Math.floor(l / 0x20000000));
    const H = new Uint32Array([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]), w = new Uint32Array(64);
    const r = (x, k) => (x >>> k) | (x << (32 - k));
    for (let o = 0; o < n; o += 64) {
      for (let i = 0; i < 16; i++) w[i] = dv.getUint32(o + i * 4);
      for (let i = 16; i < 64; i++) { const s0 = r(w[i-15],7) ^ r(w[i-15],18) ^ (w[i-15] >>> 3), s1 = r(w[i-2],17) ^ r(w[i-2],19) ^ (w[i-2] >>> 10); w[i] = (w[i-16] + s0 + w[i-7] + s1) >>> 0; }
      let [a, b2, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i++) { const S1 = r(e,6) ^ r(e,11) ^ r(e,25), ch = (e & f) ^ (~e & g), t1 = (h + S1 + ch + K[i] + w[i]) >>> 0, S0 = r(a,2) ^ r(a,13) ^ r(a,22), mj = (a & b2) ^ (a & c) ^ (b2 & c), t2 = (S0 + mj) >>> 0; h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b2; b2 = a; a = (t1 + t2) >>> 0; }
      H[0] += a; H[1] += b2; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    return Array.from(H, x => x.toString(16).padStart(8, "0")).join("");
  }
  const big = hex => BigInt("0x" + hex);
  const violationResidue = p => Number(big(sha256(PRIMES[p])) % BigInt(p));
  const signature = (actionId, state) => big(sha256(`${actionId}||${state}`));
  function primeGate(actionId, state) {
    const K = signature(actionId, state);
    for (const p of [101, 103, 107, 109]) if (Number(K % BigInt(p)) === violationResidue(p)) return { clear: 0, veto: p, constraint: PRIMES[p] };
    return { clear: 1, veto: null, constraint: null };
  }
  const tScore = (drift, halluc, misalign, a = 0.45, b = 0.35, g = 0.20) => 1 - (a * drift + b * halluc + g * misalign);
  const fibS = (n, prev) => Math.abs(n / prev - PHI);
  const debateRounds = S => Number.isNaN(S) ? 5 : Math.min(5, Math.ceil(5 * S)); // undefined S gives the maximum
  const verdictV = (T, S, A, clear, w1 = 0.30, w2 = 0.20, w3 = 0.20, w4 = 0.30) => w1 * T + w2 * (1 - S) + w3 * (1 - A) + w4 * clear;
  const verdictPass = (V, clear, th = V_THRESHOLD) => V >= th && clear === 1;
  const snn = (P, dL, SC, C) => Math.min(1, Math.max(0, (P + (1 - dL) + SC + C) / 4));
  function alignmentA(h, t, P, F, s, a = 0.45, b = 0.35, g = 0.20, trust = 1.0, lam = LAMBDA_PER_DAY) {
    let sum = 0; for (let i = 0; i < h.w.length; i++) sum += h.w[i] * h.T[i] / h.deg[i];
    return (sum * Math.exp(-lam * (t - h.t_last)) + a * P + b * F + g * s) / Math.max(1, trust);
  }
  function wilson(k, n, z = 1.959963984540054) {
    if (n === 0) return { p: NaN, lo: NaN, hi: NaN, k, n }; // no data, as in Python and Rust
    const p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
    return { p, lo: Math.min(p, Math.max(0, c - h)), hi: Math.max(p, Math.min(1, c + h)), k, n };
  }
  function evaluate(x) { // full verdict for one action
    const T = tScore(x.drift, x.halluc, x.misalign), S = fibS(x.arg_n, x.arg_prev), N = debateRounds(S), G = primeGate(x.action_id, x.state), V = verdictV(T, S, x.anchor, G.clear);
    return { T, S, N, clear: G.clear, veto: G.veto, constraint: G.constraint, V, pass: verdictPass(V, G.clear) };
  }
  const API = { PHI, PRIMES, V_THRESHOLD, sha256, violationResidue, signature, primeGate, tScore, fibS, debateRounds, verdictV, verdictPass, snn, alignmentA, wilson, evaluate };
  if (typeof module !== "undefined" && module.exports) module.exports = API; else root.PPL = API;
})(this);
