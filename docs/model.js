/* The project's two random forests, exported from scikit-learn (see data.json "forest" for the layout).
   Nodes are in depth-first order, so a left child is always the next node; only right children are stored. */
const r3 = (v) => { const x = Math.round(v * 1000) / 1000; return x; };

/* The 26 inputs, in the order the API builds them. */
export function features(A, D) {
  const f = (c) => [c.avg_threat_level, c.avg_tech_gen, c.modern_pct, c.avg_stealth, c.avg_ew, c.fighter_count, c.sam_count, c.uav_count, c.budget, c.aircraft, c.zone];
  return [...f(A), ...f(D),
    r3(A.avg_threat_level / Math.max(D.avg_threat_level, 0.01)), r3(A.avg_tech_gen / Math.max(D.avg_tech_gen, 0.01)),
    r3(A.aircraft / Math.max(D.aircraft, 1)), r3(Math.min(A.budget / Math.max(D.budget, 0.01), 100))];
}

export function makeForest(D, buf) {
  const open = (m) => {
    const f = new Uint8Array(buf, ...m.f), t = new Float32Array(buf, ...m.t), r = new Uint16Array(buf, ...m.r), v = new Uint16Array(buf, ...m.v);
    // leaf values are stored in node order; index them once
    const leaf = new Int32Array(f.length);
    for (let i = 0, n = 0; i < f.length; i++) leaf[i] = f[i] === 255 ? n++ : -1;
    return (x) => {
      const out = new Array(m.k).fill(0), trees = m.off.length - 1;
      for (let k = 0; k < trees; k++) {
        const o = m.off[k];
        let n = 0;
        while (f[o + n] !== 255) n = x[f[o + n]] <= t[o + n] ? n + 1 : r[o + n];
        for (let j = 0; j < m.k; j++) out[j] += v[leaf[o + n] * m.k + j] / 65535;
      }
      return out.map((s) => s / trees);
    };
  };
  const outcome = open(D.forest.outcome), win = open(D.forest.win);
  return {
    predict(raw) {
      const x = raw.map((v, i) => Math.fround((v - D.mean[i]) / D.scale[i]));
      return { outcome: outcome(x), win: Math.min(1, Math.max(0, win(x)[0])) };
    },
  };
}
