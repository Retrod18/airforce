import { T, $, $$, bars, scene, load, slider, syncOut, clamp, esc } from './lib.js';
import { features, makeForest } from './model.js';

const D = await load('data.json');
const forest = makeForest(D, await (await fetch('forest.bin')).arrayBuffer());
const C = D.countries, by = Object.fromEntries(C.map((c) => [c.name, c]));
const MAX = { aircraft: Math.max(...C.map((c) => c.aircraft)), budget: Math.max(...C.map((c) => c.budget)) };
const pct = (v) => `${Math.round(v * 100)}%`;
const round3 = (v) => Math.round(v * 1000) / 1000;

/* ── the matchup ── */
const att = $('#att'), def = $('#def');
att.innerHTML = def.innerHTML = C.map((c) => `<option>${esc(c.name)}</option>`).join('');
att.value = 'France'; def.value = 'Japan';
const sideControls = (key, c) =>
  slider(`${key}-aircraft`, 'Combat aircraft', 0, MAX.aircraft, 1, c.aircraft) +
  slider(`${key}-budget`, 'Military budget', 0.1, MAX.budget, 0.1, c.budget, ' bn USD');
let edited = { att: {}, def: {} };
const resetSide = (key) => {
  edited[key] = {};
  $(`#${key}c`).innerHTML = sideControls(key, by[$(`#${key}`).value]);
  $$('input', $(`#${key}c`)).forEach(syncOut);
};
const side = (key) => ({ ...by[$(`#${key}`).value], ...edited[key] });

function run() {
  const A = side('att'), B = side('def');
  const { outcome, win } = forest.predict(features(A, B));
  const label = { Attacker_Wins: `${A.name} wins`, Defender_Wins: `${B.name} holds`, Stalemate: 'Stalemate' };
  const colour = { Attacker_Wins: 'var(--a)', Defender_Wins: 'var(--b)', Stalemate: 'var(--neutral)' };
  const top = D.classes[outcome.indexOf(Math.max(...outcome))];
  $('#verdict').textContent = `Most likely: ${label[top]}`;
  $('#win').textContent = Math.round(win * 100);
  bars($('#out'), D.classes.map((k, i) => ({ label: label[k], value: outcome[i], text: pct(outcome[i]), color: colour[k] })), { max: 1 });
  // the API's own rules of thumb, derived from the win score
  const loss = (v) => clamp(v * 40, 5, 75).toFixed(0);
  const days = Math.max(3, Math.trunc(15 / Math.max(Math.abs(win - 0.5) * 2, 0.05)));
  $('#facts').innerHTML = [['Attacker losses', `${loss(1 - win)}%`], ['Defender losses', `${loss(win)}%`], ['Duration', `${days} days`]]
    .map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('');
  $('#ka').textContent = A.name; $('#kb').textContent = B.name;
  const rows = [['Combat aircraft', 'aircraft'], ['Budget (bn USD)', 'budget'], ['Fighters in dataset', 'fighter_count'], ['Missile systems', 'sam_count'], ['Drones', 'uav_count'], ['Modern systems (%)', 'modern_pct'], ['Average threat level', 'avg_threat_level'], ['Average stealth', 'avg_stealth'], ['Electronic warfare', 'avg_ew'], ['Technology generation', 'avg_tech_gen']];
  $('#cmp').innerHTML = `<thead><tr><th>Measure</th><th class="num">${esc(A.name)}</th><th class="num">${esc(B.name)}</th></tr></thead><tbody>${rows.map(([l, k]) => {
    const s = (x, y) => `<td class="num"${x[k] > y[k] ? ' style="font-weight:700"' : ''}>${x[k].toLocaleString('en')}</td>`;
    return `<tr><td>${l}</td>${s(A, B)}${s(B, A)}</tr>`;
  }).join('')}</tbody>`;
  const all = C.filter((c) => c.name !== A.name).map((c) => ({ c, ...forest.predict(features(A, c)) })).sort((x, y) => y.win - x.win);
  $('#all').innerHTML = `<thead><tr><th>Defender</th><th class="num">Win score</th><th>Most likely</th></tr></thead><tbody>${all.map(({ c, outcome: o, win: w }) => {
    const k = D.classes[o.indexOf(Math.max(...o))];
    return `<tr tabindex="0" data-c="${esc(c.name)}" class="${c.name === B.name ? 'on' : ''}"><td>${esc(c.name)}</td><td class="num">${Math.round(w * 100)}</td><td>${k === 'Attacker_Wins' ? 'Attacker wins' : k === 'Defender_Wins' ? 'Defender holds' : 'Stalemate'}</td></tr>`;
  }).join('')}</tbody>`;
  globe?.redraw();
}
function pick(key, name) {
  const el = $(`#${key}`), other = key === 'att' ? def : att, before = el.dataset.now;
  el.value = name;
  if (other.value === name) { other.value = before && before !== name ? before : C.find((c) => c.name !== name).name; other.dataset.now = other.value; resetSide(other.id); }
  el.dataset.now = name;
  resetSide(key); run();
}
att.addEventListener('change', () => pick('att', att.value));
def.addEventListener('change', () => pick('def', def.value));
for (const key of ['att', 'def']) $(`#${key}c`).addEventListener('input', (e) => { edited[key][e.target.id.split('-')[1]] = Number(e.target.value); run(); });
$('#swap').addEventListener('click', () => {
  [att.value, def.value] = [def.value, att.value];
  att.dataset.now = att.value; def.dataset.now = def.value;
  resetSide('att'); resetSide('def'); run();
});
$('#reset').addEventListener('click', () => { resetSide('att'); resetSide('def'); run(); });
const rowPick = (e) => { const r = e.target.closest('tr[data-c]'); if (r && (e.type === 'click' || e.key === 'Enter')) { pick('def', r.dataset.c); $('#all tr.on')?.focus({ preventScroll: true }); } };
$('#all').addEventListener('click', rowPick);
$('#all').addEventListener('keydown', rowPick);

/* ── the systems table ── */
const opts = (all, list) => `<option value="">${all}</option>${[...new Set(list)].sort().map((v) => `<option>${esc(v)}</option>`).join('')}`;
$('#sc').innerHTML = opts('All countries', D.systems.map((s) => s.c));
$('#st').innerHTML = opts('All types', D.systems.map((s) => s.k));
function systems() {
  const q = $('#sq').value.trim().toLowerCase(), c = $('#sc').value, k = $('#st').value;
  const list = D.systems.filter((s) => (!q || s.n.toLowerCase().includes(q)) && (!c || s.c === c) && (!k || s.k === k));
  $('#sys').innerHTML = `<thead><tr><th>System</th><th>Country</th><th>Type</th><th class="num">In service</th><th class="num">Top speed (km/h)</th><th class="num">Range (km)</th><th class="num">Stealth</th><th>Model says</th></tr></thead><tbody>${list.map((s) => `<tr><td>${esc(s.n)}</td><td>${esc(s.c)}</td><td>${esc(s.k)}</td><td class="num">${s.y}</td><td class="num">${s.spd.toLocaleString('en')}</td><td class="num">${s.rng.toLocaleString('en')}</td><td class="num">${s.st}</td><td>${s.p >= 0.5 ? 'Modern' : 'Traditional'}, ${pct(Math.max(s.p, 1 - s.p))} sure</td></tr>`).join('') || '<tr><td colspan="8">No system matches. Clear the search or choose all countries.</td></tr>'}</tbody>`;
}
for (const id of ['#sq', '#sc', '#st']) $(id).addEventListener('input', systems);

/* ── hero: a turning globe with an arc between the two sides ── */
const rad = Math.PI / 180;
const vec = (lat, lng) => [Math.cos(lat * rad) * Math.sin(lng * rad), Math.sin(lat * rad), Math.cos(lat * rad) * Math.cos(lng * rad)];
const dots = Array.from({ length: 1500 }, (_, i) => { const y = 1 - (2 * (i + 0.5)) / 1500, a = i * 2.399963, r = Math.sqrt(1 - y * y); return [Math.cos(a) * r, y, Math.sin(a) * r]; });
const places = C.map((c) => ({ c, v: vec(c.lat, c.lng) }));
let hot = null;
const globe = scene($('#scene'), (g, s) => {
  const wide = s.w > 800, R = Math.min(s.w * (wide ? 0.34 : 0.56), s.h * (wide ? 0.44 : 0.34));
  const cx = wide ? s.w * 0.69 : s.w * 0.6, cy = wide ? s.h * 0.5 : s.h * 0.34;
  const yaw = -1.3 - s.t * 0.09 + (s.inside ? (s.px / s.w - 0.5) * 0.9 : 0), tilt = 0.42 + (s.inside ? (s.py / s.h - 0.5) * 0.4 : 0);
  const rot = ([x, y, z]) => { const X = x * Math.cos(yaw) + z * Math.sin(yaw), Z = -x * Math.sin(yaw) + z * Math.cos(yaw); return [X, y * Math.cos(tilt) - Z * Math.sin(tilt), y * Math.sin(tilt) + Z * Math.cos(tilt)]; };
  const put = (v, k = 1) => { const p = rot(v); return [cx + p[0] * R * k, cy - p[1] * R * k, p[2]]; };
  g.fillStyle = T.panel; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill();
  for (const d of dots) { const [x, y, z] = put(d); if (z < 0) continue; g.globalAlpha = 0.12 + z * 0.4; g.fillStyle = T.muted; g.fillRect(x, y, 1.8, 1.8); }
  g.globalAlpha = 1;
  const a = places.find((p) => p.c.name === att.value).v, b = places.find((p) => p.c.name === def.value).v;
  const om = Math.acos(clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1, 1));
  const arc = (t) => { const k1 = Math.sin((1 - t) * om) / Math.sin(om), k2 = Math.sin(t * om) / Math.sin(om); return put([0, 1, 2].map((i) => a[i] * k1 + b[i] * k2), 1 + 0.22 * Math.sin(Math.PI * t)); };
  g.lineWidth = 2.5; g.strokeStyle = T.accent; g.beginPath();
  let pen = false;
  for (let i = 0; i <= 50; i++) { const [x, y, z] = arc(i / 50); if (z < -0.15) { pen = false; continue; } pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }
  g.stroke();
  const m = arc((s.t * 0.35) % 1); if (m[2] > -0.15) { g.fillStyle = T.ink; g.beginPath(); g.arc(m[0], m[1], 4.5, 0, 7); g.fill(); }
  hot = null;
  g.font = `600 15px ${T.font}`;
  for (const p of places) {
    const [x, y, z] = put(p.v); if (z < 0) continue;
    const near = Math.hypot(x - s.px, y - s.py) < 16, on = p.c.name === att.value || p.c.name === def.value;
    if (near) hot = p.c.name;
    g.fillStyle = p.c.name === def.value ? T.b : on || near ? T.accent : T.ink;
    g.beginPath(); g.arc(x, y, on || near ? 6.5 : 3.6, 0, 7); g.fill();
    if (on || near) { g.fillStyle = T.ink; g.fillText(p.c.name, x + 12, y + 5); }
  }
  $('#scene').style.cursor = hot ? 'pointer' : '';
});
$('#scene').addEventListener('click', () => { if (hot) { pick('def', hot); $('#dash').scrollIntoView(); } });

att.dataset.now = att.value; def.dataset.now = def.value;
resetSide('att'); resetSide('def'); run(); systems();
