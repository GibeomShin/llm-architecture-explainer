{
const $ = i => document.getElementById(i), V = MODEL.vocab, N = 4, MAX = 16;
const P0 = {}; { const b = Uint8Array.from(atob(MODEL.data), c => c.charCodeAt(0)), f = new Float32Array(b.buffer); let o = 0; for (const [k, s] of MODEL.meta) { const n = s.reduce((a, c) => a * c, 1); P0[k] = {s, d: Array.from(f.subarray(o, o + n))}; o += n } }
// the miniature on show: its weights P, its settings C and how to run it
let model = 'qwen9', fam = 'qwen35', P, C; const loaded = {qwen35: P0};
// sizes of one design (Qwen3.5-4B and 9B) share its miniature: fam is the design, model the released model
const live = m => { const k = fam = MODELS[m].like || m; P = loaded[k] ??= unpack(MINIS[k]); C = k === 'qwen35' ? {...MODEL.config, kind: k} : MINIS[k].config };
const compute = (ids, o) => fam === 'qwen35' ? run(ids, P, C, o) : run4(ids, P, C, o); live(model);
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
let tower = null, rec = null, zh = false, ids = [], R, layer = 0, step = 'state', focus = 0, head = 0, tau = 1, sel = {}, timer = 0, message = '', views = [], off = {};
const D = pair => pair[+zh], t = k => D(TEXT[k]);
const fmt = v => { const a = Math.abs(v); return (v < 0 && a >= .005 ? '−' : '') + (a >= 100 ? a.toFixed(0) : a >= 10 ? a.toFixed(1) : a.toFixed(2)) };
const big = n => n.toLocaleString('en-US');
const word = i => V[i], isZh = i => /[^\x00-\x7f]/.test(V[i]);
const seqs = {delta: ['norm', 'dproj', 'conv', 'dgate', 'state', 'dout', 'add1', 'mlp', 'add2'], attn: ['norm', 'aproj', 'rope', 'score', 'read', 'aout', 'add1', 'mlp', 'add2']};
const kind = i => C.types[i] === 'linear_attention' ? 'delta' : 'attn', isMoe = i => !!DESIGN[fam].moe[i], hasNg = i => i === 1 && !!DESIGN[fam].ng, partName = i => D(DESIGN[fam].names[kind(i) === 'attn' && model === 'deepseek' && i > 1 ? 'comp' : kind(i)]);
const stepsOf = i => i < 0 ? ['emb'] : i === N ? (fam === 'qwen35' ? ['out'] : ['merge', 'out']) : fam === 'qwen35' ? seqs[kind(i)] : [...(hasNg(i) ? ['ngram'] : []), 'mix4', ...(kind(i) === 'delta' ? seqs.delta.slice(1, 6) : model === 'qwen4' ? ['aproj', 'rope', 'index', 'score', 'read', 'aout'] : fam === 'glm' || fam === 'kimi' ? ['squeeze', 'index', 'score', 'read', 'aout'] : ['squeeze', ...(i === 2 ? ['pool'] : []), ...(i > 1 ? ['index'] : []), 'score', 'read', 'aout']), 'add1', 'mixb', ...(isMoe(i) ? ['route', 'expert'] : ['mlp']), 'add2'];
const lname = i => i < 0 ? t('emb') : i === N ? t('out') : (zh ? `第 ${i + 1} 层` : `Layer ${i + 1}`) + ' · ' + partName(i);

/* ---------- tokens ---------- */
const lookup = [...V.keys()].sort((a, b) => V[b].length - V[a].length);
function tokenize(s) {
  const out = []; s = s.replace(/,/g, '，').replace(/^\s+/, ''); let bad = '';
  while (s) {
    const i = lookup.find(i => s.toLowerCase().startsWith(V[i].toLowerCase()) && (!/[a-z]/i.test(V[i]) || !/^[a-z]/i.test(s.slice(V[i].length))));
    if (i === undefined) { bad = s.match(/^([a-z]+|[^])/i)[0]; break }
    out.push(i); s = s.slice(V[i].length).replace(/^\s+/, '');
  }
  return {out, bad};
}
const join = a => a.reduce((s, i, n) => { const w = word(i), cap = w === 'the' && (n === 0 || word(a[n - 1]) === '.') ? 'The' : w; return s + (n && !isZh(i) && w !== '.' ? ' ' : '') + cap }, '');
function setIds(a) {
  if (a.length > MAX) { message = 'toolong'; return paint() }
  if (timer) stop(); message = ''; ids = a; R = compute(ids, off); focus = ids.length - 1; sel = {}; $('text').value = join(ids); paint();
}
function submit() {
  const {out, bad} = tokenize($('text').value);
  if (bad) { $('msg').textContent = t('unknown') + bad; return }
  if (out.length) setIds(out);
}
const probs = () => softmax(R.logits.map(v => v / tau));
const ranked = () => probs().map((p, i) => ({p, i, l: R.logits[i]})).sort((a, b) => b.p - a.p);

/* ---------- colour ---------- */
let pal; const parse = s => s.match(/[\d.]+/g).slice(0, 3).map(Number);
function palette() { const e = document.createElement('i'); document.body.append(e); const g = v => (e.style.color = `var(--${v})`, getComputedStyle(e).color); pal = {z: parse(g('zero')), p: parse(g('pos')), n: parse(g('neg')), r: Object.fromEntries([...'xqkvmfgow'].map(k => [k, parse(g('c-' + k))])), ink: g('ink'), dim: g('dim'), bg: g('bg')}; e.remove() }
const shade = (v, m, role) => { const a = Math.min(1, Math.abs(v) / (m || 1)) ** .75, c = v < 0 ? pal.n : pal.r[role] || pal.p; return `rgb(${pal.z.map((z, i) => Math.round(z + (c[i] - z) * a))})` };
const peak = M => { let m = 1e-9; for (const r of M) for (const v of r) if (Math.abs(v) > m) m = Math.abs(v); return m };

/* ---------- flow picture ---------- */
function flow() {
  const top = ranked(), p = picture({partName, isMoe, hasNg, design: DESIGN[fam], model: fam, R, ids, focus, layer, step, N, kind, word, esc, t, zh, shade, peak, top, off, M: MODELS[model]}), f = $('flow');
  f.setAttribute('viewBox', `0 0 ${p.W} ${p.H}`); f.innerHTML = p.svg; f.setAttribute('aria-label', `${t('flowH')}${zh ? '：' : ': '}${join(ids)} → ${word(top[0].i)} ${(top[0].p * 100).toFixed(1)}%`);
  $('keyU').hidden = !R.layers[Math.max(0, Math.min(N - 1, layer))].mix.see; $('keyC').hidden = !R.layers[Math.max(0, Math.min(N - 1, layer))].mix.readC;
  $('off').querySelectorAll('button').forEach(b => { b.setAttribute('aria-pressed', !off[b.dataset.off]); b.textContent = t('sw_' + b.dataset.off) + ' · ' + t(off[b.dataset.off] ? 'swOff' : 'swOn') });
  const cut3 = off.skip || off.mix || off.mlp, base = cut3 && compute(ids, {}), bp = base && softmax(base.logits.map(v => v / tau)), bi = base && bp.indexOf(Math.max(...bp)), pc = v => (v * 100).toFixed(1) + '%';
  $('offMsg').textContent = cut3 ? t(top[0].i === bi ? 'offK' : 'offR').replaceAll('{a}', word(bi)).replace('{p}', pc(bp[bi])).replace('{b}', word(top[0].i)).replace('{q}', pc(top[0].p)).replace('{r}', pc(top.find(o => o.i === bi).p)) + (off.mix ? (zh ? '' : ' ') + t('offG') : '') : t('offP');
}

/* ---------- matrices ---------- */
// one matrix: {id, n: name, M, rows: token labels?, cw, ch, ex(r,c) → html}
const dotT = (la, a, lb, b, res, after = '') => { const n = a.length; return `<div class="scroll"><table class="dot"><tr><th>${la}</th>${a.map(v => `<td>${fmt(v)}</td>`).join('')}</tr><tr><th>× ${lb}</th>${b.map(v => `<td>${fmt(v)}</td>`).join('')}</tr><tr><th>${t('product')}</th>${a.map((v, i) => `<td>${fmt(v * b[i])}</td>`).join('')}</tr></table></div><p class="eq">${t('sum')} = <b>${fmt(res ?? dot(a, b))}</b>${after}</p>` };
const rowOf = (...ids) => r => ids.map(id => ({id, r})), cellOf = (...ids) => (r, c) => ids.map(id => ({id, r, c})), prod = (a, b) => (r, c) => [{id: a, r}, {id: b, c}];
const eq = s => `<p class="eq">${s}</p>`;
// which part each matrix belongs to, so it wears the colour it has in the picture
let edge = [8, 16]; const thirds = c => c < edge[0] ? 'q' : c < edge[1] ? 'k' : 'v', MAT = {emb: {E: 'x', x: 'x'}, norm: {x: 'x', o: 'x'}, dproj: {x: 'x', o: thirds}, conv: {a: thirds, o: thirds}, dgate: {x: 'x', k: 'g', b: 'g'}, state: {p: 'm', f: 'g', k: 'k', d: 'v', S: 'm', o: 'm', r: 'm'}, dout: {o0: 'm', g: 'g', o: 'm'}, add1: {a: 'x', b: 'm', o: 'x'}, mlp: {n: 'x', g: 'g', u: 'f', p: 'f', o: 'f'}, add2: {a: 'x', b: 'f', o: 'x'}, aproj: {x: 'x', q: 'q', k: 'k', v: 'v'}, rope: {q0: 'q', q: 'q', k0: 'k', k: 'k'}, score: {q: 'q', k: 'k', s: 'm', a: 'm'}, read: {a: 'm', v: 'v', o: 'm'}, aout: {o0: 'm', gt: 'g', g: 'm', o: 'm'}, out: {h: 'x', E: 'x', l: 'o', p: 'o'}};
let sweep = null; // {id, n}: while a matrix fills in, only its first n cells are shown
const sources = () => { const c = sel[step], v = c && views.find(v => v.id === c.id); return v?.src ? v.src(c.r, c.c) : [] };
function draw(v) {
  const {M, cv, cw, ch, lw} = v, r = devicePixelRatio || 1, w = lw + M[0].length * cw, h = M.length * ch, m = v.max || peak(M), g = cv.getContext('2d');
  cv.width = Math.ceil(w * r); cv.height = Math.ceil(h * r); cv.style.width = w + 'px'; cv.style.height = h + 'px'; g.scale(r, r);
  const link = sources().filter(q => q.id === v.id), gone = (i, j) => v.hide?.(i, j) || (sweep?.id === v.id && i * M[0].length + j > sweep.n);
  const lit = (i, j) => link.some(q => (q.r === undefined || q.r === i) && (q.c === undefined || q.c === j));
  M.forEach((row, i) => row.forEach((x, j) => { g.globalAlpha = link.length && !lit(i, j) ? .28 : 1; g.fillStyle = gone(i, j) ? pal.bg : shade(x, m, v.role(j)); g.fillRect(lw + j * cw, i * ch, cw - (cw > 9 ? 1 : 0), ch - 1);
    if (cw >= 28 && !gone(i, j)) { g.fillStyle = Math.abs(x) / m > .5 ? pal.bg : pal.ink; g.font = '13px Inter,sans-serif'; g.textAlign = 'center'; g.fillText((v.fm || fmt)(x), lw + j * cw + cw / 2, i * ch + ch / 2 + 4.5) } }));
  g.globalAlpha = 1; g.strokeStyle = pal.ink; g.lineWidth = 2;
  for (const q of link) { const a = q.c === undefined, b = q.r === undefined; g.strokeRect(lw + (a ? 0 : q.c * cw) + 1, (b ? 0 : q.r * ch) + 1, (a ? M[0].length * cw : cw) - 2, (b ? M.length * ch : ch) - 2) }
  g.font = '13px Inter,"PingFang SC","Microsoft YaHei",sans-serif'; g.textAlign = 'right';
  if (lw) v.rows.forEach((s, i) => { g.fillStyle = pal.ink; g.font = (v.tok && i === focus ? '700 ' : '') + '13px Inter,"PingFang SC","Microsoft YaHei",sans-serif'; g.fillText(s, lw - 6, i * ch + ch / 2 + 4.5) });
  const c = sel[step]; if (c && c.id === v.id) { g.strokeStyle = pal.ink; g.lineWidth = 2.5; g.strokeRect(lw + c.c * cw + 1, c.r * ch + 1, cw - 2, ch - 2) }
}
function explain() { const c = sel[step], v = c && views.find(v => v.id === c.id); $('calc').innerHTML = v ? `<b>${esc(v.n)}[${v.rows ? esc(v.rows[c.r]) : c.r + 1}, ${c.c + 1}] = ${fmt(v.M[c.r][c.c])}</b>` + v.ex(c.r, c.c) : '' }
function pick(v, r, c) { r = Math.max(0, Math.min(v.M.length - 1, r)); c = Math.max(0, Math.min(v.M[0].length - 1, c)); if (v.hide?.(r, c)) return; sel[step] = {id: v.id, r, c}; views.forEach(draw); explain() }
function mats(list) {
  const old = $('mats').scrollLeft; $('mats').replaceChildren(); views = [];
  for (const it of list) {
    if (typeof it === 'string') { const s = document.createElement('span'); s.className = 'op'; s.textContent = it; $('mats').append(s); continue }
    const v = it, n = v.M[0].length, part = (R.four && ROLES4[step] || MAT[step])[v.id] || 'w'; v.role = typeof part === 'string' ? () => part : part; v.cw ??= n <= 2 ? 52 : n <= 8 ? 20 : n <= 16 ? 14 : n <= 32 ? 8 : 7; v.ch ??= v.tok ? 21 : 13; v.lw = v.rows && !v.nolab ? v.lw2 || 68 : 0;
    const f = document.createElement('figure'), k = document.createElement('figcaption'), sp = document.createElement('span'); k.textContent = v.n; sp.textContent = `${v.M.length} × ${n}` + (v.note ? ' · ' + v.note : ''); k.append(sp); f.style.setProperty('--part', typeof part === 'string' ? `var(--c-${part})` : `linear-gradient(90deg,var(--c-q) ${edge[0] / n * 100}%,var(--c-k) ${edge[0] / n * 100}% ${edge[1] / n * 100}%,var(--c-v) ${edge[1] / n * 100}%)`);
    const cv = v.cv = document.createElement('canvas'); cv.tabIndex = 0; cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', `${v.n}, ${v.M.length} × ${n}`);
    const at = e => { const b = cv.getBoundingClientRect(), x = e.clientX - b.left - v.lw; if (x >= 0) pick(v, Math.floor((e.clientY - b.top) / v.ch), Math.floor(x / v.cw)) };
    cv.addEventListener('click', e => { stop(); at(e) }); cv.addEventListener('pointermove', e => e.pointerType === 'mouse' && !timer && at(e));
    cv.addEventListener('keydown', e => { const d = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[e.key]; if (d) { e.preventDefault(); const c = sel[step]?.id === v.id ? sel[step] : {r: 0, c: 0}; pick(v, c.r + d[0], c.c + d[1]) } });
    f.append(k, cv); $('mats').append(f); views.push(v);
  }
  if (!views.some(v => v.id === sel[step]?.id)) { const v = views[views.length - 1]; sel[step] = {id: v.id, r: v.tok ? focus : 0, c: 0} }
  { const q = sel[step], v = views.find(v => v.id === q.id); if (q.r >= v.M.length || q.c >= v.M[0].length || v.hide?.(q.r, q.c)) { const r = v.tok ? focus : 0, row = v.M[r].map((x, c) => v.hide?.(r, c) ? -Infinity : x); sel[step] = {id: v.id, r, c: Math.max(0, row.indexOf(Math.max(...row)))} } }
  views.forEach(draw); explain(); $('mats').scrollLeft = old;
}
function detail(from) {
  const S = stepText(model, step), L = R.layers[layer], X = L?.mix, w = ids.map(word), T = ids.length, dm = 8, K = {tok: 1, rows: w};
  $('st').textContent = D(S[0]); $('body').style.setProperty('--part', `var(--c-${ROLE_OF[step]})`); $('sp').textContent = D(S[1]); $('sf').textContent = Array.isArray(S[2]) ? D(S[2]) : S[2]; $('sr').textContent = t('real').replace('#', MODELS[model].name) + D(S[3]);
  const plain = (id, n, M, o = {}) => ({id, n, M, ex: () => '', ...o});
  const mm = (id, n, A, B, O, la, lb, o = {}) => ({id, n, M: O, ...K, ex: (r, c) => dotT(`${la}[${esc(w[r])}]`, A[r], `${lb}[·,${c + 1}]`, col(B, c), O[r][c]), ...o});
  const normM = (id, X0, O, wt) => ({id, n: 'x̂', M: O, ...K, nolab: 1, src: rowOf('x'), ex: (r, c) => eq(`RMS = √mean(x²) = ${fmt(rms(X0[r]))}`) + eq(`${fmt(X0[r][c])} / ${fmt(rms(X0[r]))} × (1 + ${fmt(wt[c])}) = <b>${fmt(O[r][c])}</b>`)});
  const addM = (A, B, O, a, b, o) => [plain('a', a, A, K), '+', plain('b', b, B, {...K, nolab: 1}), '=', {id: 'o', n: o, M: O, ...K, nolab: 1, src: cellOf('a', 'b'), ex: (r, c) => eq(`${fmt(A[r][c])} + ${fmt(B[r][c])} = <b>${fmt(O[r][c])}</b>`)}];
  const nl = {...K, nolab: 1}, h = head, opts = [];
  const heads = (n, lab) => { for (let i = 0; i < n; i++) opts.push(`<button data-h="${i}" aria-pressed="${i === h}">${t(lab)} ${i + 1}</button>`) };
  const act = fam === 'kimi' ? 'SiTU' : 'SiLU'; edge = fam === 'glm' || fam === 'kimi' ? [16, 32] : [8, 16]; const own = R.four && detail4({L, X, w, T, K, nl, h, opts, heads, plain, mm, act});
  let list;
  if (own) list = own;
  else if (step === 'emb') list = [plain('E', 'E', R.E, {rows: V, ch: 13, cw: 14, nolab: 1, note: zh ? '词表' : 'vocabulary', ex: (r, c) => eq(`${esc(V[r])}: ${fmt(R.E[r][c])}`)}), '→', {id: 'x', n: 'x', M: R.emb, ...K, src: r => [{id: 'E', r: ids[r]}], ex: (r, c) => eq(`x[${esc(w[r])}] = E[${esc(w[r])}] → E[${ids[r] + 1}, ${c + 1}] = <b>${fmt(R.emb[r][c])}</b>`)}];
  else if (step === 'norm') list = [plain('x', 'x', L.x, K), '→', normM('o', L.x, L.n1, L.w1)];
  else if (step === 'dproj') { const nm = c => thirds(c).toUpperCase(), qn = `Q ${edge[0]} · K ${edge[1] - edge[0]} · V 16`; list = [plain('x', 'x̂', L.n1, K), '×', plain('W', 'W', X.W, {note: t('weight')}), '=', {id: 'o', n: 'QKV₀', note: qn, M: X.qkv0, ...nl, src: prod('x', 'W'), ex: (r, c) => eq(nm(c)) + dotT(`x̂[${esc(w[r])}]`, L.n1[r], `W[·,${c + 1}]`, col(X.W, c))}] }
  else if (step === 'conv') list = [plain('a', 'QKV₀', X.qkv0, K), '→', {id: 'o', n: 'Q K V', note: `Q ${edge[0]} · K ${edge[1] - edge[0]} · V 16`, M: X.qkv, ...nl, src: (r, c) => [0, 1, 2, 3].filter(j => r - j >= 0).map(j => ({id: 'a', r: r - j, c})), ex: (r, c) => { const a = [], b = [], l = []; for (let j = 0; j < 4; j++) if (r - 3 + j >= 0) { a.push(X.qkv0[r - 3 + j][c]); b.push(X.conv[c * 4 + j]); l.push(esc(w[r - 3 + j])) } return eq(l.join(', ')) + dotT('QKV₀', a, t('weight'), b, X.sum[r][c]) + eq(`SiLU(${fmt(X.sum[r][c])}) = <b>${fmt(X.qkv[r][c])}</b>`) }}];
  else if (step === 'dgate') { const Aw = R.four ? X.A : P[`model.layers.${layer}.linear_attn.A_log`].d.map(Math.exp), b = R.four ? X.dt : P[`model.layers.${layer}.linear_attn.dt_bias`].d;
    list = [plain('x', 'x̂', L.n1, K), '→', {id: 'k', n: zh ? '保留 keep' : 'keep', note: X.rows ? (zh ? '2 个头 × 8 行' : '2 heads × 8 rows') : t('vhead') + ' 1, 2', M: X.keep, max: 1, ...nl, src: rowOf('x'), ex: (r, c) => X.rows ? eq(`f(x̂) = ${fmt(X.a0[r][c])}, A = ${fmt(Aw[c >> 3])}, b = ${fmt(b[c])}`) + eq(`exp(−5 × sigmoid(${fmt(Aw[c >> 3])} × (${fmt(X.a0[r][c])} + ${fmt(b[c])}))) = <b>${fmt(X.keep[r][c])}</b>`) : eq(`x̂·Wₐ = ${fmt(X.a0[r][c])}, A = ${fmt(Aw[c])}, b = ${fmt(b[c])}`) + eq(`exp(−${fmt(Aw[c])} × softplus(${fmt(X.a0[r][c])} + ${fmt(b[c])})) = <b>${fmt(X.keep[r][c])}</b>`)}, {id: 'b', n: zh ? '写入 write' : 'write', note: t('vhead') + ' 1, 2', M: X.beta, max: 1, ...nl, src: rowOf('x'), ex: (r, c) => eq(`sigmoid(x̂·W_b) = sigmoid(${fmt(X.b0[r][c])}) = <b>${fmt(X.beta[r][c])}</b>`)}] }
  else if (step === 'state') {
    heads(2, 'vhead'); opts.push(`<label for="tk">${t('token')} <b>${esc(w[focus])}</b></label><input type="range" id="tk" min="0" max="${T - 1}" value="${focus}">`);
    const s = X.heads[h].steps[focus], m = Math.max(peak(s.prev), peak(s.S)), z = {ch: 18, cw: 18}; let bi = {id: 'S', r: 0, c: 0}; s.S.forEach((q, r) => q.forEach((v, c) => { if (Math.abs(v) > Math.abs(s.S[bi.r][bi.c])) bi = {id: 'S', r, c} }));
    list = [plain('p', zh ? 'S₋₁（之前）' : 'S₋₁ before', s.prev, {...z, max: m, ex: (r, c) => eq(`× keep ${fmt(s.keep[r] ?? s.keep)} = <b>${fmt(s.decayed[r][c])}</b>`)}), ...(X.rows ? ['⊙', plain('f', 'keep', s.keep.map(v => [v]), {...z, cw: 40, max: 1})] : []), '·', plain('k', 'kᵀ', s.k.map(v => [v]), z), '×', plain('d', 'write·(v − k·S)', [s.d], {...z, note: `write ${fmt(s.beta)}`, src: (_, c) => [{id: 'p', c}, {id: 'k'}], ex: (_, c) => dotT('k', s.k, `keep·S₋₁[·,${c + 1}]`, col(s.decayed, c), s.mem[c]) + eq(`${fmt(s.beta)} × (v ${fmt(s.v[c])} − ${fmt(s.mem[c])}) = <b>${fmt(s.d[c])}</b>`)}), '=',
      {id: 'S', n: zh ? 'S（之后）' : 'S after', M: s.S, max: m, ...z, src: (r, c) => [{id: 'p', r, c}, {id: 'k', r}, {id: 'd', c}], ex: (r, c) => eq(`keep ${fmt(s.keep[r] ?? s.keep)} × ${fmt(s.prev[r][c])} + k ${fmt(s.k[r])} × ${fmt(s.d[c])} = <b>${fmt(s.S[r][c])}</b>`)}, '→', plain('o', 'o = q·S', [s.out], {...z, src: (_, c) => [{id: 'S', c}], ex: (_, c) => dotT('q', s.q, `S[·,${c + 1}]`, col(s.S, c), s.out[c])}),
      {id: 'r', n: zh ? '每个词元的贡献' : 'Read from each token', M: w.map((_, j) => [X.heads[h].read[focus][j]]), cw: 52, ch: 21, tok: 1, rows: w, hide: r => r > focus, ex: r => eq(zh ? `展开递推后，输出 o 中 v[${esc(w[r])}] 的系数为 <b>${fmt(X.heads[h].read[focus][r])}</b>。` : `Unrolling the updates, v[${esc(w[r])}] enters the output o with coefficient <b>${fmt(X.heads[h].read[focus][r])}</b>.`)}];
    sel.state ??= bi;
  }
  else if (step === 'dout') list = [plain('o0', 'o', X.o, K), '→', {id: 'g', n: `norm(o) ⊙ ${R.four ? 'sigmoid' : 'SiLU'}(z)`, M: X.g, ...nl, src: cellOf('o0'), ex: (r, c) => eq(`norm(o) = ${fmt(X.on[r][c])}, ${R.four ? 'sigmoid' : 'SiLU'}(${fmt(X.z[r][c])}) = ${fmt(X.zg[r][c])}`) + eq(`${fmt(X.on[r][c])} × ${fmt(X.zg[r][c])} = <b>${fmt(X.g[r][c])}</b>`)}, '×', plain('W', 'W_out', X.Wo, {note: t('weight')}), '=', mm('o', 'Δ', X.g, X.Wo, X.out, 'g', 'W_out', {...nl, src: prod('g', 'W')})];
  else if (step === 'add1') list = addM(L.s1, L.d1, L.mid, 'x', 'Δ', 'x′');
  else if (step === 'mlp') list = [plain('n', 'x̂', L.n2, K), '→', mm('g', 'x̂·W_gate', L.n2, L.Wg, L.mg, 'x̂', 'W_gate', {...nl, src: rowOf('n')}), mm('u', 'x̂·W_up', L.n2, L.Wu, L.mu, 'x̂', 'W_up', {...nl, src: rowOf('n')}), '→', {id: 'p', n: `${act}(gate) ⊙ up`, M: L.mp, ...nl, src: cellOf('g', 'u'), ex: (r, c) => eq(`${act}(${fmt(L.mg[r][c])}) × ${fmt(L.mu[r][c])} = ${fmt(L.ma[r][c])} × ${fmt(L.mu[r][c])} = <b>${fmt(L.mp[r][c])}</b>`)}, '→', mm('o', 'Δ', L.mp, L.Wd, L.mo, `${act}(gate) ⊙ up`, 'W_down', {...nl, src: rowOf('p')})];
  else if (step === 'add2') list = addM(L.s2, L.d2, L.y, 'x′', 'Δ', 'y');
  else if (step === 'aproj') { heads(4, 'head'); const Wq = cut(X.Wq, h * 16, h * 16 + 8), H = X.heads[h]; list = [plain('x', 'x̂', L.n1, K), '×', plain('W', 'W_q', Wq, {note: t('weight')}), '=', mm('q', 'Q', L.n1, Wq, H.q0, 'x̂', 'W_q', {...nl, src: prod('x', 'W')}), mm('k', 'K', L.n1, X.Wk, X.k0, 'x̂', 'W_k', {...nl, src: rowOf('x')}), mm('v', 'V', L.n1, X.Wv, X.v, 'x̂', 'W_v', {...nl, src: rowOf('x')})] }
  else if (step === 'rope') { heads(4, 'head'); const H = X.heads[h], rot = (id, n, A, B) => ({id, n, M: B, ...nl, src: (r, c) => c > 1 ? [{id: id + '0', r, c}] : [{id: id + '0', r, c: 0}, {id: id + '0', r, c: 1}], ex: (r, c) => c > 1 ? eq(zh ? '该列不旋转。' : 'This column is not rotated.') : eq(`θ = ${r}, cos θ = ${fmt(Math.cos(r))}, sin θ = ${fmt(Math.sin(r))}`) + eq(c ? `${fmt(A[r][0])} × ${fmt(Math.sin(r))} + ${fmt(A[r][1])} × ${fmt(Math.cos(r))} = <b>${fmt(B[r][1])}</b>` : `${fmt(A[r][0])} × ${fmt(Math.cos(r))} − ${fmt(A[r][1])} × ${fmt(Math.sin(r))} = <b>${fmt(B[r][0])}</b>`)}); list = [plain('q0', 'norm(Q)', H.qN, K), '→', rot('q', zh ? '旋转后的 Q' : 'Q rotated', H.qN, H.q), plain('k0', 'norm(K)', H.kN, nl), '→', rot('k', zh ? '旋转后的 K' : 'K rotated', H.kN, H.k)]; sel.rope ??= {id: 'q', r: focus, c: 0} }
  else if (step === 'score') { heads(4, 'head'); const H = X.heads[h], hide = (r, c) => c > r, cs = Math.max(15, Math.min(24, Math.floor(222 / T))), cw = 30; list = [plain('q', 'Q', H.q, {...K, cw: 9}), '·', plain('k', 'K', H.k, {...nl, cw: 9}), '=', {id: 's', n: 'Q·Kᵀ / √d', M: H.score, ...nl, cw: cs, hide, src: (r, c) => [{id: 'q', r}, {id: 'k', r: c}], ex: (r, c) => dotT(`q[${esc(w[r])}]`, H.q[r], `k[${esc(w[c])}]`, H.k[c], undefined, ` &nbsp; / √8 = <b>${fmt(H.score[r][c])}</b>`)}, '→', {id: 'a', n: 'A = softmax', fm: x => x > .995 ? '1' : x.toFixed(2).slice(1), M: H.att, max: 1, ...nl, cw, hide, src: rowOf('s'), ex: (r, c) => eq(`exp(${fmt(H.score[r][c])}) / Σ exp(${H.score[r].slice(0, r + 1).map(fmt).join(', ')}) = <b>${fmt(H.att[r][c])}</b>`) + eq(`${esc(w[r])} ← ${esc(w[c])}: ${(H.att[r][c] * 100).toFixed(1)}%`)}]; sel.score ??= {id: 'a', r: focus, c: H.att[focus].indexOf(Math.max(...H.att[focus]))} }
  else if (step === 'read') { heads(4, 'head'); const H = X.heads[h]; list = [plain('a', 'A', H.att, {...K, max: 1, hide: (r, c) => c > r, cw: 20}), '×', plain('v', 'V', H.v, K), '=', {id: 'o', n: 'o', M: H.o, ...nl, src: prod('a', 'v'), ex: (r, c) => dotT(`A[${esc(w[r])}]`, H.att[r].slice(0, r + 1), `V[·,${c + 1}]`, col(H.v, c).slice(0, r + 1), H.o[r][c])}] }
  else if (step === 'aout') list = [plain('o0', 'o', X.o, {...K, note: zh ? '4 个头' : '4 heads'}), '⊙', plain('gt', 'sigmoid(gate)', X.gate, {...nl, max: 1}), '=', {id: 'g', n: 'o ⊙ gate', M: X.g, ...nl, src: cellOf('o0', 'gt'), ex: (r, c) => eq(`${fmt(X.o[r][c])} × ${fmt(X.gate[r][c])} = <b>${fmt(X.g[r][c])}</b>`)}, '→', mm('o', 'Δ', X.g, X.Wo, X.out, 'o ⊙ gate', 'W_o', {...nl, src: prod('g', 'W')})];
  else { const a = ranked().slice(0, 10), T1 = T - 1; opts.push(`<label for="tau">${t('temp')} <b>${tau.toFixed(1)}</b></label><input type="range" id="tau" min="0.2" max="2" step="0.1" value="${tau}">`); const rows = a.map(o => word(o.i)), z = {rows, ch: 24};
    list = [plain('h', 'h', [R.h[T1]], {ch: 24, note: w[T1]}), '·', plain('E', R.U ? 'W' : 'E', a.map(o => (R.U || R.E)[o.i]), {...z, note: zh ? '前 10 个词' : 'top 10 words'}), '=', {id: 'l', n: 'logits', M: a.map(o => [o.l]), ...z, nolab: 1, src: r => [{id: 'h'}, {id: 'E', r}], ex: r => dotT('h', R.h[T1], `${R.U ? 'W' : 'E'}[${esc(rows[r])}]`, (R.U || R.E)[a[r].i], a[r].l)}, '→', {id: 'p', n: 'softmax', M: a.map(o => [o.p]), max: 1, ...z, nolab: 1, src: () => [{id: 'l'}], ex: r => eq(`exp(${fmt(a[r].l)} / ${tau.toFixed(1)}) / Σ₇₄ = <b>${(a[r].p * 100).toFixed(1)}%</b>`)}];
    sel.out ??= {id: 'l', r: 0, c: 0} }
  mats(list);
  if (from) { $(from).previousElementSibling.querySelector('b').textContent = from === 'tk' ? w[focus] : tau.toFixed(1); return } // keep the slider being dragged
  $('opts').innerHTML = opts.join('');
  $('opts').querySelectorAll('[data-h]').forEach(b => b.onclick = () => { stop(); head = +b.dataset.h; if (step === 'score') delete sel.score; detail() });
  const tk = $('tk'), ta = $('tau'); if (tk) tk.oninput = () => { stop(); focus = +tk.value; flow(); detail('tk') }; if (ta) ta.oninput = () => { stop(); tau = +ta.value; flow(); detail('tau') };
}
/*DETAIL4*/
/* ---------- page ---------- */
const order = () => { const a = []; for (let l = -1; l <= N; l++) for (const s of stepsOf(l)) a.push([l, s]); return a };
function go(l, s) { layer = l; step = s; if (l < 0 || l >= N || head >= (kind(l) === 'attn' && l < N ? 4 : 2)) head = 0; panel(); flow() }
function move(d) { const o = order(), i = o.findIndex(([l, s]) => l === layer && s === step) + d; if (o[i]) go(...o[i]); return !!o[i] }
function panel() {
  $('layers').innerHTML = Array.from({length: N + 2}, (_, i) => `<button data-l="${i - 1}" aria-pressed="${i - 1 === layer}">${lname(i - 1)}</button>`).join('');
  $('steps').innerHTML = stepsOf(layer).map(s => `<button style="--part:var(--c-${ROLE_OF[s]})" data-s="${s}"${s === step ? ' aria-current="step"' : ''}>${D(stepText(model, s)[0])}</button>`).join('');
  const cur = $('steps').querySelector('[aria-current]'), n = $('steps'); if (n.scrollWidth > n.clientWidth) n.scrollLeft = cur.offsetLeft - n.offsetLeft - 20;
  const o = order(); $('prev').disabled = layer === -1; $('fwd').disabled = layer === N; detail();
}
/* Playing fills each result matrix cell by cell, then moves on. The memory step replays the tokens instead. */
let raf = 0; const MAIN = {emb: 'x', state: '', rope: 'q', score: 'a', out: 'l', dgate: 'b'};
function stop() { clearTimeout(timer); cancelAnimationFrame(raf); timer = 0; if (sweep) { sweep = null; views.forEach(draw) } $('calc').setAttribute('aria-live', 'polite'); $('flow').classList.remove('on'); $('play').textContent = t('play') }
function film() {
  const mine = timer = setTimeout(() => {}, 0), later = (f, ms) => { timer = setTimeout(f, ms) }, next = () => { sweep = null; if (move(1)) film(); else stop() };
  $('play').textContent = t('pause'); $('flow').classList.add('on'); $('calc').setAttribute('aria-live', 'off');
  if (step === 'state') { const T = ids.length; let i = 0; const tick = () => { focus = i; flow(); detail('tk'); $('tk').value = i; delete sel.state; if (++i < T) later(tick, 420); else later(next, 1400) }; return tick() }
  const v = views.find(v => v.id === (MAIN[step] ?? 'o')), keep = sel[step], n = v.M[0].length, all = v.M.length * n;
  if (matchMedia('(prefers-reduced-motion:reduce)').matches) return later(next, 2600);
  const t0 = performance.now(), span = Math.min(3000, 600 + all * 14);
  const frame = now => { const k = Math.min(all - 1, Math.floor((now - t0) / span * all)); if (k !== sweep?.n) { sweep = {id: v.id, n: Math.max(0, k)}; const r = Math.floor(sweep.n / n), c = sweep.n % n; if (!v.hide?.(r, c)) { sel[step] = {id: v.id, r, c}; explain() } views.forEach(draw) } if (k < all - 1) raf = requestAnimationFrame(frame); else { sweep = null; if (keep) sel[step] = keep; views.forEach(draw); explain(); later(next, 1300) } };
  sweep = {id: v.id, n: 0}; raf = requestAnimationFrame(frame);
}
/* ---------- the released models ---------- */
for (const k in MODELS) MODELS[k].id = k;
const bar = (l, v, m, c, txt) => `<div><span>${l}</span><i${c} style="width:${Math.max(.4, v / m * 100)}%"></i><span>${txt}</span></div>`;
function memory() {
  const {grow, flat, note} = MODELS[model].mem, n = 2 ** +$('ctx').value, a = n * grow[1], d = flat[1], m = Math.max(a, d), size = v => v >= 1e9 ? (v / 1e9).toFixed(2) + 'B' : v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e4 ? (v / 1e3).toFixed(0) + 'K' : big(v);
  $('ctxL').textContent = t('ctx') + big(n); $('memN').textContent = D(note); $('mem').innerHTML = bar(D(grow[0]), a, m, '', size(a)) + bar(D(flat[0]), d, m, '', size(d));
}
function real() { // everything that depends on the chosen model
  const M = MODELS[model], ran = window.REAL_OK && !!REAL[model]?.length, bn = v => zh ? (v * 10 >= 100 ? big(Math.round(v * 10)) : (v * 10).toFixed(1)) + ' 亿' : v.toFixed(v < 100 ? 2 : 0) + 'B', max = Math.max(...M.params.map(p => p[1]));
  $('pick').firstElementChild.innerHTML = Object.entries(MODELS).map(([k, m]) => `<button data-m="${k}" aria-pressed="${k === model}">${m.name}</button>`).join(''); $('pick').setAttribute('aria-label', t('pickH')); { const r = $('pick').firstElementChild, b = r.querySelector('[aria-pressed=true]'); r.scrollLeft = b.offsetLeft - r.offsetLeft - 16 }
  $('mname').textContent = `${M.name} · ${D(M.date)}`; $('mintro').textContent = D(M.intro);
  $('ribbon').innerHTML = M.layers.map((L, i) => `<button data-b="${i + 1}" class="${L.kind}" aria-pressed="${i + 1 === shown()}" aria-label="${zh ? `第 ${i + 1} 层` : `Layer ${i + 1}`}${zh ? '，' : ', '}${D(L.name)}" title="${i + 1} · ${D(L.name)}">${i + 1}</button>`).join(''); block();
  $('nums').innerHTML = M.nums.map(([a, k]) => `<div><b>${a}</b>${D(k)}</div>`).join('');
  $('partsBox').hidden = !M.parts.length; $('parts').innerHTML = M.parts.map(([a, b, f]) => `<div><h4>${D(a)}</h4><p>${D(b)}</p><p class="f">${esc(Array.isArray(f) ? D(f) : f)}</p></div>`).join('');
  $('recorded').hidden = !ran; $('norun').hidden = ran || !M.big; if (M.big) $('noP').textContent = D(M.big);
  $('recH').textContent = t('recH').replace('#', M.name); $('recN').textContent = t(model === 'qwen4' ? 'recN4' : 'recN');
  $('realH').textContent = t('realH').replace('#', M.layers.length); $('realP').textContent = t('realP') + (M.across ? ' ' + t('realX') : '') + (M.across && ran ? ' ' + t('realL') : ''); $('left').textContent = D(M.left);
  $('parP').textContent = D(M.paramText); $('par').innerHTML = M.params.map(([k, v]) => bar(D(k), v, max, ' class="m"', bn(v))).join('');
  const col = ['', 'qwen35', 'qwen9', 'qwen4', 'glm', 'deepseek', 'kimi'], names = [t('vsA'), 'GPT-2 small', ...col.slice(1).map(k => MODELS[k].name)], now = i => i > 1 && col[i - 1] === model ? ' class="now"' : '';
  $('vsHead').innerHTML = `<tr>${names.map((n, i) => `<th${now(i)}>${n}</th>`).join('')}</tr>`; const cell = c => esc(typeof c === 'string' ? c : D(c));
  $('vs').innerHTML = VERSUS.map(([a, why, ...r]) => `<tr><td><b>${D(a)}</b><small>${D(why)}</small></td>${r.map((c, i) => `<td${now(i + 1)} data-l="${names[i + 1].split('-').slice(0, 2).join('-').replace('-35B', '').replace(' small', '')}">${cell(c)}</td>`).join('')}</tr>`).join('');
  memory(); if (ran) rec.paint(); else rec?.paint(); tower?.text();
}
let open = null; const shown = () => Math.min(open ?? MODELS[model].show, MODELS[model].layers.length);
function block() {
  const M = MODELS[model], l = shown(), p = blockPicture(M, l, {D, t, zh, big}); $('block').setAttribute('viewBox', `0 0 ${p.W} ${p.H}`); $('block').innerHTML = p.svg;
  $('blockH').textContent = `${zh ? `第 ${l} 层` : `Layer ${l}`} · ${D(M.layers[l - 1].name)}`; $('block').setAttribute('aria-label', $('blockH').textContent);
  $('ribbon').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', +b.dataset.b === l));
}
// Changing the design keeps the sentence, the layer and the token, so the two can be compared directly.
const choose = k => { if (k === model) return; stop(); model = k; open = null; live(k); R = compute(ids, off); sel = {}; head = 0; const s = stepsOf(layer); if (!s.includes(step)) step = layer < 0 || layer === N ? s.at(-1) : kind(layer) === 'attn' ? 'score' : 'state'; paint(); tower?.swap() };
const sizes = d => Object.entries(MODELS).filter(([k, m]) => k === d || m.like === d);
// sizes of one design next to each other, every pair of bars to scale
function compare(sz) {
  if (sz.length < 2) return; const q = m => m.core.delta.qkv.reduce((n, p) => n + p[0].split(' × ').reduce((a, v) => a * v, 1), 0), sum = m => m.params.reduce((n, p) => n + p[1], 0), bn = v => zh ? (v * 10).toFixed(0) + ' 亿' : v.toFixed(1) + 'B';
  const rows = [['szVec', 'x', m => m.hidden, big], ['szMlp', 'f', m => m.layers[0].ffn[0][2], big], ['szQkv', 'm', q, big], ['szLay', 'w', m => m.layers.length, big], ['szPar', 'w', sum, bn]];
  $('versus').innerHTML = rows.map(([k, r, f, show]) => { const v = sz.map(s => f(s[1])), top = Math.max(...v), up = v.at(-1) / v[0]; return `<div style="--part:var(--${r === 'w' ? 'ink' : 'c-' + r})"><b>${t(k)}</b><em>${up === 1 ? t('szSame') : '× ' + up.toFixed(1)}</em>${sz.map(([id, m], i) => `<span class="${id === model ? 'on' : ''}"><small>${m.name.split('-')[1]}</small><i style="width:${v[i] / top * 58}%"></i>${show(v[i])}</span>`).join('')}</div>` }).join('');
}
// every released model: which layers use attention, then its main sizes to scale
function everyone() {
  const all = Object.entries(MODELS), short = m => m.name.replace('-35B-A3B', '').replace('-Flash-1214', '').replace('-Flash', '').replace('-Pro', ''), on = k => k === model ? 'on' : '';
  $('strips').innerHTML = all.map(([k, m]) => `<div class="${on(k)}"><span>${short(m)}</span><span class="cells" aria-hidden="true">${m.layers.map(l => `<i class="${l.kind}"></i>`).join('')}</span><span>${t('evC').replace('#', m.layers.filter(l => l.kind === 'attn').length).replace('@', m.layers.length)}</span></div>`).join('');
  const total = m => parseFloat(m.nums[0][0]) * (/T$/.test(m.nums[0][0]) ? 1000 : 1), used = m => m.layers.some(l => l.experts) ? parseFloat(m.nums[1][0]) : total(m), count = v => v >= 1000 ? v / 1000 + (zh ? ' 万亿' : 'T') : zh ? big(Math.round(v * 10)) + ' 亿' : v + 'B', context = m => +m.nums.at(-1)[0].replace(/,/g, '');
  $('bars4').innerHTML = [['szVec', 'c-x', m => m.hidden, big], ['szPar', 'ink', total, count], ['szUse', 'c-f', used, count], ['szCtx', 'c-m', context, big]].map(([key, color, f, show]) => { const top = Math.max(...all.map(([, m]) => f(m))); return `<div style="--part:var(--${color})"><b>${t(key)}</b>${all.map(([k, m]) => `<span class="${on(k)}"><small>${short(m)}</small><i style="width:${Math.max(.8, f(m) / top * 38)}%"></i>${show(f(m))}</span>`).join('')}</div>` }).join('');
}
function thumb(k) { const d = DESIGN[k], c = r => `var(--c-${r})`; let s = d.recall ? `<path d="M2 16H206" stroke="${c('x')}" stroke-width="5"/><path d="M4 16V10H206M104 16V4H206" fill="none" stroke="${c('x')}" stroke-width="2"/>` : ''; for (let i = 0; i < (d.recall ? 0 : d.lines); i++) s += `<path d="M2 ${6 + i * 4}H206" stroke="${c('x')}" stroke-width="${d.lines > 1 ? 2 : 5}"/>`;
  for (let l = 0; l < 4; l++) { const x = 8 + l * 50, attn = k === 'deepseek' || l === 3; s += `<rect x="${x}" y="25" width="19" height="38" rx="3" fill="${c('m')}" opacity="${attn ? 1 : .45}"/>` + (k === 'deepseek' && l > 1 ? `<rect x="${x}" y="25" width="8" height="38" rx="3" fill="${c('k')}"/>` : '') + (d.moe[l] ? Array.from({length: 8}, (_, i) => `<rect x="${x + 22 + (i % 2) * 10}" y="${25 + (i >> 1) * 10}" width="8" height="8" fill="${c('f')}" opacity="${(i * 5 + l) % 8 < 2 ? 1 : .35}"/>`).join('') : `<rect x="${x + 22}" y="25" width="18" height="38" rx="3" fill="${c('f')}"/>`) + (d.ng && l === 1 ? `<rect x="${x - 7}" y="14" width="12" height="9" fill="${c('g')}"/>` : '') }
  return `<svg viewBox="0 0 208 66" aria-hidden="true">${s}</svg>` }
function paint() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en'; document.title = zh ? '大模型图解：Qwen、DeepSeek、GLM、Kimi' : 'LLM Explainer: Qwen, DeepSeek, GLM, Kimi';
  document.querySelectorAll('[data-t]').forEach(e => e.textContent = t(e.dataset.t));
  $('en').setAttribute('aria-pressed', !zh); $('zh').setAttribute('aria-pressed', zh); $('text').setAttribute('aria-label', zh ? '输入句子' : 'Prompt');
  $('ex').innerHTML = EXAMPLES.map((e, i) => [e, i]).filter(([, i]) => (i > 2) === zh).map(([e, i]) => `<button data-e="${i}" aria-pressed="${join(ids) === e}">${esc(e)}</button>`).join('');
  const best = ranked()[0]; $('next').textContent = `${t('add')} “${word(best.i)}”`; $('next').disabled = ids.length >= MAX; $('undo').disabled = ids.length < 2; $('msg').textContent = message ? t(message) : '';
  $('words').innerHTML = V.map((w, i) => `<button data-w="${i}">${esc(w)}</button>`).join('');
  $('play').textContent = t(timer ? 'pause' : 'play');
  $('jump').innerHTML = Object.entries(MODELS).filter(([, m]) => !m.like).map(([k, m]) => `<button data-m="${k}" aria-pressed="${k === fam}"><b>${m.name.replace('-1214', '')}${sizes(k).slice(1).map(s => ' / ' + s[1].name.split('-').at(-1)).join('')}</b>${thumb(k)}<span>${D(DESIGN[k].short)}</span></button>`).join('');
  const sz = sizes(fam); $('size').hidden = sz.length < 2; compare(sz); everyone(); $('sizes').innerHTML = sz.map(([k, m]) => `<button data-m="${k}" aria-pressed="${k === model}">${m.name}</button>`).join('');
  $('links').innerHTML = Object.values(MODELS).map(m => `<a href="https://huggingface.co/${m.repo}">${m.name}</a>`).join(' · ');
  real(); flow(); panel();
}
const setLang = (z, save) => { zh = z; if (save) { try { localStorage.setItem('qx-lang', z ? 'zh' : 'en') } catch {} history.replaceState(null, '', z ? '#zh' : '#en') } };
const swap = z => { const other = EXAMPLES.findIndex(e => e === join(ids)); setLang(z, true); if (other >= 0 && (other > 2) !== z) setIds(tokenize(EXAMPLES[(other + 3) % 6]).out); else paint() };
$('en').onclick = () => swap(false); $('zh').onclick = () => swap(true);
addEventListener('hashchange', () => { if (/^#(en|zh)$/.test(location.hash)) swap(location.hash === '#zh') });
$('form').onsubmit = e => { e.preventDefault(); submit() };
$('next').onclick = () => setIds([...ids, ranked()[0].i]); $('undo').onclick = () => setIds(ids.slice(0, -1));
$('ex').onclick = e => { const b = e.target.closest('[data-e]'); if (b) setIds(tokenize(EXAMPLES[b.dataset.e]).out) };
$('words').onclick = e => { const b = e.target.closest('[data-w]'); if (b) setIds([...ids, +b.dataset.w]) };
$('layers').onclick = e => { const b = e.target.closest('[data-l]'); if (b) { stop(); const l = +b.dataset.l, s = stepsOf(l); go(l, s.includes(step) ? step : l < 0 || l === N ? s[0] : kind(l) === 'attn' ? 'score' : 'state') } };
$('steps').onclick = e => { const b = e.target.closest('[data-s]'); if (b) { stop(); go(layer, b.dataset.s) } };
$('flow').onclick = e => { const g = e.target.closest('[data-go]'), f = e.target.closest('[data-f]'); if (g || f) stop(); if (g) { const [l, s] = g.dataset.go.split(','); go(+l, s); $('calcs').scrollIntoView({block: 'start', behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth'}) } if (f) { focus = +f.dataset.f; sel = {}; flow(); detail() } };
$('prev').onclick = () => { stop(); move(-1) }; $('fwd').onclick = () => { stop(); move(1) };
$('play').onclick = () => { if (timer) return stop(); if (layer === N) go(-1, 'emb'); film() };
$('ctx').oninput = memory;
$('ribbon').onclick = e => { const b = e.target.closest('[data-b]'); if (b) { open = +b.dataset.b; block() } };
$('off').onclick = e => { const b = e.target.closest('[data-off]'); if (b) { stop(); off[b.dataset.off] = !off[b.dataset.off]; R = compute(ids, off); paint() } };
$('sizes').onclick = e => { const b = e.target.closest('[data-m]'); if (b) { choose(b.dataset.m); $('sizes').querySelector('[aria-pressed=true]').focus({preventScroll: true}) } };
$('jump').onclick = e => { const b = e.target.closest('[data-m]'); if (!b || b.dataset.m === fam) return; const y = b.getBoundingClientRect().top; choose(sizes(b.dataset.m).at(-1)[0]); const n = $('jump').querySelector('[aria-pressed=true]'); n.focus({preventScroll: true}); scrollBy({top: n.getBoundingClientRect().top - y, behavior: 'instant'}) }; $('pick').onclick = e => { const b = e.target.closest('[data-m]'); if (b) { choose(b.dataset.m); $('pick').scrollIntoView({block: 'start', behavior: 'instant'}); $('pick').querySelector('[aria-pressed=true]').focus({preventScroll: true}) } };
const recolor = () => { palette(); tower?.paint(); rec?.paint(); flow(); views.forEach(draw) };
new MutationObserver(recolor).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']}); matchMedia('(prefers-color-scheme:dark)').addEventListener('change', recolor);
rec = window.REAL_OK ? makeRecorded({t, esc, lang: () => zh, shade, D, spec: () => MODELS[model], changed: () => { tower?.text(); tower?.ask() }}) : null;
tower = window.THREE && makeTower({t, D, big, lang: () => zh, still: () => matchMedia('(prefers-reduced-motion:reduce)').matches, model: () => MODELS[model], picks: rec}); if (!tower) $('space').hidden = true;
const hot = window.claude?.hot; hot?.snapshot?.(() => ({ids, off, model, layer, step, focus, head, tau, zh, text: $('text').value}));
const start = d => {
  let saved; try { saved = localStorage.getItem('qx-lang') } catch {}
  setLang(d.zh ?? (/^#(en|zh)$/.test(location.hash) ? location.hash === '#zh' : saved ? saved === 'zh' : /^zh/.test(navigator.language)));
  palette(); if (d.off) off = d.off; if (MODELS[d.model] && d.model !== model) choose(d.model); if (d.layer !== undefined) ({layer, step, head, tau} = d);
  setIds(d.ids?.length ? d.ids : tokenize(EXAMPLES[zh ? 3 : 0]).out);
  if (d.ids) { focus = d.focus; $('text').value = d.text; flow(); detail() }
};
hot?.ready ? hot.ready(d => start(d || {})) : start(hot?.data ?? {});
}
