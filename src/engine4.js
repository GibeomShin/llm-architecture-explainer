// The four newer miniatures (Qwen4, GLM-5.3, DeepSeek-V4.1, Kimi K3.1 designs). Four residual streams, attention residuals,
// experts, n-gram tables, sparse and compressed attention. Checked against train_minis.py, which is checked against transformers.
const nrm = (X, w, base = 0, eps = 1e-6) => X.map(r => { const s = Math.sqrt(dot(r, r) / r.length + eps); return r.map((v, i) => v / s * (w ? base + w[i] : 1)) });
const nrmS = (X, w, H) => X.map(r => { const o = []; for (let i = 0; i < r.length; i += H) { const p = r.slice(i, i + H), s = Math.sqrt(dot(p, p) / H + 1e-6); p.forEach((v, j) => o.push(v / s * (1 + w[i + j]))) } return o });
const flatS = xs => xs[0].map((_, t) => xs.flatMap(x => x[t])), splitS = (X, H) => [0, 1, 2, 3].map(s => cut(X, s * H, (s + 1) * H));
const rotq = (x, d) => x.map((r, t) => { const [p, th, rd, pairs, back] = d(t), o = r.slice(), n = r.length, at = pairs ? n - rd : 0; for (let i = 0; i < rd / 2; i++) { const a = (back ? -p : p) / th ** (2 * i / rd), C = Math.cos(a), S = Math.sin(a), j = at + (pairs ? 2 * i : i), k = pairs ? j + 1 : j + rd / 2; o[j] = r[j] * C - r[k] * S; o[k] = r[k] * C + r[j] * S } return o });
const GRP = 2, BUD = 3, WINDOW = 4, clamp = (v, a, b) => Math.max(a, Math.min(b, v)), root = g => Math.sqrt(Math.max(Math.abs(g), 1e-6)) * Math.sign(g);

// The memory update of DeltaNet and KDA. keep[t][h] is a list with one rate per memory row.
function memoryMix(L, T, D, V0, kAt, act) {
  L.qkv = zeros(T, L.qkv0[0].length); L.sum = zeros(T, L.qkv0[0].length);
  for (let t = 0; t < T; t++) for (let ch = 0; ch < L.qkv0[0].length; ch++) { let s = 0; for (let j = 0; j < 4; j++) if (t - 3 + j >= 0) s += L.conv[ch * 4 + j] * L.qkv0[t - 3 + j][ch]; L.sum[t][ch] = s; L.qkv[t][ch] = silu(s) }
  L.o = zeros(T, 2 * D); L.heads = []; L.V0 = V0;
  for (let h = 0; h < 2; h++) {
    let S = zeros(D, D), R = zeros(D, T); const steps = [], read = zeros(T, T), [qa, ka] = kAt(h);
    for (let t = 0; t < T; t++) {
      const q = l2(L.qkv[t].slice(qa, qa + D)).map(v => v / Math.sqrt(D)), k = l2(L.qkv[t].slice(ka, ka + D)), v = L.qkv[t].slice(V0 + h * D, V0 + (h + 1) * D), keep = L.rates(t, h), beta = L.beta[t][h];
      const prev = S, S1 = S.map((r, i) => r.map(z => z * keep[i])), mem = v.map((_, j) => dot(k, col(S1, j))), err = v.map((z, j) => z - mem[j]), d = err.map(z => z * beta);
      S = S1.map((r, i) => r.map((z, j) => z + k[i] * d[j])); const out = v.map((_, j) => dot(q, col(S, j)));
      const R1 = R.map((r, i) => r.map(z => z * keep[i])), rm = Array.from({length: T}, (_, j) => dot(k, col(R1, j)));
      R = R1.map((r, i) => r.map((z, j) => z + k[i] * beta * ((j === t) - rm[j]))); read[t] = Array.from({length: T}, (_, j) => dot(q, col(R, j)));
      out.forEach((z, j) => L.o[t][h * D + j] = z); steps.push({q, k, v, keep, beta, prev, decayed: S1, mem, err, d, S, out});
    }
    L.heads.push({steps, read});
  }
  L.zg = L.z.map(r => r.map(sig)); L.on = L.o.map(r => [0, 1].flatMap(h => { const p = r.slice(h * D, h * D + D), s = Math.sqrt(dot(p, p) / D + L.eps); return p.map((v, j) => v / s * L.nw[j]) }));
  L.g = mul(L.on, L.zg); L.out = matmul(L.g, L.Wo); L.read = L.heads[0].read.map((r, t) => r.map((_, j) => L.heads.reduce((s, h) => s + Math.abs(h.read[t][j]), 0) / 2)); return L;
}
function qwenDelta(x, w, p) {
  const L = {W: w.W(p + 'in_proj_qkv.weight'), conv: w.v(p + 'conv1d.weight'), nw: w.v(p + 'norm.weight'), Wo: w.W(p + 'out_proj.weight'), eps: 1e-6}, A = L.A = w.v(p + 'A_log').map(Math.exp), dt = L.dt = w.v(p + 'dt_bias');
  L.qkv0 = matmul(x, L.W); L.b0 = matmul(x, w.W(p + 'in_proj_b.weight')); L.a0 = matmul(x, w.W(p + 'in_proj_a.weight')); L.beta = L.b0.map(r => r.map(sig)); L.keep = L.a0.map(r => r.map((v, h) => Math.exp(-A[h] * softplus(v + dt[h]))));
  L.z = matmul(x, w.W(p + 'in_proj_z.weight')); L.rates = (t, h) => Array(8).fill(L.keep[t][h]); return memoryMix(L, x.length, 8, 16, () => [0, 8]);
}
function kda(x, w, p, full) {
  const Ws = ['q', 'k', 'v'].map(n => w.W(p + n + '_proj.weight')), L = {W: Ws[0].map((_, i) => Ws.flatMap(M => M[i])), conv: w.v(p + 'conv1d.weight'), nw: w.v(p + 'o_norm.weight'), Wo: w.W(p + 'o_proj.weight'), eps: 1e-5, rows: 1}, A = L.A = w.v(p + 'forget_gate.A_log').map(Math.exp), dt = L.dt = w.v(p + 'forget_gate.dt_bias');
  L.qkv0 = matmul(x, L.W); L.b0 = matmul(x, w.W(p + 'b_proj.weight')); L.beta = L.b0.map(r => r.map(sig)); L.a0 = matmul(matmul(x, w.W(p + 'forget_gate.f_a_proj.weight')), w.W(p + 'forget_gate.f_b_proj.weight'));
  L.keep = L.a0.map(r => r.map((v, j) => Math.exp(-5 * sig(A[j >> 3] * (v + dt[j]))))); L.z = full ? matmul(x, w.W(p + 'g_proj.weight')) : matmul(matmul(x, w.W(p + 'g_a_proj.weight')), w.W(p + 'g_b_proj.weight')); L.rates = (t, h) => L.keep[t].slice(h * 8, h * 8 + 8);
  return memoryMix(L, x.length, 8, 32, h => [h * 8, 16 + h * 8]);
}
// which complete groups each token reads: the best BUD by index score
const pickGroups = (score, T) => Array.from({length: T}, (_, t) => { const n = Math.floor((t + 1) / GRP), o = [...Array(n).keys()].sort((a, b) => score[t][b] - score[t][a]).slice(0, BUD); return Array.from({length: Math.floor(T / GRP)}, (_, g) => o.includes(g)) });
const maskSoft = (s, see) => { let m = -Infinity; s.forEach((v, j) => { if (see(j) && v > m) m = v }); const e = s.map((v, j) => see(j) ? Math.exp(v - m) : 0), z = e.reduce((a, b) => a + b, 0) || 1; return e.map(v => v / z) };
const avg = (hs, f) => hs[0].att.map((r, t) => r.map((_, j) => hs.reduce((s, h) => s + h.att[t][j], 0) / hs.length));
function finish(L, T) {
  const n = Math.floor(T / GRP); L.see = (t, j) => j <= t && (j >= Math.floor((t + 1) / GRP) * GRP || L.chosen[t][j >> 1]); L.o = zeros(T, 32);
  L.heads.forEach((H, h) => { H.score = H.q.map(a => H.k.map(b => dot(a, b) / Math.sqrt(8))); H.att = H.score.map((r, t) => maskSoft(r, j => L.see(t, j))); H.o = matmul(H.att, H.v); H.o.forEach((r, t) => r.forEach((z, j) => L.o[t][h * 8 + j] = z)) }); L.read = avg(L.heads);
}
function qsa(x, w, p) {
  const T = x.length, n = Math.floor(T / GRP), L = {sparse: 1, Wq: w.W(p + 'q_proj.weight'), Wk: w.W(p + 'k_proj.weight'), Wv: w.W(p + 'v_proj.weight'), Wo: w.W(p + 'o_proj.weight')}, at = t => [t, 1e4, 2];
  L.qg = matmul(x, L.Wq); L.k0 = matmul(x, L.Wk); L.v = matmul(x, L.Wv); const m = L.im = matmul(x, w.W(p + 'indexer.index_qk_proj.weight')), qn = w.v(p + 'indexer.q_layernorm.weight'), kn = w.v(p + 'indexer.k_layernorm.weight');
  L.iq = [0, 1].map(h => rotq(nrm(cut(m, h * 8, h * 8 + 8), qn, 1), at)); L.ik = rotq(nrm(Array.from({length: n}, (_, g) => cut(m, 16, 24)[2 * g].map((v, j) => (v + m[2 * g + 1][16 + j]) / 2)), kn, 1), g => [g * GRP, 1e4, 2]);
  L.iscore = x.map((_, t) => L.ik.map(k => L.iq.reduce((s, q) => s + Math.max(0, dot(q[t], k)), 0) / Math.sqrt(8))); L.chosen = pickGroups(L.iscore, T);
  const qN = w.v(p + 'q_norm.weight'), kN = nrm(L.k0, w.v(p + 'k_norm.weight'), 1), k = rotq(kN, at); L.gate = zeros(T, 32);
  L.heads = [0, 1, 2, 3].map(h => { const q0 = cut(L.qg, h * 16, h * 16 + 8), N = nrm(q0, qN, 1); cut(L.qg, h * 16 + 8, h * 16 + 16).forEach((r, t) => r.forEach((v, j) => L.gate[t][h * 8 + j] = sig(v))); return {q0, qN: N, kN, q: rotq(N, at), k, v: L.v} });
  finish(L, T); L.g = mul(L.o, L.gate); L.out = matmul(L.g, L.Wo); return L;
}
function mla(x, w, p) {
  const T = x.length, n = Math.floor(T / GRP), L = {sparse: 1, squeeze: 1, Wa: w.W(p + 'q_a_proj.weight'), Wb: w.W(p + 'q_b_proj.weight'), Wc: w.W(p + 'kv_a_proj_with_mqa.weight'), We: w.W(p + 'kv_b_proj.weight'), Wo: w.W(p + 'o_proj.weight')}, i = p + 'indexer.';
  L.qr0 = matmul(x, L.Wa); L.qr = nrm(L.qr0, w.v(p + 'q_a_layernorm.weight'), 0, 1e-5); L.q0 = matmul(L.qr, L.Wb); L.c0 = matmul(x, L.Wc); L.c = nrm(L.c0, w.v(p + 'kv_a_layernorm.weight'), 0, 1e-5); L.kv = matmul(L.c, L.We);
  const qi = matmul(L.qr, w.W(i + 'wq_b.weight')), wk = matmul(x, w.W(i + 'wk.weight')), kw = w.v(i + 'k_norm.weight'), kb = w.v(i + 'k_norm.bias'), gt = matmul(x, w.W(i + 'index_kpool_compress_gate')), ape = w.m(i + 'index_kpool_compress_ape'), wt = matmul(x, w.W(i + 'weights_proj.weight'));
  const kn = wk.map(r => { const m = r.reduce((a, b) => a + b) / 8, s = Math.sqrt(r.reduce((a, b) => a + (b - m) ** 2, 0) / 8 + 1e-6); return r.map((v, j) => (v - m) / s * kw[j] + kb[j]) });
  L.ik = Array.from({length: n}, (_, g) => kn[0].map((_, j) => { const s = softmax([0, 1].map(o => gt[2 * g + o][j] + ape[o][j])); return s[0] * kn[2 * g][j] + s[1] * kn[2 * g + 1][j] })); L.iq = [0, 1].map(h => cut(qi, h * 8, h * 8 + 8));
  L.iscore = x.map((_, t) => L.ik.map(k => L.iq.reduce((s, q, h) => s + Math.max(0, dot(q[t], k) / Math.sqrt(8)) * wt[t][h] / Math.SQRT2, 0))); L.chosen = pickGroups(L.iscore, T);
  L.heads = [0, 1, 2, 3].map(h => ({q: cut(L.q0, h * 8, h * 8 + 8), k: cut(L.kv, h * 16, h * 16 + 8), v: cut(L.kv, h * 16 + 8, h * 16 + 16)})); L.v = L.heads[0].v; L.k0 = L.heads[0].k; finish(L, T); L.g = L.o; L.out = matmul(L.o, L.Wo); return L;
}
// DeepSeek: the latest 4 tokens in full, plus (from layer 3 on) the best 3 compressed entries out of a cache made by layer 3
function windowAttn(x, w, p, l, sh) {
  const T = x.length, th = l < 2 ? 1e4 : 4e4, at = t => [t, th, 4, 1], L = {win: 1, comp: l > 1, source: l === 2, squeeze: 1, Wa: w.W(p + 'wq_a.weight'), Wb: w.W(p + 'wq_b.weight'), Wc: w.W(p + 'wkv.weight'), Wo: w.W(p + 'wo_b.weight'), sink: w.v(p + 'attn_sink')};
  L.qr0 = matmul(x, L.Wa); L.qr = nrm(L.qr0, w.v(p + 'q_norm.weight'), 0, 1e-20); L.q0 = matmul(L.qr, L.Wb); L.c0 = matmul(x, L.Wc); L.c = nrm(L.c0, w.v(p + 'kv_norm.weight'), 0, 1e-20); L.k0 = rotq(L.c, at); L.v = L.k0; let kv = L.k0; const n = L.comp ? Math.floor(T / GRP) : 0;
  if (l === 2) {
    const a = matmul(x, w.W(p + 'c_wkv.weight')), g = matmul(x, w.W(p + 'c_wgate.weight')), gp = t => [t * GRP, th, 4, 1]; L.pa = a; L.pw = g.map((r, t) => r.map((v, j) => { const o = t ^ 1; return o < T ? softmax([v, g[o][j]])[0] : 0 }));
    const lat = nrm(Array.from({length: n}, (_, i) => a[0].map((_, j) => a[2 * i][j] * L.pw[2 * i][j] + a[2 * i + 1][j] * L.pw[2 * i + 1][j])), w.v(p + 'c_norm.weight'), 0, 1e-20); sh.kv = rotq(lat, gp);
    L.ik = n ? rotq(nrm(matmul(lat, w.W(p + 'i_wk.weight')), w.v(p + 'i_k_norm.weight'), 0, 1e-20), gp) : []; const qi = matmul(L.qr, w.W(p + 'i_wq_b.weight')), wt = matmul(x, w.W(p + 'i_weights_proj.weight')); L.iq = [0, 1].map(h => rotq(cut(qi, h * 8, h * 8 + 8), at));
    sh.score = x.map((_, t) => L.ik.map(k => L.iq.reduce((s, q, h) => s + Math.max(0, dot(q[t], k)) * wt[t][h] / 4, 0))); sh.chosen = pickGroups(sh.score, T); sh.iq = L.iq; sh.ik = L.ik;
  }
  if (L.comp) { Object.assign(L, {cache: sh.kv, iscore: sh.score, chosen: sh.chosen, iq: sh.iq, ik: sh.ik}); kv = [...kv, ...sh.kv] }
  L.kv = kv; L.see = (t, j) => j < T ? j <= t && j > t - WINDOW : L.chosen[t][j - T]; L.o = zeros(T, 32);
  L.heads = [0, 1, 2, 3].map(h => { const q = rotq(cut(L.q0, h * 8, h * 8 + 8), at), H = {q, k: kv, v: kv, sink: L.sink[h]}; H.score = q.map(a => kv.map(b => dot(a, b) / Math.sqrt(8))); H.att = H.score.map((r, t) => maskSoft([...r, H.sink], j => j === kv.length || L.see(t, j)).slice(0, -1)); H.o0 = matmul(H.att, kv); H.o = rotq(H.o0, t => [t, th, 4, 1, 1]); H.o.forEach((r, t) => r.forEach((z, j) => L.o[t][h * 8 + j] = z)); return H });
  const oa = w.v(p + 'wo_a'); L.g = L.o.map(r => { const o = []; for (let g = 0; g < 2; g++) for (let i = 0; i < 8; i++) { let s = 0; for (let j = 0; j < 16; j++) s += r[g * 16 + j] * oa[g * 128 + i * 16 + j]; o.push(s) } return o }); L.out = matmul(L.g, L.Wo);
  const m = avg(L.heads); L.read = m.map(r => r.slice(0, T)); L.readC = L.comp ? m.map(r => r.slice(T)) : null; return L;
}
const situ = g => 4 * Math.tanh(g / 4) * sig(g), bend = u => 25 * Math.tanh(u / 25); // Kimi's activation: a SiLU that levels off
function dense(x, w, p, lim) { const L = {Wg: w.W(p + 'gate_proj.weight'), Wu: w.W(p + 'up_proj.weight'), Wd: w.W(p + 'down_proj.weight')}, a = v => lim ? Math.min(10, v) : v, b = v => lim ? clamp(v, -10, 10) : v; L.mg = matmul(x, L.Wg); L.ma = L.mg.map(r => r.map(v => lim === 'situ' ? situ(v) : silu(a(v)))); L.mu = matmul(x, L.Wu); L.mp = L.ma.map((r, i) => r.map((v, j) => v * (lim === 'situ' ? bend(L.mu[i][j]) : b(L.mu[i][j])))); L.mo = matmul(L.mp, L.Wd); return L }
function moe(x, w, p, kind) {
  const q = kind === 'qwen4', L = {Wr: w.W(p + 'gate.weight')}, up = w.W(p + 'experts.gate_up_proj'), dn = w.W(p + 'experts.down_proj'), scale = {qwen4: 1, glm: 2.5, deepseek: 1.5}[kind]; L.r = matmul(x, L.Wr); L.p = L.r.map(r => q ? softmax(r) : r.map(v => kind === 'glm' ? sig(v) : Math.sqrt(softplus(v)))); L.scale = scale;
  L.top = L.p.map(r => [...r.keys()].sort((a, b) => r[b] - r[a]).slice(0, 2)); L.w = L.p.map((r, t) => { const s = L.top[t].reduce((a, e) => a + r[e], 0); return r.map((v, e) => L.top[t].includes(e) ? v / s * scale : 0) });
  L.runs = x.map((r, t) => L.top[t].map(e => { const g = matmul([r], cut(up, e * 32, e * 32 + 16))[0], u = matmul([r], cut(up, e * 32 + 16, e * 32 + 32))[0], m = g.map((v, j) => q ? silu(v) * u[j] : silu(Math.min(10, v)) * clamp(u[j], -10, 10)); return {e, w: L.w[t][e], g, u, m, y: matmul([m], cut(dn, e * 16, e * 16 + 16))[0]} }));
  L.shared = dense(x, w, p + (q ? 'shared_expert.' : 'shared_experts.'), !q); L.sg = q ? matmul(x, w.W(p + 'shared_expert_gate.weight')).map(r => sig(r[0])) : x.map(() => 1);
  L.mo = x.map((_, t) => L.shared.mo[t].map((v, j) => v * L.sg[t] + L.runs[t].reduce((s, z) => s + z.w * z.y[j], 0))); return L;
}
// Kimi: attention over the best 5 single tokens. Q, K and V come from squeezed vectors, the last 2 numbers of K are shared by all heads
const PICK1 = 5;
function gatedMla(x, w, p) {
  const T = x.length, i = p + 'indexer.', L = {sparse: 1, squeeze: 1, single: 1, Wa: w.W(p + 'q_a_proj.weight'), Wb: w.W(p + 'q_b_proj.weight'), Wc: w.W(p + 'kv_a_proj_with_mqa.weight'), We: w.W(p + 'kv_b_proj.weight'), Wg: w.W(p + 'g_proj.weight'), Wo: w.W(p + 'o_proj.weight')};
  L.qr0 = matmul(x, L.Wa); L.qr = nrm(L.qr0, w.v(p + 'q_a_layernorm.weight')); L.q0 = matmul(L.qr, L.Wb); L.c0 = matmul(x, L.Wc); L.c = nrm(cut(L.c0, 0, 8), w.v(p + 'kv_a_layernorm.weight')); L.kr = cut(L.c0, 8, 10); L.kv = matmul(L.c, L.We);
  const qi = matmul(L.qr, w.W(i + 'wq_b.weight')), kw = w.v(i + 'k_norm.weight'), kb = w.v(i + 'k_norm.bias'), wt = matmul(x, w.W(i + 'weights_proj.weight'));
  L.ik = matmul(x, w.W(i + 'wk.weight')).map(r => { const m = r.reduce((a, b) => a + b) / 8, s = Math.sqrt(r.reduce((a, b) => a + (b - m) ** 2, 0) / 8 + 1e-6); return r.map((v, j) => (v - m) / s * kw[j] + kb[j]) }); L.iq = [0, 1].map(h => cut(qi, h * 8, h * 8 + 8));
  L.iscore = x.map((_, t) => L.ik.map(k => L.iq.reduce((s, q, h) => s + Math.max(0, dot(q[t], k) / Math.sqrt(8)) * wt[t][h] / Math.SQRT2, 0)));
  L.chosen = L.iscore.map((r, t) => { const o = [...Array(t + 1).keys()].sort((a, b) => r[b] - r[a]).slice(0, PICK1); return r.map((_, j) => o.includes(j)) }); L.see = (t, j) => L.chosen[t][j]; L.o = zeros(T, 32);
  L.heads = [0, 1, 2, 3].map(h => { const H = {q: cut(L.q0, h * 8, h * 8 + 8), k: cut(L.kv, h * 14, h * 14 + 6).map((r, t) => [...r, ...L.kr[t]]), v: cut(L.kv, h * 14 + 6, h * 14 + 14)}; H.score = H.q.map(a => H.k.map(b => dot(a, b) / Math.sqrt(8))); H.att = H.score.map((r, t) => maskSoft(r, j => L.see(t, j))); H.o = matmul(H.att, H.v); H.o.forEach((r, t) => r.forEach((z, j) => L.o[t][h * 8 + j] = z)); return H });
  L.v = L.heads[0].v; L.k0 = L.heads[0].k; L.read = avg(L.heads); L.gate = matmul(x, L.Wg).map(r => r.map(sig)); L.g = mul(L.o, L.gate); L.out = matmul(L.g, L.Wo); return L;
}
// Kimi: the chosen experts work on a vector squeezed to half its width
function latentMoe(x, w, p) {
  const L = {latent: 1, scale: 1, Wr: w.W(p + 'gate.weight'), Wl: w.W(p + 'routed_expert_down_proj.weight'), Wb: w.W(p + 'routed_expert_up_proj.weight'), ln: w.v(p + 'routed_expert_norm.weight')}, up = w.W(p + 'experts.gate_up_proj'), dn = w.W(p + 'experts.down_proj'); L.r = matmul(x, L.Wr); L.p = L.r.map(r => r.map(sig));
  L.top = L.p.map(r => [...r.keys()].sort((a, b) => r[b] - r[a]).slice(0, 2)); L.w = L.p.map((r, t) => { const s = L.top[t].reduce((a, e) => a + r[e], 0); return r.map((v, e) => L.top[t].includes(e) ? v / s : 0) }); L.z = matmul(x, L.Wl);
  L.runs = L.z.map((r, t) => L.top[t].map(e => { const g = matmul([r], cut(up, e * 32, e * 32 + 16))[0], u = matmul([r], cut(up, e * 32 + 16, e * 32 + 32))[0], m = g.map((v, j) => situ(v) * bend(u[j])); return {e, w: L.w[t][e], g, u, m, y: matmul([m], cut(dn, e * 8, e * 8 + 8))[0]} }));
  L.mixd = L.runs.map(u => u[0].y.map((_, j) => u.reduce((s, z) => s + z.w * z.y[j], 0))); L.mn = nrm(L.mixd, L.ln, 0, 1e-5); L.back = matmul(L.mn, L.Wb); L.shared = dense(x, w, p + 'shared_experts.', 'situ'); L.mo = add(L.back, L.shared.mo); return L;
}
// Kimi's skip connection. One running sum collects results; every 2 layers it is saved and a new one starts. Each block reads a softmax-weighted mix of everything saved plus the sum.
const SAVE = 2;
function runKimi(ids, P, c, off) {
  const w = reader(P), T = ids.length, E = w.m('embed_tokens.weight'), U = w.m('lm_head.weight'), R = {ids, E, U, emb: ids.map(i => E[i].slice()), layers: [], four: 1, recall: 1}, z0 = zeros(T, 16); let saved = [], sum = R.emb;
  const recall = (xs, n, normName) => { const nw = w.v(n + '_norm.weight'), pw = w.v(n + '_proj.weight'), h = {xs, wn: w.v(normName)}; h.score = ids.map((_, t) => xs.map(x => { const s = Math.sqrt(dot(x[t], x[t]) / 16 + 1e-5); return x[t].reduce((a, v, j) => a + v / s * nw[j] * pw[j], 0) })); h.use = xs.length > 1 ? h.score.map(softmax) : ids.map(() => [1]); h.x0 = ids.map((_, t) => z0[0].map((_, j) => xs.reduce((a, x, i) => a + x[t][j] * h.use[t][i], 0))); h.x = nrm(h.x0, h.wn, 0, 1e-5); return h };
  for (let l = 0; l < 4; l++) {
    const p = `layers.${l}.`, a = p + 'self_attn.', L = {type: c.types[l], saves: l % SAVE === 0}; R.layers.push(L); L.xs = [...saved, sum];
    const h1 = L.h1 = recall(L.xs, p + 'self_attention_res', p + 'input_layernorm.weight'); L.mix = l < 3 ? kda(h1.x, w, a, true) : gatedMla(h1.x, w, a); h1.d = off.mix ? z0 : L.mix.out;
    if (L.saves) { saved = L.xs; sum = z0 } if (off.skip) { saved = saved.map(() => z0); sum = z0 } h1.sum0 = sum; sum = add(sum, h1.d); L.mids = [...saved, sum];
    const h2 = L.h2 = recall(L.mids, p + 'mlp_res', p + 'post_attention_layernorm.weight'); L.ff = l ? latentMoe(h2.x, w, p + 'mlp.') : dense(h2.x, w, p + 'mlp.', 'situ'); h2.d = off.mlp ? z0 : L.ff.mo;
    if (off.skip) { saved = saved.map(() => z0); sum = z0 } h2.sum0 = sum; sum = add(sum, h2.d); L.ys = [...saved, sum]; L.n1 = h1.x; L.n2 = h2.x; h1.sum = L.mids.at(-1); h2.sum = sum; if (L.ff.mg) Object.assign(L, L.ff);
  }
  R.xs = [...saved, sum]; R.hm = recall(R.xs, 'output_attn_res', 'norm.weight'); R.h = R.hm.x; R.last = R.hm.use; R.logits = U.map(e => dot(e, R.h[T - 1])); return R;
}
// four streams into one input. xs: [stream][token][number]
function gated(xs, w, p, H, combine = true) {
  const n = nrmS(flatS(xs), w.v(p + 'hc_norm.weight'), H), g = matmul(matmul(n, w.W(p + 'input_mix_weight_down.weight')).map(r => r.map(v => silu(v / 4))), w.W(p + 'input_mix_weight_up.weight')).map(r => r.map(sig)), L = {n: splitS(n, H), g: splitS(g, H)};
  L.x = xs[0].map((r, t) => r.map((_, j) => L.n.reduce((s, m, i) => s + m[t][j] * L.g[i][t][j], 0) / 4)); L.share = n.map((_, t) => L.g.map(m => m[t].reduce((a, b) => a + b) / H)); if (combine) L.post = matmul(n, w.W(p + 'block_inject_weight.weight')).map(r => r.map(v => 2 * sig(v / 4))); return L;
}
function hyper(xs, w, p, eps) {
  const F = w.W(p + 'fn'), b = w.v(p + 'base'), s = w.v(p + 'scale'), m = matmul(flatS(xs).map(r => { const z = Math.sqrt(dot(r, r) / r.length + eps); return r.map(v => v / z) }), F);
  return {pre: m.map(r => r.slice(0, 4).map((v, i) => sig(v * s[0] + b[i]) + 1e-6)), post: m.map(r => r.slice(4, 8).map((v, i) => 2 * sig(v * s[1] + b[4 + i]))), comb: m.map(r => { let c = [0, 1, 2, 3].map(i => softmax(r.slice(8 + i * 4, 12 + i * 4).map((v, j) => v * s[2] + b[8 + i * 4 + j])).map(v => v + 1e-6)); const cl = () => { const z = [0, 1, 2, 3].map(j => c.reduce((a, q) => a + q[j], 0) + 1e-6); c = c.map(q => q.map((v, j) => v / z[j])) }; cl(); for (let k = 0; k < 19; k++) { c = c.map(q => { const z = q.reduce((a, v) => a + v) + 1e-6; return q.map(v => v / z) }); cl() } return c })};
}
function ngram(ids, w, p, c) {
  const E = w.m(p + 'ngram_embedding.weight'), n = c.mult.length, m = c.mult.map(BigInt), N = {rows: [], phrases: [], E};
  ids.forEach((_, t) => { let r = BigInt(ids[t]) * m[0]; const o = []; for (let i = 1; i < n; i++) { r ^= BigInt(t - i >= 0 ? ids[t - i] : c.pad) * m[i]; for (let j = 0; j < 2; j++) { const k = 2 * i - 2 + j; o.push(Number(r % BigInt(c.primes[k])) + c.primes.slice(0, k).reduce((a, b) => a + b, 0)) } } N.rows.push(o) });
  N.e = N.rows.map(r => r.flatMap(i => E[i])); return N;
}
function run4(ids, P, c, off = {}) {
  if (c.kind === 'kimi') return runKimi(ids, P, c, off);
  const w = reader(P), kind = c.kind, H = 16, T = ids.length, E = w.m('embed_tokens.weight'), U = w.m('lm_head.weight'), q4 = kind === 'qwen4', eps = kind === 'glm' ? 1e-5 : 1e-20, R = {ids, E, U, emb: ids.map(i => E[i].slice()), layers: [], four: 1}, z0 = zeros(T, H);
  let xs = [0, 1, 2, 3].map(() => R.emb), pre = ids.map(() => [1, 0, 0, 0]); const sh = {};
  for (let l = 0; l < 4; l++) {
    const p = `layers.${l}.`, L = {type: c.types[l], xs0: xs};
    if (l === 1 && kind !== 'glm') {
      const a = q4 ? 'ple.' : 'engram.', N = L.ng = ngram(ids, w, p + a + (q4 ? 'ple_embedding.' : 'embed.'), c); let k;
      if (q4) { k = splitS(nrmS(matmul(N.e, w.W(p + a + 'key_proj.weight')), w.v(p + a + 'norm_key.weight'), H), H); N.v = matmul(N.e, w.W(p + a + 'value_proj.weight')); const q = splitS(nrmS(flatS(xs), w.v(p + a + 'norm_query.weight'), H), H); N.gate = ids.map((_, t) => k.map((m, s) => sig(root(dot(m[t], q[s][t]) / 4)))) }
      else { const kv = matmul(N.e, w.W(p + a + 'wkv.weight')), qk = w.m(p + a + 'qk_weight'); N.v = cut(kv, 64, 80); k = splitS(kv, H).map(m => nrm(m, null, 0, 1e-20)); const q = xs.map(m => nrm(m, null, 0, 1e-20)); N.gate = ids.map((_, t) => k.map((m, s) => sig(root(m[t].reduce((a, v, j) => a + v * q[s][t][j] * qk[s][j], 0) / 4)))) }
      N.add = xs.map((_, s) => N.v.map((r, t) => r.map(v => v * N.gate[t][s])));
      if (q4) { const f = flatS(N.add), n = nrmS(f, w.v(p + a + 'norm_conv.weight'), H), cv = w.v(p + a + 'conv1d.weight'); N.add = splitS(f.map((r, t) => r.map((v, ch) => { let s = 0; for (let j = 0; j < 4; j++) { const u = t - (3 - j) * 3; if (u >= 0) s += cv[ch * 4 + j] * n[u][ch] } return v + silu(s) })), H) }
      xs = xs.map((m, s) => add(m, N.add[s]));
    }
    L.xs = xs;
    const block = (name, normName, f, drop, tag) => {
      let h, x; if (q4) { h = gated(xs, w, p + name + '.', H); x = h.x; h.use = h.share } else { h = hyper(xs, w, p + name + '.', eps); h.use = kind === 'glm' ? h.pre : pre; pre = h.pre; h.x0 = xs[0].map((r, t) => r.map((_, j) => xs.reduce((s, m, i) => s + m[t][j] * h.use[t][i], 0))); h.wn = w.v(p + normName); x = h.x = nrm(h.x0, h.wn, 0, eps) }
      const m = f(x), d = drop ? z0 : (m.out || m.mo), before = xs; h.d = d;
      h.kept = [0, 1, 2, 3].map(s => off.skip ? z0 : q4 ? before[s] : ids.map((_, t) => Array.from({length: H}, (_, j) => before.reduce((a, b, r) => a + b[t][j] * (kind === 'glm' ? h.comb[t][r][s] : h.comb[t][s][r]), 0))));
      xs = h.kept.map((k, s) => k.map((r, t) => r.map((v, j) => v + d[t][j] * h.post[t][s]))); h.before = before; h.after = xs; return [h, m];
    };
    const a = p + 'self_attn.', mix = q4 ? (l < 3 ? x => qwenDelta(x, w, p + 'linear_attn.') : x => qsa(x, w, a)) : kind === 'glm' ? (l < 3 ? x => kda(x, w, a) : x => mla(x, w, a)) : x => windowAttn(x, w, a, l, sh);
    [L.h1, L.mix] = block(q4 ? 'attn_hyper_connection' : 'attn_hc', 'input_layernorm.weight', mix, off.mix);
    [L.h2, L.ff] = block(q4 ? 'mlp_hyper_connection' : 'ffn_hc', 'post_attention_layernorm.weight', kind === 'glm' && l < 3 ? x => dense(x, w, p + 'mlp.', true) : x => moe(x, w, p + 'mlp.', kind), off.mlp);
    L.n1 = L.h1.x; L.n2 = L.h2.x; L.mids = L.h1.after; L.ys = xs; if (L.ff.mg) Object.assign(L, L.ff); R.layers.push(L);
  }
  if (q4) { R.hm = gated(xs, w, 'hyper_connection_mixer.', H, false); R.h = R.hm.x; R.last = R.hm.share } else { R.last = kind === 'glm' ? ids.map(() => [.25, .25, .25, .25]) : pre; R.h = nrm(xs[0].map((r, t) => r.map((_, j) => xs.reduce((s, m, i) => s + m[t][j] * R.last[t][i], 0))), w.v('norm.weight'), 0, eps) }
  R.xs = xs; R.logits = U.map(e => dot(e, R.h[T - 1])); return R;
}
