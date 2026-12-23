// A miniature Qwen3.5 text model in plain JavaScript. The operations follow
// transformers' modeling_qwen3_5.py; every intermediate matrix is kept for display.
const sig = x => 1 / (1 + Math.exp(-x)), silu = x => x * sig(x), softplus = x => Math.log1p(Math.exp(x));
const zeros = (r, c) => Array.from({length: r}, () => Array(c).fill(0));
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s };
const col = (M, c) => M.map(r => r[c]);
const matmul = (A, B) => { const Bt = B[0].map((_, c) => col(B, c)); return A.map(r => Bt.map(b => dot(r, b))) };
const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
const mul = (A, B) => A.map((r, i) => r.map((v, j) => v * B[i][j]));
const cut = (M, a, b) => M.map(r => r.slice(a, b));
const softmax = v => { const m = Math.max(...v), e = v.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b); return e.map(x => x / s) };
const rms = v => Math.sqrt(dot(v, v) / v.length + 1e-6);
const rmsnorm = (X, w) => X.map(r => { const s = rms(r); return r.map((v, i) => v / s * (1 + w[i])) });
const l2 = v => { const n = Math.sqrt(dot(v, v) + 1e-6); return v.map(x => x / n) };

// weights: {name: {s: shape, d: flat array}}. Linear weights are stored [out, in]; W() returns [in, out] so that y = x W.
function reader(P) {
  const raw = n => P['model.' + n], memo = {};
  return {
    v: n => raw(n).d,
    m: n => memo[n] ??= (({s, d}) => Array.from({length: s[0]}, (_, i) => d.slice(i * s[1], (i + 1) * s[1])))(raw(n)),
    W: n => memo['t' + n] ??= (({s, d}) => Array.from({length: s[1]}, (_, i) => Array.from({length: s[0]}, (_, o) => d[o * s[1] + i])))(raw(n)),
  };
}

function deltaNet(x, w, p, c) {
  const T = x.length, H = c.vHeads, D = c.dim, kd = c.kHeads * D, L = {};
  L.W = w.W(p + 'in_proj_qkv.weight'); L.qkv0 = matmul(x, L.W);
  L.conv = w.v(p + 'conv1d.weight');                       // [channels, 1, 4]
  L.sum = zeros(T, L.W[0].length); L.qkv = zeros(T, L.W[0].length);
  for (let t = 0; t < T; t++) for (let ch = 0; ch < L.sum[0].length; ch++) {
    let s = 0; for (let j = 0; j < 4; j++) if (t - 3 + j >= 0) s += L.conv[ch * 4 + j] * L.qkv0[t - 3 + j][ch];
    L.sum[t][ch] = s; L.qkv[t][ch] = silu(s);
  }
  const A = w.v(p + 'A_log'), dt = w.v(p + 'dt_bias');
  L.b0 = matmul(x, w.W(p + 'in_proj_b.weight')); L.a0 = matmul(x, w.W(p + 'in_proj_a.weight'));
  L.beta = L.b0.map(r => r.map(sig));
  L.keep = L.a0.map(r => r.map((v, h) => Math.exp(-Math.exp(A[h]) * softplus(v + dt[h]))));
  L.o = zeros(T, H * D); L.heads = [];
  for (let h = 0; h < H; h++) {
    const kh = Math.floor(h * c.kHeads / H), at = kh * D;
    let S = zeros(D, D), R = zeros(D, T); const steps = [], read = zeros(T, T);
    for (let t = 0; t < T; t++) {
      const q = l2(L.qkv[t].slice(at, at + D)).map(v => v / Math.sqrt(D)), k = l2(L.qkv[t].slice(kd + at, kd + at + D));
      const v = L.qkv[t].slice(2 * kd + h * D, 2 * kd + (h + 1) * D), keep = L.keep[t][h], beta = L.beta[t][h];
      const prev = S, S1 = S.map(r => r.map(z => z * keep)), mem = v.map((_, j) => dot(k, col(S1, j)));
      const err = v.map((z, j) => z - mem[j]), d = err.map(z => z * beta);
      S = S1.map((r, i) => r.map((z, j) => z + k[i] * d[j]));
      const out = v.map((_, j) => dot(q, col(S, j)));
      // the same recursion with one-hot values gives the exact weight of every earlier token's value in this output
      const R1 = R.map(r => r.map(z => z * keep)), rm = Array.from({length: T}, (_, j) => dot(k, col(R1, j)));
      R = R1.map((r, i) => r.map((z, j) => z + k[i] * beta * ((j === t) - rm[j])));
      read[t] = Array.from({length: T}, (_, j) => dot(q, col(R, j)));
      out.forEach((z, j) => L.o[t][h * D + j] = z);
      steps.push({q, k, v, keep, beta, prev, decayed: S1, mem, err, d, S, out});
    }
    L.heads.push({steps, read});
  }
  L.z = matmul(x, w.W(p + 'in_proj_z.weight')); L.zg = L.z.map(r => r.map(silu)); L.nw = w.v(p + 'norm.weight');
  L.on = L.o.map(r => { const n = []; for (let h = 0; h < H; h++) { const s = r.slice(h * D, h * D + D), m = rms(s); s.forEach((v, j) => n.push(v / m * L.nw[j])) } return n });
  L.g = mul(L.on, L.zg); L.Wo = w.W(p + 'out_proj.weight'); L.out = matmul(L.g, L.Wo);
  L.read = L.heads[0].read.map((r, t) => r.map((_, j) => L.heads.reduce((s, h) => s + Math.abs(h.read[t][j]), 0) / H));
  return L;
}

function attention(x, w, p, c) {
  const T = x.length, H = c.qHeads, D = c.dim, G = H / c.kvHeads, L = {};
  L.Wq = w.W(p + 'q_proj.weight'); L.Wk = w.W(p + 'k_proj.weight'); L.Wv = w.W(p + 'v_proj.weight');
  L.qg = matmul(x, L.Wq); L.k0 = matmul(x, L.Wk); L.v = matmul(x, L.Wv);
  const qn = w.v(p + 'q_norm.weight'), kn = w.v(p + 'k_norm.weight'), rd = D * c.rot;
  const rope = (M) => M.map((r, t) => { const o = r.slice(); for (let i = 0; i < rd / 2; i++) { const a = t / c.theta ** (2 * i / rd), C = Math.cos(a), S = Math.sin(a), j = i + rd / 2; o[i] = r[i] * C - r[j] * S; o[j] = r[j] * C + r[i] * S } return o });
  L.heads = []; L.o = zeros(T, H * D); L.gate = zeros(T, H * D);
  for (let h = 0; h < H; h++) {
    const g = Math.floor(h / G), q0 = cut(L.qg, h * 2 * D, h * 2 * D + D), gate = cut(L.qg, h * 2 * D + D, h * 2 * D + 2 * D);
    const qN = rmsnorm(q0, qn), kN = rmsnorm(cut(L.k0, g * D, g * D + D), kn), q = rope(qN), k = rope(kN), v = cut(L.v, g * D, g * D + D);
    const score = q.map(a => k.map(b => dot(a, b) / Math.sqrt(D)));
    const att = score.map((r, t) => [...softmax(r.slice(0, t + 1)), ...Array(T - t - 1).fill(0)]);
    const o = matmul(att, v);
    o.forEach((r, t) => r.forEach((z, j) => { L.o[t][h * D + j] = z; L.gate[t][h * D + j] = sig(gate[t][j]) }));
    L.heads.push({q0, qN, kN, q, k, v, score, att, o});
  }
  L.g = mul(L.o, L.gate); L.Wo = w.W(p + 'o_proj.weight'); L.out = matmul(L.g, L.Wo);
  L.read = L.heads[0].att.map((r, t) => r.map((_, j) => L.heads.reduce((s, h) => s + h.att[t][j], 0) / H));
  return L;
}

// off: {skip, mix, mlp} leaves that part out of every layer
function run(ids, P, c, off = {}) {
  const drop = (M, yes) => yes ? M.map(r => r.map(() => 0)) : M;
  const w = reader(P), E = w.m('embed_tokens.weight');
  let x = ids.map(i => E[i].slice()); const R = {ids, E, emb: x, layers: []};
  c.types.forEach((type, i) => {
    const p = `layers.${i}.`, L = {type, x};
    L.w1 = w.v(p + 'input_layernorm.weight'); L.n1 = rmsnorm(x, L.w1);
    L.mix = type === 'linear_attention' ? deltaNet(L.n1, w, p + 'linear_attn.', c.delta) : attention(L.n1, w, p + 'self_attn.', c.attn);
    L.s1 = drop(x, off.skip); L.d1 = drop(L.mix.out, off.mix); L.mid = add(L.s1, L.d1);
    L.w2 = w.v(p + 'post_attention_layernorm.weight'); L.n2 = rmsnorm(L.mid, L.w2);
    L.Wg = w.W(p + 'mlp.gate_proj.weight'); L.Wu = w.W(p + 'mlp.up_proj.weight'); L.Wd = w.W(p + 'mlp.down_proj.weight');
    L.mg = matmul(L.n2, L.Wg); L.ma = L.mg.map(r => r.map(silu)); L.mu = matmul(L.n2, L.Wu); L.mp = mul(L.ma, L.mu); L.mo = matmul(L.mp, L.Wd);
    L.s2 = drop(L.mid, off.skip); L.d2 = drop(L.mo, off.mlp); x = L.y = add(L.s2, L.d2); R.layers.push(L);
  });
  R.wf = w.v('norm.weight'); R.h = rmsnorm(x, R.wf); R.logits = E.map(e => dot(e, R.h[ids.length - 1]));
  return R;
}
