# Trains the four newer miniatures (Qwen4, GLM-5.3, DeepSeek-V4.1, Kimi K3.1 designs) on the same sentences as train_mini.py.
# usage: python train_minis.py <qwen4|glm|deepseek|kimi> <steps> <seed>
# Parameter names follow transformers (qwen4_moe, glm5_next), so check_minis.py can load them into the official classes.
# DeepSeek-V4.1 follows the inference code in its model repository, Kimi K3.1 the modeling code of Kimi K3 plus the index named in its weight files.
import torch, sys, os, time, random, math, torch.nn as nn, torch.nn.functional as F
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_mini.py')).read()
words = dict(random=random); exec(src[src.index("A=['cat'"):src.index('cfg=')], words); pick, V, ix = words['pick'], words['V'], words['ix']
H, S, T4, EX, PICK, WIDE, D = 16, 4, 4, 8, 2, 16, 8   # width, streams, layers, experts, chosen, expert width, head width
silu, sg = F.silu, torch.sigmoid
par = lambda *s, std=.15: nn.Parameter(torch.randn(*s) * std)
lin = lambda a, b: nn.Linear(a, b, bias=False)
unit = lambda x, eps: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

class Norm(nn.Module):  # base 1: weight starts at 0 and counts from 1 (Qwen4). base 0: weight starts at 1 (GLM, DeepSeek)
    def __init__(s, n, base=0, group=None, eps=1e-6):
        super().__init__(); s.weight = nn.Parameter(torch.zeros(n) if base else torch.ones(n)); s.base, s.group, s.eps = base, group, eps
    def forward(s, x):
        y = unit(x.unflatten(-1, (-1, s.group)), s.eps).flatten(-2) if s.group else unit(x, s.eps)
        return y * (s.base + s.weight)

def rot(x, pos, theta, rd, pairs=False, at=0, back=False):
    """Rotate rd numbers starting at `at`. pairs: neighbours form a pair (DeepSeek); otherwise i and i+rd/2 (Qwen)."""
    f = 1 / theta ** (torch.arange(0, rd, 2).float() / rd); a = pos.float()[:, None] * f * (-1 if back else 1)
    if x.dim() == 4: a = a.unsqueeze(1)  # [B,T,heads,d]
    c, s = a.cos(), a.sin(); z = x[..., at:at + rd]
    if pairs: p, q = z[..., 0::2], z[..., 1::2]; r = torch.stack((p * c - q * s, p * s + q * c), -1).flatten(-2)
    else: p, q = z.chunk(2, -1); r = torch.cat((p * c - q * s, q * c + p * s), -1)
    return torch.cat((x[..., :at], r, x[..., at + rd:]), -1)

class Conv(nn.Module):
    def __init__(s, ch, k=4, dil=1): super().__init__(); s.weight = nn.Parameter(torch.zeros(ch, 1, k)); s.weight.data[:, 0, -1] = 1; s.k, s.dil = k, dil
    def forward(s, x): return silu(F.conv1d(F.pad(x.transpose(1, 2), ((s.k - 1) * s.dil, 0)), s.weight, groups=x.shape[-1], dilation=s.dil)).transpose(1, 2)

def memory(q, k, v, keep, beta):
    """q,k,v [B,T,h,D]; keep broadcastable to [B,T,h,D(rows),1]"""
    l2 = lambda x: x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)
    q, k = l2(q) / D ** .5, l2(k); M = 0.; out = []
    for t in range(q.shape[1]):
        M = M * keep[:, t]; mem = (M * k[:, t, :, :, None]).sum(-2); M = M + k[:, t, :, :, None] * ((v[:, t] - mem) * beta[:, t, :, None]).unsqueeze(-2)
        out.append((M * q[:, t, :, :, None]).sum(-2))
    return torch.stack(out, 1)

class DeltaNet(nn.Module):  # Qwen4: 1 query/key head, 2 value heads
    def __init__(s):
        super().__init__(); s.in_proj_qkv = lin(H, 4 * D); s.in_proj_z = lin(H, 2 * D); s.in_proj_b = lin(H, 2); s.in_proj_a = lin(H, 2); s.conv1d = Conv(4 * D)
        s.A_log = nn.Parameter(torch.empty(2).uniform_(.01, .15).log()); s.dt_bias = nn.Parameter(torch.ones(2)); s.norm = Norm(D); s.out_proj = lin(2 * D, H)
    def forward(s, x):
        m = s.conv1d(s.in_proj_qkv(x)); q, k = [m[..., i * D:(i + 1) * D].unsqueeze(2).expand(-1, -1, 2, -1) for i in (0, 1)]; v = m[..., 2 * D:].unflatten(-1, (2, D))
        keep = (-s.A_log.exp() * F.softplus(s.in_proj_a(x) + s.dt_bias)).exp()[..., None, None]
        return s.out_proj((s.norm(memory(q, k, v, keep, sg(s.in_proj_b(x)))) * sg(s.in_proj_z(x).unflatten(-1, (2, D)))).flatten(-2))

class Forget(nn.Module):
    def __init__(s): super().__init__(); s.f_a_proj = lin(H, D); s.f_b_proj = lin(D, 2 * D); s.dt_bias = nn.Parameter(torch.empty(2 * D).uniform_(-5, -2.5)); s.A_log = nn.Parameter(torch.zeros(2))
    def forward(s, x): return -5 * sg(s.A_log.exp()[:, None] * (s.f_b_proj(s.f_a_proj(x)) + s.dt_bias).unflatten(-1, (2, D)))
class KDA(nn.Module):  # GLM and Kimi: two heads, one forget rate per memory row. full: Kimi's output gate is one matrix
    def __init__(s, full=False):
        super().__init__(); s.full = full; s.q_proj, s.k_proj, s.v_proj = lin(H, 2 * D), lin(H, 2 * D), lin(H, 2 * D); s.conv1d = Conv(6 * D); s.forget_gate = Forget(); s.b_proj = lin(H, 2)
        
        if full: s.g_proj = lin(H, 2 * D)
        else: s.g_a_proj, s.g_b_proj = lin(H, D), lin(D, 2 * D)
        s.o_norm = Norm(D, eps=1e-5); s.o_proj = lin(2 * D, H)
    def forward(s, x):
        q, k, v = [z.unflatten(-1, (2, D)) for z in s.conv1d(torch.cat((s.q_proj(x), s.k_proj(x), s.v_proj(x)), -1)).chunk(3, -1)]
        return s.o_proj((s.o_norm(memory(q, k, v, s.forget_gate(x).exp()[..., None], sg(s.b_proj(x)))) * sg((s.g_proj(x) if s.full else s.g_b_proj(s.g_a_proj(x))).unflatten(-1, (2, D)))).flatten(-2))

GROUP, BUDGET, WIN = 2, 3, 4   # tokens per index group, groups read, DeepSeek window
def choose(score, T, ratio, budget):
    """score [B,T,groups] -> which complete groups each token reads"""
    n = score.shape[-1]; ok = torch.arange(n)[None] < ((torch.arange(T) + 1) // ratio)[:, None]
    s = score.masked_fill(~ok, -math.inf); top = s.topk(min(budget, n), -1)
    return torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top.indices, top.values > -math.inf), ok
def teach(score, dense, ok):
    """The index is not reached by the word loss, so it learns to rank groups the way full attention would."""
    tgt = dense.masked_fill(~ok, 0); use = ok.sum(-1) > 1; tgt = tgt / (tgt.sum(-1, keepdim=True) + 1e-6)
    return -(tgt * F.log_softmax(score.masked_fill(~ok, -1e9), -1))[:, use].sum(-1).mean()
def grouped(a, n): return a[..., :n * GROUP].unflatten(-1, (n, GROUP)).sum(-1).mean(1).detach()  # heads averaged
def attend(q, k, v, chosen):
    """q,k,v [B,h,T,d]. Read the chosen groups plus the unfinished one."""
    T = q.shape[2]; sc = q @ k.transpose(-1, -2) / q.shape[-1] ** .5; pos = torch.arange(T); causal = pos[None] <= pos[:, None]
    see = torch.zeros(q.shape[0], T, T, dtype=torch.bool); n = chosen.shape[-1]; see[..., :n * GROUP] = chosen.repeat_interleave(GROUP, -1)
    see |= causal & (pos[None] >= ((pos + 1) // GROUP * GROUP)[:, None])
    return sc.masked_fill(~see[:, None], -math.inf).softmax(-1) @ v, sc.masked_fill(~causal, -math.inf).softmax(-1)

class QIndex(nn.Module):
    def __init__(s): super().__init__(); s.index_qk_proj = lin(H, 3 * D); s.q_layernorm, s.k_layernorm = Norm(D, 1), Norm(D, 1)
    def forward(s, x):
        T = x.shape[1]; n = T // GROUP; m = s.index_qk_proj(x); q = rot(s.q_layernorm(m[..., :2 * D].unflatten(-1, (2, D))), torch.arange(T), 1e4, 2)
        k = rot(s.k_layernorm(m[:, :n * GROUP, 2 * D:].unflatten(1, (n, GROUP)).mean(2)), torch.arange(n) * GROUP, 1e4, 2)
        return torch.einsum('bthd,bgd->bthg', q, k).relu().sum(2) / D ** .5
class QSA(nn.Module):
    def __init__(s): super().__init__(); s.q_proj = lin(H, 8 * D); s.k_proj, s.v_proj = lin(H, D), lin(H, D); s.o_proj = lin(4 * D, H); s.q_norm, s.k_norm = Norm(D, 1), Norm(D, 1); s.indexer = QIndex()
    def forward(s, x):
        T = x.shape[1]; q, g = s.q_proj(x).unflatten(-1, (4, 2 * D)).chunk(2, -1); p = torch.arange(T); th = 1e4
        q = rot(s.q_norm(q), p, th, 2).transpose(1, 2); k = rot(s.k_norm(s.k_proj(x)), p, th, 2)[:, None].expand(-1, 4, -1, -1); v = s.v_proj(x)[:, None].expand(-1, 4, -1, -1)
        sc = s.indexer(x.detach()); ch, ok = choose(sc, T, GROUP, BUDGET); o, dense = attend(q, k, v, ch); s.aux = teach(sc, grouped(dense, sc.shape[-1]), ok)
        return s.o_proj(o.transpose(1, 2).flatten(-2) * sg(g.flatten(-2)))

class GIndex(nn.Module):
    def __init__(s): super().__init__(); s.wq_b = lin(12, 2 * D); s.wk = lin(H, D); s.k_norm = nn.LayerNorm(D, eps=1e-6); s.weights_proj = lin(H, 2); s.index_kpool_compress_ape = nn.Parameter(torch.zeros(GROUP, D)); s.index_kpool_compress_gate = par(D, H, std=.05)
    def forward(s, x, qr):
        n = x.shape[1] // GROUP; g = lambda z: z[:, :n * GROUP].unflatten(1, (n, GROUP)); w = (g(F.linear(x, s.index_kpool_compress_gate)) + s.index_kpool_compress_ape).softmax(2)
        k = (w * g(s.k_norm(s.wk(x)))).sum(2); sc = (torch.einsum('bthd,bgd->bthg', s.wq_b(qr).unflatten(-1, (2, D)), k) * D ** -.5).relu()
        return (sc * (s.weights_proj(x) * 2 ** -.5)[..., None]).sum(2)
class MLA(nn.Module):
    def __init__(s): super().__init__(); s.q_a_proj = lin(H, 12); s.q_a_layernorm = Norm(12, eps=1e-5); s.q_b_proj = lin(12, 4 * D); s.kv_a_proj_with_mqa = lin(H, D); s.kv_a_layernorm = Norm(D, eps=1e-5); s.kv_b_proj = lin(D, 8 * D); s.o_proj = lin(4 * D, H); s.indexer = GIndex()
    def forward(s, x):
        qr = s.q_a_layernorm(s.q_a_proj(x)); q = s.q_b_proj(qr).unflatten(-1, (4, D)).transpose(1, 2); k, v = s.kv_b_proj(s.kv_a_layernorm(s.kv_a_proj_with_mqa(x))).unflatten(-1, (4, 2 * D)).transpose(1, 2).chunk(2, -1)
        sc = s.indexer(x.detach(), qr.detach()); ch, ok = choose(sc, x.shape[1], GROUP, BUDGET); o, dense = attend(q, k, v, ch); s.aux = teach(sc, grouped(dense, sc.shape[-1]), ok)
        return s.o_proj(o.transpose(1, 2).flatten(-2))

SHARE, PICKS = 2, 5   # Kimi: numbers of K that all heads share, single tokens read
class KIndex(nn.Module):
    def __init__(s): super().__init__(); s.wq_b = lin(12, 2 * D); s.wk = lin(H, D); s.k_norm = nn.LayerNorm(D, eps=1e-6); s.weights_proj = lin(H, 2)
    def forward(s, x, qr): return ((torch.einsum('bthd,bgd->bthg', s.wq_b(qr).unflatten(-1, (2, D)), s.k_norm(s.wk(x))) * D ** -.5).relu() * (s.weights_proj(x) * 2 ** -.5)[..., None]).sum(2)
class GatedMLA(nn.Module):  # Kimi
    picks = PICKS
    def __init__(s):
        super().__init__(); s.q_a_proj = lin(H, 12); s.q_a_layernorm = Norm(12); s.q_b_proj = lin(12, 4 * D); s.kv_a_proj_with_mqa = lin(H, D + SHARE); s.kv_a_layernorm = Norm(D)
        s.kv_b_proj = lin(D, 4 * (2 * D - SHARE)); s.g_proj = lin(H, 4 * D); s.o_proj = lin(4 * D, H); s.indexer = KIndex()
    def forward(s, x):
        T = x.shape[1]; qr = s.q_a_layernorm(s.q_a_proj(x)); q = s.q_b_proj(qr).unflatten(-1, (4, D)).transpose(1, 2); c, kr = s.kv_a_proj_with_mqa(x).split((D, SHARE), -1)
        k, v = s.kv_b_proj(s.kv_a_layernorm(c)).unflatten(-1, (4, 2 * D - SHARE)).transpose(1, 2).split((D - SHARE, D), -1); k = torch.cat((k, kr[:, None].expand(-1, 4, -1, -1)), -1)
        sc = s.indexer(x.detach(), qr.detach()); ch, ok = choose(sc, T, 1, s.picks); full = q @ k.transpose(-1, -2) / D ** .5
        s.aux = teach(sc, full.masked_fill(~ok, -math.inf).softmax(-1).mean(1).detach(), ok)
        return s.o_proj((full.masked_fill(~ch[:, None], -math.inf).softmax(-1) @ v).transpose(1, 2).flatten(-2) * sg(s.g_proj(x)))

RD = 4  # DeepSeek: last 4 of 8 numbers rotate
class Window(nn.Module):
    """Latest 4 tokens in full; from layer 3 on also the best 3 compressed entries (2 tokens -> 1). Layer 3 makes the cache and the index, layer 4 reuses both."""
    def __init__(s, l):
        super().__init__(); s.l = l; s.attn_sink = nn.Parameter(torch.zeros(4)); s.wq_a = lin(H, 12); s.q_norm = Norm(12, eps=1e-20); s.wq_b = lin(12, 4 * D); s.wkv = lin(H, D); s.kv_norm = Norm(D, eps=1e-20); s.wo_a = par(2, D, 2 * D, std=.25); s.wo_b = lin(2 * D, H)
        if l == 2: s.c_wkv, s.c_wgate, s.c_norm = lin(H, D), lin(H, D), Norm(D, eps=1e-20); s.i_wq_b = lin(12, 2 * D); s.i_weights_proj = lin(H, 2); s.i_wk = lin(D, D); s.i_k_norm = Norm(D, eps=1e-20)
    def forward(s, x, sh):
        B, T, _ = x.shape; p = torch.arange(T); th = 1e4 if s.l < 2 else 4e4; r = lambda z, pp, **k: rot(z, pp, th, RD, True, z.shape[-1] - RD, **k)
        qr = s.q_norm(s.wq_a(x)); q = r(s.wq_b(qr).unflatten(-1, (4, D)), p); kv = r(s.kv_norm(s.wkv(x)), p); see = ((p[None] <= p[:, None]) & (p[None] > p[:, None] - WIN)).expand(B, -1, -1); s.aux = 0.
        if s.l > 1:
            n = T // GROUP
            if s.l == 2:
                g = lambda z: z[:, :n * GROUP].unflatten(1, (n, GROUP)); lat = s.c_norm((g(s.c_wkv(x)) * g(s.c_wgate(x)).softmax(2)).sum(2)); sh['kv'] = r(lat, p[:n] * GROUP)
                ik = r(s.i_k_norm(s.i_wk(lat.detach())), p[:n] * GROUP); iq = r(s.i_wq_b(qr.detach()).unflatten(-1, (2, D)), p)
                sc = (torch.einsum('bthd,bgd->bthg', iq, ik).relu() * (s.i_weights_proj(x.detach()) * D ** -.5 * 2 ** -.5)[..., None]).sum(2)
                sh['ch'], ok = choose(sc, T, GROUP, BUDGET); dense = (torch.einsum('bthd,bgd->bhtg', q, sh['kv']) / D ** .5).masked_fill(~ok, -1e9).softmax(-1).mean(1).detach(); s.aux = teach(sc, dense, ok)
            kv = torch.cat((kv, sh['kv']), 1); see = torch.cat((see, sh['ch']), -1)
        sc = (torch.einsum('bthd,bgd->bhtg', q, kv) / D ** .5).masked_fill(~see[:, None], -math.inf); a = torch.cat((sc, s.attn_sink[None, :, None, None].expand(B, -1, T, 1)), -1).softmax(-1)[..., :-1]
        o = r(torch.einsum('bhtg,bgd->bthd', a, kv), p, back=True); return s.wo_b(torch.einsum('btgd,grd->btgr', o.flatten(-2).unflatten(-1, (2, 2 * D)), s.wo_a).flatten(-2))

class MLP(nn.Module):
    def __init__(s, w, lim): super().__init__(); s.gate_proj, s.up_proj, s.down_proj = lin(H, w), lin(H, w), lin(w, H); s.lim = lim
    def forward(s, x): g, u = s.gate_proj(x), s.up_proj(x); g, u = (g.clamp(max=10), u.clamp(-10, 10)) if s.lim else (g, u); return s.down_proj(silu(g) * u)
situ = lambda g, u: 4 * torch.tanh(g / 4) * sg(g) * 25 * torch.tanh(u / 25)
class KMLP(nn.Module):  # Kimi
    def __init__(s, w): super().__init__(); s.gate_proj, s.up_proj, s.down_proj = lin(H, w), lin(H, w), lin(w, H)
    def forward(s, x): return s.down_proj(situ(s.gate_proj(x), s.up_proj(x)))
class Latent(nn.Module):
    """Kimi: the experts work on a vector of half the width."""
    def __init__(s): super().__init__(); s.gate = Router(); s.experts = nn.Module(); s.experts.gate_up_proj = par(EX, 2 * WIDE, D); s.experts.down_proj = par(EX, D, WIDE); s.shared_experts = KMLP(WIDE); s.routed_expert_down_proj, s.routed_expert_up_proj = lin(H, D), lin(D, H); s.routed_expert_norm = Norm(D, eps=1e-5)
    def forward(s, x):
        p = sg(x @ s.gate.weight.T); w, i = p.topk(PICK, -1); full = torch.zeros_like(p).scatter(-1, i, w / w.sum(-1, keepdim=True))
        g, u = F.linear(s.routed_expert_down_proj(x), s.experts.gate_up_proj.flatten(0, 1)).unflatten(-1, (EX, 2 * WIDE)).chunk(2, -1); y = (torch.einsum('btew,ehw->bteh', situ(g, u), s.experts.down_proj) * full[..., None]).sum(-2)
        m = (p / p.sum(-1, keepdim=True)).mean((0, 1)); s.bal = (m * (m * EX).log()).sum() + ((full > 0).float().mean((0, 1)) * m).sum() * .2
        return s.routed_expert_up_proj(s.routed_expert_norm(y)) + s.shared_experts(x)

class Experts(nn.Module):
    def __init__(s): super().__init__(); s.gate_up_proj = par(EX, 2 * WIDE, H); s.down_proj = par(EX, H, WIDE)
class Router(nn.Module):
    def __init__(s): super().__init__(); s.weight = par(EX, H)
class MoE(nn.Module):
    def __init__(s, kind): super().__init__(); s.kind = kind; s.gate = Router(); s.experts = Experts(); q = kind == 'qwen4'; setattr(s, 'shared_expert' if q else 'shared_experts', MLP(WIDE, not q)); s.shared_expert_gate = lin(H, 1) if q else None
    def forward(s, x):
        r = x @ s.gate.weight.T; q = s.kind == 'qwen4'; p = r.softmax(-1) if q else sg(r) if s.kind == 'glm' else F.softplus(r).sqrt(); w, i = p.topk(PICK, -1); w = w / w.sum(-1, keepdim=True) * {'qwen4': 1, 'glm': 2.5, 'deepseek': 1.5}[s.kind]
        full = torch.zeros_like(p).scatter(-1, i, w); u = F.linear(x, s.experts.gate_up_proj.flatten(0, 1)).unflatten(-1, (EX, 2 * WIDE)); g, u = u.chunk(2, -1)
        if not q: g, u = g.clamp(max=10), u.clamp(-10, 10)
        y = (torch.einsum('btew,ehw->bteh', silu(g) * u, s.experts.down_proj) * full[..., None]).sum(-2)
        m = (p / p.sum(-1, keepdim=True)).mean((0, 1)); s.bal = (m * (m * EX).log()).sum() + ((full > 0).float().mean((0, 1)) * m).sum() * .2
        return y + (sg(s.shared_expert_gate(x)) * s.shared_expert(x) if q else s.shared_experts(x))

class Gated(nn.Module):  # Qwen4 streams: gates mix four into one, the result returns with a strength per stream
    def __init__(s, combine=True): super().__init__(); n = H * S; s.hc_norm = Norm(n, 1, H); s.input_mix_weight_down, s.input_mix_weight_up = lin(n, 4), lin(4, n); s.block_inject_weight = lin(n, S) if combine else None
    def forward(s, x):
        n = s.hc_norm(x); w = sg(s.input_mix_weight_up(silu(s.input_mix_weight_down(n) / S))); m = (w * n).unflatten(-1, (S, H)).mean(-2)
        return m, (2 * sg(s.block_inject_weight(n) / S) if s.block_inject_weight is not None else None)
class Hyper(nn.Module):  # GLM and DeepSeek streams: mixed with one another by a doubly stochastic table
    def __init__(s, eps): super().__init__(); s.fn = par(24, S * H, std=.05); s.base = nn.Parameter(torch.cat((torch.randn(8) * .5, 2 * torch.eye(4).flatten()))); s.scale = nn.Parameter(torch.ones(3)); s.eps = eps
    def forward(s, x):
        m = F.linear(unit(x.flatten(-2), s.eps), s.fn); pre = sg(m[..., :4] * s.scale[0] + s.base[:4]) + 1e-6; post = 2 * sg(m[..., 4:8] * s.scale[1] + s.base[4:8])
        c = (m[..., 8:] * s.scale[2] + s.base[8:]).unflatten(-1, (4, 4)).softmax(-1) + 1e-6; c = c / (c.sum(-2, keepdim=True) + 1e-6)
        for _ in range(19): c = c / (c.sum(-1, keepdim=True) + 1e-6); c = c / (c.sum(-2, keepdim=True) + 1e-6)
        return pre, post, c

M64 = (1 << 64) - 1
def primes(start, n):
    out = []; p = start
    while len(out) < n:
        p += 1
        if all(p % q for q in range(2, int(p ** .5) + 1)): out.append(p)
    return out
def splitmix(v): v = (v + 0x9E3779B97F4A7C15) & M64; v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64; v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64; return v ^ (v >> 31)
class Ngram(nn.Module):
    """Two hash heads for every phrase length. n = longest phrase."""
    def __init__(s, n, base, pad):
        super().__init__(); s.n, s.pad = n, pad; s.pr = primes(base - 1, 2 * (n - 1)); s.off = [sum(s.pr[:i]) for i in range(len(s.pr))]; half = max(1, ((1 << 63) - 1) // len(V) // 2)
        if n == 3: s.mult = [2 * (splitmix((1234 + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % half) + 1 for i in range(n)]
        else:
            import numpy as np; s.mult = (np.random.default_rng(10007).integers(0, half, size=n) * 2 + 1).tolist()
        s.ngram_embedding = nn.Embedding(sum(s.pr), 4); s.ngram_embedding.weight.data.mul_(.3)
    def ids(s, x):
        x = x.long(); B, T = x.shape; tok = [torch.cat((x.new_full((B, min(i, T)), s.pad), x[:, :max(T - i, 0)]), 1) for i in range(s.n)]; r = tok[0] * s.mult[0]; out = []
        for i in range(1, s.n): r = r ^ (tok[i] * s.mult[i]); out += [r % s.pr[2 * i - 2 + j] + s.off[2 * i - 2 + j] for j in (0, 1)]
        return torch.stack(out, -1)
    def forward(s, x): return s.ngram_embedding(s.ids(x)).flatten(-2)
root = lambda g: g.abs().clamp_min(1e-6).sqrt() * g.sign()
class PLE(nn.Module):  # Qwen4
    def __init__(s): super().__init__(); s.ple_embedding = Ngram(3, 61, len(V) - 1); n = H * S; s.key_proj, s.value_proj = lin(16, n), lin(16, H); s.norm_key, s.norm_query, s.norm_conv = [Norm(n, 1, H) for _ in range(3)]; s.conv1d = Conv(n, 4, 3); s.conv1d.weight.data.zero_()
    def forward(s, x, ids):
        e = s.ple_embedding(ids); g = root((s.norm_key(s.key_proj(e)) * s.norm_query(x)).unflatten(-1, (S, H)).sum(-1, keepdim=True) / H ** .5); v = (sg(g) * s.value_proj(e).unsqueeze(-2)).flatten(-2)
        return v + s.conv1d(s.norm_conv(v))
class Engram(nn.Module):  # DeepSeek
    def __init__(s): super().__init__(); s.embed = Ngram(4, 61, len(V) - 1); s.wkv = lin(24, H * (S + 1)); s.qk_weight = nn.Parameter(torch.ones(S, H))
    def forward(s, x, ids): kv = s.wkv(s.embed(ids)); k = kv[..., :S * H].unflatten(-1, (S, H)); g = root((unit(x, 1e-20) * s.qk_weight * unit(k, 1e-20)).sum(-1, keepdim=True) * H ** -.5); return sg(g) * kv[..., S * H:].unsqueeze(-2)

BLOCK = 2  # Kimi: a snapshot of the running sum is saved every BLOCK layers (12 in the released model)
def recallres(vs, norm, proj):
    """Attention residuals: a softmax over the saved vectors and the running sum decides what the next block reads."""
    v = torch.stack(vs, -2); return ((unit(v, norm.eps) * norm.weight * proj.weight[0]).sum(-1).softmax(-1)[..., None] * v).sum(-2)
class KLayer(nn.Module):
    engram = ple = None
    def __init__(s, l):
        super().__init__(); s.l = l; s.self_attn = KDA(True) if l < 3 else GatedMLA(); s.mlp = Latent() if l else KMLP(32)
        s.input_layernorm, s.post_attention_layernorm, s.self_attention_res_norm, s.mlp_res_norm = [Norm(H, eps=1e-5) for _ in range(4)]; s.self_attention_res_proj, s.mlp_res_proj = lin(H, 1), lin(H, 1)
    def forward(s, x, saved):
        h = recallres(saved + [x], s.self_attention_res_norm, s.self_attention_res_proj) if saved else x
        if s.l % BLOCK == 0: saved = saved + [x]; x = 0
        x = x + s.self_attn(s.input_layernorm(h)); h = recallres(saved + [x], s.mlp_res_norm, s.mlp_res_proj)
        return x + s.mlp(s.post_attention_layernorm(h)), saved

class Layer(nn.Module):
    def __init__(s, kind, l):
        super().__init__(); s.kind, s.l = kind, l
        if kind == 'qwen4':
            if l < 3: s.linear_attn = DeltaNet()
            else: s.self_attn = QSA()
            s.mlp = MoE(kind); s.ple = PLE() if l == 1 else None; s.attn_hyper_connection, s.mlp_hyper_connection = Gated(), Gated()
        else:
            e = 1e-5 if kind == 'glm' else 1e-20; s.self_attn = Window(l) if kind == 'deepseek' else KDA() if l < 3 else MLA(); s.mlp = MLP(32, True) if kind == 'glm' and l < 3 else MoE(kind)
            s.input_layernorm, s.post_attention_layernorm = Norm(H, eps=e), Norm(H, eps=e); s.attn_hc, s.ffn_hc = Hyper(e), Hyper(e); s.engram = Engram() if kind == 'deepseek' and l == 1 else None
class Mini(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.kind = kind; s.embed_tokens = nn.Embedding(len(V), H); s.embed_tokens.weight.data.mul_(.3); s.layers = nn.ModuleList([KLayer(l) if kind == 'kimi' else Layer(kind, l) for l in range(T4)]); s.lm_head = lin(H, len(V))
        if kind == 'qwen4': s.hyper_connection_mixer = Gated(False)
        else: s.norm = Norm(H, eps=1e-5 if kind in ('glm', 'kimi') else 1e-20)
        if kind == 'kimi': s.output_attn_res_norm, s.output_attn_res_proj = Norm(H, eps=1e-5), lin(H, 1)
        for m in s.modules():
            if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=.15)
    def forward(s, ids):
        x = s.embed_tokens(ids); s.hid = []
        if s.kind == 'qwen4':
            x = x.repeat(1, 1, S)
            for L in s.layers:
                if L.ple is not None: x = x + L.ple(x, ids)
                for hc, f in ((L.attn_hyper_connection, L.linear_attn if L.l < 3 else L.self_attn), (L.mlp_hyper_connection, L.mlp)): m, w = hc(x); x = x + (f(m).unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)
                s.hid.append(x.unflatten(-1, (S, H)))
            return s.lm_head(s.hyper_connection_mixer(x)[0])
        if s.kind == 'kimi':
            saved = []
            for L in s.layers: x, saved = L(x, saved); s.hid.append(torch.stack(saved + [x], 2))
            return s.lm_head(s.norm(recallres(saved + [x], s.output_attn_res_norm, s.output_attn_res_proj)))
        x = x.unsqueeze(2).expand(-1, -1, S, -1); pre = x.new_zeros(S); pre[0] = 1; sh = {}
        for L in s.layers:
            if L.engram is not None: x = x + L.engram(x, ids)
            for hc, n, f in ((L.attn_hc, L.input_layernorm, L.self_attn), (L.ffn_hc, L.post_attention_layernorm, L.mlp)):
                p, w, c = hc(x); use = p if s.kind == 'glm' else pre; pre = p; m = n((use.unsqueeze(-1) * x).sum(-2)); d = f(m, sh) if isinstance(f, Window) else f(m)
                # GLM weighs stream r into s by c[r,s]; DeepSeek by c[s,r]
                x = w.unsqueeze(-1) * d.unsqueeze(-2) + (c.transpose(-1, -2) if s.kind == 'glm' else c) @ x
            s.hid.append(x)
        return s.lm_head(s.norm(x.mean(2) if s.kind == 'glm' else (pre.unsqueeze(-1) * x).sum(-2)))

def batch(B):
    X = torch.zeros(B, 15, dtype=torch.long); Y = torch.full((B, 15), -100)
    for i in range(B): q = [ix[w] for w in pick(random.random() < .5)]; X[i, :len(q)] = torch.tensor(q); Y[i, :len(q) - 1] = torch.tensor(q[1:])
    return X, Y
def recall(m, n=600):
    ok = c = 0; m.eval()
    with torch.no_grad():
        for _ in range(n):
            q = pick(random.random() < .5)
            if len(q) < 10: continue
            k = len(q) - (3 if q[-2] == '的' else 2); ok += m(torch.tensor([[ix[w] for w in q[:k]]]))[0, -1].argmax().item() == ix[q[k]]; c += 1
    m.train(); return ok / c
if __name__ == '__main__':
    kind, steps, sd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.manual_seed(sd); random.seed(sd); torch.set_num_threads(1); torch.set_flush_denormal(True)
    m = Mini(kind); print(kind, sum(p.numel() for p in m.parameters())); opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-3, steps, pct_start=.1); t = time.time()
    for i in range(steps):
        X, Y = batch(128); l = m(X); ce = F.cross_entropy(l.reshape(-1, len(V)), Y.reshape(-1), reduction='none').view(Y.shape); n = (Y >= 0).sum(1); w = (Y >= 0).float(); lg = n > 9; zh = X[:, 1] == ix['是']; w[torch.arange(len(n))[lg], (n - 2 - zh.long())[lg]] = 3.
        L = (ce * w).sum() / w.sum(); aux = sum(q.aux for q in m.modules() if hasattr(q, 'aux')) * .1 + sum(q.bal for q in m.modules() if hasattr(q, 'bal')) * .02
        opt.zero_grad(); (L + aux).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
        if i % 250 == 0 or i == steps - 1: print(i, round(L.item(), 3), 'recall', round(recall(m, 200), 3), int(time.time() - t), flush=True); torch.save(m.state_dict(), f'/tmp/w/{kind}_{sd}.pt')
