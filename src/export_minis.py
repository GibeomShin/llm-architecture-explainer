# Writes the trained miniatures as half-precision numbers into minis.js. usage: python export_minis.py qwen4=path glm=path deepseek=path kimi=path
# Miniatures that are not named keep the weights already in minis.js.
import sys, os, base64, json; args, sys.argv = sys.argv[1:], ['x']; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import torch; from train_minis import Mini
import re; old = open(os.path.join(here, 'minis.js')).read(); out = {m[1]: m[0] for m in re.finditer(r'(\w+):\{config:.*?data:"[^"]*"\}', old)}
for a in args:
    k, p = a.split('='); m = Mini(k); m.load_state_dict(torch.load(p)); m.half().float(); torch.save(m.state_dict(), p + '.half'); meta, buf = [], b''
    for n, t in m.state_dict().items():
        t = t.flatten(0, 1) if 'experts.' in n and t.dim() == 3 and 'shared' not in n else t; meta.append(['model.' + n, list(t.shape)]); buf += t.half().numpy().tobytes()
    c = dict(kind=k, types=['attn'] * 4 if k == 'deepseek' else ['linear_attention'] * 3 + ['attn']); g = next((x for x in m.modules() if hasattr(x, 'mult')), None)
    if g: c.update(mult=[str(int(x)) for x in g.mult], primes=g.pr, pad=g.pad)
    c['params'] = sum(x.numel() for x in m.parameters()); out[k] = (f'{k}:{{config:{json.dumps(c)},meta:{json.dumps(meta)},data:"{base64.b64encode(buf).decode()}"}}')
open(os.path.join(here, 'minis.js'), 'w').write('// Trained weights of the newer miniatures (half precision), written by export_minis.py\nconst MINIS = {' + ',\n'.join(out.values()) + '};\nconst half = h => { const s = h >> 15 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return s * (e ? 2 ** (e - 15) * (1 + f / 1024) : f * 2 ** -24) };\nfunction unpack(M) { const b = Uint8Array.from(atob(M.data), c => c.charCodeAt(0)), u = new Uint16Array(b.buffer), P = {}; let o = 0; for (const [k, s] of M.meta) { const n = s.reduce((a, c) => a * c, 1); P[k] = {s, d: Array.from(u.subarray(o, o + n), half)}; o += n } return P }\n')
