# Compares the Kimi miniature with the modeling code published for Kimi K3 (modeling_kimi_linear.py, configuration_kimi_k3.py).
# usage: python check_kimi.py <weights.half> <folder with the two files>
# The published code needs GPU kernels for the memory (fla). They are replaced here by the memory update of train_minis.py, so that
# part is not checked. The search index belongs to K3.1 only and has no published code: it is switched off by reading every token.
import sys, os, types, random, importlib.util; here = os.path.dirname(os.path.abspath(__file__)); path, folder = sys.argv[1:3]; sys.argv = ['x']; sys.path.insert(0, here)
import torch, torch.nn as nn, torch.nn.functional as F
import train_minis as tm; D = tm.D
mod = {n: types.ModuleType(n) for n in ('fla', 'fla.modules', 'fla.ops', 'fla.ops.kda', 'fla.ops.utils', 'fla.ops.utils.index', 'fla.utils', 'kk')}; mod['kk'].__path__ = [folder]
class ShortConvolution(nn.Module):
    def __init__(s, hidden_size, kernel_size, activation): super().__init__(); s.c = tm.Conv(hidden_size, kernel_size)
    def forward(s, x, **k): return s.c(x), None
class FusedRMSNormGated(nn.Module):
    def __init__(s, n, eps, activation): super().__init__(); s.weight, s.eps = nn.Parameter(torch.ones(n)), eps
    def forward(s, o, g): return tm.unit(o, s.eps) * s.weight * torch.sigmoid(g)
def chunk_kda(q, k, v, g, beta, A_log, dt_bias, lower_bound, **_): return tm.memory(q, k, v, (lower_bound * torch.sigmoid(A_log.exp()[:, None] * (g + dt_bias.view(-1, D)))).exp()[..., None], torch.sigmoid(beta)), None
mod['fla.modules'].FusedRMSNormGated, mod['fla.modules'].ShortConvolution = FusedRMSNormGated, ShortConvolution; mod['fla.ops.kda'].chunk_kda = mod['fla.ops.kda'].fused_recurrent_kda = chunk_kda
mod['fla.ops.utils.index'].prepare_cu_seqlens_from_mask = mod['fla.ops.utils.index'].prepare_lens_from_mask = None; mod['fla.utils'].tensor_cache = lambda f: f; sys.modules.update(mod)
import transformers.utils.generic as g  # names that moved after the version the code was written for
for n in ('OutputRecorder', 'check_model_inputs'): hasattr(g, n) or setattr(g, n, lambda f=None, *a, **k: f)
def load(n): s = importlib.util.spec_from_file_location('kk.' + n, os.path.join(folder, n + '.py')); m = sys.modules['kk.' + n] = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
C, M = load('configuration_kimi_k3').KimiLinearConfig, load('modeling_kimi_linear')
c = C(vocab_size=len(tm.V), hidden_size=16, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4, intermediate_size=32, hidden_act='situ', activation_situ_beta=4., activation_situ_linear_beta=25., rms_norm_eps=1e-5, q_lora_rank=12, kv_lora_rank=D, qk_rope_head_dim=2, qk_nope_head_dim=6, v_head_dim=D, mla_use_nope=True, mla_use_output_gate=True,
  num_experts=8, num_experts_per_token=2, moe_intermediate_size=16, num_shared_experts=1, first_k_dense_replace=1, moe_renormalize=True, moe_router_activation_func='sigmoid', routed_scaling_factor=1., routed_expert_hidden_size=8, latent_moe_use_norm=True, attn_res_block_size=2, linear_attn_config=dict(kda_layers=[1, 2, 3], full_attn_layers=[4], num_heads=2, head_dim=D, short_conv_kernel_size=4, use_full_rank_gate=True, gate_lower_bound=-5.))
m = tm.Mini('kimi'); m.load_state_dict(torch.load(path)); m.eval(); tm.GatedMLA.picks = 99; c._attn_implementation = 'eager'
layers = nn.ModuleList([M.KimiDecoderLayer(c, i) for i in range(4)]).eval(); st = {}
for n, t in m.layers.state_dict().items():
    l, r = n.split('.', 1)
    if 'indexer' in r: continue
    if l != '0': r = r.replace('mlp.', 'block_sparse_moe.') if r.startswith('mlp.') else r
    if 'conv1d' in r: [st.__setitem__(f'{l}.self_attn.{q}_conv1d.c.weight', w) for q, w in zip('qkv', t.chunk(3))]
    elif 'gate_up_proj' in r: [st.update({f'{l}.block_sparse_moe.experts.{e}.w1.weight': t[e, :16], f'{l}.block_sparse_moe.experts.{e}.w3.weight': t[e, 16:]}) for e in range(8)]
    elif 'experts.down_proj' in r and 'shared' not in r: [st.__setitem__(f'{l}.block_sparse_moe.experts.{e}.w2.weight', t[e]) for e in range(8)]
    else: st[f'{l}.' + r.replace('forget_gate.', '')] = t
got = layers.load_state_dict(st, strict=False); print('missing', [k for k in got.missing_keys if 'e_score' not in k], 'unexpected', got.unexpected_keys)
for L in layers[1:]: L.block_sparse_moe.gate.e_score_correction_bias.data.zero_()
worst = 0; random.seed(5)
with torch.no_grad():
    for i in range(40):
        ids = torch.tensor([[tm.ix[w] for w in tm.pick(i % 2)]]); x = m.embed_tokens(ids); T = ids.shape[1]; saved = x.new_zeros(T, 0, 16); mask = torch.full((T, T), float('-inf')).triu(1)[None, None]
        for L in layers: x, saved = L(x, attention_mask=None if L.is_linear_attn else mask, block_residual=saved)
        h = M._apply_attn_res(x.view(-1, 16), saved, m.output_attn_res_proj, types.SimpleNamespace(weight=m.output_attn_res_norm.weight, variance_epsilon=1e-5)); worst = max(worst, (m.lm_head(m.norm(h)) - m(ids)[0]).abs().max().item())
print('own torch vs published Kimi K3 code: logits', worst)
