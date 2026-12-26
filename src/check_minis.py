# Compares the page's JavaScript with train_minis.py, and train_minis.py with the official transformers classes (Qwen4, GLM)
# See check_kimi.py for Kimi.
# Run export_minis.py first, then: python check_minis.py qwen4=path.half glm=path.half deepseek=path.half kimi=path.half
import sys, json, subprocess, os; here = os.path.dirname(os.path.abspath(__file__))
ks=sys.argv[1:]; sys.argv=['x']; sys.path.insert(0,here)
import torch, random
from train_minis import Mini, pick, ix, V
torch.set_num_threads(1); random.seed(5)
for a in ks:
    k,p=a.split('='); m=Mini(k); m.load_state_dict(torch.load(p)); m.eval()
    seqs=[[ix[w] for w in pick(i%2)] for i in range(40)]+[[ix['the']],[ix['the'],ix['cat']],[ix['the'],ix['cat'],ix['is']]]; seqs=[s for s in seqs if ix['韩语'] not in s]
    js=json.loads(subprocess.run(['node',os.path.join(here,'check_minis.js'),k],input=json.dumps(seqs),capture_output=True,text=True,check=True).stdout)
    d=[0,0]
    keep=[s for s,j in zip(seqs,js) if not j['tie']]; print(k,'sentences',len(seqs),'with tied index scores',len(seqs)-len(keep)); js=[j for j in js if not j['tie']]; seqs=keep
    with torch.no_grad():
        for s,j in zip(seqs,js):
            o=m(torch.tensor([s]))[0,-1]; d[0]=max(d[0],(o-torch.tensor(j['l'])).abs().max().item()); d[1]=max(d[1],max((h[0].transpose(0,1)-torch.tensor(j['y'][i])).abs().max().item() for i,h in enumerate(m.hid)))
    print(k,'JS vs torch: logits',d[0],'streams',d[1],'unrolled',max(j['u'] for j in js))
    sd=m.state_dict(); base=dict(vocab_size=len(V),hidden_size=16,num_hidden_layers=4,num_attention_heads=4,max_position_embeddings=64,tie_word_embeddings=False,attn_implementation='eager')
    if k=='qwen4':
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM as M; from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig as C
        c=C(**base,num_key_value_heads=1,head_dim=8,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=1,linear_num_value_heads=2,moe_intermediate_size=16,shared_expert_intermediate_size=16,num_experts=8,num_experts_per_tok=2,norm_topk_prob=True,layer_types=['linear_attention']*3+['full_attention'],hc_count=4,hc_lowrank=4,ple_layer_ids=[2],ple_embed_dim=16,ple_conv_kernel_size=4,ngram_size=3,heads_per_ngram=2,ngram_vocab_size_base=61,make_ngram_vocab_size_divisible_by=1,seed=1234,eos_token_id=len(V)-1,indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=8,indexer_budget=6,indexer_compress_ratio=2,output_gate_type='sigmoid',rope_parameters=dict(rope_type='default',rope_theta=10000.,partial_rotary_factor=.25,mrope_section=[1,0,0],mrope_interleaved=True))
    elif k=='glm':
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel as M; from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig as C
        c=C(**base,num_key_value_heads=4,intermediate_size=32,moe_intermediate_size=16,n_routed_experts=8,num_experts_per_tok=2,q_lora_rank=12,kv_lora_rank=8,v_head_dim=8,qk_nope_head_dim=8,index_topk=6,index_kpool=2,index_head_dim=8,index_n_heads=2,linear_head_dim=8,linear_num_heads=2,rms_norm_eps=1e-5,pad_token_id=None,eos_token_id=None,mlp_layer_types=['dense']*3+['sparse'])
    else: continue
    o=M(c).eval().float(); body=getattr(o,'model',o); st={q:v for q,v in sd.items() if q!='lm_head.weight'}
    r=body.load_state_dict(st,strict=False); print('missing',[x for x in r.missing_keys if 'e_score' not in x],'unexpected',r.unexpected_keys)
    if k=='qwen4':
        for x in body.modules():
            if hasattr(x,'layer_multipliers'): print('hash',x.layer_multipliers.tolist()==m.layers[1].ple.ple_embedding.mult, x.head_vocab_sizes==m.layers[1].ple.ple_embedding.pr)
    w=0
    with torch.no_grad():
        for s in seqs: h=body(torch.tensor([s]),use_cache=False).last_hidden_state; w=max(w,(h@sd['lm_head.weight'].T-m(torch.tensor([s]))).abs().max().item())
    print(k,'own torch vs transformers: logits',w)
