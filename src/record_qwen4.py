"""Run the released Qwen4-35B-A3B on a small machine: each layer's weights are read from Hugging Face
by range request, used for all prompts with the official transformers layer code, and dropped again."""
import torch,json,base64,time,sys,math,threading
from concurrent.futures import ThreadPoolExecutor
import urllib.request as u
import transformers.models.qwen4_moe.modeling_qwen4_moe as Q
from transformers import AutoConfig
from tokenizers import Tokenizer
DIR,HEADS,OUT=sys.argv[1:4];REPO='Qwen/Qwen4-35B-A3B';torch.set_num_threads(4);torch.set_grad_enabled(False)
H=json.load(open(HEADS));DT=dict(BF16=torch.bfloat16,F32=torch.float32,I64=torch.int64,F16=torch.float16)
pool=ThreadPoolExecutor(12)
def rng(f,a,b):
    for i in range(8):
        try:
            r=u.urlopen(u.Request(f'https://huggingface.co/{REPO}/resolve/main/{f}',headers={'Range':f'bytes={a}-{b}'}),timeout=90).read()
            assert len(r)==b-a+1; return r
        except Exception as e: err=e;time.sleep(1+i)
    raise err
def tensor(k):
    m=H[k];a,b=m['data_offsets'];a+=m['base'];b+=m['base'];S=1<<25
    buf=bytearray(b''.join(pool.map(lambda s:rng(m['file'],s,min(b,s+S)-1),range(a,b,S))))
    return torch.frombuffer(buf,dtype=DT[m['dtype']]).reshape(m['shape'])
P='model.language_model.'
def fetch(prefix,skip='ngram_embedding.'):
    ks=[k for k in H if k.startswith(prefix) and skip not in k]
    with ThreadPoolExecutor(8) as p: return dict(zip([k[len(prefix):] for k in ks],p.map(tensor,ks)))
class Rows(torch.nn.Module): # n-gram table: only the rows that are looked up are read
    def __init__(s):
        super().__init__();s.weight=torch.empty(0);n=0;s.at=[]
        for i in range(128):
            m=H[f'{P}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight'];s.at.append((n,n+m['shape'][0],m));n+=m['shape'][0]
    def one(s,i):
        lo,_,m=next(x for x in s.at if x[0]<=i<x[1]);d=m['shape'][1];w=d*2;assert m['dtype']=='BF16';a=m['base']+m['data_offsets'][0]+(i-lo)*w
        return torch.frombuffer(bytearray(rng(m['file'],a,a+w-1)),dtype=torch.bfloat16)
    def forward(s,ids): return torch.stack(list(pool.map(s.one,ids.flatten().tolist()))).reshape(*ids.shape,-1)
cfg=AutoConfig.from_pretrained(DIR).text_config;cfg._attn_implementation='eager'
with torch.device('meta'): model=Q.Qwen4MoeTextModel(cfg).to(torch.bfloat16).eval()
rot=Q.Qwen4MoeTextRotaryEmbedding(config=cfg)
mixer=model.hyper_connection_mixer;print(mixer.load_state_dict(fetch(P+'hyper_connection_mixer.'),assign=True))
E,LM=tensor(P+'embed_tokens.weight'),tensor('lm_head.weight');print('tables',E.shape,LM.shape,flush=True)
tok=Tokenizer.from_file(DIR+'/tokenizer.json')
cap=[];orig=Q.torch_chunk_gated_delta_rule
def spy(q,k,v,g=None,beta=None,**kw):
    out=orig(q,k,v,g=g,beta=beta,**kw);cap.append((q,k,v,g,beta,out[0]));return out
Q.torch_chunk_gated_delta_rule=spy
for m in model.modules():
    if hasattr(m,'torch_chunk_gated_delta_rule'): m.torch_chunk_gated_delta_rule=spy
def reads(q,k,v,g,b,out):
    q,k=[Q.l2norm(x[0].float()).repeat_interleave(2,1) for x in (q,k)];q=q/math.sqrt(q.shape[-1]);v,g,b=v[0].float(),g[0].float(),b[0].float()
    T,Hd,D=q.shape;R=torch.zeros(Hd,D,T);C=torch.zeros(T,Hd,T)
    for t in range(T):
        R=R*g[t].exp()[:,None,None];e=-torch.einsum('hd,hdj->hj',k[t],R);e[:,t]+=1
        R=R+torch.einsum('hd,hj->hdj',k[t],e*b[t][:,None]);C[t]=torch.einsum('hd,hdj->hj',q[t],R)
    err=((torch.einsum('thj,jhd->thd',C,v)-out[0].float()).abs().max()/out.float().abs().max()).item()
    W=C.abs()*v.norm(dim=-1).T[None];W=W/W.sum(-1,keepdim=True).clamp_min(1e-9)
    return W.mean(1),g.exp(),b,err
u8=lambda x:base64.b64encode((x.float().clamp(0,1)*255).round().byte().contiguous().numpy().tobytes()).decode()
PROMPTS=[("en","The capital of China is"),("en","Tom likes tea and Mia likes milk. Tom likes"),("en","Data visualization empowers users to"),
         ("zh","中国的首都是"),("zh","设椅子数量为x，桌子数量为y。桌子数量为"),("zh","人工智能正在改变")]
def lens(h):
    p=(mixer(h)@LM.T).float()[0].softmax(-1);v,i=p.topk(5,-1)
    return [[[tok.decode([a]),round(b,4)] for a,b in zip(ii,vv)] for ii,vv in zip(i.tolist(),v.tolist())]
S=[]
for lang,p in PROMPTS:
    ids=torch.tensor([tok.encode(p).ids]);e=E[ids];pos=torch.arange(ids.shape[1]).view(1,1,-1).expand(3,1,-1);kw=dict(config=cfg,inputs_embeds=e,attention_mask=None,cache=None)
    S.append(dict(lang=lang,text=p,ids=ids,h=e.repeat(1,1,cfg.hc_count),pe=rot(e,pos),am=Q.create_compression_mask(**kw),cm=Q.create_recurrent_attention_mask(**kw),lens=[],attn=[],delta=[],keep=[],write=[],exp=[],ew=[],err=0))
for s in S: s['lens'].append(lens(s['h']))
pool2=ThreadPoolExecutor(1);fut=pool2.submit(fetch,P+'layers.0.')
for l,L in enumerate(model.layers):
    t0=time.time();sd=fut.result();fut=pool2.submit(fetch,P+f'layers.{l+1}.') if l+1<len(model.layers) else None;t1=time.time()
    if L.ple is not None: L.ple.ple_embedding.ngram_embedding=Rows()
    r=L.load_state_dict(sd,assign=True,strict=False);bad=[k for k in r.missing_keys]+r.unexpected_keys;assert not bad,bad
    got={};hk=[L.mlp.gate.register_forward_hook(lambda m,i,o:got.update(r=o))]
    if L.layer_type!='linear_attention': hk.append(L.self_attn.register_forward_hook(lambda m,i,o:got.update(a=o[1])))
    for s in S:
        cap.clear();s['h']=L(s['h'],position_embeddings=s['pe'],attention_mask=s['am'],conv_mask=s['cm'],cache=None,ple_input_ids=s['ids'])
        s['lens'].append(lens(s['h']));s['exp'].append(got['r'][2]);s['ew'].append(got['r'][1])
        if L.layer_type=='linear_attention':
            w,k,b,err=reads(*cap[0]);s['delta'].append(w);s['keep'].append(k);s['write'].append(b);s['err']=max(s['err'],err)
        else: s['attn'].append(got['a'][0])
    [h.remove() for h in hk];L.to_empty(device='meta');del sd
    print(l+1,f'wait {t1-t0:.1f}s run {time.time()-t1:.1f}s',[s['lens'][-1][-1][0] for s in (S[0],S[3])],flush=True)
R=[]
for s in S:
    R.append(dict(lang=s['lang'],text=s['text'],tok=[tok.decode([i]) for i in s['ids'][0].tolist()],lens=s['lens'],attn=u8(torch.stack(s['attn'])),delta=u8(torch.stack(s['delta'])),keep=u8(torch.stack(s['keep'])),write=u8(torch.stack(s['write'])),
        exp=base64.b64encode(torch.stack(s['exp']).byte().numpy().tobytes()).decode(),ew=u8(torch.stack(s['ew']))))
    print(s['text'],s['lens'][-1][-1],'unroll err',round(s['err'],5))
open(OUT,'w').write('REAL["qwen4"] = '+json.dumps(R,ensure_ascii=False,separators=(',',':'))+';\n')
