"""Run the released Qwen3.5-9B on a small machine: each layer's weights are read from Hugging Face by range request,
used for all prompts with the official transformers layer code, and dropped again. Usage: record_qwen9.py <work folder> <output>"""
import torch,json,base64,time,sys,math,struct,os
from concurrent.futures import ThreadPoolExecutor
import urllib.request as u
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
from transformers import AutoConfig
from tokenizers import Tokenizer
DIR,OUT=sys.argv[1:3];REPO='Qwen/Qwen3.5-9B';BASE=f'https://huggingface.co/{REPO}/resolve/main/'
torch.set_num_threads(4);torch.set_grad_enabled(False);pool=ThreadPoolExecutor(12);DT=dict(BF16=torch.bfloat16,F32=torch.float32)
def rng(f,a,b):
    for i in range(8):
        try:
            r=u.urlopen(u.Request(BASE+f,headers={'Range':f'bytes={a}-{b}'}),timeout=90).read()
            assert len(r)==b-a+1;return r
        except Exception as e: err=e;time.sleep(1+i)
    raise err
for f in ('config.json','tokenizer.json','model.safetensors.index.json'):
    if not os.path.exists(f'{DIR}/{f}'): open(f'{DIR}/{f}','wb').write(u.urlopen(BASE+f).read())
H={}
for f in sorted(set(json.load(open(DIR+'/model.safetensors.index.json'))['weight_map'].values())):
    n=struct.unpack('<Q',rng(f,0,7))[0]
    for k,m in json.loads(rng(f,8,7+n)).items():
        if k!='__metadata__': H[k]={**m,'file':f,'base':8+n}
def tensor(k):
    m=H[k];a,b=[x+m['base'] for x in m['data_offsets']];S=1<<25
    buf=bytearray(b''.join(pool.map(lambda s:rng(m['file'],s,min(b,s+S)-1),range(a,b,S))))
    return torch.frombuffer(buf,dtype=DT[m['dtype']]).reshape(m['shape']).to(torch.bfloat16)
def fetch(prefix):
    ks=[k for k in H if k.startswith(prefix)]
    with ThreadPoolExecutor(8) as p: return dict(zip([k[len(prefix):] for k in ks],p.map(tensor,ks)))
P='model.language_model.'
cfg=AutoConfig.from_pretrained(DIR).text_config;cfg._attn_implementation='eager'
with torch.device('meta'): model=Q.Qwen3_5TextModel(cfg).to(torch.bfloat16).eval()
model.norm.load_state_dict(fetch(P+'norm.'),assign=True);rot=Q.Qwen3_5TextRotaryEmbedding(config=cfg)
E,LM=tensor(P+'embed_tokens.weight'),tensor('lm_head.weight');print('tables',E.shape,LM.shape,flush=True)
tok=Tokenizer.from_file(DIR+'/tokenizer.json')
cap=[];orig=Q.torch_chunk_gated_delta_rule
def spy(q,k,v,g=None,beta=None,**kw):
    out=orig(q,k,v,g=g,beta=beta,**kw);cap.append((q,k,v,g,beta,out[0]));return out
Q.torch_chunk_gated_delta_rule=spy
for m in model.modules():
    if hasattr(m,'torch_chunk_gated_delta_rule'): m.torch_chunk_gated_delta_rule=spy
def reads(q,k,v,g,b,out): # share of each token's value in the memory reading, see record.py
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
    p=(model.norm(h)@LM.T).float()[0].softmax(-1);v,i=p.topk(5,-1)
    return [[[tok.decode([a]),round(b,4)] for a,b in zip(ii,vv)] for ii,vv in zip(i.tolist(),v.tolist())]
S=[]
for lang,p in PROMPTS:
    ids=torch.tensor([tok.encode(p).ids]);e=E[ids];pos=torch.arange(ids.shape[1]).view(1,1,-1).expand(3,1,-1);kw=dict(config=cfg,inputs_embeds=e,attention_mask=None,cache=None)
    S.append(dict(lang=lang,text=p,ids=ids,h=e,pe=rot(e,pos),am=Q.create_causal_mask(**kw,position_ids=pos[0]),lens=[lens(e)],attn=[],delta=[],keep=[],write=[],err=0))
pool2=ThreadPoolExecutor(1);fut=pool2.submit(fetch,P+'layers.0.')
for l,L in enumerate(model.layers):
    t0=time.time();sd=fut.result();fut=pool2.submit(fetch,P+f'layers.{l+1}.') if l+1<len(model.layers) else None;t1=time.time()
    L.load_state_dict(sd,assign=True);got={};lin=L.block_type=='linear_attention'
    hk=None if lin else L.self_attn.register_forward_hook(lambda m,i,o:got.update(a=o[1]))
    for s in S:
        cap.clear();s['h']=L(s['h'],position_embeddings=s['pe'],attention_mask=None if lin else s['am'],cache=None);s['lens'].append(lens(s['h']))
        if lin:
            w,k,b,err=reads(*cap[0]);s['delta'].append(w);s['keep'].append(k);s['write'].append(b);s['err']=max(s['err'],err)
        else: s['attn'].append(got['a'][0])
    if hk: hk.remove()
    L.to_empty(device='meta');del sd
    print(l+1,f'wait {t1-t0:.1f}s run {time.time()-t1:.1f}s',[s['lens'][-1][-1][0] for s in (S[0],S[3])],flush=True)
R=[]
for s in S:
    R.append(dict(lang=s['lang'],text=s['text'],tok=[tok.decode([i]) for i in s['ids'][0].tolist()],lens=s['lens'],**{k:u8(torch.stack(s[k])) for k in ('attn','delta','keep','write')}))
    print(s['text'],s['lens'][-1][-1],'unroll err',round(s['err'],5))
open(OUT,'w').write('REAL["qwen9"] = '+json.dumps(R,ensure_ascii=False,separators=(',',':'))+';\n')
