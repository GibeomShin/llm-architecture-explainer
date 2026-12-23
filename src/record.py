"""Run the released Qwen3.5-4B (bfloat16, CPU, plain text completion) and record what the page shows."""
import torch,json,base64,time,sys,math
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
from transformers import AutoTokenizer
H=sys.argv[1];OUT=sys.argv[2];torch.set_num_threads(4)
t0=time.time()
tok=AutoTokenizer.from_pretrained(H)
model,info=Q.Qwen3_5ForCausalLM.from_pretrained(H,dtype=torch.bfloat16,attn_implementation='eager',output_loading_info=True)
model.eval();print('loaded',time.time()-t0,'missing',info['missing_keys'],flush=True)
cap=[]; orig=Q.torch_chunk_gated_delta_rule
def spy(q,k,v,g=None,beta=None,**kw):
    out=orig(q,k,v,g=g,beta=beta,**kw); cap.append((q,k,v,g,beta,out[0])); return out
def rebind(m):
    for n in ('torch_chunk_gated_delta_rule',):
        if hasattr(m,n): setattr(m,n,spy)
Q.torch_chunk_gated_delta_rule=spy
for m in model.modules(): rebind(m)
def reads(q,k,v,g,b,out):
    q,k=[Q.l2norm(x[0].float()).repeat_interleave(2,1) for x in (q,k)]; q=q/math.sqrt(q.shape[-1]); v=v[0].float();g=g[0].float();b=b[0].float()
    T,Hd,D=q.shape; R=torch.zeros(Hd,D,T); C=torch.zeros(T,Hd,T)
    for t in range(T):
        R=R*g[t].exp()[:,None,None]; e=-torch.einsum('hd,hdj->hj',k[t],R); e[:,t]+=1
        R=R+torch.einsum('hd,hj->hdj',k[t],e*b[t][:,None]); C[t]=torch.einsum('hd,hdj->hj',q[t],R)
    err=(torch.einsum('thj,jhd->thd',C,v)-out[0].float()).abs().max()/out.float().abs().max()
    n=v.norm(dim=-1)                                   # coefficient × size of the value it carries
    W=C.abs()*n.T[None]; W=W/W.sum(-1,keepdim=True).clamp_min(1e-9)
    return W.transpose(0,1),g.exp(),b,err.item()      # [head,T,T]
u8=lambda x:base64.b64encode((x.clamp(0,1)*255).round().byte().contiguous().numpy().tobytes()).decode()
PROMPTS=[("en","The capital of China is"),("en","Tom likes tea and Mia likes milk. Tom likes"),("en","Data visualization empowers users to"),
         ("zh","中国的首都是"),("zh","设椅子数量为x，桌子数量为y。桌子数量为"),("zh","人工智能正在改变")]
res=[]
norm=model.model.norm;head=model.lm_head
for lang,p in PROMPTS:
    t0=time.time();ids=tok(p,return_tensors='pt').input_ids;cap.clear();hs=[]
    hooks=[l.register_forward_hook(lambda m,i,o:hs.append(o[0] if isinstance(o,tuple) else o)) for l in model.model.layers]
    with torch.no_grad():
        emb=model.model.embed_tokens(ids);o=model(ids,use_cache=False,output_attentions=True)
        [h.remove() for h in hooks]
        att=[a for a in o.attentions if a is not None];assert len(att)==8 and len(cap)==24,(len(att),len(cap))
        lens=[]
        for h in [emb]+hs:
            pr=head(norm(h)).float()[0].softmax(-1);v,i=pr.topk(5,-1)
            lens.append([[[tok.decode([a]),round(b,4)] for a,b in zip(ii,vv)] for ii,vv in zip(i.tolist(),v.tolist())])
        fin=o.logits[0].float().softmax(-1);same=(torch.tensor([[x[1] for x in r] for r in lens[-1]])-fin.topk(5,-1).values).abs().max().item()
        fv=[head(norm(h)).float()[0,-1].softmax(-1)[fin[-1].argmax()].item() for h in [emb]+hs]
        rd=[reads(*c) for c in cap]
    T=ids.shape[1]
    res.append(dict(lang=lang,text=p,tok=[tok.decode([i]) for i in ids[0].tolist()],ids=ids[0].tolist(),lens=lens,path=[round(x,5) for x in fv],
        attn=u8(torch.stack([a[0].float() for a in att])),delta=u8(torch.stack([r[0].mean(0) for r in rd])),keep=u8(torch.stack([r[1] for r in rd])),write=u8(torch.stack([r[2] for r in rd]))))
    print(p,'|',res[-1]['tok'],lens[-1][-1],'final diff',round(same,5),'unroll err',max(r[3] for r in rd),round(time.time()-t0,1),flush=True)
open(OUT,'w').write('const REAL = {"qwen35": '+json.dumps(res,ensure_ascii=False,separators=(',',':'))+'};\n')
