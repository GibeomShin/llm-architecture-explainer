import os,torch,random,json,base64,sys,numpy as np,time
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
sd=int(sys.argv[2]);torch.manual_seed(sd);random.seed(sd);torch.set_num_threads(2);torch.set_flush_denormal(True)
A=['cat','dog','bird','fish'];C=['black','white','red','blue']
P=['Tom','Anna','Leo','Mia'];F=['tea','coffee','milk','juice']
N=[('France','Paris','French'),('China','Beijing','Chinese'),('Japan','Tokyo','Japanese'),('Korea','Seoul','Korean')]
zA=['猫','狗','鸟','鱼'];zC=['黑色','白色','红色','蓝色'];zP=['小明','小红','小李','小王'];zF=['茶','咖啡','牛奶','果汁']
zN=[('法国','巴黎','法语'),('中国','北京','中文'),('日本','东京','日语'),('韩国','首尔','韩语')]
def pick(z):
    t=random.randrange(6);a,b=random.sample(range(4),2);c,d=random.sample(range(4),2);e=random.choice((0,1));q=(a,c) if e else (b,d);n=random.randrange(4)
    if not z:
        if t<2: return ['the',A[a],'is',C[c],'and','the',A[b],'is',C[d],'.','the',A[q[0]],'is',C[q[1]],'.']
        if t<4: return [P[a],'likes',F[c],'and',P[b],'likes',F[d],'.',P[q[0]],'likes',F[q[1]],'.']
        if t==4: return ['the','capital','of',N[n][0],'is',N[n][1],'.']
        return [P[a],'lives','in',N[n][1],'and','speaks',N[n][2],'.']
    if t<2: return [zA[a],'是',zC[c],'的','，',zA[b],'是',zC[d],'的','。',zA[q[0]],'是',zC[q[1]],'的','。']
    if t<4: return [zP[a],'喜欢',zF[c],'，',zP[b],'喜欢',zF[d],'。',zP[q[0]],'喜欢',zF[q[1]],'。']
    if t==4: return [zN[n][0],'的','首都','是',zN[n][1],'。']
    return [zP[a],'住在',zN[n][1],'，','说',zN[n][2],'。']
V=['the','is','and','.','likes','capital','of','lives','in','speaks']+A+C+P+F+[x for n in N for x in n]+['是','的','，','。','喜欢','首都','住在','说']+zA+zC+zP+zF+[x for n in zN for x in n]
ix={w:i for i,w in enumerate(V)};print(len(V))
cfg=Qwen3_5TextConfig(vocab_size=len(V),hidden_size=16,intermediate_size=48,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=1,head_dim=8,
 linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=1,linear_num_value_heads=2,tie_word_embeddings=True,max_position_embeddings=64,
 rope_parameters=dict(rope_type='default',rope_theta=10000.0,partial_rotary_factor=.25,mrope_section=[1,0,0]),attn_implementation='eager',initializer_range=.15)
m=Qwen3_5ForCausalLM(cfg);print(sum(p.numel() for p in m.parameters()),cfg.layer_types)
S=int(sys.argv[1]);[l.linear_attn.A_log.data.uniform_(.01,.15).log_() for l in m.model.layers if hasattr(l,'linear_attn')];opt=torch.optim.AdamW(m.parameters(),lr=6e-3,weight_decay=.01);sch=torch.optim.lr_scheduler.OneCycleLR(opt,8e-3,S,pct_start=.1)
def batch(B):
    X=torch.zeros(B,15,dtype=torch.long);Y=torch.full((B,15),-100)
    for i in range(B):
        s=[ix[w] for w in pick(random.random()<.5)];X[i,:len(s)]=torch.tensor(s);Y[i,:len(s)-1]=torch.tensor(s[1:])
    return X,Y
def ev():
    ok=[0,0]
    m.eval()
    with torch.no_grad():
        for _ in range(150):
            s=pick(random.random()<.5)
            if len(s)<10: continue
            k=len(s)-(3 if s[-2]=='的' else 2)
            ok[0]+=m(torch.tensor([[ix[w] for w in s[:k]]]),use_cache=False).logits[0,-1].argmax().item()==ix[s[k]];ok[1]+=1
    m.train();return ok[0]/ok[1]
t=time.time()
for i in range(S):
    X,Y=batch(192);l=m(X,use_cache=False).logits
    ce=torch.nn.functional.cross_entropy(l.reshape(-1,len(V)),Y.reshape(-1),reduction='none').view(Y.shape);n=(Y>=0).sum(1);w=(Y>=0).float();lg=n>9;zh=X[:,1]==ix['是'];w[torch.arange(len(n))[lg],(n-2-zh.long())[lg]]=3.;L=(ce*w).sum()/w.sum();opt.zero_grad();L.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();sch.step()
    if i%300==299: torch.save(m.state_dict(),f'mini_{sd}.pt')
    if i%300==0 or i==S-1: print(i,round(L.item(),3),'recall',round(ev(),3),int(time.time()-t),flush=True)
torch.save(m.state_dict(),f'mini_{sd}.pt');json.dump(V,open('v.json','w'),ensure_ascii=False)
