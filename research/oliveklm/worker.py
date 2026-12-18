import os, json, math, random, time, hashlib, shutil, importlib, sys, inspect
from pathlib import Path
from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import pandas as pd
from huggingface_hub import HfApi, snapshot_download
os.environ['HF_MODULES_CACHE']=str(Path(sys.argv[1])/('hf_modules_'+os.environ['RANK']))
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
ROOT=Path(sys.argv[1]); settings=json.loads((ROOT/'settings.json').read_text()); globals().update(settings)
HF_TOKEN=os.environ.get('HF_TOKEN'); api=HfApi(token=HF_TOKEN)
RANK=int(os.environ['RANK']); LOCAL=int(os.environ['LOCAL_RANK']); WORLD=int(os.environ['WORLD_SIZE']); assert WORLD in (1,2)
torch.cuda.set_device(LOCAL); DEVICE=torch.device('cuda',LOCAL); AMP=torch.float16
from datetime import timedelta
dist.init_process_group('nccl', device_id=DEVICE, timeout=timedelta(minutes=90))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
revfile=ROOT/'revisions.json'; rev=json.loads(revfile.read_text()); DATA=ROOT/'data'; SRC=ROOT/'source'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
m=json.loads((DATA/'manifest.json').read_text())
assert m.get('quota_pass') and not m.get('fixture',False)
assert m.get('checksums'), 'Missing checksums'
for p,h in m['checksums'].items():
    f=(DATA/p).resolve(); assert f.is_relative_to(DATA.resolve())
    assert sha(f)==h,p
assert sha(DATA/'tokenizer/tokenizer.json')==m['tokenizer_sha256']
tok=AutoTokenizer.from_pretrained(DATA/'tokenizer',local_files_only=True)
V=len(tok); EOS=tok.eos_token_id
assert V==m['vocab_size'] and EOS==m['eos_id'] and V<=65536
assert m['dtype']=='<u2'
print('Actual:',m.get('actual'),'vocab:',V,'EOS:',EOS)
print(pd.DataFrame(m['quota_report']).to_string(index=False))

assert TRUST_REVIEWED_CODE, 'Review downloaded Python files, set TRUST_REVIEWED_CODE=True, rerun configuration and following cells.'
PATCH=ROOT/'architecture'
if RANK==0:
    shutil.copytree(SRC,PATCH,dirs_exist_ok=True)
    p=PATCH/'modeling_klm.py'
    s=p.read_text()
    assert 'class AttnResSources' in s and 'class NgramMemory' in s, 'Unexpected KLM architecture; inspect source before adapting'
    # Replace the helper binding after module definitions; KLM resolves the global at forward time.
    patch = r"""
    
    class AttnResSources:
        def __init__(self, first, capacity, eps):
            self.values = [first]
            self.eps = eps
            self.normed = [self._norm(first)]
        def _norm(self, v):
            return F.rms_norm(v.float(), (v.shape[-1],), eps=self.eps)
        def add(self, v):
            self.values.append(v)
            self.normed.append(self._norm(v))
        def mix(self, query, partial=None):
            with torch.autocast(query.device.type, enabled=False):
                values = self.values if partial is None else self.values + [partial]
                norms = self.normed if partial is None else self.normed + [self._norm(partial)]
                logits = torch.stack(norms, dim=-2) @ query.float()
                weights = logits.softmax(-1)
                return sum(w.unsqueeze(-1).to(v.dtype)*v for w,v in zip(weights.unbind(-1),values))
    """
    import textwrap
    p.write_text(s+textwrap.dedent(patch))
dist.barrier()
# Check the public API via the downloaded original config, preserving architecture dimensions.
cfg=AutoConfig.from_pretrained(PATCH,trust_remote_code=True,local_files_only=True)
keys={}
for label,n in [('bigrams',2),('trigrams',3)]:
    a=np.load(DATA/'ngrams'/f'{label}.npy',allow_pickle=False).astype(np.int64)
    k=np.load(DATA/'ngrams'/f'{label}_keys.npy',allow_pickle=False).astype(np.int64)
    assert a.ndim==2 and a.shape==(len(k),n) and len(k)>0
    assert a.min()>=0 and a.max()<V and not (a==EOS).any()
    recomputed=np.zeros(len(a),dtype=np.int64)
    for j in range(n): recomputed=recomputed*V+a[:,j]
    assert np.array_equal(k,recomputed) and np.all(k[1:]>k[:-1])
    keys[label]=k
if STAGE == 'pretrain':
    cfg.vocab_size=V; cfg.bos_token_id=tok.bos_token_id; cfg.eos_token_id=EOS; cfg.pad_token_id=tok.pad_token_id
    cfg.n_bigrams=len(keys['bigrams']); cfg.n_trigrams=len(keys['trigrams']); cfg.use_cache=False
    assert cfg.num_hidden_layers==24 and cfg.hidden_size==512
    model=AutoModelForCausalLM.from_config(cfg,trust_remote_code=True)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod,(nn.Linear,nn.Embedding)):
                nn.init.normal_(mod.weight,std=0.02)
                if getattr(mod,'bias',None) is not None: nn.init.zeros_(mod.bias)
        memories=[x for x in model.modules() if hasattr(x,'bigram_keys') and hasattr(x,'trigram_keys')]
        assert len(memories)==1
        mem=memories[0]
        assert mem.vocab_size==V
        for label, attr in [('bigrams','bigram_keys'),('trigrams','trigram_keys')]:
            buf=getattr(mem,attr); arr=keys[label]
            assert buf.shape==(len(arr),)
            assert arr.max()<=torch.iinfo(buf.dtype).max
            buf.copy_(torch.from_numpy(arr).to(buf.dtype))
elif STAGE == 'continued':
    assert cfg.vocab_size==V and cfg.eos_token_id==EOS
    assert cfg.num_hidden_layers==24 and cfg.hidden_size==512
    assert cfg.n_bigrams==len(keys['bigrams']) and cfg.n_trigrams==len(keys['trigrams'])
    model,info=AutoModelForCausalLM.from_pretrained(PATCH,trust_remote_code=True,local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    for field in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        assert not info.get(field), (field,info.get(field))
    cfg=model.config; cfg.use_cache=False
    memories=[x for x in model.modules() if hasattr(x,'bigram_keys') and hasattr(x,'trigram_keys')]
    assert len(memories)==1
    mem=memories[0]
    for label,attr in [('bigrams','bigram_keys'),('trigrams','trigram_keys')]:
        assert np.array_equal(getattr(mem,attr).cpu().numpy(),keys[label]), 'Pretrained memory keys differ from original corpus'
else:
    raise ValueError('Expected pretrain or continued')
model=model.to(DEVICE)
print('Parameters:',sum(p.numel() for p in model.parameters()))
print('Memory:',cfg.n_bigrams,cfg.n_trigrams)

# Memory-mapped windows, no cross-shard reads. EOS-based model resets plus masked cross-document targets.
# Each window has SEQ+1 tokens; stride SEQ means each prediction is counted at most once per pass.
class Windows:
    def __init__(self, split, sources=None):
        self.arr=[]; self.rows=[]; self.offsets=[]; self.sources=[]
        for sh in m['shards']:
            if sh['split']!=split or (sources and sh['source'] not in sources): continue
            p=DATA/sh['path']; a=np.memmap(p,dtype='<u2',mode='r')
            off=np.load(p.with_suffix('.idx.npy'),allow_pickle=False)
            assert len(a)==sh['tokens'] and off[0]==0 and off[-1]==len(a)
            assert np.all(off[1:]>off[:-1]) and np.all(a[off[1:].astype(np.int64)-1]==EOS)
            assert int(a.max())<V
            i=len(self.arr); self.arr.append(a); self.offsets.append(off); self.sources.append(sh['source'])
            self.rows.extend((i,j) for j in range(0,len(a)-SEQ,SEQ))
        self.rows=np.asarray(self.rows,dtype=np.int64).reshape(-1,2)
        assert len(self.rows)>0,split
    def batch(self, ids):
        a=np.stack([self.arr[i][j:j+SEQ+1] for i,j in self.rows[ids]]).astype(np.int64)
        x=torch.from_numpy(a[:,:-1].copy()).to(DEVICE)
        y=torch.from_numpy(a[:,1:].copy()).to(DEVICE)
        y.masked_fill_(x==EOS,-100)
        return x,y
train=Windows('train')

print('Training windows:',len(train.rows),'input positions/pass:',len(train.rows)*SEQ)
# Full logits are still materialized by KLM; checkpointed CE only avoids retaining
# a full FP32 log-softmax tensor. No change to the objective or loss normalization.
def ce(logits,y,kind):
    x=logits.reshape(-1,V); y=y.reshape(-1)
    if kind=='full':
        return F.cross_entropy(x.float(),y,ignore_index=-100,reduction='sum')
    assert kind=='chunked'
    def part(a,b):
        with torch.autocast('cuda',enabled=False):
            return F.cross_entropy(a.float(),b,ignore_index=-100,reduction='sum')
    return sum(checkpoint(part,x[i:i+CE_CHUNK],y[i:i+CE_CHUNK],use_reentrant=False)
               for i in range(0,len(y),CE_CHUNK))

def loss_sum(x,y):
    with torch.autocast('cuda',dtype=AMP):
        return ce(model(input_ids=x,use_cache=False).logits,y,LOSS_MODE)

import statistics
from collections import defaultdict
raw=model
# Runtime discovery from the actual downloaded class; fail closed on interface mismatch.
mod=sys.modules[type(raw).__module__]
original=getattr(mod,'recurrence',None)
assert callable(original), 'Expected KLM recurrence function not found'
print('Recurrence signature:',inspect.signature(original),flush=True)
print(inspect.getsource(original),flush=True)

def optimized_recurrence(q,k,v,g,b,w,starts,state, *, precompute=True, use_bmm=True):
    B,T,H,K=k.shape
    D=v.shape[-1]
    q=q*K**-0.5
    if state is None: state=q.new_zeros(B,H,K,D)
    keep=(~starts).float()
    out=[]
    with torch.autocast(q.device.type,enabled=False):
        if precompute:
            decay=keep[:,:,None,None]*g.exp()
            erase_key=b*k
            write_value=w*v
        def read(a,s):
            if use_bmm:
                return torch.bmm(a.reshape(B*H,1,K),s.reshape(B*H,K,D)).reshape(B,H,D)
            return torch.einsum('bhk,bhkv->bhv',a,s)
        for t in range(T):
            d=decay[:,t] if precompute else keep[:,t,None,None]*g[:,t].exp()
            e=erase_key[:,t] if precompute else b[:,t]*k[:,t]
            u=write_value[:,t] if precompute else w[:,t]*v[:,t]
            state=state*d.unsqueeze(-1)
            erase=read(e,state)
            state=state+k[:,t].unsqueeze(-1)*(u-erase).unsqueeze(-2)
            out.append(read(q[:,t],state))
    return torch.stack(out,1),state

def install_recurrence():
    assert tuple(inspect.signature(original).parameters)==('q','k','v','g','b','w','starts','state')
    assert KERNEL in ('original','precompute','bmm','combined','compiled','manual','fused8','fused16','fused32')
    if KERNEL=='original': base=original
    elif KERNEL=='manual':
        from oliveklm_v05_kernels import manual_recurrence as base
    elif KERNEL.startswith('fused'):
        from oliveklm_v05_kernels import fused_recurrence
        def base(q,k,v,g,b,w,starts,state):
            return fused_recurrence(q,k,v,g,b,w,starts,state,tile=int(KERNEL[5:]))
    else:
        def base(q,k,v,g,b,w,starts,state):
            return optimized_recurrence(q,k,v,g,b,w,starts,state,
                precompute=KERNEL!='bmm',use_bmm=KERNEL!='precompute')
        if KERNEL=='compiled':
            base=torch.compile(base,backend='inductor',dynamic=False,fullgraph=True)
    def wrapped(q,k,v,g,b,w,starts,state):
        assert q.ndim==4 and starts.dtype==torch.bool
        assert all(t.shape[:2]==q.shape[:2] for t in (k,v,g,b,w,starts))
        out=[]
        for i in range(0,q.shape[1],REC_CHUNK):
            j=i+REC_CHUNK
            args=tuple(t[:,i:j] for t in (q,k,v,g,b,w,starts))+(state,)
            o,state=checkpoint(base,*args,use_reentrant=False) if torch.is_grad_enabled() and KERNEL not in ("manual","fused8","fused16","fused32") else base(*args)
            out.append(o)
        return torch.cat(out,dim=1),state
    mod.recurrence=wrapped

# Direct recurrent-output, final-state and input-gradient checks, including nonzero state.
def recurrence_probe():
    B,T,H,K,D=2,REC_CHUNK+3,4,128,128
    gen=torch.Generator(device=DEVICE).manual_seed(SEED+17)
    def rand(shape): return torch.randn(shape,device=DEVICE,generator=gen)
    xs=[rand((B,T,H,K))*0.08, F.normalize(rand((B,T,H,K)),dim=-1),rand((B,T,H,D))*0.1,
        -rand((B,T,H,K)).abs()*0.1,rand((B,T,H,K)).sigmoid(),rand((B,T,H,D)).sigmoid()]
    starts=torch.zeros((B,T),device=DEVICE,dtype=torch.bool); starts[0,REC_CHUNK]=True; starts[1,2]=True
    initial=rand((B,H,K,D))*0.01
    def run(fn):
        args=[x.detach().clone().requires_grad_() for x in xs]; st=initial.clone().requires_grad_()
        o,s=fn(*args,starts,st)
        grads=torch.autograd.grad(o.square().mean()+s.square().mean(),args+[st])
        return (o.detach(),s.detach(),*[g.detach() for g in grads])
    ref=run(original); got=run(mod.recurrence)
    errors=[]
    for a,b in zip(ref,got):
        assert torch.isfinite(b).all()
        err=float((a-b).norm()/a.norm().clamp_min(1e-12)); errors.append(err)
        torch.testing.assert_close(a,b,rtol=2e-3,atol=2e-5)
        assert err<0.003,errors
    return errors

def boundary_test(net):
    net.eval()
    # Use gradients-enabled forward for checkpointed paths; no backward here.
    z=torch.tensor([[5,6,EOS,7,8,9]],device=DEVICE)
    a=net(input_ids=z,use_cache=False).logits.detach()
    zz=z.clone(); zz[0,:2]=torch.tensor([10,11],device=DEVICE)
    torch.testing.assert_close(a[:,3:],net(input_ids=zz,use_cache=False).logits.detach()[:,3:],atol=2e-4,rtol=2e-4)
    zz=z.clone(); zz[0,-1]=12
    torch.testing.assert_close(a[:,:-1],net(input_ids=zz,use_cache=False).logits.detach()[:,:-1],atol=2e-4,rtol=2e-4)
    net.train()

# Use identical real inputs (including EOS reset) across candidate and reference.
# Compare with FP16 autocast and the same scaled backward used in actual training.
def probe(net,kind):
    raw.zero_grad(set_to_none=True)
    x,y=train.batch([RANK])
    x=x.clone(); y=y.clone(); x[:,SEQ//2]=EOS; y[:,SEQ//2-1]=EOS; y[:,SEQ//2]=-100
    with torch.autocast('cuda',dtype=AMP):
        logits=net(input_ids=x,use_cache=False).logits
        loss=ce(logits,y,kind)/(y!=-100).sum()
    assert torch.isfinite(loss)
    (loss*1024).backward()
    grads={n:p.grad.detach().float().cpu().div_(1024) for n,p in raw.named_parameters() if p.grad is not None}
    assert grads and all(torch.isfinite(g).all() for g in grads.values())
    return logits.detach().float().cpu(),float(loss.detach()),grads
boundary_test(raw)
state=torch.get_rng_state(); cuda_state=torch.cuda.get_rng_state(DEVICE)
ref,rl,rg=probe(raw,'full')
assert mem.bigram.weight.grad is not None and mem.trigram.weight.grad is not None
raw.zero_grad(set_to_none=True)
install_recurrence()
recurrence_errors=recurrence_probe()
torch.set_rng_state(state); torch.cuda.set_rng_state(cuda_state,DEVICE)
got,gl,gg=probe(raw,LOSS_MODE)
torch.testing.assert_close(got,ref,atol=0.015,rtol=0.02)
assert abs(gl-rl)<0.01,(gl,rl)
assert gg.keys()==rg.keys()
num=sum(float((gg[k]-v).square().sum()) for k,v in rg.items())
den=sum(float(v.square().sum()) for v in rg.values())
rel=(num/max(den,1e-20))**0.5
assert rel<0.03, f'Global gradient mismatch: {rel}'
for k,v in rg.items():
    if v.norm()>1e-3: assert (gg[k]-v).norm()/v.norm()<0.1,k
correctness=dict(gradient_relative_l2=rel,loss_abs_error=abs(gl-rl),logit_max_abs_error=float((got-ref).abs().max()),passed=True,recurrence_relative_errors=recurrence_errors)
print('Equivalence:',correctness,flush=True)
all_used=all(n in gg for n,p in raw.named_parameters() if p.requires_grad)
assert not FAST_DDP or all_used, "Unused trainable parameter in probe"
raw.zero_grad(set_to_none=True); del ref,rg,got,gg
torch.cuda.empty_cache()
boundary_test(raw)
# Reset RNG before timed runs, preserve same initialization and order across cases.
torch.manual_seed(SEED); torch.cuda.manual_seed(SEED)
candidate=raw
model=DDP(candidate,device_ids=[LOCAL],output_device=LOCAL,find_unused_parameters=not FAST_DDP,broadcast_buffers=False,gradient_as_bucket_view=FAST_DDP) if WORLD>1 else candidate
opt=torch.optim.AdamW(raw.parameters(),lr=LR,betas=(0.9,0.95),weight_decay=0.1)
scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
# Token-budget training, fixed validation samples, atomic checkpoint/resume.
identity=dict(stage=STAGE,knowledge_ratio=KNOWLEDGE_RATIO,revisions=rev,manifest=sha(DATA/'manifest.json'),architecture=sha(PATCH/'modeling_klm.py'),worker=sha(Path(__file__)),kernel_source=sha(Path(__file__).with_name('oliveklm_v05_kernels.py')),seed=SEED,seq=SEQ,micro=MICRO,accum=ACCUM,world=WORLD,kernel=KERNEL,chunk=REC_CHUNK,loss=LOSS_MODE,ce_chunk=CE_CHUNK,fast_ddp=FAST_DDP,lr=LR,schedule=TOTAL_SCHEDULE,eval_windows=EVAL_WINDOWS,torch=str(torch.__version__))
state=dict(step=0,tokens=0,cursor=0,train_seconds=0.,overflows=0,source_targets={},source_inputs={})
rows=[]; evaluations=[]; CKPT=ROOT/'latest.pt'
assert 0<RUN_UNTIL<=TOTAL_SCHEDULE
if RANK==0 and RESUME_REMOTE and not CKPT.exists():
    from huggingface_hub import hf_hub_download
    assert api.model_info(CHECKPOINT_REPO).private
    shutil.copy2(hf_hub_download(CHECKPOINT_REPO,'latest.pt',token=HF_TOKEN),CKPT)
dist.barrier()
if CKPT.exists():
    ck=torch.load(CKPT,map_location='cpu',weights_only=False) # only own trusted checkpoint
    assert ck['identity']==identity,'Checkpoint identity mismatch'
    raw.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); scaler.load_state_dict(ck['scaler'])
    state=ck['state']; rows=ck['rows']; evaluations=ck['evaluations']; rng=ck['rng'][RANK]
    torch.set_rng_state(rng['torch']); torch.cuda.set_rng_state(rng['cuda'],DEVICE); random.setstate(rng['python']); np.random.set_state(rng['numpy']); del ck
    print('Resumed',state,flush=True)
# Absolute cursor supports deterministic epoch wrap, including batches crossing an epoch.
from functools import lru_cache
@lru_cache(maxsize=2)
def epoch_order(epoch):
    if STAGE == 'pretrain':
        return np.random.default_rng(SEED+epoch).permutation(len(train.rows))
    rng=np.random.default_rng(SEED+epoch)
    labels=np.asarray(train.sources)[train.rows[:,0]]
    k=np.flatnonzero(labels=='odia_knowledge'); r=np.flatnonzero(labels!='odia_knowledge')
    assert len(k) and len(r)
    nk=int(len(labels)*KNOWLEDGE_RATIO); nr=len(labels)-nk
    def draw(pool,n):
        q,rem=divmod(n,len(pool))
        return np.concatenate([rng.permutation(pool) for _ in range(q)]+[rng.permutation(pool)[:rem]])
    order=np.concatenate([draw(k,nk),draw(r,nr)]); rng.shuffle(order); return order
def sample_ids(cursor,n):
    parts=[]
    while n:
        epoch,pos=divmod(cursor,len(train.rows)); take=min(n,len(train.rows)-pos)
        parts.append(epoch_order(epoch)[pos:pos+take]); cursor+=take; n-=take
    return np.concatenate(parts)
source_names=sorted(set(train.sources))
source_index={name:i for i,name in enumerate(source_names)}
shard_source=np.array([source_index[x] for x in train.sources])
val={name:Windows('validation',{name}) for name in source_names}
def lr_at(t):
    warm=max(1,int(TOTAL_SCHEDULE*.02))
    if t<warm: return LR*max(.01,t/warm)
    return LR*(.1+.9*.5*(1+math.cos(math.pi*min(1,(t-warm)/(TOTAL_SCHEDULE-warm)))))
@torch.no_grad()
def evaluate(pools=None, final_test=False):
    raw.eval(); result={'step':state['step'],'tokens':state['tokens']}
    for name,pool in (val if pools is None else pools).items():
        ids=np.random.default_rng(SEED+99).choice(len(pool.rows),min(TEST_WINDOWS if final_test else EVAL_WINDOWS,len(pool.rows)),replace=False)[RANK::WORLD]
        stats=torch.zeros(2,device=DEVICE,dtype=torch.float64)
        for j in range(0,len(ids),4):
            x,y=pool.batch(ids[j:j+4])
            with torch.autocast('cuda',dtype=AMP): z=raw(input_ids=x,use_cache=False).logits
            stats[0]+=F.cross_entropy(z.float().reshape(-1,V),y.reshape(-1),ignore_index=-100,reduction='sum'); stats[1]+=(y!=-100).sum()
        dist.all_reduce(stats); loss,count=stats.tolist(); assert count>0 and math.isfinite(loss)
        result.update({name+'_loss':loss/count,name+'_ppl':math.exp(loss/count),name+'_tokens':int(count)})
    # Aggregate source NLL by evaluated target count, not mean of perplexities.
    for group, names in {'odia':['sangraha_verified','fineweb_odia','sangraha_synthetic','odia_knowledge'],'odia_original':['sangraha_verified','fineweb_odia','sangraha_synthetic'],'knowledge':['odia_knowledge'],'english':['fineweb_english'],'parallel':['samanantar'],'overall':source_names}.items():
        names=[x for x in names if x in source_names]
        if not names: continue
        n=sum(result[x+'_tokens'] for x in names); loss=sum(result[x+'_loss']*result[x+'_tokens'] for x in names)/n
        result.update({group+'_loss':loss,group+'_ppl':math.exp(loss),group+'_tokens':n})
    questions=[('odia','ଓଡ଼ିଶାର ରାଜଧାନୀ ହେଉଛି',' ଭୁବନେଶ୍ୱର',[' କଟକ',' ପୁରୀ']),('odia','ଭାରତର ରାଜଧାନୀ ହେଉଛି',' ନୂଆଦିଲ୍ଲୀ',[' ମୁମ୍ବାଇ',' କୋଲକାତା']),('odia','ସୂର୍ଯ୍ୟ ଉଦୟ ହୁଏ',' ପୂର୍ବ ଦିଗରେ',[' ପଶ୍ଚିମ ଦିଗରେ',' ଉତ୍ତର ଦିଗରେ']),('english','The capital of Odisha is',' Bhubaneswar',[' Cuttack',' Puri']),('english','The capital of India is',' New Delhi',[' Mumbai',' Kolkata']),('english','The sun rises in the',' east',[' west',' north'])]
    details=[]
    for lang,prompt,answer,distractors in questions:
        prefix=tok.encode(prompt,add_special_tokens=False); scores=[]
        for candidate in [answer]+distractors:
            suffix=tok.encode(candidate,add_special_tokens=False); assert prefix and suffix
            x=torch.tensor([prefix+suffix],device=DEVICE)
            with torch.autocast('cuda',dtype=AMP): logits=raw(input_ids=x,use_cache=False).logits
            z=logits[0,len(prefix)-1:-1].float(); y=x[0,len(prefix):]
            scores.append(float(-F.cross_entropy(z,y)))
        details.append(dict(language=lang,prompt=prompt,options=[answer]+distractors,scores=scores,correct=int(np.argmax(scores)==0)))
    for lang in ('odia','english'):
        result[lang+'_fact_accuracy']=float(np.mean([x['correct'] for x in details if x['language']==lang]))
    if RANK==0: (ROOT/f"facts-{state['tokens']}.json").write_text(json.dumps(details,ensure_ascii=False,indent=2))
    raw.train()
    if final_test:
        if RANK==0: (ROOT/'test_metrics.json').write_text(json.dumps(result,indent=2))
    else: evaluations.append(result)
    if RANK==0: print('Test' if final_test else 'Validation',result,flush=True)

def save():
    local=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(DEVICE),python=random.getstate(),numpy=np.random.get_state())
    rng=[None]*WORLD; dist.all_gather_object(rng,local)
    if RANK==0:
        tmp=ROOT/'latest.tmp'; torch.save(dict(identity=identity,model=raw.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),state=state,rows=rows,evaluations=evaluations,rng=rng),tmp); os.replace(tmp,CKPT)
        pd.DataFrame(rows).to_csv(ROOT/'training.csv',index=False); pd.DataFrame(evaluations).to_csv(ROOT/'evaluation.csv',index=False)
        if REMOTE_CHECKPOINT and (state['step']%REMOTE_EVERY==0 or state['tokens']>=RUN_UNTIL):
            for attempt in range(3):
                try:
                    api.create_repo(CHECKPOINT_REPO,private=True,exist_ok=True)
                    if not api.model_info(CHECKPOINT_REPO).private: raise RuntimeError('Refusing public checkpoint repository')
                    api.upload_file(path_or_fileobj=str(CKPT),path_in_repo='latest.pt',repo_id=CHECKPOINT_REPO,commit_message=f"Tokens {state['tokens']}")
                    print('Remote checkpoint uploaded',state['tokens'],flush=True); break
                except Exception as exc:
                    print('Remote checkpoint failed; local checkpoint retained:',type(exc).__name__,flush=True)
                    if getattr(getattr(exc,'response',None),'status_code',None) in (401,403): break
                    if attempt<2: time.sleep(5*2**attempt)
        print('Saved',state,flush=True)
    dist.barrier()

if not evaluations: evaluate()
retries=0; raw.train(); torch.cuda.reset_peak_memory_stats()
while state['tokens']<RUN_UNTIL:
    cursor=state['cursor']; old_rng=torch.cuda.get_rng_state(DEVICE); old_cpu=torch.get_rng_state()
    opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); dist.barrier(); start=time.perf_counter()
    count=torch.zeros((),device=DEVICE,dtype=torch.float64); ls=count.clone(); nominal=MICRO*ACCUM*SEQ
    exposure=torch.zeros((2,len(source_names)),device=DEVICE,dtype=torch.int64)
    for i in range(ACCUM):
        ids=sample_ids(cursor+RANK*MICRO,MICRO); cursor+=WORLD*MICRO
        x,y=train.batch(ids)
        with model.no_sync() if i<ACCUM-1 else nullcontext():
            loss=loss_sum(x,y); scaler.scale(loss/nominal).backward()
        groups=torch.as_tensor(shard_source[train.rows[ids,0]],device=DEVICE)
        exposure[0].scatter_add_(0,groups,(y!=-100).sum(1))
        exposure[1].scatter_add_(0,groups,torch.full_like(groups,SEQ))
        count+=(y!=-100).sum(); ls+=loss.detach(); del x,y,loss
    stats=torch.stack([count,ls]); dist.all_reduce(stats); n=int(stats[0].item()); assert n>0
    scaler.unscale_(opt)
    for p in raw.parameters():
        if p.grad is not None: p.grad.mul_(nominal*WORLD/n)
        elif p.requires_grad: raise RuntimeError('Missing gradient')
    norm=torch.nn.utils.clip_grad_norm_(raw.parameters(),1.)
    bad=(~torch.isfinite(norm)|~torch.isfinite(stats).all()).int(); dist.all_reduce(bad,op=dist.ReduceOp.MAX)
    if bad.item():
        state['overflows']+=1; retries+=1; scaler.update(new_scale=scaler.get_scale()/2); torch.cuda.set_rng_state(old_rng,DEVICE); torch.set_rng_state(old_cpu)
        if retries>12: raise RuntimeError('Repeated nonfinite update')
        continue
    lr=lr_at(state['tokens']+n)
    for group in opt.param_groups: group['lr']=lr
    scaler.step(opt); scaler.update(); retries=0
    dist.all_reduce(exposure); exp=exposure.cpu().tolist()
    assert sum(exp[0])==n
    for idx,name in enumerate(source_names):
        for key,vals in [('source_targets',exp[0]),('source_inputs',exp[1])]:
            state[key][name]=state[key].get(name,0)+vals[idx]
    torch.cuda.synchronize(); elapsed=torch.tensor(time.perf_counter()-start,device=DEVICE,dtype=torch.float64); dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
    state.update(step=state['step']+1,tokens=state['tokens']+n,cursor=cursor,train_seconds=state['train_seconds']+elapsed.item())
    row=dict(step=state['step'],tokens=state['tokens'],loss=stats[1].item()/n,grad_norm=norm.item(),lr=lr,seconds=elapsed.item(),tokens_per_second=n/elapsed.item(),scale=scaler.get_scale(),epoch=cursor//len(train.rows)); row.update({f'targets_{k}':v for k,v in state['source_targets'].items()}); rows.append(row)
    if RANK==0 and state['step']%10==0: print(row,flush=True)
    if state['step']%EVAL_EVERY==0 or state['tokens']>=RUN_UNTIL: evaluate()
    if state['step']%SAVE_EVERY==0 or state['tokens']>=RUN_UNTIL: save()
if FINAL_TEST and state['tokens']>=TOTAL_SCHEDULE:
    evaluate({name:Windows('test',{name}) for name in source_names},final_test=True)
peak=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=DEVICE,dtype=torch.float64); dist.all_reduce(peak,op=dist.ReduceOp.MAX)
if RANK==0:
    (ROOT/'exposure.json').write_text(json.dumps({'source_targets':state['source_targets'],'source_inputs':state['source_inputs'],'completed_epochs':state['cursor']//len(train.rows)},indent=2))
    # Generation uses the portable reference recurrence; same trained weights.
    mod.recurrence=original; raw.eval(); samples=[]
    with torch.no_grad():
        for prompt in ['ଓଡ଼ିଶାର ରାଜଧାନୀ','ଧାନ ଚାଷ ପାଇଁ','The capital of Odisha is','Water is essential because','ଭାରତର ରାଜଧାନୀ','ଆଜି ପାଣିପାଗ','ମଣିଷ ଶରୀରରେ ଜଳ','ଓଡ଼ିଆ ଭାଷା','The sun rises in','Rice is grown','Plants need sunlight','A computer is']:
            ids=tok.encode(prompt,add_special_tokens=False); initial=len(ids)
            for _ in range(24):
                x=torch.tensor([ids[-SEQ:]],device=DEVICE)
                with torch.autocast('cuda',dtype=AMP): z=raw(input_ids=x,use_cache=False).logits
                nxt=int(z[0,-1].argmax()); ids.append(nxt)
                if nxt==EOS: break
            samples.append(dict(prompt=prompt,completion=tok.decode(ids[initial:],skip_special_tokens=True)))
    (ROOT/'samples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2))
    (ROOT/'result.json').write_text(json.dumps(dict(state=state,kernel=KERNEL,correctness=correctness,throughput=state['tokens']/max(state['train_seconds'],1e-9),peak_alloc_gib=peak[0].item()/2**30,peak_reserved_gib=peak[1].item()/2**30,evaluation=evaluations[-1]),indent=2))
    if EXPORT_MODEL and state['tokens']>=TOTAL_SCHEDULE:
        out=ROOT/f'model-{state["tokens"]}'; raw.save_pretrained(out,safe_serialization=True); tok.save_pretrained(out)
        for p in PATCH.glob('*.py'): shutil.copy2(p,out/p.name)
        for p in PATCH.glob('LICENSE*'): shutil.copy2(p,out/p.name)
        c=json.loads((out/'config.json').read_text()); c['auto_map']={k:v.split('--')[-1] if isinstance(v,str) else v for k,v in c.get('auto_map',{}).items()}; (out/'config.json').write_text(json.dumps(c,indent=2))
        reload_report={'passed':False}
        try:
            reloaded=AutoModelForCausalLM.from_pretrained(out,trust_remote_code=True,local_files_only=True).eval()
            with torch.no_grad():
                xx=torch.tensor([[5,6,7,8],[5,EOS,7,8]])
                a=reloaded(input_ids=xx,use_cache=False).logits; b=raw(input_ids=xx.to(DEVICE),use_cache=False).logits.cpu()
                torch.testing.assert_close(a,b,rtol=.003,atol=.003)
            reload_report={'passed':True,'max_abs_error':float((a-b).abs().max())}
        except Exception as exc:
            reload_report['error']=repr(exc)
        (ROOT/'reload.json').write_text(json.dumps(reload_report,indent=2))
        (out/'README.md').write_text(f'# OliveKLM {STAGE}\nExperimental Odia–English training, {TOTAL_SCHEDULE} predicted-token target. Context {SEQ}. Not instruction tuned. Review dataset rights before redistribution.\n')
        if UPLOAD_MODEL and reload_report['passed']:
            try:
                api.create_repo(MODEL_REPO,private=True,exist_ok=True)
                if not api.model_info(MODEL_REPO).private: raise RuntimeError('Refusing public model repository')
                api.upload_folder(folder_path=str(out),repo_id=MODEL_REPO)
            except Exception as exc: print('Model upload failed; local export retained',type(exc).__name__,flush=True)
dist.barrier(); dist.destroy_process_group()
