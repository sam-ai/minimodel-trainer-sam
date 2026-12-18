"""Experimental FP32 DeltaNet-2 kernels; first-order gradients only."""
import torch
import triton
import triton.language as tl

@triton.jit
def forward_kernel(Q,K,D,E,U,S,O,F,HIST,T:tl.constexpr,N:tl.constexpr,M:tl.constexpr,C:tl.constexpr,SAVE:tl.constexpr):
    h=tl.program_id(0); c=tl.program_id(1)*C+tl.arange(0,C); r=tl.arange(0,N)
    ix=h*N*M+r[:,None]*M+c[None,:]
    s=tl.load(S+ix,c[None,:]<M,0)
    for t in range(T):
        a=(h*T+t)*N+r; z=(h*T+t)*M+c
        if SAVE: tl.store(HIST+((h*T+t)*N+r[:,None])*M+c[None,:],s,c[None,:]<M)
        p=s*tl.load(D+a)[:,None]
        e=tl.load(E+a); k=tl.load(K+a); q=tl.load(Q+a)
        u=tl.load(U+z,c<M,0)
        v=u-tl.sum(e[:,None]*p,0)
        s=p+k[:,None]*v[None,:]
        o=tl.sum(q[:,None]*s,0)
        tl.store(O+z,o,c<M)
    tl.store(F+ix,s,c[None,:]<M)

@triton.jit
def backward_kernel(Q,K,D,E,U,HIST,DO,DF,DQ,DK,DD,DE,DU,DS,T:tl.constexpr,N:tl.constexpr,M:tl.constexpr,C:tl.constexpr,P:tl.constexpr):
    h=tl.program_id(0); tile=tl.program_id(1); c=tile*C+tl.arange(0,C); r=tl.arange(0,N)
    ix=h*N*M+r[:,None]*M+c[None,:]
    adj=tl.load(DF+ix,c[None,:]<M,0)
    for it in range(T):
        t=T-1-it; a=(h*T+t)*N+r; z=(h*T+t)*M+c
        prev=tl.load(HIST+((h*T+t)*N+r[:,None])*M+c[None,:],c[None,:]<M,0)
        d=tl.load(D+a); e=tl.load(E+a); k=tl.load(K+a); q=tl.load(Q+a)
        u=tl.load(U+z,c<M,0); dy=tl.load(DO+z,c<M,0)
        p=prev*d[:,None]; v=u-tl.sum(e[:,None]*p,0); s=p+k[:,None]*v[None,:]
        j=adj+q[:,None]*dy[None,:]
        dv=tl.sum(j*k[:,None],0)
        dp=j-e[:,None]*dv[None,:]
        # Each value-column tile contributes partial gradients for key-axis inputs.
        offset=((h*P+tile)*T+t)*N+r
        tl.store(DQ+offset,tl.sum(s*dy[None,:],1))
        tl.store(DK+offset,tl.sum(j*v[None,:],1))
        tl.store(DD+offset,tl.sum(dp*prev,1))
        tl.store(DE+offset,-tl.sum(p*dv[None,:],1))
        tl.store(DU+z,dv,c<M)
        adj=dp*d[:,None]
    tl.store(DS+ix,adj,c[None,:]<M)

class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,d,e,u,s,tile):
        assert all(x.is_cuda and x.dtype==torch.float32 and x.is_contiguous() for x in (q,k,d,e,u,s))
        A,T,N=q.shape; M=u.shape[-1]
        assert N==128 and k.shape==d.shape==e.shape==q.shape and s.shape==(A,N,M)
        o=torch.empty_like(u); f=torch.empty_like(s)
        grid=(A,triton.cdiv(M,tile))
        forward_kernel[grid](q,k,d,e,u,s,o,f,s,T,N,M,tile,False,num_warps=4)
        ctx.save_for_backward(q,k,d,e,u,s); ctx.tile=tile
        return o,f
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,do,df):
        q,k,d,e,u,s=ctx.saved_tensors; A,T,N=q.shape; M=u.shape[-1]; C=ctx.tile; P=triton.cdiv(M,C)
        do=torch.zeros_like(u) if do is None else do.contiguous(); df=torch.zeros_like(s) if df is None else df.contiguous()
        hist=torch.empty((A,T,N,M),device=q.device,dtype=q.dtype)
        o=torch.empty_like(u); f=torch.empty_like(s)
        grid=(A,P)
        forward_kernel[grid](q,k,d,e,u,s,o,f,hist,T,N,M,C,True,num_warps=4)
        partial=[torch.empty((A,P,T,N),device=q.device,dtype=q.dtype) for _ in range(4)]
        du=torch.empty_like(u); ds=torch.empty_like(s)
        backward_kernel[grid](q,k,d,e,u,hist,do,df,*partial,du,ds,T,N,M,C,P,num_warps=4)
        return (*[x.sum(1) for x in partial],du,ds,None)

def fused_recurrence(q,k,v,g,b,w,starts,state,tile=16):
    B,T,H,N=k.shape; M=v.shape[-1]
    assert all(x.dtype==torch.float32 for x in (q,k,v,g,b,w)), 'Expected FP32 recurrence inputs'
    def layout(x): return x.transpose(1,2).contiguous().reshape(B*H,T,-1)
    with torch.autocast(q.device.type,enabled=False):
        d=(~starts).float()[:,:,None,None]*g.exp()
        s=q.new_zeros(B,H,N,M) if state is None else state
        o,f=Fused.apply(layout(q*N**-0.5),layout(k),layout(d),layout(b*k),layout(w*v),s.contiguous().reshape(B*H,N,M),tile)
    return o.reshape(B,H,T,M).transpose(1,2),f.reshape(B,H,N,M)

class Manual(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,d,e,u,s):
        ctx.save_for_backward(q,k,d,e,u,s)
        outputs=[]
        for t in range(q.shape[1]):
            p=s*d[:,t,:,None]; v=u[:,t]-torch.bmm(e[:,t,None,:],p).squeeze(1)
            s=p+k[:,t,:,None]*v[:,None,:]
            outputs.append(torch.bmm(q[:,t,None,:],s).squeeze(1))
        return torch.stack(outputs,1),s
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,do,df):
        q,k,d,e,u,s=ctx.saved_tensors
        with torch.autocast(q.device.type,enabled=False):
            states=[s]; T=q.shape[1]
            for t in range(T):
                p=s*d[:,t,:,None]; v=u[:,t]-torch.bmm(e[:,t,None,:],p).squeeze(1)
                s=p+k[:,t,:,None]*v[:,None,:]; states.append(s)
            adj=torch.zeros_like(s) if df is None else df
            do=torch.zeros_like(u) if do is None else do
            grads=[torch.empty_like(x) for x in (q,k,d,e,u)]
            for t in reversed(range(T)):
                prev=states[t]; p=prev*d[:,t,:,None]; v=u[:,t]-torch.bmm(e[:,t,None,:],p).squeeze(1)
                dy=do[:,t]; j=adj+q[:,t,:,None]*dy[:,None,:]
                dv=(j*k[:,t,:,None]).sum(1); dp=j-e[:,t,:,None]*dv[:,None,:]
                grads[0][:,t]=(states[t+1]*dy[:,None,:]).sum(-1)
                grads[1][:,t]=(j*v[:,None,:]).sum(-1)
                grads[2][:,t]=(dp*prev).sum(-1)
                grads[3][:,t]=-(p*dv[:,None,:]).sum(-1)
                grads[4][:,t]=dv; adj=dp*d[:,t,:,None]
            return (*grads,adj)

def manual_recurrence(q,k,v,g,b,w,starts,state):
    B,T,H,N=k.shape; M=v.shape[-1]
    def layout(x): return x.transpose(1,2).contiguous().reshape(B*H,T,-1)
    with torch.autocast(q.device.type,enabled=False):
        d=(~starts).float()[:,:,None,None]*g.exp()
        s=q.new_zeros(B,H,N,M) if state is None else state
        o,f=Manual.apply(layout(q*N**-0.5),layout(k),layout(d),layout(b*k),layout(w*v),s.contiguous().reshape(B*H,N,M))
    return o.reshape(B,H,T,M).transpose(1,2),f.reshape(B,H,N,M)
