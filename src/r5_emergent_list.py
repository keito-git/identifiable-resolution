import sys, json, numpy as np
sys.path.insert(0, "."); import r5_blocks as r
def go(name):
    if name=="dreem": seqs,cats=r.dreem_V(); tr=True
    elif name.endswith("_turnbound"): seqs,cats=r.turn_seqs(name.replace("_turnbound","")); tr="turns"
    else:
        kind,nc=name.split("_")[1],int(name.split("_")[2]); seqs,cats=r.iemocap_V(kind,nc); tr=True
    K=len(cats); B=r.Blocks(K); a,b,sid=r.build(seqs,tr); st=B.stats(a,b,sid)
    rng=np.random.default_rng(11); acc=np.zeros((len(seqs),len(B.gi))); cnt=np.zeros(len(seqs))
    for _ in range(100 if K<9 else 40):
        a0,b0,s0=r.build(seqs,tr,rng); m_,c_=B.ab_per_seq(a0,b0,s0,len(seqs)); acc+=m_*(c_>0)[:,None]; cnt+=(c_>0)
    ids=np.unique(sid); st["abperm"]=acc[ids]/np.maximum(cnt[ids],1)[:,None]*st["n"][:,None]
    agg=B.summarize(st); base="base_perm"; sg=r.Blocks.signs(agg,base)
    lo,hi,bs,sgn,mu,nu=r.orig_tables(B,agg,sg,base)
    name_=lambda s:"+".join(c for i,c in enumerate(cats) if (s>>i)&1)
    out=[]
    for k in range(len(B.gi)):
        if not r.is_agg_transition(B,k) or sg[k]==0: continue
        G,H=B.S[B.gi[k]],B.S[B.hj[k]]
        ii=r.implied(G,H,sg[k],lo,hi,bs,sgn,mu,nu,agg[base][k],"interval")
        if ii is False:
            cons=[(i,j) for i in range(K) for j in range(K) if (G>>i)&1 and (H>>j)&1]
            ng=sum(sgn[i,j]!=0 for i,j in cons); same=sum(sgn[i,j]==sg[k] for i,j in cons); opp=sum(sgn[i,j]==-sg[k] for i,j in cons)
            out.append(dict(k=int(k), G=name_(G),H=name_(H),sign=int(sg[k]),size=len(cons),n_guar=int(ng),same=int(same),opp=int(opp),
                            margin=float((agg["lo"][k]-agg[base][k]) if sg[k]>0 else (agg[base][k]-agg["hi"][k])),
                            lo=float(agg["lo"][k]),hi=float(agg["hi"][k]),base=float(agg[base][k])))
    rb=np.random.default_rng(20261226); nS=len(st["n"]); keep=np.zeros(len(out))
    for _ in range(200):
        w=rb.multinomial(nS,np.ones(nS)/nS).astype(float); sb=r.Blocks.signs(B.summarize(st,w),base)
        keep+=np.array([sb[e["k"]]==e["sign"] for e in out],float)
    for e,kp in zip(out,keep): e["boot_share"]=float(kp/200)
    print("   stable(>=0.975):",int((keep/200>=0.975).sum()),"of",len(out),"; none-type stable:",sum(e["boot_share"]>=0.975 for e in out if e["n_guar"]==0))
    none=[e for e in out if e["n_guar"]==0]; opp=[e for e in out if e["opp"]>0]
    print(f"== {name}: emergent {len(out)}, with no guaranteed constituent {len(none)}, with an opposite-sign constituent {len(opp)}")
    print("   sign counts", {s: sum(e['sign']==s for e in out) for s in (1,-1)})
    for e in sorted(none, key=lambda e:-e["margin"])[:6]: print("   none:",e)
    for e in sorted(opp, key=lambda e:-e["margin"])[:3]: print("   opp:",e)
    json.dump(out, open(f"../results/r5_emergent_{name}.json","w"), indent=1)
for nm in sys.argv[1:]: go(nm)
