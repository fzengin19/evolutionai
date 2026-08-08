"""Can the predictor learn the LADDER label? N=50 features -> N=125/N=400 outcome.
2046 pairs in scale_1 -- 4x the paired-A/B set I analysed before."""
import json, math, collections
import numpy as np, xgboost as xgb
R='experiments/growth_surrogate/2026-07-06-probe-discrimination/results/'
def sp(a,b):
    ra=np.argsort(np.argsort(a)).astype(float); rb=np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra,rb)[0,1])
P=dict(max_depth=4,eta=0.05,subsample=0.8,colsample_bytree=0.8,reg_lambda=1.0,
       objective='reg:squarederror',seed=0,nthread=4)

def featurise(row):
    f={}
    def flat(d,pre=''):
        for k,v in d.items():
            if isinstance(v,dict): flat(v,pre+k+'.')
            elif isinstance(v,bool): f[pre+k]=float(v)
            elif isinstance(v,(int,float)) and math.isfinite(v): f[pre+k]=float(v)
    flat(row['features'])
    g=row['candidate_genome']; gm=row['generator_metadata']
    f['depth']=float(g['depth']); f['tpc']=float(g['trainable_param_count'])
    f['lego_param_frac']=float(g['lego_param_frac']); f['n_ports']=float(len(g['hyper_ports']))
    f['port_mean']=float(np.mean(g['hyper_ports'])); f['port_max']=float(max(g['hyper_ports']))
    for k in ('softmax','gdn','mamba2','sliding','identity'):
        f['n_'+k]=float(sum(1 for a in gm['attention_sequence'] if a==k))
    f['ffn_mult_mean']=float(np.mean(gm['ffn_hidden_mult_sequence']))
    return f
GENN=('depth','tpc','lego_param_frac','n_ports','port_mean','port_max','n_softmax','n_gdn',
      'n_mamba2','n_sliding','n_identity','ffn_mult_mean')

for src,path,tgt_h in (('scale_1',R+'scale_1/dataset.jsonl',125),
                       ('scale_1',R+'scale_1/dataset.jsonl',400),
                       ('scale_5',R+'scale_5/dataset.jsonl',125)):
    rows=[json.loads(l) for l in open(path) if l.strip()]
    by=collections.defaultdict(dict)
    for r in rows:
        if r.get('probe',{}).get('probe_status')=='completed': by[r['candidate_id']][r['N']]=r
    pairs=[(c,d[50],d[tgt_h]) for c,d in by.items() if 50 in d and tgt_h in d]
    if len(pairs)<60: continue
    names=sorted(featurise(pairs[0][1]))
    X=np.array([[featurise(a).get(k,np.nan) for k in names] for _,a,_ in pairs])
    y=np.array([b['features']['loss_drop_vs_base_last'] for _,_,b in pairs])
    # split by candidate hash so the same architecture never straddles
    h=np.array([int(c.split('_')[-1][:8],16)%10 for c,_,_ in pairs])
    tr=h<7; ca=h>=7
    X=np.where(np.isfinite(X),X,np.nan); X=np.where(np.isfinite(X),X,np.nanmedian(X[tr],axis=0))
    keep=[i for i in range(X.shape[1]) if np.std(X[tr,i])>0]
    X=X[:,keep]; nm=[names[i] for i in keep]
    PR=[i for i,n in enumerate(nm) if n not in GENN]; TPC=nm.index('tpc')
    print(f'\n=== {src}: N50 -> N{tgt_h} | {len(pairs)} pairs (train {tr.sum()} / test {ca.sum()}) ===')
    for tag,cols in (('xgb ALL',list(range(len(nm)))),('xgb PROBE only',PR)):
        b=xgb.train(P,xgb.DMatrix(X[tr][:,cols],label=y[tr]),num_boost_round=400)
        p=b.predict(xgb.DMatrix(X[ca][:,cols])); t=y[ca]
        r2=1-((t-p)**2).sum()/((t-t.mean())**2).sum()
        print(f'  {tag:16s} R2 {r2:+.3f}  Spearman {sp(p,t):+.3f}')
    print(f'  {"trivial: params":16s} {"":13s} Spearman {sp(X[ca][:,TPC],y[ca]):+.3f}')
    print(f'  {"trivial: N50 drop":16s} {"":13s} Spearman {sp(X[ca][:,nm.index("loss_drop_vs_base_last")],y[ca]):+.3f}')
    # size-controlled: z-score target within param quintile
    q=np.quantile(X[:,TPC],[0,.2,.4,.6,.8,1.]); bk=np.clip(np.digitize(X[:,TPC],q[1:-1]),0,4)
    yz=np.zeros_like(y)
    for k in range(5):
        s=bk==k
        if s.sum()>1: yz[s]=(y[s]-y[s].mean())/y[s].std(ddof=1)
    b=xgb.train(P,xgb.DMatrix(X[tr][:,PR],label=yz[tr]),num_boost_round=400)
    obs=sp(b.predict(xgb.DMatrix(X[ca][:,PR])),yz[ca])
    rng=np.random.default_rng(0); null=[]
    for _ in range(60):
        yp=yz.copy(); yp[tr]=rng.permutation(yp[tr])
        bb=xgb.train(P,xgb.DMatrix(X[tr][:,PR],label=yp[tr]),num_boost_round=400)
        null.append(sp(bb.predict(xgb.DMatrix(X[ca][:,PR])),yz[ca]))
    null=np.array(null)
    print(f'  SIZE-CONTROLLED probe   Spearman {obs:+.3f}  null {null.mean():+.3f}+-{null.std():.3f}  p={(np.abs(null)>=abs(obs)).mean():.3f}')
