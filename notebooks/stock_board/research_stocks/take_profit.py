"""Rule B picks with a football-style exit: sell at the first daily close where the net profit after fees reaches the
target; otherwise sell at the time limit. Win = money back is more than money put in, after fees.
Fees (assumption): US$1 per order, two orders, plus 0.05% price slippage. Only picks whose full time limit has
passed in the data are counted, so early winners are not counted before slow losers."""
import sys, itertools, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, rule_b as B, sb_core as C
P=C.load_panel(); SP=pd.read_parquet('/private/tmp/stocks/stock_prices.parquet'); U=pd.read_csv('rule_b_universe.csv',parse_dates=['added'])
spy=P['SPY'].dropna().loc['2000-01-01':]; spy=spy.loc[:SP.dropna(how='all').index[-1]]
X=SP.reindex(spy.index).ffill(limit=5); X=X[[t for t in X.columns if t in set(U.ticker) and X[t].notna().sum()>=750]]
M=B.compute(spy,X,positions=np.arange(4,len(spy),5)); W=M['dates']; T=list(X.columns); iw=M['iw']
added=U.set_index('ticker').added
el=np.array([[pd.isna(added[t]) or d>=added[t] for t in T] for d in W])&np.isfinite(X.values[iw])
mask,score=B.qualify(M,el); px=X.values; s=spy.values; n=len(spy)
FX=1.29
def trade(series,e,target,limit,fee):
    path=series[e+1:e+limit+1]/series[e]-1-fee
    path=pd.Series(path).ffill().values
    hit=np.where(path>=target)[0]
    d=hit[0] if len(hit) else limit-1
    return path[d],d+1,bool(len(hit))
def run(target,limit,size_sgd):
    fee=2*1.0/(size_sgd/FX)+0.0005
    busy=np.zeros(len(T),int)-1; rows=[]
    for w in np.where(W>=pd.Timestamp('2008-01-01'))[0]:
        e=iw[w]+1
        if e+limit>=n: break
        for j in B.ordered(mask[w],score[w]):
            if busy[j]<=e and np.isfinite(px[e,j]):
                r,days,hit=trade(px[:,j],e,target,limit,fee)
                if not np.isfinite(r): continue
                busy[j]=e+days
                # same exit for every other eligible stock that week, and for the market
                others=[trade(px[:,o],e,target,limit,fee)[0] for o in np.where(el[w])[0] if np.isfinite(px[e,o])]
                others=np.array([v for v in others if np.isfinite(v)])
                m=trade(s,e,target,limit,fee)[0]
                rows.append((W[w],spy.index[e],spy.index[e+days],T[j],r,days,hit,(others>0).mean(),others.mean(),float(m>0),m))
                break
    R=pd.DataFrame(rows,columns=['signal','entry','exit','stock','net','days','hit_target','any_win','any_net','spy_win','spy_net']); R['size']=size_sgd
    return R
def summ(z,size):
    w=z[z.net>0].net; l=z[z.net<=0].net
    return dict(trades=len(z),win=(z.net>0).mean(),avg_win=size*w.mean() if len(w) else 0,avg_loss=size*l.mean() if len(l) else 0,
                per_trade=size*z.net.mean(),total=size*z.net.sum(),worst=size*z.net.min(),days=z.days.median(),
                any_win=z.any_win.mean(),any_per=size*z.any_net.mean(),spy_win=z.spy_win.mean(),spy_per=size*z.spy_net.mean())
rows=[]
for target,limit in itertools.product((0.0001,0.01,0.02,0.03,0.05,0.10),(63,126,252)):
    R=run(target,limit,1000)
    for per,z in (('2008-16',R[R.exit<'2017-01-01']),('2017on',R[R.signal>='2017-01-01'])):
        rows.append(dict(target=target,limit=limit,period=per,**summ(z,1000)))
    print('done',target,limit,flush=True)
G=pd.DataFrame(rows); G.to_csv('research_stocks/take_profit_grid.csv',index=False)
pd.set_option('display.width',250)
for per in ('2008-16','2017on'):
    print('\n##',per,'(S$1,000 per trade)'); print(G[G.period==per].drop(columns='period').round(3).to_string(index=False))
d=G[(G.period=='2008-16')&(G.per_trade>0)].sort_values(['win','per_trade'],ascending=False)
b=d.iloc[0]; print('\n## chosen on 2008-16: highest win rate with positive profit: target',b.target,'limit',b.limit)
for size in (100,500,1000):
    R=run(b.target,int(b.limit),size)
    for per,z in (('2008-16',R[R.exit<'2017-01-01']),('2017on',R[R.signal>='2017-01-01'])):
        q=summ(z,size); print('@@size',size,per,{k:round(float(v),3) for k,v in q.items()})
    if size==1000: R.to_csv('research_stocks/take_profit_chosen.csv',index=False); print(R[R.signal>='2017-01-01'].groupby(R.signal.dt.year).agg(trades=('net','size'),wins=('net',lambda v:(v>0).sum()),profit=('net',lambda v:round(1000*v.sum())),any_win=('any_win','mean')).to_string())
