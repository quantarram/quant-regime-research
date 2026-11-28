"""Past test of the live board when EVERY passing stock without an open trade is bought (S$1,000 each, live exit rule)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import numpy as np, pandas as pd, stock_screen as B, build_small_wins as R, sb_core as C
P=C.load_panel(); SP=pd.read_parquet('/private/tmp/stocks/stock_prices.parquet'); U=pd.read_csv('universe.csv',parse_dates=['added'])
spy=P['SPY'].dropna().loc['2000-01-01':]; spy=spy.loc[:SP.dropna(how='all').index[-1]]
X=SP.reindex(spy.index).ffill(limit=5); X=X[[t for t in X.columns if t in set(U.ticker) and X[t].notna().sum()>=750]]
M=B.compute(spy,X,positions=np.arange(4,len(spy),5)); W=M['dates']; T=list(X.columns); iw=M['iw']; added=U.set_index('ticker').added
el=np.array([[pd.isna(added[t]) or d>=added[t] for t in T] for d in W])&np.isfinite(X.values[iw])
mask,score=B.qualify(M,el); px=X.values; n=len(spy); rows=[]; busy=np.zeros(len(T),int)-1
for w in np.where(W>=pd.Timestamp('2008-01-01'))[0]:
    e=iw[w]+1
    if e+R.LIMIT>=n: break
    for j in B.ordered(mask[w],score[w]):
        if busy[j]>e or not np.isfinite(px[e,j]): continue
        closes=pd.Series(px[e:e+R.LIMIT+1,j]).ffill().values
        d,net,why=R.exit_scan(closes,1000/1.29); busy[j]=e+d
        rows.append((W[w],spy.index[e],spy.index[e+d],T[j],net,d,why))
Z=pd.DataFrame(rows,columns=['signal','entry','exit','stock','net','days','why']); Z.to_csv('research_stocks/all_qualifiers_trades.csv',index=False)
def peak(z): return int(pd.concat([pd.Series(1,index=z.entry),pd.Series(-1,index=z.exit)]).groupby(level=0).sum().sort_index().cumsum().max())
for lab,z in (('2008-16',Z[Z.exit<'2017-01-01']),('2017on',Z[Z.signal>='2017-01-01'])):
    l=z[z.net<=0].net
    print(f'@@ {lab}: trades {len(z)} stocks {z.stock.nunique()} win {(z.net>0).mean():.1%} per trade {1000*z.net.mean():+.1f} total {1000*z.net.sum():+.0f} avg loss {1000*l.mean():+.0f} peak open {peak(z)} median days {z.days.median():.0f}')
print(Z.groupby(Z.signal.dt.year).agg(trades=('net','size'),win=('net',lambda v:round((v>0).mean(),2)),per=('net',lambda v:round(1000*v.mean(),1))).to_string())
