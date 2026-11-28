"""Fee effect by trade size, and the same exit applied to the market (SPY) in EVERY week, not only Rule B weeks."""
F=open('research_stocks/take_profit.py').read(); exec(F.split('rows=[]\nfor target,limit')[0])
for target,limit in ((0.02,126),(0.05,252)):
    print(f'\n# target {target:.0%} net, limit {limit} days')
    for size in (100,500,1000):
        R=run(target,limit,size)
        for per,z in (('2008-16',R[R.exit<'2017-01-01']),('2017on',R[R.signal>='2017-01-01'])):
            q=summ(z,size); print(f"RB size {size} {per}: trades {q['trades']} win {q['win']:.1%} per trade {q['per_trade']:+.2f} total {q['total']:+.0f} | any stock win {q['any_win']:.1%} {q['any_per']:+.2f} | SPY same weeks win {q['spy_win']:.1%} {q['spy_per']:+.2f}")
    for size in (100,1000):
        fee=2*1.0/(size/FX)+0.0005; rows=[]
        for w in np.where(W>=pd.Timestamp('2008-01-01'))[0]:
            e=iw[w]+1
            if e+limit>=n: break
            r,d,h=trade(s,e,target,limit,fee); rows.append((W[w],spy.index[e+d],r,d))
        Z=pd.DataFrame(rows,columns=['signal','exit','net','days'])
        for per,z in (('2008-16',Z[Z.exit<'2017-01-01']),('2017on',Z[Z.signal>='2017-01-01'])):
            print(f"SPY EVERY WEEK size {size} {per}: trades {len(z)} win {(z.net>0).mean():.1%} per trade {size*z.net.mean():+.2f} worst {size*z.net.min():+.0f} median days {z.days.median():.0f}")
        if size==1000:
            z=Z[Z.signal>='2008-01-01']; print(z.groupby(z.signal.dt.year).agg(win=('net',lambda v:round((v>0).mean(),2)),per=('net',lambda v:round(1000*v.mean(),1))).T.to_string())
