"""Batch 7: producing-region rainfall (RAIN) and temperature (TMP), monthly, anomalies against earlier years only. See STUDY_PLAN_WORLD.md.
  python cpe_world_data.py --fetch   # one-off history pull from NASA POWER -> data/world/world_monthly.csv
  python cpe_world_data.py           # rebuild the engine panel data/world/world_daily.parquet from that file"""
import json, os, sys, time, urllib.request
import numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); DW=os.path.join(HERE,'data','world'); CSV=os.path.join(DW,'world_monthly.csv')
REGIONS={'BRA':[(-21.5,-45.5),(-21.2,-47.8),(-23.5,-51.5)],'ARG':[(-33,-61),(-35,-62),(-32,-63)],'IND':[(27,80),(18.5,75),(22,71)],
         'AUS':[(-31.5,117),(-33,147),(-36,142)],'WAF':[(6.5,-5.5),(6.5,-1.8)],'SEA':[(15,102),(12.7,108),(2,102)],'BS':[(49,32),(45.5,40)]}
VARS={'RAIN':'PRECTOTCORR','TMP':'T2M'}
def point(lat,lon,start,end):
    u=(f'https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,PRECTOTCORR&community=AG&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON')
    for k in range(3):
        try:
            p=json.load(urllib.request.urlopen(u,timeout=90))['properties']['parameter']
            d=pd.DataFrame(p); d.index=pd.to_datetime(d.index,format='%Y%m%d'); return d.where(d>-900)
        except Exception:
            if k==2: raise
            time.sleep(5)
def fetch(start='19810101',end=None):
    end=end or (pd.Timestamp.today()-pd.Timedelta(days=1)).strftime('%Y%m%d'); cols={}
    for reg,pts in REGIONS.items():
        ds=[point(la,lo,start,end) for la,lo in pts]
        for v,src in VARS.items():
            daily=pd.concat([d[src] for d in ds],axis=1).mean(axis=1,skipna=False)
            g=daily.resample('MS'); m=g.mean(); m[g.count()<m.index.days_in_month-2]=np.nan   # complete months only
            cols[reg+v]=m
        print(reg,'done',flush=True)
    return pd.DataFrame(cols).dropna()
def anomaly(s):
    """value minus the mean of the same calendar month in earlier years (10 to 30 of them)"""
    return s-s.groupby(s.index.month).transform(lambda x:x.shift(1).rolling(30,min_periods=10).mean())
def monthly():
    d=pd.read_csv(CSV,index_col=0,parse_dates=True)
    return {c:anomaly(d[c]).dropna() for c in d.columns}
def build(price_index):
    price_index=pd.bdate_range(price_index.min(),price_index.max()); cols={}
    for k,s in monthly().items():
        a=pd.Series(s.values,index=pd.DatetimeIndex([d+pd.DateOffset(months=1)+pd.Timedelta(days=14) for d in s.index]))
        d=a.reindex(a.index.union(price_index)).ffill().reindex(price_index); d[d.index<a.index.min()]=np.nan
        cols[k+'_chg']=d; cols[k+'_mean']=d.cumsum()
    return pd.DataFrame(cols)
if __name__=='__main__':
    os.makedirs(DW,exist_ok=True)
    if '--fetch' in sys.argv: fetch().round(5).to_csv(CSV)
    px=pd.read_parquet(os.path.join(HERE,'..','multiasset_prices_live_history.parquet'))
    X=build(px.index); X.to_parquet(os.path.join(DW,'world_daily.parquet')); print(X.shape, 'months to', pd.read_csv(CSV).iloc[-1,0])
