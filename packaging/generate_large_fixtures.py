"""Create explicitly synthetic stress fixtures; never present them as real business data."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def generate(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    cases=[]
    n=100000;i=np.arange(n)
    business=pd.DataFrame({'sales':((i%500)+10)*1.25,'cost':((i%500)+10)*.75,
        'region':['R'+str(v) for v in i%8],'product':['P'+str(v) for v in i%6],
        'customer':['C'+str(v) for v in i%5000],
        'date':pd.date_range('2022-01-01',periods=n,freq='h').astype(str)})
    business.loc[::997,'sales']=np.nan;business.loc[::2000,'cost']=np.nan
    path=directory/'business.csv'
    if not path.exists():business.to_csv(path,index=False)
    cases.append({'file':path.name,'rows':n,'columns':len(business.columns),'kind':'synthetic transactions; not market evidence'})
    path=directory/'million.csv';n=1000000
    if not path.exists():
        for start in range(0,n,100000):
            i=np.arange(start,min(start+100000,n))
            f=pd.DataFrame({'sentinel':np.where(i==n-1,200,0),'amount':(i%100)+.25,
                **{f'x{k}':np.sin(i/(17+k)+k).round(4) for k in range(6)},
                'label':i%2,'group':['G'+str(v) for v in i%4],
                'code':['record_'+str(v) for v in i],'flag':i%3==0})
            f.to_csv(path,index=False,mode='w' if start==0 else 'a',header=start==0)
    cases.append({'file':path.name,'rows':n,'columns':12,'kind':'synthetic tall mixed table; sentinel 200 at active row 1,000,000'})
    path=directory/'wide.csv';n=5000
    if not path.exists():
        values=np.random.default_rng(42).normal(size=(n,500)).round(4)
        f=pd.DataFrame(values,columns=[f'feature_{j}' for j in range(500)]);f['label']=np.arange(n)%2
        f.to_csv(path,index=False)
    cases.append({'file':path.name,'rows':n,'columns':501,'kind':'synthetic wide numeric table'})
    for item in cases:
        path=directory/item['file'];item['bytes']=path.stat().st_size
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
        item['sha256']=h.hexdigest()
    (directory/'synthetic-provenance.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    print(json.dumps(cases),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    generate(parser.parse_args().directory)
