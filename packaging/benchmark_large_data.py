"""Bounded, reproducible large-data checks against real ML Studio functions.

Windows process working-set/private memory are sampled, not inferred from CSV size.
Each case runs in a separate process with a time and memory watchdog. Datasets stay
under ignored build/; compact reports contain no fabricated timing or model scores.
"""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import warnings
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class Counters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in ['PeakWorkingSetSize','WorkingSetSize',
        'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
        'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]


def memory(pid=None):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x410, False, pid) if pid else kernel.GetCurrentProcess()
    if not handle:
        return {}
    try:
        value = Counters(); value.cb = ctypes.sizeof(value)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(value), value.cb):
            return {}
        return {'working_set': value.WorkingSetSize, 'private_bytes': value.PrivateUsage,
                'process_peak_working_set': value.PeakWorkingSetSize}
    finally:
        if pid: kernel.CloseHandle(handle)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''): h.update(part)
    return h.hexdigest()


class Reporter:
    def __init__(self, path, case):
        self.path, self.case, self.steps = Path(path), case, []
        self.save('running')

    def save(self, status, error=None):
        report = {'case':self.case, 'pid':os.getpid(), 'status':status,
                  'steps':self.steps, 'memory_scope':'Main worker process; Qt renderer children excluded.'}
        if error:report['error'] = error
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        for attempt in range(20):
            try:tmp.replace(self.path);break
            except PermissionError:
                if attempt==19:raise
                time.sleep(.025)  # Windows can briefly hold the reader's destination open.

    def step(self, name, work):
        samples = [memory()]; stop = threading.Event()
        def sample():
            while not stop.wait(.05): samples.append(memory())
        thread = threading.Thread(target=sample, daemon=True); thread.start()
        started, cpu = time.perf_counter(), time.process_time()
        status, error, details = 'passed', None, None
        caught=[]
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                details = work()
            return details
        except Exception as exc:
            status, error = 'failed', f'{type(exc).__name__}: {exc}'
            raise
        finally:
            stop.set(); thread.join(); samples.append(memory())
            item = {'name':name,'status':status,'seconds':round(time.perf_counter()-started,4),
                    'cpu_seconds':round(time.process_time()-cpu,4),
                    'peak_working_set_mb':round(max(s.get('working_set',0) for s in samples)/2**20,2),
                    'peak_private_mb':round(max(s.get('private_bytes',0) for s in samples)/2**20,2)}
            if error:item['error'] = error
            if caught:item['warnings']=[{'category':w.category.__name__,'message':str(w.message)} for w in caught]
            if isinstance(details,dict):item['details'] = details
            self.steps.append(item); self.save('running')


def worker(case, data, result):
    r = Reporter(result, case)
    try:
        import numpy as np
        import pandas as pd
        from mlstudio.data import load_csv, DatasetVersions, Transformation
        from mlstudio.analyzer import analyze, profile
        from mlstudio.preprocessing import preview_change, inspect_finding
        from mlstudio.training import train, predict
        from mlstudio.dataset_visuals import build_chart
        from mlstudio.business import analyze_business
        source = data / ('covertype.csv' if case.startswith('covertype') or case=='guards' else 'wide.csv' if case=='wide-training' else case+'.csv')
        before = digest(source)
        holder = {}
        def read():
            holder['frame'] = load_csv(str(source))
            f = holder['frame']
            return {'rows':len(f),'columns':len(f.columns),'csv_mb':round(source.stat().st_size/1e6,2),
                    'frame_mb':round(f.memory_usage(deep=True).sum()/2**20,2)}
        r.step('CSV import', read); f = holder['frame']
        if case in {'covertype-full','million','wide'}:
            r.step('Full quality analysis',lambda: {'findings':len(analyze(f))})
            p = r.step('Full column profile',lambda: profile(f))
            # Keep only a bounded result instead of writing full profiles to the report.
            r.steps[-1]['details'] = {'rows':p['rows'],'columns':p['columns'],'missing_cells':sum(v['missing'] for v in p['fields'])}
            versions = r.step('Create versioned dataset',lambda: DatasetVersions(f))
            def preview():
                frame = versions.current
                assert frame.iloc[-1].equals(f.iloc[-1]) and len(frame)==len(f)
                return {'first_page_rows':len(frame.head(100)),'last_page_rows':len(frame.tail(100)),
                        'all_columns':len(frame.columns)}
            r.step('Full-width first/last table pages',preview)
            if case=='covertype-full':
                change = Transformation('Filter rows',['Cover_Type'],'2')
                expected = int((f.Cover_Type==2).sum())
                r.step('Cleaning preview',lambda: preview_change(f,'Filter rows','Cover_Type','2')['summary'])
                def history():
                    versions.apply(change); assert len(versions.current)==expected
                    versions.undo(); assert len(versions.current)==581012
                    versions.redo(); assert len(versions.current)==expected
                    return {'retained_rows':expected,'undo_redo':True}
                r.step('Apply / Undo / Redo',history)
            elif case=='million':
                issue = next(i for i in analyze(f) if i.title=='Potential outliers' and i.columns==['sentinel'])
                def evidence():
                    detail = inspect_finding(f,issue)
                    assert detail['affected_count']==1 and detail['preview']['positions']==[1000000]
                    return {'matching_rows':1,'active_row':1000000,'value':200}
                r.step('Late outlier evidence',evidence)
        elif case=='covertype-charts':
            f = f.sample(n=250000,random_state=42).reset_index(drop=True)
            configurations = [{'kind':'histogram','columns':['Elevation']},
                {'kind':'scatter','columns':['Elevation','Slope']},
                {'kind':'box','columns':['Elevation']},
                {'kind':'bar','columns':[],'group':'Cover_Type','statistic':'count'},
                {'kind':'correlation','columns':list(f.columns[:10]),'correlation':'pearson'},
                {'kind':'correlation','columns':list(f.columns[:10]),'correlation':'spearman'}]
            for cfg in configurations:
                def chart(cfg=cfg):
                    report,figure = build_chart(f,cfg)
                    import io
                    buffer=io.BytesIO(); figure.savefig(buffer,format='svg');figure.clear()
                    assert report['rows']==250000 and len(buffer.getvalue())>1000
                    rows=report['table']['data']
                    if cfg['kind']=='histogram':assert sum(row[2] for row in rows)==250000
                    if cfg['kind']=='box':
                        assert rows[0][1]==250000 and rows[0][3]==float(np.median(f.Elevation))
                    if cfg['kind']=='bar':
                        from collections import Counter
                        assert {int(row[0]):int(row[1]) for row in rows}==dict(Counter(f.Cover_Type))
                    if cfg['kind']=='correlation':
                        if cfg['correlation']=='pearson':expected=float(np.corrcoef(f.iloc[:,0],f.iloc[:,1])[0,1])
                        else:
                            from scipy.stats import spearmanr
                            expected=float(spearmanr(f.iloc[:,0],f.iloc[:,1]).statistic)
                        assert abs(rows[0][2]-expected)<1e-12
                        assert report['support']['data'][0][2]==250000
                    if cfg['kind']=='scatter':
                        points=report['interactive']['points'];assert len(points)<=5000
                        for point in [*points[:3],*points[-3:]]:
                            assert point[1:]==[float(f.iloc[point[0]][c]) for c in cfg['columns']]
                    return {'active_rows':250000,'svg_bytes':len(buffer.getvalue()),
                            'flagged_rows':report['outliers']['count'],'numeric_evidence_asserted':True}
                r.step('Chart '+cfg['kind']+' '+cfg.get('correlation',''),chart)
        elif case=='covertype-training':
            from sklearn.model_selection import train_test_split
            f,_=train_test_split(f,train_size=20000,random_state=42,stratify=f.Cover_Type)
            f=f.reset_index(drop=True)
            for algorithm,params in [('Decision Tree',{'max_depth':12}),('Random Forest',{'n_estimators':50,'max_depth':16}),('Logistic Regression',{})]:
                def fit(algorithm=algorithm,params=params):
                    fitted=train(f,'Cover_Type',algorithm,parameters=params)
                    assert fitted.metadata['training_rows']==15000 and fitted.metadata['test_rows']==5000
                    assert len(predict(fitted,f.drop(columns='Cover_Type').head(100)))==100
                    return {'input_rows':20000,'training_rows':15000,'heldout_rows':5000,
                            'algorithm':algorithm,'accuracy':fitted.metrics['Accuracy'],
                            'scope':'Stratified random sample from full Covertype; runtime/correctness check, not a final benchmark or spatial validation.'}
                r.step('Train + held-out test + predict: '+algorithm,fit)
        elif case=='business':
            cfg={'measure':'sales','aggregate':'sum','dimension':'region','pivot':'product',
                 'date':'date','customer':'customer','cost':'cost','scenario_percent':10}
            def business():
                report=analyze_business(f,cfg)
                expected=float(f.sales.sum())
                assert abs(report['metric']['value']-expected)<1e-6
                assert report['filtered_rows']==100000
                assert len(report['detail']['data'])==200
                assert abs(report['scenario']['value']-expected*1.1)<1e-6
                paired=np.isfinite(f.sales.to_numpy())&np.isfinite(f.cost.to_numpy())
                expected_profit=float(np.sum(f.sales.to_numpy()[paired])-np.sum(f.cost.to_numpy()[paired]))
                assert abs(report['finance']['profit']-expected_profit)<1e-6
                return {'rows':100000,'sales_total':report['metric']['value'],'paired_profit':report['finance']['profit'],
                        'drilldown_shown':200,'numeric_assertions':True}
            r.step('KPI / segments / trend / pivot / scenario',business)
        elif case=='wide-training':
            def too_wide():
                try:train(f,'label','Decision Tree')
                except ValueError as exc:
                    assert '200 retained' in str(exc)
                    return {'rejected_input_features':500,'message':str(exc)}
                raise AssertionError('Expected feature-count preflight.')
            r.step('Reject 500 retained training features',too_wide)
            def selected():
                result=train(f,'label','Decision Tree',preparation={'excluded':list(f.columns[200:500])},parameters={'max_depth':8})
                assert len(result.metadata['features'])==200
                return {'rows':len(f),'retained_features':200,'heldout_rows':result.metadata['test_rows'],
                        'accuracy':result.metrics['Accuracy'],'scope':'Synthetic independent labels; correctness/resource test, not model-quality evidence.'}
            r.step('Train 200 explicitly selected features',selected)
            def memory_guard():
                frame=pd.DataFrame(np.ones((20000,198)),columns=[f'n{i}' for i in range(198)])
                frame['category']=['v'+str(i%100) for i in range(20000)];frame['label']=np.arange(20000)%2
                try:train(frame,'label','Decision Tree')
                except ValueError as exc:
                    assert 'memory budget' in str(exc)
                    return {'dense_cells_at_least':5960000,'message':str(exc)}
                raise AssertionError('Expected encoded-memory preflight.')
            r.step('Encoded memory budget rejection',memory_guard)
        elif case=='guards':
            from mlstudio.training import cluster
            for name,fn in [('Training >20k',lambda:train(f,'Cover_Type','Decision Tree')),
                            ('Visuals >250k',lambda:build_chart(f,{'kind':'histogram','columns':['Elevation']})),
                            ('Business >100k',lambda:analyze_business(f,{'aggregate':'count'})),
                            ('Clustering >10k',lambda:cluster(f,'K-Means'))]:
                def reject(fn=fn):
                    try:fn()
                    except ValueError as exc:return {'clear_rejection':str(exc)}
                    raise AssertionError('Expected a documented size guard before fitting.')
                r.step(name,reject)
            def file_guard():
                with tempfile.NamedTemporaryFile('wb',dir=data,prefix='mlstudio-size-guard-',suffix='.csv',delete=False) as stream:
                    oversized=Path(stream.name);stream.truncate(250000001)
                try:
                    try:load_csv(str(oversized))
                    except ValueError as exc:
                        assert '250 MB' in str(exc)
                        return {'file_bytes':250000001,'message':str(exc),'content_not_parsed':True}
                    raise AssertionError('Oversized CSV should reject before parsing.')
                finally:oversized.unlink(missing_ok=True)
            r.step('CSV file-size guard',file_guard)
        assert digest(source)==before
        r.steps.append({'name':'Source preservation','status':'passed','sha256':before})
        r.save('passed')
    except Exception:
        r.save('failed',traceback.format_exc()); raise


def run(data, output, cases, timeout=240, memory_mb=3000):
    data,output=Path(data).resolve(),Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for case in cases:
        result=output/(case+'.json');log=output/(case+'.log')
        if result.exists():raise ValueError('Use a new output directory or choose cases with no prior report.')
        with log.open('w',encoding='utf-8') as stream:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',case,
                '--data',str(data),'--output',str(result)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW)
            started=time.monotonic();reason=None
            while process.poll() is None:
                if time.monotonic()-started>timeout:reason='Case exceeded watchdog time budget';break
                if result.is_file():
                    try:pid=json.loads(result.read_text(encoding='utf-8'))['pid']
                    except (ValueError,KeyError,OSError):pid=None
                    usage=memory(pid) if pid else {}
                    if max(usage.get('working_set',0),usage.get('private_bytes',0))>memory_mb*2**20:
                        reason='Case exceeded watchdog working-set/private-memory budget';break
                time.sleep(.2)
            if reason:
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True);process.wait()
                report=json.loads(result.read_text(encoding='utf-8')) if result.exists() else {'case':case,'steps':[]}
                report.update(status='stopped_by_watchdog',error=reason)
                result.write_text(json.dumps(report,indent=2),encoding='utf-8')
        report=json.loads(result.read_text(encoding='utf-8'));summary.append(report)
        if process.returncode and report['status']=='running':
            report.update(status='harness_or_worker_error',error=f'Worker exited {process.returncode}; see case log.')
            result.write_text(json.dumps(report,indent=2),encoding='utf-8')
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps({'case':case,'status':report['status'],'steps':len(report['steps']),
                          'seconds':round(time.monotonic()-started,2)}),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker');parser.add_argument('--cases',nargs='+',default=['covertype-full','covertype-charts','covertype-training','business','million','wide','guards'])
    parser.add_argument('--timeout',type=int,default=240);parser.add_argument('--memory-mb',type=int,default=3000)
    a=parser.parse_args()
    if a.worker=='ui-covertype':
        from verify_large_data_ui import run as verify_ui
        verify_ui(a.data/'covertype.csv',a.output)
    elif a.worker:worker(a.worker,a.data,a.output)
    else:run(a.data,a.output,a.cases,a.timeout,a.memory_mb)
