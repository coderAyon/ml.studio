"""Measure actual Qt/WebEngine actions and main-event-loop stalls on a large CSV."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from PySide6.QtCore import Qt,QSettings,QTimer,QEventLoop
from PySide6.QtWidgets import QApplication,QFileDialog
QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from mlstudio.desktop import ModernWindow
from mlstudio.ui_smoke import evaluate,wait_for
from benchmark_large_data import Reporter,digest


def run(source, output):
    source,output=Path(source).resolve(),Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    evidence=output.parent/'ui-artifacts';evidence.mkdir(exist_ok=True)
    r=Reporter(output,'ui-covertype')
    app=QApplication.instance() or QApplication([])
    window=ModernWindow(evidence/'storage');c,b=window.controller,window.bridge
    c.settings=QSettings(str(evidence/'settings.ini'),QSettings.Format.IniFormat)
    c.settings.setValue('referenceTheme','pastel');c.settings.setValue('businessMode',False)
    window.resize(1440,900);window.show()
    js=lambda code:evaluate(window,code)
    notices=[];b.notice.connect(lambda msg:notices.append(json.loads(msg)))
    gaps=[];last=[time.perf_counter()]
    heartbeat=QTimer();heartbeat.setInterval(20)
    def beat():
        now=time.perf_counter();gaps.append(now-last[0]);last[0]=now
    heartbeat.timeout.connect(beat);heartbeat.start()
    original_open=QFileDialog.getOpenFileName
    before=digest(source)
    def action(name, code, condition, assertion=None):
        gaps.clear();last[0]=time.perf_counter()
        def work():
            js(code);wait_for(window,condition,timeout=180)
            loop=QEventLoop();QTimer.singleShot(100,loop.quit);loop.exec()
            if assertion:assertion()
            ordered=sorted(gaps)
            return {'event_loop_max_gap_ms':round(max(gaps,default=0)*1000,1),
                    'event_loop_p95_gap_ms':round(ordered[int((len(ordered)-1)*.95)]*1000,1) if ordered else None,
                    'heartbeat_samples':len(gaps),'gaps_over_200ms':sum(v>.2 for v in gaps),
                    'responsiveness_budget_ms':200,'budget_met':max(gaps,default=0)<=.2}
        return r.step(name,work)
    try:
        wait_for(window,"document.body.dataset.ready==='true'")
        QFileDialog.getOpenFileName=lambda *args:(str(source),'')
        action('Import full 581,012 × 55 through UI',"cmd('import');true",
               'state.dataset?.rows===581012&&!state.busy',
               lambda: (len(c.dataset.current)==581012) or (_ for _ in ()).throw(AssertionError('Wrong row count')))
        action('Open full-width dataset page',"navigate('data');true",'view.page===\'data\'&&state.dataset.preview.data.length===100')
        assert len(b.snapshot()['dataset']['preview']['columns'])==55
        action('Last-page navigation',"cmd('table_query',{page:5810});true",'state.dataset.table_page===5810')
        snap=b.snapshot()['dataset'];assert snap['preview']['positions']==list(range(581001,581013))
        action('Sort all rows by elevation',"cmd('table_query',{sort:'Elevation',descending:true,page:0});true",
               'state.dataset.table_page===0&&state.dataset.preview.data.length===100')
        values=b.snapshot()['dataset']['preview']['data'];assert values[0][0]>=values[-1][0]
        action('Search all columns over full dataset',"cmd('table_query',{search:'99999999',page:0});true",'state.dataset.filtered_rows===0')
        action('Reset search to complete dataset',"cmd('table_query',{});true",'state.dataset.preview.data.length===100')
        window.grab().save(str(evidence/'full-dataset.png'))
        count=len(notices)
        action('Training size limit through UI',"cmd('simple_train',{target:'Cover_Type',task:'classification',algorithm:'Decision Tree'});true",'!state.busy')
        assert any(n['kind']=='error' and '20,000' in n['message'] for n in notices[count:])
        window.grab().save(str(evidence/'full-dataset.png'))
        assert digest(source)==before
        r.steps.append({'name':'Data integrity','status':'passed','rows':581012,'columns':55,
                        'last_page_positions_verified':True,'source_sha256':before})
        r.save('passed')
        print(json.dumps({'passed':True,'steps':len(r.steps),'responsiveness_budget_met':
            all(s.get('details',{}).get('budget_met',True) for s in r.steps)}),flush=True)
    except Exception:
        import traceback
        r.save('failed',traceback.format_exc());raise
    finally:
        preserved=digest(source)==before
        current=json.loads(output.read_text(encoding='utf-8'))
        r.steps.append({'name':'Source integrity after UI acceptance','status':'passed' if preserved else 'failed',
                        'sha256':before,'preserved':preserved})
        r.save(current['status'],current.get('error'))
        heartbeat.stop();QFileDialog.getOpenFileName=original_open
        if not c.busy:window.close()
        app.processEvents()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();run(a.source,a.output)
