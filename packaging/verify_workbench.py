"""Native acceptance for evidence-first cleaning, BI drivers and async table views."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt,QSettings,QEventLoop,QTimer
from PySide6.QtWidgets import QApplication,QFileDialog
QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from mlstudio.desktop import ModernWindow
from mlstudio.data import DatasetVersions
from mlstudio.analyzer import analyze
from mlstudio.ui_smoke import evaluate,wait_for


def run(out):
    out.mkdir(parents=True,exist_ok=True);app=QApplication([]);w=ModernWindow(out/'storage')
    c,b=w.controller,w.bridge;c.settings=QSettings(str(out/'settings.ini'),QSettings.Format.IniFormat)
    w.resize(1440,900);w.show();checks=[];old=QFileDialog.getSaveFileName
    js=lambda code:evaluate(w,code)
    def settle(milliseconds=250):
        loop=QEventLoop();QTimer.singleShot(milliseconds,loop.quit);loop.exec()
    def screenshot(name):
        # DOM success alone is insufficient: a covered WebEngine can yield a blank grab.
        for attempt in range(3):
            w.raise_();w.activateWindow();w.view.update();settle(1500)
            shot=w.grab();image=shot.toImage()
            dark=sum(max(image.pixelColor(x,y).getRgb()[:3])<140
                for x in range(int(image.width()*.24),image.width()-30,6)
                for y in range(80,image.height()-30,6))
            if dark>100:
                shot.save(str(out/name));return
        raise AssertionError('Native screenshot has no rendered text; visual acceptance is not valid.')
    def load(f):
        source=out/'synthetic.csv';f.to_csv(source,index=False)
        c.source=str(source);c.dataset=DatasetVersions(f);c.issues=analyze(f);c.refresh_data();b.publish()
        return source.read_bytes()
    try:
        wait_for(w,"document.body.dataset.ready==='true'")
        f=pd.DataFrame({'x':[1.,np.nan,2.]*40,'answer':['yes','no','yes']*40})
        before=load(f);c.target.setCurrentText('answer');b.publish()
        js("navigate('preprocessing');cmd('preprocess_preview',{operation:'Drop missing rows',column:'x'});true")
        wait_for(w,"!!document.querySelector('[data-target-shift]')")
        assert js("document.querySelectorAll('[data-workbench-tool]').length")==6
        assert b.preprocess_preview['receipt']['target_shift']['removed_classes']==['no']
        assert js("document.querySelector('[data-target-shift] .receipt-warning').textContent.includes('Classes lost')")
        assert js("!document.querySelector('[data-target-shift] .receipt-warning').closest('details')")
        for theme in ['pastel','dark']:
            js("cmd('preferences',{theme:"+json.dumps(theme)+"});true");settle()
            assert js("getComputedStyle(document.querySelector('.trust-review')).color")
            screenshot(f'{theme}-target-guard.png')
        QFileDialog.getSaveFileName=lambda *a:(str(out/'receipt.json'),'')
        js("document.querySelector('[data-receipt-export]').click();true")
        assert json.loads((out/'receipt.json').read_text())['receipt']['target_shift']['removed_classes']==['no']
        assert (out/'synthetic.csv').read_bytes()==before
        pd.testing.assert_frame_equal(c.dataset.current,f)
        js("document.querySelector('[data-workbench-tool=rows]').click();true")
        assert js("document.querySelector('.prep-manual').open&&document.getElementById('prep-operation').value==='Remove duplicates'")
        pd.testing.assert_frame_equal(c.dataset.current,f)
        checks.append('Target Shift Guard, receipt export, six real toolbox shortcuts and source preservation')
        f=pd.DataFrame({'sales':[10.,20.,30.,5.]*30,'region':['A','B','A','C']*30,
                        'date':['2026-01-02','2026-01-03','2026-02-01','2026-02-02']*30})
        load(f)
        js("cmd('business_mode',{enabled:true});cmd('business_run',{config:{measure:'sales',aggregate:'sum',dimension:'region',date:'date'}});true")
        wait_for(w,"state.business?.result?.drivers?.status==='ready'&&!state.busy")
        assert b.business.result['drivers']['net_change']==150
        js("navigate('business_drivers');true");settle()
        QFileDialog.getSaveFileName=lambda *a:(str(out/'drivers.csv'),'')
        js("document.querySelector('[data-business-export=drivers]').click();true")
        assert pd.read_csv(out/'drivers.csv')['Change'].sum()==150
        for theme in ['pastel','dark']:
            js("cmd('preferences',{theme:"+json.dumps(theme)+"});true")
            for width in [800,1024,1440]:
                w.resize(width,900);settle()
                assert js('document.documentElement.scrollWidth-innerWidth')<=1
            screenshot(f'{theme}-business-drivers.png')
        checks.append('Actual period contributions, CSV export and six responsive driver layouts')
        js("cmd('business_mode',{enabled:false});true")
        load(pd.DataFrame({'number':range(21001),'label':['keep']*21001}))
        js("navigate('data');cmd('table_query',{search:'21000'});true")
        wait_for(w,"!state.busy&&state.dataset?.filtered_rows===1")
        assert b.snapshot()['dataset']['preview']['positions']==[21001]
        checks.append('Exact full-data background query and original row positions')
        js("navigate('workflow');true")
        signature=b.flow.signature();b.flow.running_signature=signature;c.busy=True
        b.flow.on_progress(json.dumps({'signature':signature,'node':'1'}));b.publish()
        assert b.flow.state()['active_node']=='1'
        c.busy=False;b.flow.active_node=None;b.publish()
        js("cmd('preferences',{reduce_motion:true});true");settle()
        assert js("document.getAnimations().filter(a=>a.playState==='running').length")==0
        checks.append('Revision-scoped node progress and reduced-motion preference')
        result={'passed':True,'checks':checks}
        (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
    finally:
        QFileDialog.getSaveFileName=old
        if not c.busy:w.close()
        app.processEvents()


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
