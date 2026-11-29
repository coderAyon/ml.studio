"""Native acceptance of the Dataset visuals destination and its chart controls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PySide6.QtWidgets import QApplication,QFileDialog
from PySide6.QtCore import QSettings
from .desktop import ModernWindow
from .data import DatasetVersions
from .analyzer import analyze
from .ui_smoke import evaluate,wait_for,capture


def run(directory='examples/dataset-visuals-verified'):
    out=Path(directory).resolve();out.mkdir(parents=True,exist_ok=True)
    app=QApplication.instance() or QApplication([])
    w=ModernWindow(out/'storage');c,b=w.controller,w.bridge
    c.settings=QSettings(str(out/'preferences.ini'),QSettings.Format.IniFormat)
    c.settings.setValue('referenceTheme','pastel');w.resize(1530,980);w.show()
    wait_for(w,"document.body.dataset.ready==='true'")
    frame=pd.DataFrame({'length':[1.,2.,3.,4.]*30+[100.],
                        'width':[2.,4.,6.,8.]*30+[200.],'species':['A','B','C']*40+['A']})
    source=out/'synthetic-visuals.csv';frame.to_csv(source,index=False)
    c.source=str(source);c.dataset=DatasetVersions(frame);c.issues=analyze(frame);c.refresh_data();b.publish()
    def js(code):return evaluate(w,code)
    wait_for(w,'window.appState?.dataset?.rows===121')
    order=json.loads(js("JSON.stringify(Array.from(document.querySelectorAll('#navigation [data-page]')).map(el=>el.dataset.page))"))
    assert order[order.index('data')+1]=='dataset_visuals'
    js("document.querySelector('#navigation [data-page=dataset_visuals]').click();true")
    wait_for(w,"window.appState.dataset_visuals?.kind==='scatter' && !state.busy")
    assert js("document.querySelectorAll('.dv-chart-tabs > .dv-chart-choices [data-dv-kind]').length===5")
    assert b.dataset_visual_result['outliers']['count']==1
    assert js("Array.from(document.querySelectorAll('#linked-scatter circle.flagged')).some(n=>n.textContent.includes('Row 121'))")
    js("""document.querySelector('.dv-customize').open=true;
       document.querySelector('#dv-grid').click();
       const yl=document.querySelector('#dv-ylabel');yl.value='Width in cm';yl.dispatchEvent(new Event('input',{bubbles:true}));
       document.querySelector('[data-action=dv_draw]').click();true""")
    wait_for(w,"state.dataset_visuals.config.ylabel==='Width in cm' && !state.busy")
    assert js("!document.querySelector('.dv-scatter-tick path') && document.querySelector('.dv-scatter-label').textContent.includes('Width in cm')")
    js("document.querySelector('[data-action=dv_rows]').click();true")
    assert js("document.querySelector('.dv-outlier-rows').open")
    assert js("document.querySelector('.dv-outlier-rows .table-scroll').textContent.includes('121')")
    capture(w,out,'dataset_visuals');(out/'dataset_visuals.png').replace(out/'scatter-light.png')
    checks=['Automatic scatter, both axes, custom grid and exact flagged row 121']
    js("document.querySelector('.dv-more-charts > summary').click();true")
    kinds=json.loads(js("JSON.stringify([...document.querySelectorAll('[data-dv-kind]')].map(b=>b.dataset.dvKind))"))
    for kind in [k for k in kinds if k not in {'scatter','correlation'}] + ['correlation']:
        js("document.querySelector('[data-dv-kind="+kind+"]').click();true")
        wait_for(w,"window.appState.dataset_visuals.kind==='"+kind+"' && !state.busy")
        wait_for(w,"!!document.querySelector('.dv-plot svg')||document.querySelector('.dv-plot img')?.naturalWidth>0")
        if kind=='correlation':assert js("document.querySelector('.dv-matrix-scroll title').textContent.includes('finite pairs')")
    checks.append(f'All {len(kinds)} chart gallery choices render dataset results')
    for method in ['spearman','kendall','pearson']:
        js("document.querySelector('#dv-correlation').value='"+method+"';document.querySelector('#dv-correlation').dispatchEvent(new Event('change',{bubbles:true}));document.querySelector('[data-action=dv_draw]').click();true")
        wait_for(w,"window.appState.dataset_visuals.config.correlation==='"+method+"'")
        assert b.dataset_visual_result['pairs']['data'][0][2]>.99
        assert b.dataset_visual_result['pairs']['data'][0][3]==121
    checks.append('Pearson, Spearman and Kendall share actual pair-count evidence')
    js("document.querySelector('.dv-customize').open=true;document.querySelector('#dv-title').value='My relationship map';document.querySelector('#dv-title').dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('[data-action=dv_draw]').click();true")
    wait_for(w,"window.appState.dataset_visuals.title==='My relationship map'")
    js("document.querySelector('[data-action=dv_expand]').click();true")
    assert js("document.body.classList.contains('dv-chart-expanded')")
    js("document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));true")
    assert js("!document.body.classList.contains('dv-chart-expanded')")
    capture(w,out,'dataset_visuals');(out/'dataset_visuals.png').replace(out/'correlation-light.png')
    old=QFileDialog.getSaveFileName
    try:
        for fmt in ['png','svg','csv','outliers','correlation_pairs']:
            path=out/('export-'+fmt+('.csv' if fmt in {'outliers','correlation_pairs'} else '.'+fmt))
            QFileDialog.getSaveFileName=lambda *a,p=path:(str(p),'')
            b.command('dataset_visual_export',json.dumps({'format':fmt}))
            assert path.exists() and path.stat().st_size>30
    finally:QFileDialog.getSaveFileName=old
    checks.append('Custom title, expand/Escape and actual image/table/outlier/pair exports')
    js("studioUI.command('preferences',{theme:'dark'});true")
    wait_for(w,"document.documentElement.dataset.theme==='dark'")
    capture(w,out,'dataset_visuals');(out/'dataset_visuals.png').replace(out/'correlation-dark.png')
    js("document.querySelector('.dv-result').scrollIntoView({block:'start'});true")
    from PySide6.QtCore import QEventLoop,QTimer
    loop=QEventLoop();QTimer.singleShot(300,loop.quit);loop.exec()
    w.grab().save(str(out/'correlation-detail-dark.png'))
    assert c.dataset.current.equals(frame)
    (out/'result.json').write_text(json.dumps({'passed':True,'checks':checks},indent=2),encoding='utf-8')
    w.close();app.processEvents()


if __name__=='__main__':run()
