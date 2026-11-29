"""Native mode/report acceptance using isolated, clearly synthetic business records."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from PySide6.QtCore import Qt,QSettings,QEventLoop,QTimer
from PySide6.QtWidgets import QApplication,QFileDialog,QMessageBox
QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from mlstudio.desktop import ModernWindow
from mlstudio.data import DatasetVersions
from mlstudio.ui_smoke import evaluate,wait_for
import numpy as np
import pandas as pd


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    app=QApplication([]);w=ModernWindow(out/'storage');c,b=w.controller,w.bridge
    c.settings=QSettings(str(out/'settings.ini'),QSettings.Format.IniFormat)
    c.settings.setValue('businessMode',False);c.settings.setValue('referenceTheme','pastel')
    f=pd.DataFrame({'sales':[100.,200.,50.,75.]*20,'cost':[60.,120.,30.,40.]*20,
        'region':['East','West','East','North']*20,'product':['A','B']*40,
        'date':pd.date_range('2026-01-01',periods=80).astype(str),'customer':['x','y','z','x']*20})
    source=out/'synthetic-business.csv';f.to_csv(source,index=False);original=source.read_bytes()
    c.source=str(source);c.import_options={};c.dataset=DatasetVersions(f);c.refresh_data();w.resize(1440,900);w.show()
    js=lambda code:evaluate(w,code)
    wait_for(w,"document.body.dataset.ready==='true'")
    js("navigate('home');true")
    assert js("document.querySelector('#active-dataset-name').textContent==='synthetic-business.csv'")
    js("document.querySelector('[data-workspace-mode=business]').click();true")
    wait_for(w,"state.business.enabled && view.page==='business' && !!document.querySelector('[data-business-build]')")
    assert js("!document.querySelector('#biz-measure')")
    def apply_section(page, fields, condition):
        js(f"document.querySelector('#navigation [data-page={page}]').click();true")
        for key,value in fields.items():
            assert js(f"""(()=>{{const el=document.getElementById('biz-{key}');
                el.value={json.dumps(str(value))};el.dispatchEvent(new Event('change',{{bubbles:true}}));return true}})()""")
        js("document.querySelector('[data-business-build]').click();true")
        wait_for(w, f"({condition}) && !state.busy")

    aggregations = {'count':80, 'mean':106.25, 'median':87.5, 'min':50, 'max':200, 'distinct':4}
    for method, value in aggregations.items():
        fields = {'aggregate':method, **({'measure':'sales'} if method != 'count' else {})}
        apply_section('business_setup', fields,
                      f"state.business.result?.config.aggregate==='{method}' && state.business.result.metric.value==={value}")
        assert js("document.querySelector('.business-analysis-result h2').textContent==='Calculated metric'")
    apply_section('business_setup', {'aggregate':'sum','measure':'sales','cost':'cost','customer':'customer'},
                  'state.business.result?.metric.value===8500')
    assert b.business.result['finance']['profit'] == 3500
    apply_section('business_segments', {'dimension':'region'}, 'state.business.result?.segments?.total_groups===3')
    grains = {'day':'2026-03-21', 'week':'2026-03-16/2026-03-22', 'quarter':'2026Q1',
              'year':'2026', 'month':'2026-03'}
    for grain, latest in grains.items():
        apply_section('business_trends', {'date':'date','grain':grain},
                      f"state.business.result?.config.grain==='{grain}' && state.business.result.trend?.current_period==='{latest}'")
    apply_section('business_trends', {'date_from':'2026-01-02','date_to':'2026-01-03'},
                  'state.business.result?.filtered_rows===2 && state.business.result?.metric.value===250')
    apply_section('business_trends', {'date_from':'','date_to':''},
                  "state.business.result?.filtered_rows===80 && state.business.result?.config.date_to===''")
    apply_section('business_pivot', {'pivot_row':'product','pivot':'region'}, "state.business.result?.pivot?.columns[0]==='product'")
    apply_section('business_drivers', {'driver_dimension':'product','driver_date':'date','driver_grain':'week'},
                  "state.business.result?.drivers?.status==='ready'")
    assert b.business.result['drivers']['table']['columns'][0]=='product'
    assert b.business.result['metric']['value']==8500
    js("navigate('business');true")
    assert js("document.querySelectorAll('.business-kpi').length===4")
    loop=QEventLoop();QTimer.singleShot(400,loop.quit);loop.exec()
    w.grab().save(str(out/'overview-light.png'))
    js("navigate('business_segments');Array.from(document.querySelectorAll('[data-business-segment]')).find(n=>n.textContent.includes('East')).click();true")
    wait_for(w,"state.business.result?.filtered_rows===40&&!state.busy")
    assert b.business.result['metric']['value']==3000

    def add_condition(column, condition, value):
        js(f"""(() => {{
          for (const [id, value] of [['biz-filter-column',{json.dumps(column)}], ['biz-filter-op',{json.dumps(condition)}]]) {{
            const input=document.getElementById(id);
            input.value=value;input.dispatchEvent(new Event('change',{{bubbles:true}}));
          }}
          const value=document.getElementById('biz-filter-value');
          if (value) value.value={json.dumps(value)};
          document.querySelector('[data-business-add-filter]').click();
        }})();true""")

    js("navigate('business_data');true")
    conditions = [
        ('region','eq','East',40), ('region','ne','East',40), ('region','contains','st',60),
        ('sales','gt','100',20), ('sales','ge','100',40), ('sales','lt','100',40),
        ('sales','le','100',60), ('customer','missing','',0), ('customer','present','',80),
    ]
    for column, condition, value, count in conditions:
        js("document.querySelector('[data-business-clear-filters]')?.click();true")
        add_condition(column, condition, value)
        js("document.querySelector('[data-business-build]').click();true")
        wait_for(w, f"state.business.result?.config.filters[0]?.op==='{condition}' && state.business.result.filtered_rows==={count} && !state.busy")
        if count == 0:
            assert js("document.querySelector('.business-analysis-result').textContent.includes('No records match')")
    js("document.querySelector('[data-business-clear-filters]').click();true")
    add_condition('region', 'eq', 'East')
    add_condition('sales', 'ge', '100')
    js("document.querySelector('[data-business-build]').click();true")
    wait_for(w,"state.business.result?.config.filters.length===2 && state.business.result.filtered_rows===20 && !state.busy")
    js("navigate('business_data');document.querySelector('[data-business-clear-filters]').click();document.querySelector('[data-business-build]').click();true")
    wait_for(w,"state.business.result?.filtered_rows===80&&!state.busy")
    apply_section('business_scenario', {'target':10000,'scenario_percent':-100},
                  'state.business.result?.scenario.percent===-100 && state.business.result.scenario.value===0')
    apply_section('business_scenario', {'target':10000,'scenario_percent':10},
                  'state.business.result?.scenario.percent===10')
    assert b.business.result['scenario']['value']==9350
    old_save,old_open=QFileDialog.getSaveFileName,QFileDialog.getOpenFileName
    try:
        js("navigate('business_report');true")
        for kind in ['html','summary','segments','trend','drivers','pivot','data']:
            path=out/('business-'+kind+('.html' if kind=='html' else '.csv'))
            QFileDialog.getSaveFileName=lambda *args,p=path:(str(p),'')
            js(f"document.querySelector('[data-business-export={kind}]').click();true")
            wait_for(w,"!state.busy");assert path.stat().st_size>10
            if kind=='html':
                assert 'Business overview' in path.read_text(encoding='utf-8')
            else:
                exported = pd.read_csv(path)
                if kind=='summary':
                    kpis = exported.set_index('metric')['value']
                    assert kpis['selected_metric']==8500 and kpis['cost']==5000 and kpis['profit']==3500
                    assert np.isclose(kpis['margin_percent'], 3500 / 8500 * 100)
                    assert kpis['target_value']==10000 and kpis['what_if']==9350
                elif kind in {'segments','trend'}:
                    assert exported['Value'].sum()==8500 and exported['Records'].sum()==80
                elif kind=='drivers':
                    dates = pd.to_datetime(f['date']).dt.to_period('W-SUN')
                    last_two = f.groupby(dates)['sales'].sum().tail(2)
                    assert exported['Change'].sum()==last_two.iloc[1]-last_two.iloc[0]
                elif kind=='pivot':
                    assert exported.drop(columns='product').sum().sum()==8500
                elif kind=='data':
                    pd.testing.assert_frame_equal(exported, f)
        definition=out/'report-definition.json';QFileDialog.getSaveFileName=lambda *args:(str(definition),'')
        js("document.querySelector('[data-action=business_definition_save]').click();true");assert definition.is_file()
        QFileDialog.getOpenFileName=lambda *args:(str(definition),'')
        js("document.querySelector('[data-action=business_definition_open]').click();true");wait_for(w,"!state.busy")
        project=out/'business-project.json';c.save_project(str(project))
        assert json.loads(project.read_text())['business_config']['measure']=='sales'
        prior=c.dataset.revision_id;QFileDialog.getOpenFileName=lambda *args:(str(project),'')
        js("cmd('open');true");wait_for(w,f"state.dataset?.revision_id!=={json.dumps(prior)}&&!state.busy")
        assert c.business_config['measure']=='sales' and c.business_config['dimension']=='region'
        assert c.business_config['pivot_row']=='product' and c.business_config['driver_grain']=='week'
        assert b.business.state()['result'] is None
        js("navigate('business');document.querySelector('[data-business-build]').click();true")
        wait_for(w,"!!state.business.result&&!state.busy")
    finally:QFileDialog.getSaveFileName,QFileDialog.getOpenFileName=old_save,old_open
    screensize = w.screen().availableGeometry()
    wide = max(800, min(1440, screensize.width() - 32))
    middle = min(1024, (800 + wide) // 2) if wide <= 1024 else 1024
    sizes = sorted({800, middle, wide})
    themes = ['pastel','dark','contrast']
    pages = ['business','business_setup','business_segments','business_trends','business_drivers',
             'business_pivot','business_scenario','business_data','business_report']
    for theme in themes:
        js(f"cmd('preferences',{{theme:'{theme}'}});true")
        wait_for(w,f"document.documentElement.dataset.theme==='{theme}'")
        for width in sizes:
            w.resize(width, max(600, min(900, screensize.height() - 36)))
            wait_for(w,f"innerWidth==={width}")
            for page in pages:
                js(f"navigate('{page}');true")
                assert js("document.documentElement.scrollWidth<=innerWidth"),[theme,width,page]
                assert js("!document.querySelectorAll('#content [id]').length || new Set([...document.querySelectorAll('#content [id]')].map(el=>el.id)).size===document.querySelectorAll('#content [id]').length"),page
                if page in ['business_pivot','business_drivers'] and width==wide:
                    loop=QEventLoop();QTimer.singleShot(350,loop.quit);loop.exec()
                    w.grab().save(str(out/f'{page}-{theme}.png'))
            js("navigate('business');true");loop=QEventLoop();QTimer.singleShot(250,loop.quit);loop.exec()
            w.grab().save(str(out/f'overview-{theme}-{width}.png'))
    js("document.querySelector('[data-workspace-mode=ml]').click();true")
    wait_for(w,"!state.business.enabled&&!!document.querySelector('#navigation [data-page=models]')")
    assert c.dataset.current.equals(f) and source.read_bytes()==original
    old_question=QMessageBox.question
    QMessageBox.question=lambda *args:QMessageBox.StandardButton.Yes
    try:
        js("navigate('data');document.querySelector('.studio-file-menu > summary').click();document.querySelector('[data-action=remove_dataset]').click();true")
        wait_for(w,"state.dataset===null")
        assert source.read_bytes()==original and js("!document.querySelector('#content [data-action=remove_dataset]')")
    finally:QMessageBox.question=old_question
    checks=['Workspace dataset name and remove action','Business mode toggles and restores ML navigation',
            'Seven aggregations, paired profit and margins, five time grains, inclusive UTC date bounds',
            'Segment and Pareto, pivot, change-driver attribution and what-if calculations',
            'All nine filter operators, combined conditions, empty results, and filter reset',
            'Seven data and report exports with numeric and row-content checks, report definition open/save',
            'Project reopen restores independent axes and invalidates outputs',
            f'{len(pages)*len(sizes)*len(themes)} layouts across {len(pages)} routes, {len(sizes)} sizes and {len(themes)} themes',
            'Removing the dataset preserves the original file']
    result={'passed':True,'viewport_widths':sizes,'checks':checks}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    w.close();app.processEvents()


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
