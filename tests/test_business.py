from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest

from mlstudio.business import analyze_business


def fixture():
    return pd.DataFrame({'sales':[100.,200.,50.,np.nan,0.], 'cost':[60.,120.,30.,20.,0.],
        'region':['East','West','East','West',None], 'product':['A','B','B','A','B'],
        'date':['2026-01-05','2026-01-20','2026-02-01','bad','2026-02-02'],
        'customer':['x','y','x','z','z']})


def config():
    return {'measure':'sales','aggregate':'sum','dimension':'region','date':'date','grain':'month',
        'pivot':'product','cost':'cost','customer':'customer','target':500.,'scenario_percent':10.}


def test_actual_kpis_profit_segments_trends_and_no_mutation():
    f=fixture();before=f.copy(deep=True);r=analyze_business(f,config())
    assert r['metric']['value']==350 and r['metric']['finite_rows']==4
    assert r['finance']['profit']==140 and r['finance']['paired_rows']==4
    assert r['target']['gap']==-150 and r['target']['attainment_percent']==70
    assert r['scenario']['value']==pytest.approx(385)
    assert r['distinct_customers']==3
    assert r['trend']['table']['data']==[['2026-01',300.,2],['2026-02',50.,2]]
    assert r['trend']['invalid_dates']==1 and r['trend']['change_percent']==pytest.approx(-250/3)
    assert r['segments']['shown']==3 and len(r['pivot']['data'])==3
    assert r['filtered_rows']==5 and len(r['detail']['data'])==5
    json.dumps(r,allow_nan=False)
    pd.testing.assert_frame_equal(f,before)


def test_filters_scope_all_results_and_keep_exact_source_positions():
    r=analyze_business(fixture(),{**config(),'filters':[{'column':'region','op':'eq','value':'East'},
        {'column':'sales','op':'ge','value':60}]})
    assert r['filtered_rows']==1 and r['metric']['value']==100
    assert r['detail']['data'][0][0]==1
    assert r['distinct_customers']==1
    assert r['trend']['change_percent'] is None


def test_missing_and_negative_values_do_not_fabricate_business_ratios():
    f=fixture();f['sales']=np.nan;r=analyze_business(f,config())
    assert r['metric']['value'] is None and r['finance']['profit'] is None
    assert r['scenario']['value'] is None and r['segments']['pareto_available'] is False
    f['sales']=[-20.,10.,0.,np.inf,np.nan];r=analyze_business(f,{**config(),'target':0})
    assert r['segments']['pareto_available'] is False and r['target']['attainment_percent'] is None
    assert r['metric']['infinite_rows']==1


def test_empty_business_filter_returns_a_new_report_with_no_matching_rows():
    filters = [{'column':'region','op':'eq','value':'absent'}]
    report = analyze_business(fixture(), {**config(), 'filters': filters})
    assert report['filtered_rows'] == 0 and report['config']['filters'] == filters
    assert report['_positions'] == [] and report['detail']['data'] == []
    assert report['pivot']['data'] == [] and report['trend']['table']['data'] == []
    assert report['segments']['total_groups'] == 0 and report['distinct_customers'] == 0
    assert report['metric']['value'] is None and report['finance']['profit'] is None
    assert report['finance']['paired_rows'] == 0 and report['scenario']['value'] is None
    assert analyze_business(fixture(), {'filters':filters})['metric']['value'] == 0
    json.dumps(report, allow_nan=False)


def test_business_date_bounds_are_inclusive_utc_days_and_validate_order():
    frame = pd.DataFrame({'date':['2026-01-05T01:00:00Z', '2026-01-05T23:59:59.999999999Z',
                                  '2026-01-05T23:30:00-01:00', 'bad']})
    bounded = {'date':'date', 'date_from':'2026-01-05', 'date_to':'2026-01-05'}
    assert analyze_business(frame, bounded)['_positions'] == [0, 1]
    with pytest.raises(ValueError, match='start date must be on or before'):
        analyze_business(frame, {**bounded, 'date_from':'2026-01-06'})


def test_drill_down_preview_preserves_integer_ids_beside_decimal_measurements():
    frame = pd.DataFrame({'account':[9007199254740993], 'sales':[1.25]})
    report = analyze_business(frame, {'measure':'sales','aggregate':'sum'})
    assert report['detail']['data'] == [[1, '9007199254740993', 1.25]]
    assert frame.loc[0, 'account'] == 9007199254740993


@pytest.mark.parametrize('patch',[
    {'aggregate':'eval'}, {'measure':'absent'}, {'scenario_percent':float('inf')},
    {'date':'sales'}, {'filters':[{'column':'sales','op':'code','value':'x'}]},
    {'target':True},{'top_n':0},{'grain':'never'}, {'filters':[{'column':'sales','op':'ge','value':'text'}]},
])
def test_invalid_business_config_fails_without_changes(patch):
    f=fixture();before=f.copy(deep=True)
    with pytest.raises(ValueError):analyze_business(f,{**config(),**patch})
    pd.testing.assert_frame_equal(f,before)


def test_count_distinct_null_groups_and_safe_zero_baseline():
    r=analyze_business(fixture(),{'aggregate':'count','dimension':'region','date':'date'})
    assert r['metric']['value']==5
    assert sum(row[1] for row in r['segments']['table']['data'])==5
    r=analyze_business(fixture(),{'aggregate':'distinct','measure':'customer'})
    assert r['metric']['value']==3
    assert r['segments'] is None


def test_missing_segment_label_is_distinct_and_trend_preserves_calendar_gaps():
    f=pd.DataFrame({'group':['(missing)',None,'B'],'value':[1.,2.,3.],
                    'date':['2026-01-01','2026-03-01','2026-04-01']})
    r=analyze_business(f,{'aggregate':'sum','measure':'value','dimension':'group','date':'date'})
    assert r['segments']['missing_label']=='_(missing)'
    p=r['trend']['positions'];assert p[1]-p[0]==2 and p[2]-p[1]==1


def test_sections_can_group_and_compare_periods_independently():
    frame = pd.DataFrame({
        'region': ['East','West','East','West'], 'product': ['A','A','B','B'],
        'channel': ['app','web','app','web'], 'sales': [2.,5.,7.,11.],
        'ordered': ['2026-01-01','2026-01-01','2026-02-01','2026-02-01'],
        'closed': ['2026-01-01','2026-01-02','2026-01-01','2026-01-02'],
    })
    cfg = dict(measure='sales', aggregate='sum', dimension='region', date='ordered',
               pivot_row='product', pivot='channel', driver_dimension='channel',
               driver_date='closed', driver_grain='day')
    report = analyze_business(frame, cfg)
    assert report['segments']['table']['columns'][0] == 'region'
    assert report['pivot']['columns'] == ['product','app','web']
    assert report['pivot']['data'] == [['A',2.,5.],['B',7.,11.]]
    assert report['trend']['current_period'] == '2026-02'
    assert report['drivers']['current_period'] == '2026-01-02'
    assert report['drivers']['table']['columns'][0] == 'channel'
    assert report['drivers']['net_change'] == 7.
    independent = analyze_business(frame, {**cfg, 'dimension':'', 'date':''})
    assert independent['segments'] is None and independent['trend'] is None
    assert independent['pivot'] == report['pivot'] and independent['drivers'] == report['drivers']


def test_change_drivers_keep_missing_and_literal_segments_distinct_across_periods():
    frame = pd.DataFrame({
        'region': [None, '(missing)', 'Other', 'Other'],
        'sales': [100, 110, 20, 25],
        'date': ['2026-09-01', '2026-10-01', '2026-09-01', '2026-10-01'],
    })
    report = analyze_business(frame, {'measure': 'sales', 'aggregate': 'sum', 'dimension': 'region', 'date': 'date'})

    assert report['segments']['missing_label'] == '_(missing)'
    assert report['drivers']['table']['data'] == [
        ['(missing)', 0, 110, 110],
        ['_(missing)', 100, 0, -100],
        ['Other', 20, 25, 5],
    ]
    assert report['drivers']['net_change'] == 15


@pytest.mark.parametrize(('dtype', 'values', 'operator', 'threshold', 'positions'), [
    ('int64', [9007199254740992, 9007199254740993], 'eq', '9007199254740993', [1]),
    ('Int64', [9007199254740992, 9007199254740993, None], 'ne', 9007199254740993, [0]),
    ('Int64', [9007199254740992, 9007199254740993, None], 'lt', '9007199254740992.5', [0]),
    ('Int64', [9007199254740992, 9007199254740993, None], 'ge', '9007199254740992.5', [1]),
    ('Int64', [-9007199254740993, -9007199254740992, None], 'le', '-9007199254740992.5', [0]),
    ('Int64', [-9007199254740993, -9007199254740992, None], 'gt', '-9007199254740992.5', [1]),
    ('uint64', [18446744073709551614, 18446744073709551615], 'eq', '18446744073709551615', [1]),
    ('UInt64', [18446744073709551614, 18446744073709551615, None], 'lt', '18446744073709551616', [0, 1]),
])
def test_integer_filters_compare_exact_values(dtype, values, operator, threshold, positions):
    frame = pd.DataFrame({'account': pd.Series(values, dtype=dtype)})
    report = analyze_business(frame, {'filters': [{'column': 'account', 'op': operator, 'value': threshold}]})
    assert report['_positions'] == positions


def test_business_sum_does_not_wrap_fixed_width_unsigned_integers():
    f=pd.DataFrame({'amount':pd.Series([2**64-1,2**64-1],dtype='uint64')})
    r=analyze_business(f,{'aggregate':'sum','measure':'amount'})
    assert r['metric']['value']==pytest.approx(2.*(2**64-1)) and r['metric']['value']>0


def test_business_bridge_mode_exports_and_revision_safety(tmp_path,monkeypatch):
    from test_bridge import controller_with_data
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QFileDialog
    from mlstudio.data import DatasetVersions,Transformation
    app,c,b=controller_with_data(tmp_path)
    c.settings=QSettings(str(tmp_path/'prefs.ini'),QSettings.Format.IniFormat)
    c.dataset=DatasetVersions(fixture());c.source=str(tmp_path/'source.csv')
    c.dataset.current.to_csv(c.source,index=False);original=Path(c.source).read_bytes()
    b.research._background=lambda work,message,complete:complete(work())
    tools=b.business
    assert not tools.state()['enabled']
    tools.command('business_mode',{'enabled':True});assert tools.state()['enabled']
    tools.command('business_run',{'config':config()});assert tools.state()['result']['metric']['value']==350
    for kind in ['html','summary','segments','trend','pivot','data']:
        path=tmp_path/('report-'+kind+('.html' if kind=='html' else '.csv'))
        monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *args,p=path:(str(p),''))
        tools.command('business_export',{'kind':kind});assert path.stat().st_size>10
        if kind!='html':assert b'\r\r\n' not in path.read_bytes()
        if kind=='summary':
            kpis = pd.read_csv(path).set_index('metric')['value']
            assert kpis['selected_metric'] == 350 and kpis['profit'] == 140
            assert kpis['margin_percent'] == 40 and kpis['paired_rows'] == 4
    definition=tmp_path/'definition.json'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *args:(str(definition),''))
    tools.command('business_definition_save',{})
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *args:(str(definition),''))
    tools.command('business_definition_open',{})
    assert c.business_config['measure']=='sales'
    c.dataset.apply(Transformation('Remove duplicates',[]))
    assert tools.state()['result'] is None
    with pytest.raises(ValueError,match='current dataset'):tools.command('business_export',{'kind':'data'})
    tools.command('business_mode',{'enabled':False});assert not tools.state()['enabled']
    assert Path(c.source).read_bytes()==original
    c.close()


@pytest.fixture
def business_window(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from mlstudio.data import DatasetVersions
    from mlstudio.desktop import ModernWindow
    from mlstudio.ui_smoke import wait_for

    app = QApplication.instance() or QApplication([])
    window = ModernWindow(tmp_path / 'storage')
    controller = window.controller
    controller.settings = QSettings(str(tmp_path / 'prefs.ini'), QSettings.Format.IniFormat)
    controller.settings.setValue('businessMode', True)
    frame = pd.DataFrame({
        'region': ['East'] * 100 + ['West'] * 101,
        'account': [9007199254740992] * 100 + [9007199254740993] * 101,
        'date': pd.date_range('2026-01-01', periods=201).strftime('%Y-%m-%d'),
    })
    source = tmp_path / 'business.csv'
    frame.to_csv(source, index=False)
    controller.source = str(source)
    controller.dataset = DatasetVersions(frame)
    controller.refresh_data()
    window.show()
    try:
        wait_for(window, 'state?.dataset?.rows===201 && document.body.dataset.ready==="true"', timeout=10)
        yield window
    finally:
        window.close()
        app.processEvents()


def test_retained_report_shows_and_exports_only_applied_filters(business_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    evaluate(window, '''
        cmd('business_run',{config:{filters:[{column:'region',op:'eq',value:'East'}]}}); true
    ''')
    wait_for(window, 'state.business.result?.filtered_rows===100 && !state.busy')
    evaluate(window, '''
        navigate('business_data');
        const column = document.querySelector('#biz-filter-column');
        column.value='account';
        column.dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('#biz-filter-value').value='Nonexistent';
        document.querySelector('[data-business-add-filter]').click();
        navigate('business_report'); true
    ''')
    report_context = "document.querySelector('.business-context').textContent"
    assert evaluate(window, f"{report_context}.includes('East') && !{report_context}.includes('Nonexistent')")
    evaluate(window, '''
        navigate('business_data');
        document.querySelector('[data-business-build]').click(); true
    ''')
    wait_for(window, "document.querySelector('.toast').textContent.includes('Enter a numeric filter value') && !state.busy")
    evaluate(window, "navigate('business_report'); true")
    assert evaluate(window, f"{report_context}.includes('East') && !{report_context}.includes('Nonexistent')")
    assert evaluate(window, f"{report_context}.includes('100 matching records')")

    export = tmp_path / 'filtered.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(export), ''))
    evaluate(window, "document.querySelector('[data-business-export=data]').click(); true")
    frame = pd.read_csv(export)
    assert len(frame) == 100 and set(frame['region']) == {'East'}

    from mlstudio.data import Transformation
    window.controller.dataset.apply(Transformation('Drop columns', ['region']))
    window.controller.refresh_data()
    window.bridge.publish()
    wait_for(window, "!state.business.result && !state.dataset.fields.some(f=>f.name==='region')")
    evaluate(window, "navigate('business_data');true")
    assert evaluate(window, "document.querySelector('[data-business-incompatible]').textContent.includes('region')")
    assert evaluate(window, "document.querySelector('[data-business-remove-filter]').textContent.includes('East')")
    evaluate(window, "document.querySelector('[data-business-clear-filters]').click();document.querySelector('[data-business-build]').click();true")
    wait_for(window, "state.business.result?.filtered_rows===201 && !state.busy")


def test_adding_a_condition_clears_its_value_and_rejects_duplicates(business_window):
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    evaluate(window, "navigate('business_data');true")
    add_east = """(() => {
        const field=document.querySelector('#biz-filter-column');
        field.value='region';field.dispatchEvent(new Event('change',{bubbles:true}));
        const input=document.querySelector('#biz-filter-value');
        input.focus();input.value='East';input.dispatchEvent(new Event('input',{bubbles:true}));
        document.querySelector('[data-business-add-filter]').click();return true;
    })()"""
    evaluate(window, add_east)
    assert evaluate(window, "document.querySelector('#biz-filter-value').value") == ""
    evaluate(window, add_east)
    assert evaluate(window, "document.querySelectorAll('[data-business-remove-filter]').length") == 1
    evaluate(window, "document.querySelector('[data-business-build]').click();true")
    wait_for(window, "state.business.result?.filtered_rows===100 && !state.busy")
    assert window.bridge.business.result['config']['filters'] == [{'column':'region','op':'eq','value':'East'}]


def test_new_import_starts_with_its_own_business_metric(business_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    evaluate(window, """cmd('business_run',{config:{measure:'account',aggregate:'distinct',
        dimension:'region',date:'date'}});true""")
    wait_for(window, "state.business.result?.metric.value===2 && !state.busy")
    source = tmp_path / 'inventory.csv'
    pd.DataFrame({'item':['one','two','three'], 'stock':[5,7,2]}).to_csv(source, index=False)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(source), ''))
    evaluate(window, "cmd('import');true")
    wait_for(window, "state.dataset?.name==='inventory.csv' && !state.busy")
    assert window.controller.business_config == {}
    evaluate(window, "navigate('business');document.querySelector('[data-business-build]').click();true")
    wait_for(window, "state.business.result?.metric.value===3 && !state.busy")
    assert window.bridge.business.result['segments'] is None


def test_trend_table_starts_with_latest_and_pages_to_earliest_period(business_window):
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    evaluate(window, "cmd('business_run',{config:{date:'date',grain:'day'}}); true")
    wait_for(window, "state.business.result?.trend.current_period==='2026-07-20' && !state.busy")
    evaluate(window, "navigate('business_trends'); true")

    periods = "Array.from(document.querySelectorAll('.table-scroll tbody td:nth-child(2)'),cell=>cell.textContent)"
    assert evaluate(window, f"{periods}[0]") == '2026-07-20'
    seen = []
    for _ in range(3):
        seen.extend(json.loads(evaluate(window, f"JSON.stringify({periods})")))
        evaluate(window, "document.querySelector('[data-business-trend-page=older]').click(); true")
    assert seen[-1] == '2026-01-01'
    assert len(seen) == len(set(seen)) == 201
    evaluate(window, "document.querySelector('[data-business-trend-page=newer]').click(); true")
    assert evaluate(window, f"{periods}.includes('2026-04-11')")


def test_segment_drill_down_preserves_large_integer_label(business_window):
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    evaluate(window, "cmd('business_run',{config:{dimension:'account'}}); true")
    wait_for(window, "state.business.result?.filtered_rows===201 && !state.busy")
    evaluate(window, '''
        navigate('business_segments');
        Array.from(document.querySelectorAll('[data-business-segment]'))
            .find(button=>button.textContent.includes('9007199254740993')).click(); true
    ''')
    wait_for(window, "state.business.result?.config.filters[0]?.value==='9007199254740993' && !state.busy")
    assert window.bridge.business.result['filtered_rows'] == 101
    evaluate(window, "navigate('business_data');true")
    assert evaluate(window, """document.querySelector('.business-analysis-result tbody')
        .textContent.includes('9007199254740993')""")


def test_applying_a_zero_match_drill_down_replaces_the_previous_report(business_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    evaluate(window, """cmd('business_run',{config:{dimension:'region'}});true""")
    wait_for(window, "state.business.result?.filtered_rows===201 && !state.busy")
    evaluate(window, """navigate('business_data');
        const field=document.querySelector('#biz-filter-column');
        field.value='region';field.dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('#biz-filter-value').value='absent';
        document.querySelector('[data-business-add-filter]').click();
        document.querySelector('[data-business-build]').click();true""")
    wait_for(window, "state.business.result?.filtered_rows===0 && !state.busy", timeout=5)
    assert evaluate(window, "document.querySelector('.business-analysis-result').textContent.includes('No records match')")
    destination = tmp_path / 'no-matches.csv'
    monkeypatch.setattr(QFileDialog,'getSaveFileName', lambda *args: (str(destination),''))
    evaluate(window, "document.querySelector('[data-business-export=data]').click();true")
    assert pd.read_csv(destination).empty
    evaluate(window, """document.querySelector('[data-business-clear-filters]').click();
        document.querySelector('[data-business-build]').click();true""")
    wait_for(window, "state.business.result?.filtered_rows===201 && !state.busy")


def test_switching_workspace_keeps_a_running_business_report_alive(business_window, monkeypatch):
    from threading import Event
    from mlstudio.ui_smoke import evaluate, wait_for

    window = business_window
    can_finish = Event()

    def delayed_report(frame, config):
        if not can_finish.wait(10):
            raise RuntimeError('Test did not release the report worker.')
        return analyze_business(frame, config)

    monkeypatch.setattr('mlstudio.business_controller.analyze_business', delayed_report)
    evaluate(window, "navigate('business');document.querySelector('[data-business-build]').click();true")
    wait_for(window, "state.busy")
    try:
        evaluate(window, "document.querySelector('[data-workspace-mode=ml]').click();true")
        wait_for(window, "!state.business.enabled && state.busy && businessUI.pendingMode===null", timeout=3)
    finally:
        can_finish.set()
        wait_for(window, "!state.busy")
    assert window.bridge.business.result['metric']['value'] == 201
    evaluate(window, "document.querySelector('[data-workspace-mode=business]').click();true")
    wait_for(window, "state.business.enabled && state.business.result?.filtered_rows===201")
