import numpy as np
import pandas as pd
import pytest
from mlstudio.data import DatasetVersions, Transformation
from mlstudio.analyzer import profile
from mlstudio.business import analyze_business
from mlstudio.preprocessing import preview_change


def test_revision_profile_is_reused_and_defensive(monkeypatch):
    import mlstudio.analyzer as analyzer
    calls=[];real=analyzer.profile
    monkeypatch.setattr(analyzer,'profile',lambda f,**kwargs:(calls.append(len(f)),real(f,**kwargs))[1])
    d=DatasetVersions(pd.DataFrame({'x':[1,1,3]}))
    assert d.row_count==3 and d.column_count==1
    first=d.describe();first['fields'][0]['name']='tampered'
    assert d.describe()['fields'][0]['name']=='x' and calls==[3]
    d.apply(Transformation('Remove duplicates',[]))
    assert d.describe()['rows']==2 and calls==[3,2]
    d.undo();assert d.describe()['rows']==3


def test_extreme_examples_preserve_stable_ties_and_nullable_positions():
    f=pd.DataFrame({'x':pd.Series([0]*90+[None,200,-200,300],dtype='Float64')})
    assert [r['row'] for r in profile(f)['fields'][0]['outlier_examples']]==[94,92,93]


def test_target_shift_detects_a_lost_class_without_editing_data():
    f=pd.DataFrame({'x':[1.,None,2.],'answer':['yes','no','yes']})
    r=preview_change(f,'Drop missing rows','x',target='answer')['receipt']['target_shift']
    assert r['removed_classes']==['no'] and r['max_share_change_pp']==pytest.approx(100/3)
    assert f.answer.tolist()==['yes','no','yes']


def test_business_drivers_reconcile_changes_and_keep_all_missing_undefined():
    f=pd.DataFrame({'sales':[10.,20.,30.,5.], 'region':['A','B','A','C'],
                    'date':['2026-01-02','2026-01-03','2026-02-01','2026-02-02']})
    r=analyze_business(f,{'measure':'sales','aggregate':'sum','dimension':'region','date':'date'})['drivers']
    assert r['net_change']==5
    rows={x[0]:x[1:] for x in r['table']['data']}
    assert rows['A']==[10.,30.,20.] and rows['B']==[20.,0.,-20.]
    assert sum(x[-1] for x in r['table']['data'])==r['net_change']
    f.loc[2,'sales']=float('nan')
    r=analyze_business(f,{'measure':'sales','aggregate':'sum','dimension':'region','date':'date'})['drivers']
    assert r['net_change'] is None
    assert next(x for x in r['table']['data'] if x[0]=='A')[-1] is None


def test_positional_query_preserves_duplicate_indices_and_source():
    import numpy as np
    from mlstudio.table_query import table_page
    f=pd.DataFrame({'x':[9,3,7],'label':['find','other','FIND']},index=[4,4,4]);original=f.copy(deep=True)
    r=table_page(f,{'search':'find','sort':'x'}, {})
    assert r['positions']==[2,0] and r['filtered_rows']==2
    r=table_page(f,{'outliers_only':True},{'x':np.array([True,False,False])})
    assert r['positions']==[0]
    pd.testing.assert_frame_equal(f,original)


def test_full_table_search_checks_for_cooperative_cancellation(monkeypatch):
    import mlstudio.table_query as table_query
    from mlstudio.jobs import JobCancelled
    f=pd.DataFrame({'a':['x']*5000,'b':['y']*5000})
    monkeypatch.setattr(table_query,'checkpoint',lambda: (_ for _ in ()).throw(JobCancelled()))
    with pytest.raises(JobCancelled):
        table_query.table_page(f,{'search':'needle'}, {})


def test_integer_column_search_fast_path_preserves_exact_nullable_matching():
    import mlstudio.table_query as table_query
    for s in [pd.Series([2**60,2**60+1,-200],dtype='int64'),
              pd.Series([2**60,2**60+1,-200,pd.NA],dtype='Int64')]:
        actual=table_query._search_column(s,'6977')
        expected=s.astype('string').str.contains('6977',case=False,regex=False,na=False).to_numpy(dtype=bool)
        assert np.array_equal(actual,expected)
        assert actual.tolist()==[False,True,False]+([False] if s.hasnans else [])


def test_regression_guard_uses_numeric_evidence_not_class_warnings():
    f=pd.DataFrame({'x':[1.,None,3.],'answer':[10.,100.,30.]})
    r=preview_change(f,'Drop missing rows','x',target='answer',task='regression')['receipt']['target_shift']
    assert r['status']=='numeric' and r['before']['max']==100 and r['after']['max']==30
    assert r['after']['mean']==20 and 'removed_classes' not in r


def test_large_query_rejects_obsolete_completion(tmp_path,monkeypatch):
    from test_bridge import controller_with_data
    app,c,b=controller_with_data(tmp_path)
    c.dataset=DatasetVersions(pd.DataFrame({'x':range(21001)}));c.refresh_data();b.snapshot()
    jobs=[]
    def background(work,done,message):
        c.busy=True;jobs.append((work,done))
    monkeypatch.setattr(c,'background',background);monkeypatch.setattr(b,'publish',lambda:None)
    try:
        b.table_options={'search':'21000'}
        assert b.dataset_state()['table_loading'] and len(jobs)==1
        work,done=jobs[0];value=work()
        b.table_options={'search':'19999'};c.busy=False;done(value)
        assert b._table_key is None
        assert b.dataset_state()['table_loading'] and len(jobs)==2
        work,done=jobs[1];c.busy=False;done(work())
        assert b.dataset_state()['preview']['positions']==[20000]
        assert len(jobs)==2
    finally:c.busy=False;c.close()


def test_cancelled_large_table_search_keeps_filters_and_retries_on_request(tmp_path,monkeypatch):
    from test_bridge import controller_with_data
    app,c,b=controller_with_data(tmp_path);c.dataset=DatasetVersions(pd.DataFrame({'x':range(21001)}));c.refresh_data();b.snapshot()
    jobs=[]
    def background(work,done,message):c.busy=True;jobs.append((work,done))
    monkeypatch.setattr(c,'background',background);monkeypatch.setattr(b,'publish',lambda: b.snapshot())
    try:
        b.table_options={'search':'needle','sort':'x'}
        b.dataset_state();assert len(jobs)==1
        b.on_status('Operation cancelled');c.busy=False
        cancelled=b.dataset_state()
        assert b.table_options=={'search':'needle','sort':'x'}
        assert cancelled['table_cancelled'] and not cancelled['table_loading']
        b.command('table_retry','{}')
        assert len(jobs)==2 and c.busy
    finally:c.busy=False;c.close()


def test_progress_only_matches_current_workflow(tmp_path):
    import json
    from test_bridge import controller_with_data
    app,c,b=controller_with_data(tmp_path)
    signature=b.flow.signature();b.flow.running_signature=signature;c.busy=True
    try:
        b.flow.on_progress(json.dumps({'signature':signature,'node':'1'}))
        assert b.flow.state()['active_node']=='1'
        b.flow.on_progress(json.dumps({'signature':'old-graph','node':'2'}))
        assert b.flow.state()['active_node']=='1'
        c.busy=False
        assert b.flow.state()['active_node'] is None
    finally:c.busy=False;c.close()


def test_driver_exports_carry_periods_and_evidence_scope(tmp_path,monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from test_bridge import controller_with_data
    app,c,b=controller_with_data(tmp_path)
    f=pd.DataFrame({'sales':[10.,20.,30.,5.],'region':['A','B','A','C'],
                    'date':['2026-01-02','2026-01-03','2026-02-01','2026-02-02']})
    c.dataset=DatasetVersions(f)
    r=analyze_business(f,{'measure':'sales','aggregate':'sum','dimension':'region','date':'date'})
    b.business.result=r;b.business.key=b.business.revision()
    try:
        csv=tmp_path/'drivers.csv'
        monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a:(str(csv),''))
        b.business.command('business_export',{'kind':'drivers'})
        saved=pd.read_csv(csv)
        assert 'Previous (2026-01)' in saved and 'Current (2026-02)' in saved
        assert saved.Change.sum()==5
        html=tmp_path/'report.html'
        monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a:(str(html),''))
        b.business.command('business_export',{'kind':'html'})
        assert 'not its cause' in html.read_text(encoding='utf-8') and '2026-02' in html.read_text(encoding='utf-8')
    finally:c.close()
