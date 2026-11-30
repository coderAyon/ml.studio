import numpy as np
import pandas as pd
import pytest
from mlstudio.flow_engine import FlowEngine,CATALOG,LEARNERS
from mlstudio.training import REGRESSION


def data():
    rng=np.random.default_rng(42)
    f=pd.DataFrame({'x':rng.normal(size=120),'z':rng.normal(size=120),'label':[0,1]*60,'category':[' A ','B']*60,'number':['12','15']*60})
    f.loc[3,'x']=np.nan;f.loc[59,'z']=200
    return f


PARAMS={'Filter rows':{'column':'category','value':'A'},'Sample rows':{'rows':30},'Drop missing rows':{'column':'x'},
    'Rename column':{'column':'category','value':'place'},'Convert numeric':{'column':'number'},'Trim whitespace':{'column':'category'},
    'PCA':{'components':2},'Select features':{'k':2},'Discretize':{'bins':4},'Statistics':{},'Outlier review':{},
    'K-Means':{'columns':['x','z'],'clusters':2},'DBSCAN':{'columns':['x','z'],'eps':.5,'min_samples':3},'Hierarchical':{'columns':['x','z'],'clusters':2}}


@pytest.mark.parametrize('kind',list(PARAMS)+sorted(LEARNERS))
def test_every_added_tool_computes_real_outputs_without_mutating_source(kind):
    f=data()
    if kind in REGRESSION:
        f['label'] = 2 + np.arange(len(f)) * .2
    original=f.copy(deep=True)
    g={'nodes':{'1':{'type':'Dataset','position':[0,0],'params':{'source':'workspace'}},
        '2':{'type':kind,'position':[150,0],'params':PARAMS.get(kind,{})}},'edges':[['1','2']]}
    engine=FlowEngine();r=engine.run(g,f,'label','Decision Tree',None,'v0',strict_sources=True)['nodes']['2']
    assert r['status']=='ready',r
    if kind=='Sample rows':assert len(engine.values['2'].frame)==30
    if kind=='Filter rows':assert len(engine.values['2'].frame)==60
    if kind=='Drop missing rows':assert len(engine.values['2'].frame)==119
    if kind=='Trim whitespace':assert engine.values['2'].frame.category.iloc[0]=='A'
    if kind in {'K-Means','DBSCAN','Hierarchical'}:assert 'Cluster' in engine.values['2'].frame and len(engine.values['2'].frame)==120
    if kind in LEARNERS:assert r['model']['metadata']['algorithm']==kind
    if kind in {'PCA','Select features','Discretize'}:assert r['comparison']['cells']
    pd.testing.assert_frame_equal(f,original)


def test_empty_import_does_not_implicitly_use_loaded_workspace_and_sources_are_independent():
    g={'nodes':{'1':{'type':'Dataset','position':[0,0]},'2':{'type':'Dataset','position':[0,150],'params':{'source':'file','path':'b.csv'}}},'edges':[]}
    a=data();b=data().iloc[:40].copy()
    engine=FlowEngine();r=engine.run(g,a,'label','Decision Tree',None,'v0',sources={'2':b},strict_sources=True)
    assert r['nodes']['1']['status']=='waiting' and r['nodes']['2']['rows']==40
    g['nodes']['1']['params']={'source':'workspace'}
    r=engine.run(g,a,'label','Decision Tree',None,'v0',sources={'2':b},strict_sources=True)
    assert r['nodes']['1']['rows']==120 and r['nodes']['2']['rows']==40
    from mlstudio.training import ALGORITHMS
    from mlstudio.workflow import PORTS

    kinds = {row[0] for row in CATALOG}
    assert len(kinds) == len(CATALOG)
    assert set(ALGORITHMS) <= kinds
    assert all(PORTS[name] == ('data', 'result') for name in ALGORITHMS)


def test_dirty_workspace_does_not_block_an_independent_fresh_csv_branch():
    g={'nodes':{'1':{'type':'Dataset','position':[0,0],'params':{'source':'file','path':'fresh.csv'}},'2':{'type':'Decision Tree','position':[150,0]}},'edges':[['1','2']]}
    r=FlowEngine().run(g,data(),'label','Decision Tree',None,'v0',evaluation_error='Undo whole-data imputation',sources={'1':data()},strict_sources=True)
    assert r['nodes']['2']['status']=='ready'


def test_large_unused_workspace_does_not_block_a_small_independent_file():
    g={'nodes':{'1':{'type':'Dataset','position':[0,0],'params':{'source':'file','path':'small.csv'}},'2':{'type':'Dataset','position':[0,150],'params':{'source':'workspace'}}},'edges':[]}
    r=FlowEngine().run(g,pd.DataFrame({'x':range(20001)}),'label','Decision Tree',None,'v0',sources={'1':data()},strict_sources=True)
    assert r['nodes']['1']['rows']==120 and r['nodes']['2']['status']=='error'


def test_cluster_labels_can_flow_to_tables_but_do_not_silently_enter_model_evaluation():
    g={'nodes':{'1':{'type':'Dataset','position':[0,0]},'2':{'type':'K-Means','position':[100,0],'params':{'columns':['x','z']}},'3':{'type':'Data table','position':[200,0]},'4':{'type':'Decision Tree','position':[200,150]}},'edges':[['1','2'],['2','3'],['2','4']]}
    r=FlowEngine().run(g,data(),'label','Decision Tree',None,'v0')['nodes']
    assert r['3']['status']=='ready' and 'Cluster' in r['3']['fields']
    assert r['4']['status']=='error' and 'before clustering' in r['4']['message']


def cross_validation_graph(**params):
    return {'nodes': {
        '1': {'type': 'Dataset', 'position': [0, 0]},
        '2': {'type': 'Prepare training', 'position': [100, 0],
              'params': {'preparation': {'imputation': 'mean'}}},
        '3': {'type': 'Cross-validation', 'position': [200, 0], 'params': params},
    }, 'edges': [['1', '2'], ['2', '3']]}


@pytest.mark.parametrize('protocol', ['random', 'group', 'time'])
def test_workflow_cross_validation_uses_branch_preparation_and_reserves_final_rows(protocol, monkeypatch):
    from mlstudio import research

    frame = data().assign(group=np.repeat(np.arange(20), 6),
                          date=np.repeat(pd.date_range('2026-01-01', periods=20).astype(str), 6))
    original = frame.copy(deep=True)
    fits = []
    build = research.pipeline_for

    def observe(inputs, *args, **kwargs):
        pipeline = build(inputs, *args, **kwargs)
        original_fit = pipeline.fit

        def fit(x, y):
            assert args[-1]['imputation'] == 'mean'
            fits.append((list(x.index), list(x.columns)))
            return original_fit(x, y)

        pipeline.fit = fit
        return pipeline

    monkeypatch.setattr(research, 'pipeline_for', observe)
    g = cross_validation_graph(protocol=protocol, group='group', time_column='date', folds=3,
                               repeats=1, compare_algorithm='KNN')
    engine = FlowEngine()
    result = engine.run(g, frame, 'label', 'Decision Tree', None, 'v0')['nodes']['3']
    assert result['status'] == 'ready', result
    assert result['metrics']['validation'] == protocol
    assert result['metrics']['reserved unscored rows'] == 24
    assert result['metrics']['development rows'] == 96
    assert result['table']['columns'][-3:] == ['Fold 1', 'Fold 2', 'Fold 3']
    assert {row[0] for row in result['table']['data']} == {
        'Majority-class baseline', 'Decision Tree', 'KNN'}
    assert len(fits) == 6 and fits[:3] == fits[3:]
    assert all(len(indices) < 96 for indices, _ in fits)
    session = research.ResearchSession(frame, research.ResearchConfig(
        'label', protocol=protocol, group='group', time_column='date', folds=3, repeats=1))
    assert [indices for indices, _ in fits[:3]] == [train for train, _ in session.folds]
    assert all(not set(indices) & set(session.test_positions) for indices, _ in fits)
    if protocol == 'group':
        assert all('group' not in columns for _, columns in fits)
    if protocol == 'time':
        assert all('date' not in columns and max(indices) < 96 for indices, columns in fits)
    assert not engine.fitted
    assert engine.values['3']['table'] == result['table']
    assert engine.run(g, frame, 'label', 'Decision Tree', None, 'v0')['nodes']['3']['cached']
    changed = engine.run(g, frame, 'label', 'Logistic Regression', None, 'v0')['nodes']['3']
    assert changed['status'] == 'ready' and not changed.get('cached')
    assert 'Logistic Regression' in {row[0] for row in changed['table']['data']}
    pd.testing.assert_frame_equal(frame, original)


def test_workflow_cross_validation_rejects_unsafe_or_invalid_inputs():
    frame = data()
    results = FlowEngine().run(cross_validation_graph(), frame, 'label', 'Decision Tree',
                               None, 'v0', evaluation_error='Preview was fitted on all rows.')
    assert results['nodes']['3']['message'] == 'Preview was fitted on all rows.'
    results = FlowEngine().run(cross_validation_graph(protocol='group', folds=7), frame,
                               'label', 'Decision Tree', None, 'v0')
    assert '2–5 folds' in results['nodes']['3']['message']
    results = FlowEngine().run(cross_validation_graph(compare_algorithm='Ridge'), frame,
                               'label', 'Decision Tree', None, 'v0')
    assert 'matching' in results['nodes']['3']['message']


def test_workflow_cross_validation_reports_regression_rmse_and_training_mean_baseline():
    result = FlowEngine().run(cross_validation_graph(folds=2, repeats=2), data(), 'z',
                              'Ridge', None, 'v0')['nodes']['3']
    assert result['status'] == 'ready', result
    assert result['metrics']['metric'] == 'RMSE'
    assert result['table']['columns'][1] == 'Mean RMSE'
    assert result['table']['data'][1][0] == 'Training-mean baseline'
    assert all(row[1] >= 0 and row[3] == 4 for row in result['table']['data'])


def evaluation_graph(evaluation_kind='External evaluation'):
    return {'nodes': {
        '1': {'type': 'Dataset', 'position': [0, 0], 'params': {'source': 'workspace'}},
        '2': {'type': 'Decision Tree', 'position': [100, 0]},
        '3': {'type': 'Dataset', 'position': [0, 150], 'params': {'source': 'file', 'path': 'test.csv'}},
        '4': {'type': evaluation_kind, 'position': [200, 0]},
    }, 'edges': [['1', '2'], ['3', '4', 'output', 'data'], ['2', '4', 'output', 'model']]}


def test_workflow_named_ports_keep_prediction_csv_full_and_training_source_intact():
    frame = pd.DataFrame({'x': range(120), 'label': ['early'] * 60 + ['late'] * 60})
    scoring = pd.DataFrame({'x': [200, -2], 'prediction': ['original', 'values'], 'id': ['p1', 'p2']})
    old = scoring.copy(deep=True)
    engine = FlowEngine()
    result = engine.run(evaluation_graph('Prediction'), frame, 'label', 'Decision Tree', None, 'v0',
                        sources={'3': scoring}, strict_sources=True)['nodes']['4']
    assert result['status'] == 'ready', result
    assert result['fields'][:4] == ['x', 'prediction', 'id', '_prediction']
    assert engine.values['4'].frame['_prediction'].tolist() == ['late', 'early']
    assert 'probability_late' in engine.values['4'].frame
    assert engine.values['4'].evaluation_error
    pd.testing.assert_frame_equal(scoring, old)


def test_external_workflow_scores_supplied_test_data_and_rejects_reused_rows():
    frame = pd.DataFrame({'x': range(120), 'label': ['early'] * 60 + ['late'] * 60})
    scoring = pd.DataFrame({'x': [200, -2, 201, -1], 'label': ['late', 'early', 'late', 'early']})
    graph = evaluation_graph()
    result = FlowEngine().run(graph, frame, 'label', 'Decision Tree', None, 'v0',
                              sources={'3': scoring}, strict_sources=True)['nodes']['4']
    assert result['status'] == 'ready', result
    assert result['metrics']['Accuracy'] == 1
    assert result['metrics']['Precision (weighted)'] == result['metrics']['Recall (weighted)'] == 1
    assert result['metrics']['Test records'] == 4
    assert result['per_class']['data'][0][1:] == [1, 1, 1, 2]
    reused = FlowEngine().run(graph, frame, 'label', 'Decision Tree', None, 'v0',
                              sources={'3': frame.iloc[::3]}, strict_sources=True)['nodes']['4']
    assert reused['status'] == 'error' and 'overlap' in reused['message']


def test_workflow_external_regression_reports_scores_and_partial_overlap():
    frame = pd.DataFrame({'x': range(120), 'y': np.arange(120) * 3})
    scoring = pd.DataFrame({'x': [-4, 2, 200], 'actual': [-12, 6, 600]})
    graph = evaluation_graph()
    graph['nodes']['2']['type'] = 'Linear Regression'
    graph['nodes']['4']['params'] = {'target': 'actual'}
    score = FlowEngine().run(graph, frame, 'y', 'Linear Regression', None, 'v0',
                             sources={'3': scoring}, strict_sources=True)['nodes']['4']
    assert score['status'] == 'ready', score
    assert score['metrics']['RMSE'] == pytest.approx(0)
    assert score['confusion'] is None and score['per_class'] is None
    assert '1 shared feature row' in score['note']


def test_named_ports_validate_direction_capacity_and_preserve_legacy_edges(tmp_path):
    from mlstudio.flow_engine import validate_flow
    from mlstudio.workflow import Graph

    payload = evaluation_graph()
    original = validate_flow(payload)
    saved = tmp_path / 'workflow.json'
    original.save(saved)
    assert Graph.load(saved).edges == payload['edges']

    payload['edges'][-1] = ['2', '4', 'output', 'data']
    with pytest.raises(ValueError, match='Incompatible'):
        validate_flow(payload)
    payload['edges'][-1] = ['2', '4']
    with pytest.raises(ValueError, match='named'):
        validate_flow(payload)
    payload['edges'][-1] = ['2', '4', 'output', 'model']
    payload['edges'].append(['1', '4', 'output', 'data'])
    with pytest.raises(ValueError, match='at most'):
        validate_flow(payload)


@pytest.mark.parametrize('size', [6, 120])
def test_workflow_fit_uses_all_training_rows_before_external_scoring(size):
    frame = pd.DataFrame({'x': range(size), 'label': ['early'] * (size // 2) + ['late'] * (size // 2)})
    test_frame = pd.DataFrame({'x': [200, -2], 'label': ['late', 'early']})
    graph = evaluation_graph()
    graph['nodes']['2']['type'] = 'Fit model'
    engine = FlowEngine()
    nodes = engine.run(graph, frame, 'label', 'Decision Tree', None, 'v0',
                       sources={'3': test_frame}, strict_sources=True)['nodes']
    assert nodes['2']['status'] == nodes['4']['status'] == 'ready', nodes
    assert nodes['2']['kind'] == 'fitted_model'
    assert nodes['2']['training_rows'] == len(frame)
    assert engine.values['2'].pipeline.named_steps['model'].tree_.n_node_samples[0] == len(frame)
    assert nodes['4']['metrics']['Accuracy'] == 1
    assert not engine.fitted
    graph['nodes']['4']['type'] = 'Confusion matrix'
    graph['edges'] = [['1', '2'], ['2', '4']]
    with pytest.raises(ValueError, match='Incompatible'):
        engine.run(graph, frame, 'label', 'Decision Tree', None, 'v0')


@pytest.mark.parametrize('protocol,column', [('random', ''), ('group', 'entity'), ('time', 'date')])
def test_split_output_ports_route_disjoint_rows_and_prevent_training_on_reserved_test(protocol, column):
    frame = data().assign(x=np.arange(120), entity=np.repeat(np.arange(20), 6),
                          date=np.repeat(pd.date_range('2026-01-01', periods=20).astype(str), 6))
    graph = {'nodes': {
        '1': {'type': 'Dataset', 'position': [0, 0]},
        '2': {'type': 'Split data', 'position': [100, 0],
              'params': {'protocol': protocol, 'split_column': column}},
        '3': {'type': 'Decision Tree', 'position': [200, 0]},
        '4': {'type': 'Data table', 'position': [200, 150]},
        '5': {'type': 'KNN', 'position': [300, 0]},
        '6': {'type': 'External evaluation', 'position': [300, 150]},
    }, 'edges': [['1', '2'], ['2', '3', 'train', 'input'], ['2', '4', 'test', 'input'],
                 ['4', '5'], ['3', '6', 'output', 'model'], ['4', '6', 'output', 'data']]}
    engine = FlowEngine()
    nodes = engine.run(graph, frame, 'label', 'Decision Tree', None, 'v0')['nodes']
    assert nodes['2']['status'] == nodes['3']['status'] == 'ready', nodes
    train, test = (engine.values['2'][port].frame for port in ('train', 'test'))
    assert set(train['x']).isdisjoint(test['x'])
    assert len(train) + len(test) == len(frame)
    assert nodes['5']['status'] == 'error' and 'reserved' in nodes['5']['message']
    assert nodes['6']['status'] == 'ready' and nodes['6']['metrics']['Test records'] == len(test)
    if column:
        assert column not in nodes['3']['model']['metadata']['features']
        train_units = frame.loc[train.index, column]
        assert set(train_units).isdisjoint(test[column])
        if protocol == 'time':
            assert train_units.max() < test[column].min()


@pytest.mark.parametrize('kind',['K-Means','DBSCAN','Hierarchical'])
@pytest.mark.parametrize('columns',[None,[]],ids=['omitted-columns','empty-columns'])
def test_default_clustering_inputs_recompute_when_selected_target_changes(kind,columns,monkeypatch):
    from mlstudio import clustering
    selected=[];study=clustering.study
    def record_study(frame,columns,*args,**kwargs):
        selected.append(list(columns))
        return study(frame,columns,*args,**kwargs)
    monkeypatch.setattr(clustering,'study',record_study)
    params={'clusters':2,'min_samples':3}
    if columns is not None:params['columns']=columns
    g={'nodes':{'1':{'type':'Dataset','position':[0,0]},
        '2':{'type':kind,'position':[100,0],'params':params}},'edges':[['1','2']]}
    engine=FlowEngine();f=data()
    first=engine.run(g,f,'label','Decision Tree',None,'v0')
    assert first['nodes']['2']['status']=='ready',first
    assert selected==[['x','z']]

    result=engine.run(g,f,'z','Decision Tree',None,'v0')
    assert result['nodes']['2']['status']=='ready',result
    assert result['computed']==1 and result['cached']==1
    assert result['nodes']['1']['cached']
    assert selected==[['x','z'],['x','label']]


@pytest.mark.parametrize('kind',['K-Means','DBSCAN','Hierarchical'])
def test_explicit_clustering_inputs_reuse_cache_when_selected_target_changes(kind,monkeypatch):
    from mlstudio import clustering
    selected=[];study=clustering.study
    def record_study(frame,columns,*args,**kwargs):
        selected.append(list(columns))
        return study(frame,columns,*args,**kwargs)
    monkeypatch.setattr(clustering,'study',record_study)
    g={'nodes':{'1':{'type':'Dataset','position':[0,0]},
        '2':{'type':kind,'position':[100,0],'params':{'columns':['x','z'],'clusters':2,'min_samples':3}}},'edges':[['1','2']]}
    engine=FlowEngine();f=data()
    first=engine.run(g,f,'label','Decision Tree',None,'v0')
    assert first['nodes']['2']['status']=='ready',first
    clustered=engine.values['2']

    result=engine.run(g,f,'z','Decision Tree',None,'v0')
    assert result['computed']==0 and result['cached']==2
    assert result['nodes']['2']['cached']
    assert engine.values['2'] is clustered
    assert selected==[['x','z']]


def test_file_cache_invalidation_preserves_an_unrelated_branch():
    g={'nodes':{'1':{'type':'Dataset','position':[0,0],'params':{'source':'file','path':'one.csv'}},'2':{'type':'Dataset','position':[0,100],'params':{'source':'file','path':'two.csv'}}},'edges':[]}
    engine=FlowEngine();a=data();b=data().iloc[:40]
    key={'workspace':'v0','files':{'1':'a0','2':'b0'}}
    engine.run(g,a,'label','Decision Tree',None,key,sources={'1':a,'2':b},strict_sources=True)
    key['files']['1']='a1'
    r=engine.run(g,a,'label','Decision Tree',None,key,sources={'1':a.iloc[:70],'2':b},strict_sources=True)
    assert r['computed']==1 and r['cached']==1
    assert r['nodes']['1']['rows']==70 and r['nodes']['2']['rows']==40
