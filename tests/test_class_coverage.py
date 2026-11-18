import json
from zipfile import ZipFile

import pandas as pd

from mlstudio.research import ResearchConfig, ResearchSession
from mlstudio.research_export import export_pack, replay_pack
from mlstudio.result_brief import brief_html
from mlstudio.training import train


def test_guided_holdout_reports_an_unrepresented_class():
    frame = pd.DataFrame({'x': range(20), 'y': ['common'] * 18 + ['rare'] * 2})
    result = train(frame, 'y', 'Decision Tree', test_size=.1)
    assert result.metrics['Accuracy'] == 1
    assert result.metrics['Macro F1'] is None
    assert result.metrics['Balanced accuracy'] is None
    assert result.metrics['Per-class report']['rare']['support'] == 0
    coverage = result.metadata['class_coverage']
    assert coverage['rows'] == [
        {'label': 'common', 'training': 16, 'evaluation': 2},
        {'label': 'rare', 'training': 2, 'evaluation': 0},
    ]
    assert coverage['warning'] in result.metadata['warnings']
    assert coverage['warning'] in brief_html(result)


def test_research_final_metrics_report_a_missing_class_without_changing_time_split():
    labels = ['A', 'B'] * 12 + ['A'] * 6
    frame = pd.DataFrame({
        'when': pd.date_range('2020-01-01', periods=30).astype(str),
        'x': [label == 'B' for label in labels],
        'y': labels,
    })
    session = ResearchSession(frame, ResearchConfig('y', protocol='time', time_column='when', folds=2))
    session.compare(['Decision Tree'])
    result = session.evaluate_final('Decision Tree', 'baseline')
    assert session.test_positions == list(range(24, 30))
    assert result['metrics']['Accuracy'] == 1
    assert result['metrics']['Macro F1'] is None
    assert result['metrics']['Balanced accuracy'] is None
    assert result['per_class']['B']['support'] == 0
    assert result['class_coverage']['rows'] == [
        {'label': 'A', 'training': 12, 'evaluation': 6},
        {'label': 'B', 'training': 12, 'evaluation': 0},
    ]
    assert result['class_coverage']['warning']


def test_research_fold_coverage_is_reported_and_replayed(tmp_path):
    labels = ['A', 'B'] * 4 + ['A'] * 8 + ['A', 'B'] * 7
    frame = pd.DataFrame({
        'when': pd.date_range('2020-01-01', periods=30).astype(str),
        'x': [label == 'B' for label in labels],
        'y': labels,
    })
    session = ResearchSession(frame, ResearchConfig('y', protocol='time', time_column='when', folds=2))
    comparison = session.compare(['Decision Tree'])
    assert comparison['models'][0]['scores'] == [None, 1.0]
    assert comparison['models'][0]['mean'] == 1.0
    assert comparison['scored_folds'] == 1
    assert comparison['fold_coverage'][0]['warning']

    path = tmp_path / 'research.zip'
    export_pack(path, session, {})
    unpacked = tmp_path / 'replay'
    with ZipFile(path) as archive:
        archive.extractall(unpacked)
    results = json.loads((unpacked / 'results.json').read_text(encoding='utf-8'))
    assert results['comparison']['scored_folds'] == 1
    replay = replay_pack(unpacked)
    assert replay['comparison']['fold_coverage'] == comparison['fold_coverage']


def test_group_cv_reports_unlearnable_class_folds_instead_of_crashing():
    groups = pd.Series([group for group in range(10) for _ in range(3)])
    labels = ['B' if group in {1, 8} else 'A' for group in groups]
    frame = pd.DataFrame({'group': groups, 'x': range(30), 'y': labels})
    session = ResearchSession(frame, ResearchConfig('y', protocol='group', group='group', folds=3, repeats=1))

    result = session.compare(['Decision Tree'])

    assert result['scored_folds'] == 0
    assert result['models'][0]['scores'] == [None, None, None]
    assert all(row['training'] == 0 for fold in result['fold_coverage'] for row in fold['rows'] if row['label'] == 'B')
    assert result['models'][0]['mean'] is None
