import json
import numpy as np
import pandas as pd
import pytest
from mlstudio.dataset_visuals import build_chart,detect_outliers


def data():
    return pd.DataFrame({'x':[1.,2.,3.,4.]*10+[100.,np.nan],
                         'y':[2.,4.,6.,8.]*10+[200.,12.],
                         'group':['A','B']*21})


def test_outlier_rules_count_exact_positions_and_exclude_missing_infinity():
    frame=data();frame.loc[0,'y']=np.inf
    for rule in ['iqr','zscore']:
        mask,fields=detect_outliers(frame,['x','y'],rule)
        assert np.flatnonzero(mask).tolist()==[40]
        assert fields[0]['finite_count']==41
        assert fields[1]['infinite_count']==1
    mask,_=detect_outliers(pd.DataFrame({'x':[4.,4.,np.nan]}),['x'],'zscore')
    assert not mask.any()
    with pytest.raises(ValueError):detect_outliers(frame,['group'])


@pytest.mark.parametrize('kind,columns',[('scatter',['x','y']),('histogram',['x']),('box',['x','y']),('bar',[])])
def test_customized_charts_are_real_and_preserve_source(kind,columns):
    frame=data();before=frame.copy(deep=True)
    result,figure=build_chart(frame,{'kind':kind,'columns':columns,'group':'group','title':'My chart',
                                    'xlabel':'Horizontal','ylabel':'Vertical','color':'teal','bins':8})
    assert (figure._suptitle.get_text() if kind=='box' else figure.axes[0].get_title())=='My chart'
    assert figure.axes[0].get_xlabel()=='Horizontal'
    assert result['table']['data']
    json.dumps(result,allow_nan=False)
    if kind=='histogram':assert sum(row[2] for row in result['table']['data'])==41
    if kind=='bar':assert result['table']['data']==[['A',21.],['B',21.]]
    if kind=='scatter':assert result['outliers']['preview']['data'][0]==[41,100.,200.]
    pd.testing.assert_frame_equal(frame,before)


def test_boxplot_independent_scales_keep_each_distribution_visible_and_flag_extremes():
    frame=pd.DataFrame({
        'small units':[float(v) for v in range(1,20)]+[900.],
        'large units':[float(v*1000) for v in range(1,20)]+[9_000_000.],
        'constant':[5.]*20,
        'empty':[np.nan]*20,
    })
    before=frame.copy(deep=True)
    result,figure=build_chart(frame,{'kind':'box','columns':list(frame.columns),'show_outliers':True})

    assert len(figure.axes)==4
    assert figure._suptitle.get_text()=='Box plot'
    assert all(len(ax.get_yticks())==0 for ax in figure.axes)
    assert figure.axes[0].get_xlim()[1]<900
    assert figure.axes[1].get_xlim()[1]<9_000_000
    assert any('above scale' in text.get_text() for text in figure.axes[0].texts)
    assert any('No finite values' in text.get_text() for text in figure.axes[3].texts)
    assert result['outliers']['preview']['data'][0][1:3]==[900.,9_000_000.]
    assert 'Independent-scale' in result['protocol']
    pd.testing.assert_frame_equal(frame,before)


def test_boxplot_shared_scale_is_explicit_and_still_supported():
    frame=pd.DataFrame({'small':[1.,2.,3.,4.,900.], 'large':[1000.,2000.,3000.,4000.,9_000_000.]})
    result,figure=build_chart(frame,{'kind':'box','columns':['small','large'],'box_scale':'shared'})
    assert len(figure.axes)==1
    assert figure.axes[0].get_ylim()[1]>9_000_000
    assert 'Shared-scale' in result['protocol']


@pytest.mark.parametrize('method',['pearson','spearman','kendall'])
def test_correlation_variants_report_coefficients_and_pair_counts(method):
    frame=pd.DataFrame({'x':[1.,2.,3.,4.,np.nan],'y':[2.,4.,6.,8.,10.], 'constant':[1.]*5})
    result,figure=build_chart(frame,{'kind':'correlation','columns':['x','y','constant'],'correlation':method})
    assert result['table']['data'][0][2]==pytest.approx(1.)
    assert result['support']['data'][0][2]==4
    assert result['pairs']['data'][0]==['x','y',pytest.approx(1.),4]
    assert result['table']['data'][0][3] is None
    json.dumps(result,allow_nan=False)


def test_bridge_exports_flagged_rows_and_invalidates_on_version_change(tmp_path,monkeypatch):
    from test_bridge import controller_with_data
    from mlstudio.data import DatasetVersions,Transformation
    from PySide6.QtWidgets import QFileDialog
    app,c,b=controller_with_data(tmp_path)
    c.dataset=DatasetVersions(data());c.refresh_data();b.snapshot()
    b.command('dataset_visual_chart',json.dumps({'kind':'scatter','columns':['x','y']}))
    assert b.snapshot()['dataset_visuals']['outliers']['count']==1
    assert b.dataset_visual_result['chart'].startswith('data:image/svg+xml;base64,')
    for fmt in ['png','svg','csv','outliers']:
        path=tmp_path/('export-'+fmt+('.csv' if fmt=='outliers' else '.'+fmt))
        monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,p=path:(str(p),''))
        b.command('dataset_visual_export',json.dumps({'format':fmt}))
        assert path.exists() and path.stat().st_size>30
        if fmt=='outliers':assert pd.read_csv(path)['active_row'].tolist()==[41]
    b.command('dataset_visual_chart',json.dumps({'kind':'correlation','columns':['x','y'],'correlation':'spearman'}))
    path=tmp_path/'pairs.csv';monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a:(str(path),''))
    b.command('dataset_visual_export','{"format":"correlation_pairs"}')
    assert len(pd.read_csv(path))==1
    c.dataset.apply(Transformation('Remove duplicates',[]))
    assert b.snapshot()['dataset_visuals'] is None
    c.close()


def test_invalid_customization_rejected():
    for cfg in [{'kind':'scatter','columns':['x','x']},{'kind':'histogram','columns':['x'],'bins':1},
                {'kind':'correlation','columns':['x','y'],'correlation':'magic'},
                {'kind':'scatter','columns':['x','y'],'opacity':2},
                {'kind':'box','columns':['x'],'box_scale':'per dataset'}]:
        with pytest.raises(ValueError):build_chart(data(),cfg)


def test_scatter_uses_export_axis_limits_and_labels_for_close_large_values():
    frame = pd.DataFrame({'reading': 1e9 + np.arange(12) * .01, 'constant': [4.] * 12})
    result, figure = build_chart(frame, {'kind': 'scatter', 'columns': list(frame)})
    exported = figure.axes[0]
    for name, axis in [('x', exported.xaxis), ('y', exported.yaxis)]:
        scale = result['interactive']['axes'][name]
        assert scale['limits'] == pytest.approx(axis.get_view_interval())
        low, high = scale['limits']
        assert low < high
        assert [tick[0] for tick in scale['ticks']] == pytest.approx(
            [value for value in axis.get_majorticklocs() if low <= value <= high])
        labels = [tick[1] for tick in scale['ticks']]
        assert len(set(labels)) == len(labels) and len(labels) > 1
    assert result['interactive']['axes']['x']['offset']
    json.dumps(result['interactive']['axes'], allow_nan=False)


def test_histogram_median_and_interactive_flags_are_actual_data_evidence():
    result, figure = build_chart(data(), {'kind':'histogram','columns':['x'],'show_outliers':False})
    median = next(line for line in figure.axes[0].lines if line.get_label().startswith('Median'))
    assert median.get_xdata()[0] == data().x.median()
    result, _ = build_chart(data(), {'kind':'scatter','columns':['x','y']})
    assert result['interactive']['flagged_positions'] == [40]
    hidden, _ = build_chart(data(), {'kind':'scatter','columns':['x','y'],'show_outliers':False})
    assert hidden['interactive']['flagged_positions'] == [] and hidden['outliers']['count'] == 1


def test_undefined_correlation_cells_are_not_rendered_as_zero():
    f = pd.DataFrame({'x':[1.,2.,3.], 'constant':[1.]*3})
    report, figure = build_chart(f, {'kind':'correlation','columns':['x','constant']})
    assert report['table']['data'][0][2] is None
    assert any(text.get_text() == '—' for text in figure.axes[0].texts)
    assert np.ma.getmaskarray(figure.axes[0].images[0].get_array())[0,1]


def test_missingness_map_uses_bounded_sample_and_exact_full_dataset_counts():
    frame = pd.DataFrame({
        "category": ["A"] * 350,
        "measurement": [1.0] * 350,
    })
    frame.loc[range(0, 350, 35), "category"] = None
    frame.loc[[0, 17, 349], "measurement"] = np.nan
    before = frame.copy(deep=True)

    result, figure = build_chart(frame, {"kind": "missing", "columns": ["category", "measurement"]})

    positions = np.linspace(0, len(frame) - 1, 300, dtype=np.int64)
    expected = frame.iloc[positions][["category", "measurement"]].isna().to_numpy(dtype=np.uint8)
    image = np.asarray(figure.axes[0].images[0].get_array())
    assert result["kind"] == "missing"
    assert result["missingness"] == {
        "total_missing": 13,
        "total_cells": 700,
        "percent_missing": pytest.approx(13 / 700 * 100),
        "sampled_rows": 300,
        "sampled_first_row": 1,
        "sampled_last_row": 350,
    }
    assert result["table"]["data"] == [["category", 10, pytest.approx(10 / 350 * 100), 340],
                                       ["measurement", 3, pytest.approx(3 / 350 * 100), 347]]
    np.testing.assert_array_equal(image, expected)
    assert result["outliers"]["count"] == 0
    pd.testing.assert_frame_equal(frame, before)


def test_missingness_map_rejects_too_many_columns():
    frame = pd.DataFrame({f"c{i}": [None, 1] for i in range(41)})
    with pytest.raises(ValueError, match="1–40 columns"):
        build_chart(frame, {"kind": "missing", "columns": list(frame.columns)})
