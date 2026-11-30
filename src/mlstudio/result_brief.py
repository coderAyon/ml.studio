"""Concise, escaped result briefs and tabular PDF exports from fitted run evidence."""
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path


_REGRESSION_ORDER = (
    'RMSE',
    'MAE',
    'MSE',
    'R2',
    'Adjusted R2',
    'MAPE',
    'Explained variance',
)
_CLASSIFICATION_ORDER = (
    'Accuracy',
    'Precision (weighted)',
    'Recall (weighted)',
    'F1 (weighted)',
    'Balanced accuracy',
    'Macro F1',
    'ROC-AUC',
    'ROC-AUC (weighted OVR)',
    'Average precision',
    'Log loss',
    'MCC',
    "Cohen's kappa",
)
_METRIC_LABELS = {'R2': 'R²', 'Adjusted R2': 'Adjusted R²'}
_METRIC_UNITS = {
    'MAE': 'Target units',
    'MSE': 'Squared target units',
    'RMSE': 'Target units',
    'R2': 'Unitless',
    'Adjusted R2': 'Unitless',
    'MAPE': 'Percent',
    'Explained variance': 'Unitless',
}


def _unpack_result(result):
    if result is None:
        raise ValueError('Train or open a fitted model before creating a result brief.')
    if isinstance(result, dict):
        metrics = result.get('metrics')
        metadata = result.get('metadata')
        holdout = result.get('holdout_predictions')
    else:
        metrics = getattr(result, 'metrics', None)
        metadata = getattr(result, 'metadata', None)
        holdout = getattr(result, 'holdout_predictions', None)
    if not isinstance(metrics, dict) or not isinstance(metadata, dict):
        raise ValueError('The selected run has incomplete evaluation metrics or metadata.')
    return metrics, metadata, holdout


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def result_brief(result):
    metrics, metadata, _ = _unpack_result(result)
    diagnostic = metadata.get('diagnostics', {})
    baseline = diagnostic.get('baseline', {})
    metric = baseline.get('metric') or ('RMSE' if 'RMSE' in metrics else 'Accuracy')
    number = lambda value: float(value) if _finite_number(value) else None
    score = number(metrics.get(metric))
    reference = number(baseline.get('value'))
    improvement = (
        None
        if score is None or reference is None
        else reference - score if metric == 'RMSE' else score - reference
    )
    return {
        'algorithm': metadata.get('algorithm'),
        'target': metadata.get('target'),
        'metric': metric,
        'score': score,
        'baseline': reference,
        'baseline_name': baseline.get('name'),
        'improvement': improvement,
        'training_rows': metadata.get('training_rows'),
        'test_rows': metadata.get('test_rows'),
        'input_count': len(metadata.get('features', [])),
        'protocol': metadata.get('protocol'),
        'fingerprint': metadata.get('dataset_fingerprint'),
        'preparation': metadata.get('preparation', {}),
        'metrics': metrics,
        'warnings': metadata.get('warnings', []),
        'interpretation': (
            'A positive improvement beats the simple baseline on this same holdout. '
            'Repeated choices after viewing it need new independent final-test data.'
        ),
    }


def brief_html(result):
    brief = result_brief(result)
    esc = lambda value: html.escape(str(value))
    facts = [
        ('Method', brief['algorithm']),
        ('Outcome', brief['target']),
        ('Protocol', brief['protocol']),
        ('Training records', brief['training_rows']),
        ('Held-out records', brief['test_rows']),
        ('Input columns', brief['input_count']),
        (brief['metric'], brief['score']),
        ('Baseline', brief['baseline']),
        ('Improvement over baseline', brief['improvement']),
    ]
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>ML Studio · Result brief</title>'
        '<style>body{font:15px system-ui;color:#26334a;max-width:900px;margin:48px auto;padding:0 24px}'
        'h1{font-size:28px}table{border-collapse:collapse;width:100%}'
        'td,th{padding:12px;text-align:left;border-bottom:1px solid #d7dfeb}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f5fa;padding:18px}'
        'li{margin:8px 0}</style></head><body>'
        '<h1>ML Studio · Result brief</h1>'
        '<p>Evidence from the fitted model run. Current workspace contents are not substituted for its training dataset.</p>'
        '<table>'
        + ''.join(
            '<tr><th>' + esc(k) + '</th><td>' + esc(v if v is not None else 'Not available') + '</td></tr>'
            for k, v in facts
        )
        + '</table>'
        + '<p>' + esc(brief['interpretation']) + '</p>'
        + '<h2>Checks to explain</h2><ul>'
        + ''.join('<li>' + esc(w) + '</li>' for w in brief['warnings'])
        + '</ul><h2>Metrics</h2><pre>'
        + esc(json.dumps(brief['metrics'], indent=2, ensure_ascii=False))
        + '</pre><h2>Training preparation</h2><pre>'
        + esc(json.dumps(brief['preparation'], indent=2, ensure_ascii=False))
        + '</pre><p>Training dataset fingerprint: ' + esc(brief['fingerprint']) + '</p></body></html>'
    )


def _ordered_metrics(metrics, regression):
    order = _REGRESSION_ORDER if regression else _CLASSIFICATION_ORDER
    items = [
        (key, metrics[key])
        for key in order
        if key in metrics and (_finite_number(metrics[key]) or metrics[key] is None)
    ]
    seen = {key for key, _ in items}
    for key, value in metrics.items():
        if key not in seen and _finite_number(value):
            items.append((key, value))
    return items


def _format_number(value):
    if not _finite_number(value):
        return '—' if value is None else html.escape(str(value))
    if value != 0 and (abs(value) >= 1e8 or abs(value) < 1e-4):
        return f'{value:.4e}'
    formatted = f'{value:,.4f}'.rstrip('0').rstrip('.')
    return '0' if formatted == '-0' else formatted


def _format_metric(value, regression, key):
    if value is None:
        return 'Unavailable'
    if not _finite_number(value):
        return 'N/A'
    if (regression and key != 'MAPE') or key in {'Log loss', 'MCC', "Cohen's kappa"}:
        return _format_number(value)
    return f'{value * 100:.1f}%'


def result_report_html(result, *, selected_metrics=None, holdout_rows=None):
    """Build an escaped, table-structured HTML report suitable for PDF printing."""
    metrics, metadata, stored_holdout = _unpack_result(result)
    brief = result_brief(result)
    regression = 'RMSE' in metrics
    esc = lambda value: html.escape(str(value))

    all_metrics = _ordered_metrics(metrics, regression)
    if selected_metrics is not None:
        chosen = [str(name) for name in selected_metrics]
        chosen_set = set(chosen)
        shown_metrics = [(key, val) for key, val in all_metrics if key in chosen_set]
        if not shown_metrics:
            shown_metrics = all_metrics
            metric_note = f'All {len(all_metrics)} available holdout metrics.'
        else:
            metric_note = f'Showing {len(shown_metrics)} selected of {len(all_metrics)} available holdout metrics.'
    else:
        shown_metrics = all_metrics
        metric_note = f'Showing all {len(all_metrics)} available holdout metrics.'

    title_name = (metadata.get('display_name') or '').strip()
    algorithm_title = metadata.get('algorithm', 'Trained model')
    heading_title = f'{title_name} ({algorithm_title})' if title_name and title_name != algorithm_title else algorithm_title
    generated = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

    prep_mode = (
        'Full-data cleaning (exploratory)'
        if metadata.get('exploratory_cleaning') is True
        else 'Training-only preprocessing'
    )
    baseline = metadata.get('diagnostics', {}).get('baseline', {})
    baseline_text = (
        f"{baseline.get('name', 'Baseline')}: "
        f"{_format_metric(baseline.get('value'), regression, baseline.get('metric', ''))}"
        if baseline
        else 'Not available'
    )
    features = metadata.get('features') or []
    overview_rows = [
        ('Algorithm', algorithm_title, 'Target Column', metadata.get('target') or '—'),
        ('Validation Protocol', metadata.get('protocol') or 'Holdout evaluation', 'Preprocessing', prep_mode),
        ('Training Rows', f"{int(metadata.get('training_rows') or 0):,}", 'Held-out Test Rows', f"{int(metadata.get('test_rows') or 0):,}"),
        ('Input Features', f'{len(features)} columns', 'Training Time', f"{float(metadata.get('seconds') or 0):.2f} s"),
        ('Random Seed', str(metadata.get('seed', '—')), 'Baseline Reference', baseline_text),
    ]

    overview_table = (
        '<table class="grid" width="100%">'
        '<thead><tr><th>Property</th><th>Value</th><th>Property</th><th>Value</th></tr></thead>'
        '<tbody>'
        + ''.join(
            f'<tr><th>{esc(k1)}</th><td>{esc(v1)}</td><th>{esc(k2)}</th><td>{esc(v2)}</td></tr>'
            for k1, v1, k2, v2 in overview_rows
        )
        + '</tbody></table>'
    )

    metric_rows_html = ''.join(
        f'<tr><th>{esc(_METRIC_LABELS.get(key, key))}</th>'
        f'<td class="num"><b>{esc(_format_metric(value, regression, key))}</b></td>'
        f'<td>{esc(_METRIC_UNITS.get(key, "Score (higher is better)" if key != "Log loss" else "Loss (lower is better)") if regression or key in _METRIC_UNITS else ("Loss (lower is better)" if key == "Log loss" else "Score"))}</td></tr>'
        for key, value in shown_metrics
    )
    metrics_table = (
        f'<p class="caption">{esc(metric_note)}</p>'
        '<table class="grid" width="100%">'
        '<thead><tr><th>Metric</th><th class="num">Value</th><th>Interpretation / Unit</th></tr></thead>'
        f'<tbody>{metric_rows_html}</tbody></table>'
    )

    confusion_html = ''
    matrix = metrics.get('Confusion matrix')
    if isinstance(matrix, list) and matrix:
        labels = metrics.get('Class labels') or [str(i) for i in range(len(matrix))]
        confusion_html = (
            '<div class="section"><h2>Confusion Matrix</h2>'
            '<p class="caption">Rows represent actual classes; columns represent predicted classes.</p>'
            '<table class="grid" width="100%">'
            '<thead><tr><th>Actual \\ Predicted</th>'
            + ''.join(f'<th class="num">{esc(lbl)}</th>' for lbl in labels)
            + '</tr></thead><tbody>'
            + ''.join(
                f'<tr><th>{esc(labels[i] if i < len(labels) else i)}</th>'
                + ''.join(
                    f'<td class="num{" diag" if i == j else ""}">{int(val):,}</td>'
                    for j, val in enumerate(row)
                )
                + '</tr>'
                for i, row in enumerate(matrix)
            )
            + '</tbody></table></div>'
        )

    per_class_html = ''
    report = metrics.get('Per-class report') or {}
    if isinstance(report, dict) and report:
        labels = metrics.get('Class labels') or [
            key for key in report if key not in {'accuracy', 'macro avg', 'weighted avg'}
        ]
        class_rows = [
            (lbl, report[lbl])
            for lbl in labels
            if isinstance(report.get(lbl), dict) and 'precision' in report[lbl]
        ]
        if class_rows:
            per_class_html = (
                '<div class="section"><h2>Per-Class Performance</h2>'
                '<table class="grid" width="100%">'
                '<thead><tr><th>Class</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1-Score</th><th class="num">Support</th></tr></thead>'
                '<tbody>'
                + ''.join(
                    f'<tr><th>{esc(lbl)}</th>'
                    f'<td class="num">{esc(_format_metric(row.get("precision"), False, "precision"))}</td>'
                    f'<td class="num">{esc(_format_metric(row.get("recall"), False, "recall"))}</td>'
                    f'<td class="num">{esc(_format_metric(row.get("f1-score"), False, "f1"))}</td>'
                    f'<td class="num">{int(row.get("support") or 0):,}</td></tr>'
                    for lbl, row in class_rows
                )
                + '</tbody></table></div>'
            )

    rows_source = holdout_rows
    if rows_source is None:
        rows_source = stored_holdout
    if rows_source is None:
        diag_records = metadata.get('diagnostics', {}).get('records') or []
        rows_source = [
            [rec.get('csv_row'), rec.get('actual'), rec.get('predicted')]
            for rec in diag_records
        ]

    predictions_html = ''
    if rows_source:
        rows_sorted = sorted(rows_source, key=lambda r: (r[0] is None, r[0] or 0))
        preview_limit = 40
        sample = rows_sorted[:preview_limit]
        page_break = ' style="page-break-before:always;"' if (confusion_html or per_class_html) else ''
        predictions_html = (
            f'<div class="section"{page_break}><h2>Holdout Test Predictions</h2>'
            f'<p class="caption">Showing {len(sample)} of {len(rows_sorted):,} recorded test rows.</p>'
            '<table class="grid" width="100%">'
            + (
                '<thead><tr><th class="num">Row</th><th class="num">Actual</th><th class="num">Predicted</th><th class="num">Residual</th><th class="num">Abs. Error</th></tr></thead>'
                if regression
                else '<thead><tr><th class="num">Row</th><th>Actual</th><th>Predicted</th><th>Outcome</th></tr></thead>'
            )
            + '<tbody>'
            + ''.join(
                (
                    f'<tr><td class="num">{int(r[0]):,}</td>'
                    f'<td class="num">{_format_number(r[1])}</td>'
                    f'<td class="num">{_format_number(r[2])}</td>'
                    f'<td class="num">{_format_number(r[1] - r[2]) if _finite_number(r[1]) and _finite_number(r[2]) else "—"}</td>'
                    f'<td class="num">{_format_number(abs(r[1] - r[2])) if _finite_number(r[1]) and _finite_number(r[2]) else "—"}</td></tr>'
                )
                if regression
                else (
                    f'<tr><td class="num">{int(r[0]):,}</td>'
                    f'<td>{esc("—" if r[1] is None else r[1])}</td>'
                    f'<td>{esc("—" if r[2] is None else r[2])}</td>'
                    f'<td>{"Correct" if r[1] == r[2] else "Incorrect"}</td></tr>'
                )
                for r in sample
            )
            + '</tbody></table></div>'
        )

    prep = metadata.get('preparation') or {}
    prep_rows = [
        ('Numeric Imputation', prep.get('imputation', 'median')),
        ('Categorical Imputation', prep.get('categorical_imputation', 'most_frequent')),
        ('Numeric Scaling', prep.get('scaling', 'standard')),
        ('Outlier Handling', prep.get('outliers', 'keep')),
        ('Feature Selection', prep.get('feature_selection', 'none')),
        ('Input Features Used', ', '.join(str(f) for f in features) if features else '—'),
    ]
    prep_html = (
        '<div class="section"><h2>Training Preparation &amp; Provenance</h2>'
        '<table class="grid" width="100%">'
        '<thead><tr><th>Setting</th><th>Configuration</th></tr></thead>'
        '<tbody>'
        + ''.join(f'<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>' for k, v in prep_rows)
        + f'<tr><th>Dataset Fingerprint</th><td class="mono">{esc(brief["fingerprint"] or "—")}</td></tr>'
        + '</tbody></table></div>'
    )

    warnings = brief.get('warnings') or []
    warnings_html = ''
    if warnings:
        warnings_html = (
            '<div class="section"><h2>Validation Notes</h2><ul>'
            + ''.join(f'<li>{esc(w)}</li>' for w in warnings)
            + '</ul></div>'
        )

    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<title>ML Studio · Evaluation Result</title>'
        '<style>'
        'body{font-family:"Segoe UI",Arial,sans-serif;font-size:10pt;color:#1d243b;margin:0;}'
        '.banner{background:#f3effd;border:1px solid #d9cff4;border-radius:6px;padding:12px 14px;margin-bottom:14px;}'
        '.banner h1{font-size:16pt;margin:0 0 4px 0;color:#271d4d;}'
        '.banner p{margin:0;font-size:9.5pt;color:#554e72;}'
        '.section{page-break-inside:avoid;}'
        'h2{font-size:11.5pt;color:#2c2254;margin:16px 0 6px 0;border-bottom:1px solid #e2dcf4;padding-bottom:3px;page-break-after:avoid;}'
        '.caption{font-size:8.5pt;color:#5d6480;margin:0 0 6px 0;page-break-after:avoid;}'
        'table.grid{width:100%;border-collapse:collapse;margin-bottom:10px;font-size:9pt;}'
        'table.grid th,table.grid td{border:1px solid #d9d3eb;padding:6px 8px;text-align:left;vertical-align:top;}'
        'table.grid thead th{background:#efeafd;color:#2d2159;font-weight:bold;}'
        'table.grid tbody th{background:#faf8ff;color:#262b42;font-weight:600;}'
        'table.grid .num{text-align:right;}'
        'table.grid td.diag{background:#efeafd;color:#4b2cb3;font-weight:bold;}'
        '.mono{font-family:Consolas,monospace;font-size:8pt;}'
        'ul{margin:4px 0 10px 18px;padding:0;font-size:9pt;color:#4f4968;}'
        'li{margin-bottom:4px;}'
        '</style></head><body>'
        f'<div class="banner"><h1>ML Studio · {esc(heading_title)}</h1>'
        f'<p>Evaluation Result Report · Target: <b>{esc(metadata.get("target") or "—")}</b> · '
        f'Protocol: <b>{esc(metadata.get("protocol") or "Holdout")}</b> · Generated {esc(generated)}</p></div>'
        '<div class="section"><h2>Run Overview</h2>'
        + overview_table
        + '</div><div class="section"><h2>Holdout Metrics</h2>'
        + metrics_table
        + '</div>'
        + confusion_html
        + per_class_html
        + predictions_html
        + prep_html
        + warnings_html
        + '</body></html>'
    )


def export_result_pdf(path, result, *, selected_metrics=None, holdout_rows=None):
    """Render a tabular evaluation result report directly to PDF via Qt."""
    from PySide6.QtCore import QMarginsF
    from PySide6.QtGui import QFont, QPageLayout, QPageSize, QPdfWriter, QTextDocument

    html_content = result_report_html(
        result, selected_metrics=selected_metrics, holdout_rows=holdout_rows
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = QPdfWriter(str(destination))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(12, 12, 12, 12), QPageLayout.Unit.Millimeter)
    writer.setTitle('ML Studio · Evaluation Result')
    document = QTextDocument()
    document.setDefaultFont(QFont('Segoe UI', 9))
    document.setHtml(html_content)
    document.print_(writer)
    return destination
