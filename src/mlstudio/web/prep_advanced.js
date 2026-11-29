// Extra preparation controls stay folded away until a student needs them.
['Extra Trees Regressor','Gradient Boosting Regressor','AdaBoost Regressor','KNN Regressor','Lasso','Elastic Net','Baseline Regressor'].forEach(name=>minimalRegression.add(name));

function renderFittedFeatureRanking(ranking) {
  if (!ranking?.rows.length) return '';
  const rows = ranking.rows.map(({feature, score, selected}) => `<tr>
    <td>${esc(feature)}</td><td>${score === null ? 'Unavailable' : score.toPrecision(5)}</td>
    <td>${selected ? 'Kept' : 'Dropped'}</td></tr>`).join('');
  const method = {f_test:'F-test',chi2:'Chi-square',mutual_information:'Mutual information'}[ranking.method] || 'F-test';
  return `<h3>Training feature ranking</h3>
    <p>${method} scores for encoded inputs using training rows. Showing ${ranking.rows.length} of ${ranking.total} inputs.</p>
    <div class="table-scroll"><table><thead><tr><th>Encoded input</th><th>Score</th>
    <th>Selection</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderDecisionTree(tree) {
  if (!tree) return '';
  const scope = tree.depth > tree.display_depth
    ? ` Preview limited to depth ${tree.display_depth}.`
    : '';
  return `<details class="help-details"><summary>Decision tree rules</summary>
    <div class="help-body">
      <p>Depth ${tree.depth} · ${tree.leaves} leaves.${scope}</p>
      <p>Split thresholds use the prepared inputs listed above.</p>
      <pre class="table-scroll">${esc(tree.rules)}</pre>
    </div>
  </details>`;
}

function renderFittedPreparation(metadata) {
  const fitted=metadata?.fitted_preparation;
  if (!fitted) return '';
  const fills=(fitted.numeric_fill_values||[]).map(item=>`${esc(item.column)} = ${esc(item.fill_value)}`);
  const textFields=(fitted.text_features||[]).map(item=>`${esc(item.column)} (${num(item.terms)} terms)`);
  const inputs=(fitted.encoded_columns||[]).map(esc);
  return `<details class="help-details" data-fitted-preparation><summary>What actually entered this model · ${num(fitted.output_features)} prepared inputs</summary>
    <div class="help-body"><p>${esc(fitted.note||'')}</p>
    <p>${(fitted.steps||[]).map(esc).join(' → ')}</p>
    ${fills.length?`<p>Numeric fill values learned during training · ${fills.join(', ')}</p>`:''}
    ${textFields.length?`<p>Training text vocabulary · ${textFields.join(', ')}</p>`:''}
    ${inputs.length?`<p>Prepared inputs · ${inputs.join(', ')}</p>`:''}
    ${fitted.explained_variance_ratio?.length?`<p>Training variance explained by component · ${fitted.explained_variance_ratio.map(v=>v==null?'Unavailable':(100*v).toFixed(1)+'%').join(', ')}</p>`:''}
    ${renderFittedFeatureRanking(fitted.feature_ranking)}</div></details>${renderDecisionTree(metadata.decision_tree)}`;
}
