// A receipt explains measured tradeoffs; it never substitutes a quality score.
function targetShiftMarkup(s){
 if(!s)return '';
 if(s.status==='numeric')return `<aside class="trust-review" data-target-shift><h3>Numeric Target Shift Guard · ${esc(s.target)}</h3><div class="table-scroll"><table><thead><tr><th>Outcome statistic</th><th>Before</th><th>After</th></tr></thead><tbody>${Object.keys(s.before).map(k=>`<tr><td>${esc(k.replaceAll('_',' '))}</td><td>${s.before[k]===null?'—':esc(s.before[k])}</td><td>${s.after[k]===null?'—':esc(s.after[k])}</td></tr>`).join('')}</tbody></table></div><p class="hint">${esc(s.note)}</p></aside>`;
 if(s.status!=='ready')return `<aside class="trust-review"><h3>Target Shift Guard</h3><p>${esc(s.note)}</p></aside>`;
 return `<aside class="trust-review" data-target-shift><span class="hq-label">TARGET SHIFT GUARD</span><h3>Does cleaning change who your data represents?</h3><p>Outcome: <strong>${esc(s.target)}</strong> · largest share change <strong>${s.max_share_change_pp===null?'—':s.max_share_change_pp.toFixed(2)+' percentage points'}</strong></p>${s.removed_classes.length?`<p class="receipt-warning" role="alert">Classes lost from this sample: ${s.removed_classes.map(esc).join(', ')}</p>`:''}<div class="table-scroll"><table><thead><tr><th>Outcome value</th><th>Before</th><th>After</th><th>Share change (pp)</th></tr></thead><tbody>${s.rows.map(r=>`<tr><td>${esc(r.label)} <small>(${esc(r.type)})</small></td><td>${r.before}</td><td>${r.after}</td><td>${r.share_change_pp===null?'—':r.share_change_pp.toFixed(2)}</td></tr>`).join('')}</tbody></table></div><p class="hint">${esc(s.note)}</p></aside>`;
}
const previewWithoutReceipt = renderPrepPreview;
renderPrepPreview = function(p) {
const preview = previewWithoutReceipt(p), shift = p.receipt?.target_shift;
  if (!shift || !['ready','numeric'].includes(shift.status)) return preview;
  const lost = shift.removed_classes || [];
  const warning = lost.length ? `<p class="receipt-warning" role="alert">All rows would be removed for ${lost.map(esc).join(', ')}.</p>` : '';
  return warning + preview + `<details class="prep-other-action"><summary>Effect on ${esc(shift.target)}</summary>${targetShiftMarkup(shift)}</details>`;
};
