// A receipt explains measured tradeoffs; it never substitutes a quality score.
function targetShiftMarkup(s){
 if(!s)return '';
 if(s.status==='numeric')return `<aside class="trust-review" data-target-shift><h3>Numeric Target Shift Guard · ${esc(s.target)}</h3><div class="table-scroll"><table><thead><tr><th>Outcome statistic</th><th>Before</th><th>After</th></tr></thead><tbody>${Object.keys(s.before).map(k=>`<tr><td>${esc(k.replaceAll('_',' '))}</td><td>${s.before[k]===null?'—':esc(s.before[k])}</td><td>${s.after[k]===null?'—':esc(s.after[k])}</td></tr>`).join('')}</tbody></table></div><p class="hint">${esc(s.note)}</p></aside>`;
 if(s.status!=='ready')return `<aside class="trust-review"><h3>Target Shift Guard</h3><p>${esc(s.note)}</p></aside>`;
 return `<aside class="trust-review" data-target-shift><span class="hq-label">TARGET SHIFT GUARD</span><h3>Does cleaning change who your data represents?</h3><p>Outcome: <strong>${esc(s.target)}</strong> · largest share change <strong>${s.max_share_change_pp===null?'—':s.max_share_change_pp.toFixed(2)+' percentage points'}</strong></p>${s.removed_classes.length?`<p class="receipt-warning" role="alert">Classes lost from this sample: ${s.removed_classes.map(esc).join(', ')}</p>`:''}<div class="table-scroll"><table><thead><tr><th>Outcome value</th><th>Before</th><th>After</th><th>Share change (pp)</th></tr></thead><tbody>${s.rows.map(r=>`<tr><td>${esc(r.label)} <small>(${esc(r.type)})</small></td><td>${r.before}</td><td>${r.after}</td><td>${r.share_change_pp===null?'—':r.share_change_pp.toFixed(2)}</td></tr>`).join('')}</tbody></table></div><p class="hint">${esc(s.note)}</p></aside>`;
}
const previewWithoutReceipt = renderPrepPreview;
renderPrepPreview = function(p) {
 const original = previewWithoutReceipt(p), r = p.receipt;
 if (!r) return original;
 return targetShiftMarkup(r.target_shift)+`<section class="help-details" data-cleaning-receipt><h3>Cleaning Impact Receipt</h3><p class="hint">Review the benefits and costs together before applying.</p><div class="receipt-metrics"><span>Rows retained <b>${r.rows_retained_percent===null?'—':r.rows_retained_percent+'%'}</b></span><span>Missing cells Δ <b>${r.missing_cells_delta}</b></span><span>Duplicate rows Δ <b>${r.duplicate_rows_delta}</b></span></div>${r.column_evidence.map(c=>`<p>${esc(c.column)} · distinct values <strong>${c.distinct_before} → ${c.distinct_after}</strong></p>`).join('')}${r.warnings.map(w=>`<p class="receipt-warning" role="alert">${esc(w)}</p>`).join('')}<p class="hint">${esc(r.interpretation)}</p><button class="button small" data-receipt-export>Export receipt JSON</button><details><summary>Evidence scope</summary><p class="hint">${esc(r.scope)}</p></details></section>${original}`;
};
document.addEventListener('click', e => {
 if (!e.target.closest('[data-receipt-export]')) return;
 cmd('cleaning_receipt_export',{});
});
