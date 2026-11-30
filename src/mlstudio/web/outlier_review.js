// Outliers are visible where students first inspect their CSV, including every table page.
const outlierUI={selected:null,key:'',expanded:false};
const outlierData=renderData;
renderData=function(){
 const t=document.createElement('template');t.innerHTML=outlierData();const d=state.dataset;if(!d)return t.innerHTML;
 const key=d.instance_key+'|'+d.version;if(outlierUI.key!==key){outlierUI.key=key;outlierUI.selected=null;}
 const marks=new Set((d.outlier_marks||[]).map(m=>JSON.stringify([m.row,m.column])));
 const panel=t.content.querySelector('#dataset-search')?.closest('section.panel');
 if(panel){const headers=Array.from(panel.querySelectorAll('thead th')).map(th=>th.querySelector('[data-sort-column]')?.dataset.sortColumn);panel.querySelectorAll('tbody tr').forEach((tr,i)=>{
  const row=d.preview.positions?.[i]??i+1;const index=tr.querySelector('.index');if(index){index.textContent=row;index.title='Active row position · retained index '+d.preview.index[i];}
  tr.querySelectorAll('td').forEach((td,j)=>{const column=headers[j];if(!column||!marks.has(JSON.stringify([row,column])))return;
   td.classList.add('outlier-cell');td.innerHTML=`<button class="outlier-value" data-outlier-row="${row}" data-outlier-field="${esc(column)}" aria-label="Row ${row}, ${esc(column)}, ${esc(td.textContent)}, possible IQR outlier"><strong>${esc(td.textContent)}</strong><span>⚑ Outlier</span></button>`;
  });
 });}
 const selected=outlierUI.selected;
 if(selected){const f=d.fields.find(f=>f.name===selected.column),r=d.preview.positions?.indexOf(selected.row),c=d.preview.columns.indexOf(selected.column),value=r>=0&&c>=0?d.preview.data[r][c]:selected.value;
  if(f?.outliers){const b=f.outliers,detail=document.createElement('section');detail.className='outlier-detail panel';detail.id='outlier-detail';detail.innerHTML=`<div class="panel-body"><h3>Row ${selected.row} · ${esc(f.name)} · <strong>${esc(value)}</strong></h3><p>This value is outside the IQR limits <b>${insightNumber(b.lower)} to ${insightNumber(b.upper)}</b>. The middle half of values lies between ${insightNumber(b.q1)} and ${insightNumber(b.q3)}.</p><p>Rule: Q1 − 1.5 × IQR / Q3 + 1.5 × IQR. Missing and infinite values are excluded. Scaling alone does not remove outliers.</p><div class="actions"><button class="button" data-outlier-box="${esc(f.name)}">See boxplot</button><button class="button" data-outlier-review="${esc(f.name)}">Review in Prepare data</button></div></div>`;if(panel)panel.before(detail);else t.content.querySelector('.tabs')?.before(detail);}
 }
 return t.innerHTML;
};
window.studioPages.data=renderData;
queryExplorer=function(){cmd('table_query',{search:view.search,sort:explorer.sort,descending:explorer.descending,page:explorer.page,outliers_only:!!state.dataset?.outlier_filter,outlier_column:state.dataset?.outlier_column||''});};
document.addEventListener('click',e=>{
 const cell=e.target.closest('[data-outlier-row]'),box=e.target.closest('[data-outlier-box]'),review=e.target.closest('[data-outlier-review]');
 if(cell){outlierUI.selected={row:Number(cell.dataset.outlierRow),column:cell.dataset.outlierField,value:cell.querySelector('strong').textContent};render();document.getElementById('outlier-detail')?.scrollIntoView({block:'center',behavior:'smooth'});}
 if(box){visualsHub.tab='charts';navigate('dataset_visuals');dvSync();datasetVisual.kind='box';datasetVisual.columns=[box.dataset.outlierBox];datasetVisual.show_outliers=true;dvDraw();render();}
 if(review){const issue=state.issues.find(i=>i.title==='Potential outliers'&&i.columns.includes(review.dataset.outlierReview));if(issue){prepUI.previewSection='issues';openPrepareSection('issues');cmd('preprocess_inspect',{id:issue.id,row:outlierUI.selected?.row});}}
});
