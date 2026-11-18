// A student-facing presentation layer. All existing routes, actions and controls remain intact.
const student={help:false,focus:null,disclosures:new Map()};
const studentPages={
 home:['Your learning workspace','Start with a CSV, explore a question and learn from your results.'],
 data:['Meet your data','Each row is one record. Each column tells you something about it.'],
 preprocessing:['Prepare your data','Choose something to check. See the rows before making a change.'],
 analytics:['Explore with charts','Ask a question about your data, then choose how to show the answer.'],
 models:['Try a model','Choose what you want to predict. We will guide you through the rest.'],
 results:['Your results','Review what you learned, make predictions or save your work.'],
 advanced:['More tools','Focused tools for a closer look at your results.'],
 settings:['Settings','Personalize your workspace.'],
 analyzer:['Check data quality','Explore the evidence behind each finding.'],
 safety:['Choose a fair test','Decide which records your model should learn from and which it should be tested on.'],
 reliability:['Compare with more confidence','Try methods on the same repeated tests and examine how much their scores vary.'],
 impact:['Compare preparation choices','See whether a different way of preparing data changes the results.'],
 errors:['Learn from mistakes','Look at the test records where the chosen model made an error.'],
 researchpack:['Save a repeatable experiment','Keep the data, settings and results needed to repeat your research.'],
 workflow:['Build a visual workflow','Connect the available steps and run them in order.'],
 history:['Past experiments','Open a previous run to review its settings and results.'],
 predictions:['Make new predictions','Use your current model with a new CSV containing the same input columns.'],
 reports:['Save and share','Export a report, a cleaned dataset or your list of changes.'],
 dataset_visuals:['Visuals','Explore charts, relationships and unusual values in your dataset.']
};
const studentGuide={
 home:{goal:'Start a small experiment',steps:['Import your CSV, or open saved work.','Look at the rows and understand what each column means.','Prepare the data, explore a question, then try a model.'],tip:'You can move between steps at any time. You do not need to use every advanced tool.'},
 data:{goal:'Understand what is in your file',steps:['Read the row and column counts above the table.','Search or sort the records to find something interesting.','Open the column details or row inspector when you need a closer look.'],tip:'A row is usually one person, flower, transaction or other observation. A column is a recorded property, such as age or species.'},
 preprocessing:{goal:'Check first, then change',steps:['Select a finding in the left panel.','Inspect the matching records on the right. Unusual does not always mean wrong.','Preview a possible change. Apply only when it makes sense; Undo is available.'],tip:'The training plan fills missing input values and scales numbers using training records only. It does not change your CSV. Never guess missing outcome labels.'},
 analytics:{goal:'Turn a question into a chart',steps:['Choose an example question or type your own using the column names.','Click Review my question and check the selected calculation and columns.','Create your chart, then open its table and explanation.'],tip:'The question matcher supports a defined set of offline rules. If it does not understand, edit the plan or use the manual chart tools.'},
 dataset_visuals:{goal:'See how your columns are distributed and connected',steps:['Choose a histogram, scatter plot, box plot or category chart.','Pick the columns you want to compare and update the chart.','Review flagged outliers and correlation evidence without changing your dataset.'],tip:'Charts use the active dataset. Outlier flags are evidence to review; they do not remove or label records automatically.'},
 models:{goal:'Learn from examples and test on unseen records',steps:['Choose whether to predict a category, predict a number or find groups.','Choose the answer column for prediction, then click Train & see results.','Read the result and its warnings. Compare methods when you are ready.'],tip:'Inputs are the columns used to make a prediction. The answer column (target) is what the model tries to predict. Testing uses records not used to fit the model.'},
 results:{goal:'Use and save what you learned',steps:['Review the current model or a previous experiment.','For new predictions, provide a CSV with exactly the required input columns.','Export reports and save your project before closing.'],tip:'The fitted model stays in this app session. A saved project keeps your data reference and settings; it does not keep the fitted model.'},
 advanced:{goal:'Choose a tool for a specific question',steps:['Use fair-test settings when rows belong to the same person or follow time.','Compare repeated tests to see how stable a result is.','Inspect errors or export a repeatable research pack when needed.'],tip:'You can complete a first experiment with the main steps. These tools give more control when you need it.'}
};
const studentTerms=[
 ['Dataset','The table you imported. It contains records (rows) and fields (columns).'],
 ['Feature / input','A measurement or label the model uses to make a prediction.'],
 ['Target / outcome','The answer column you want the model to predict, such as species or price.'],
 ['Classification','Predicting a category, such as pass/fail or flower species.'],
 ['Regression','Predicting a numeric amount, such as price or temperature.'],
 ['Clustering','Finding similar groups without an answer column. The groups need your interpretation.'],
 ['Missing value','A blank or unrecorded entry. A missing input can be filled during training; a missing answer needs separate review.'],
 ['Outlier','An unusually large or small measurement. It may be a valid observation, not a mistake.'],
 ['IQR','The range from the 25th to the 75th percentile. The outlier check flags values beyond 1.5 times that range outside its boundaries.'],
 ['Median / mean','Median is the middle value after sorting. Mean is the total divided by the number of recorded values.'],
 ['Scaling','Putting numeric measurements on comparable scales so large units do not dominate some methods.'],
 ['Encoding','Representing categories as numbers a model can use. The model handles previously unseen categories according to its saved training pipeline.'],
 ['Training / test split','Training records teach the model. Test records check predictions on examples not used to fit it.'],
 ['Data leakage','When information from test records or the answer is used during learning, making performance look better than it is.'],
 ['Accuracy','The fraction of correct predictions on the tested records. It can be misleading when one class is much more common.'],
 ['Precision / recall','Precision asks how often a predicted class is correct. Recall asks how many actual members of that class were found.'],
 ['F1 score','A balance between precision and recall. Weighted F1 gives more weight to larger classes, so also inspect the per-class results.'],
 ['MAE / RMSE','Measures of numeric prediction error. Lower is better; RMSE gives more weight to large errors. Compare them in the units of the answer.'],
 ['Cross-validation','Repeating training and checking on different splits. It helps show variation; it does not guarantee future performance.'],
 ['Correlation','How two numeric measurements vary together. A correlation does not prove that one causes the other.'],
 ['PCA','A way to display several measurements in fewer dimensions. A two-dimensional view can hide differences.']
];
function studentSetText(node,text){if(!node)return;const icon=node.querySelector(':scope > .icon');if(icon){node.replaceChildren(icon,document.createTextNode(text));}else node.textContent=text;}
function studentRename(scope,selector,labels){scope.querySelectorAll(selector).forEach(node=>{const replacement=labels[node.textContent.trim()];if(replacement)studentSetText(node,replacement);});}
function studentJourney(){const current=['data','preprocessing','analytics','models'].indexOf(view.page);if(current<0)return;const journey=document.createElement('nav');journey.className='student-journey';journey.setAttribute('aria-label','Your learning steps');journey.innerHTML=[['data','Get to know your data'],['preprocessing','Prepare'],['analytics','Explore'],['models','Try a model']].map(([page,label],i)=>`<button data-page="${page}" class="${i===current?'current':''}" ${i===current?'aria-current="step"':''}><span>${i+1}</span><b>${label}</b>${icon('chevron')}</button>`).join('');const heading=content.querySelector(':scope>.page-title');if(heading)heading.after(journey);else content.prepend(journey);}
function studentQuickHelp(){if(view.page==='home'||view.page==='advanced'||view.page==='results')return;const guide=studentGuide[view.page];if(!guide)return;const help=document.createElement('details');help.className='student-quick-help';help.innerHTML=`<summary>${icon('help')}New here? A quick guide</summary><div><b>${esc(guide.goal)}</b><ol>${guide.steps.map(step=>`<li>${esc(step)}</li>`).join('')}</ol></div>`;const journey=content.querySelector('.student-journey');if(journey)journey.after(help);}
function studentFold(scope,selector,label){const element=scope.querySelector(selector);if(!element||element.closest('.student-extra-details'))return;const details=document.createElement('details');details.className='help-details student-extra-details';const summary=document.createElement('summary');summary.textContent=label;element.replaceWith(details);details.append(summary,element);}
function studentSoftenPreparation(){if(view.page!=='preprocessing')return;const intro=content.querySelector('.prep-intro>div>p');if(intro)intro.innerHTML='<b>Check your data here.</b> Preview a change before applying it. Your original CSV stays safe.';
 studentRename(content,'.prep-findings h2,.prep-review h2,.prep-training h2,summary',{
 '1. Choose what to review':'What would you like to check?',
 '2. Your preview appears here':'Let’s take a closer look',
 '2. Inspect the actual rows':'Here are the matching records',
 '3. Review before & after':'What will change?',
 'Automatic preparation for model training':'Let the model prepare its inputs',
 'Change training preparation or exclude feature columns':'Adjust preparation or choose which inputs to use',
 'More cleaning operations · type, text, columns & rows':'More ways to clean your data',
 'Detection method & suggested next step':'How was this found?'
 });
 content.querySelectorAll('.prep-finding').forEach(card=>{const heading=card.querySelector('b');if(heading?.textContent==='Potential outliers'){heading.textContent='Unusual values';heading.title='Potential outliers · 1.5 × IQR check';}const badge=card.querySelector('.tag');if(badge)badge.title='Count reported by this check; open it for the precise scope.';});
 const fences=content.querySelector('.prep-fences');if(fences){const detail=state.preprocessing?.detail;studentFold(content,'.prep-fences','See the numerical limits behind this check');if(detail?.title==='Potential outliers'){const note=document.createElement('p');note.className='student-note';note.innerHTML='<b>Unusual does not always mean wrong.</b> Compare these values with what you know about the subject.';content.querySelector('.prep-review>.panel-body')?.prepend(note);}}
 // Keep caution visible. The full explanation is one click away rather than deleted.
 const caution=content.querySelector('.prep-review .prep-caution');if(caution){const short=document.createElement('p');short.className='student-care-note';short.textContent=state.preprocessing?.preview?.exploratory?'This change is for exploring your data. Undo it before testing a model, or use training-only preparation below.':'Check the meaning of these records before changing them.';caution.before(short);studentFold(content,'.prep-review .prep-caution','Read the full caution before deciding');}
 studentFold(content,'.prep-review .prep-preview-counts','Change summary · records, values and missing entries');
 const pipeline=content.querySelector('.prep-pipeline');if(pipeline){const prep=state.preprocessing?.preparation||{};const labels=[['Numeric gaps','Fill missing numbers'],['Categories','Prepare category labels'],['Scaling','Adjust measurement scales'],['Outliers','Unusual values']];pipeline.querySelectorAll('span').forEach((node,i)=>{const value=node.textContent.split('→').slice(1).join('→').trim();node.innerHTML=`<span class="student-prep-check">${icon('check')}</span><b>${labels[i]?.[1]||''}</b><small>${esc(value)}</small>`;});pipeline.setAttribute('aria-label','Current training preparation plan');}
}
function studentSoftenVisuals(){if(view.page!=='analytics'&&!(view.page==='dataset_visuals'&&content.querySelector('.requirement-studio')))return;
 studentRename(content,'.panel-head h2',{'Visual summary · Describe what you need':'What would you like to discover?'});
 const intro=content.querySelector('.requirement-studio>.panel-head p');if(intro)intro.textContent='Start with a question or pick an example from your own columns.';
 const matchNote=content.querySelector('#visual-question')?.nextElementSibling;if(matchNote?.classList.contains('hint')){studentFold(content,'.requirement-studio>.panel-body>.hint','How does the question helper work?');}
 const examples=content.querySelector('.requirement-examples');if(examples){const heading=document.createElement('p');heading.className='student-example-label';heading.textContent='Try a question';examples.before(heading);examples.querySelectorAll('button').forEach((button,i)=>{button.dataset.fullQuestion=button.textContent;button.title=button.textContent;if(i>2)button.classList.add('student-extra-example');});if(examples.children.length>3){const details=document.createElement('details');details.className='student-more-examples';details.innerHTML='<summary>More example questions</summary><div class="requirement-examples"></div>';const extra=details.querySelector('div');examples.querySelectorAll('.student-extra-example').forEach(button=>extra.append(button));examples.after(details);}}
 studentRename(content,'summary',{'Insert a column name · supported requests':'Choose a column name or see supported questions','Refine the chart · filters, sorting & labels':'Fine-tune your chart','Result table & how it was calculated':'See the numbers and how we calculated them','More visual tools · Lab studio & chart controls':'All chart tools & lab exercises'});
}
function studentMaintainDisclosures(){content.querySelectorAll('details').forEach((details,i)=>{const summary=details.querySelector(':scope>summary');if(!summary)return;const key=view.page+'|'+(details.id||summary.textContent.trim())+'|'+i;if(student.disclosures.has(key))details.open=student.disclosures.get(key);details.addEventListener('toggle',()=>{if(details.isConnected)student.disclosures.set(key,details.open);});});}
function studentApply(){if(!state)return;document.body.classList.add('student-workspace');
 const names={home:'Home',data:'Workspace',dataset_visuals:'Visuals',analytics:'Charts & questions',workflow:'Workflow',preprocessing:'Prepare data',models:'Train & compare',results:'My results',advanced:'More tools'};
 document.querySelectorAll('#navigation [data-page]').forEach(button=>{const span=button.querySelector('span');if(span&&names[button.dataset.page])span.textContent=names[button.dataset.page];});
 const caption=document.querySelector('.minimal-nav-caption');if(caption)caption.textContent='LEARN WITH YOUR DATA';
 const workspace=document.querySelector('.workspace-switcher strong,.workspace-switcher b');if(workspace)workspace.textContent='My study space';
 const guide=studentPages[view.page],heading=content.querySelector(':scope>.page-title');if(guide&&heading){const h=heading.querySelector('h1'),p=heading.querySelector('p');if(h)h.textContent=guide[0];if(p)p.textContent=guide[1];}
 const homeHeading=content.querySelector('.minimal-home-heading h1');if(homeHeading)homeHeading.textContent=state.dataset?'Let’s explore your data.':'A good question starts here.';
 const eyebrow=content.querySelector('.minimal-eyebrow');if(eyebrow)eyebrow.textContent='YOUR STUDY SPACE';
 studentRename(content,'.minimal-home-main .panel-head h2',{'Your workflow':'Your next steps','Suggested next step':'Ready for your next step?'});
 studentRename(content,'.minimal-workflow-step b',{'Understand the dataset':'Meet your data','Prepare the data':'Check & prepare','Explore a question':'Explore a question','Train & compare':'Learn with a model'});
 studentRename(content,'[data-action]',{'Understand requirement':'Review my question','Calculate visual summary':'Create my chart','Build a plan manually':'Choose the chart myself','Review multiple questions':'Review a list of questions','Train & show results':'Train & see results','Compare 3 starting methods':'Try 3 methods side by side','Apply this change':'Apply change','Save training plan':'Save these choices','Export cleaned CSV':'Save cleaned CSV'});
 studentRename(content,'summary',{'Choose another algorithm & inspect the protocol':'Try another method or see test settings','Compare a few starting methods':'Want to compare a few methods?','How your data will be prepared':'What happens automatically?','Detailed metrics, confusion matrix & training settings':'Understand the score & see more detail','Full comparison and metric explanations':'Understand these scores','Understand this dataset · row inspector & detailed column statistics':'Learn more about your rows and columns'});
 if(view.page==='models'){const target=content.querySelector('label[for=minimal-target]');if(target)target.textContent='Which column contains the answer?';const task=content.querySelector('label[for=minimal-task]');if(task)task.textContent='What do you want to learn?';studentRename(content,'.minimal-training-layout .panel-head h2',{'1 · Set your goal':'Your goal','2 · Read the result':'What did the model learn?'});}
 studentJourney();studentQuickHelp();studentSoftenPreparation();studentSoftenVisuals();studentMaintainDisclosures();
 const current=document.getElementById('breadcrumb-current');if(current&&names[view.page])current.textContent=names[view.page];
 if(student.help)studentRenderHelp();
}
function studentOpenHelp(){student.focus=content.querySelector('#student-help')||document.activeElement;student.help=true;studentRenderHelp();document.querySelector('#student-help-panel [data-student-close]')?.focus();}
function studentCloseHelp(){student.help=false;document.getElementById('student-help-overlay')?.remove();if(student.focus?.isConnected)student.focus.focus();}
function studentRenderHelp(){let overlay=document.getElementById('student-help-overlay');if(overlay){const oldPage=overlay.dataset.page;if(oldPage===view.page)return;overlay.remove();}overlay=document.createElement('div');overlay.id='student-help-overlay';overlay.className='student-help-overlay';overlay.dataset.page=view.page;const g=studentGuide[view.page]||{goal:studentPages[view.page]?.[0]||'Explore this tool',steps:['Read the short description at the top.','Open the settings or details you need.','Review the evidence and save your work.'],tip:'Your data and calculations stay on this computer. Open the main steps from the left menu at any time.'};overlay.innerHTML=`<aside id="student-help-panel" class="student-help-panel" role="dialog" aria-modal="true" aria-label="Quick help for your study"><header><div><span>YOUR LEARNING COMPANION</span><h2>A little help, right here.</h2></div><button class="icon-button" data-student-close aria-label="Close quick help">${icon('close')}</button></header><div class="student-help-body"><section><span class="student-help-kicker">ON THIS PAGE</span><h3>${esc(g.goal)}</h3><ol>${g.steps.map(s=>`<li>${esc(s)}</li>`).join('')}</ol><p class="student-help-tip">${esc(g.tip)}</p></section><section><h3>What does that word mean?</h3><label for="student-term-search">Find a term</label><input class="input" id="student-term-search" placeholder="Try target, outlier or accuracy…" type="search"><div class="student-terms">${studentTerms.map(([term,meaning])=>`<details data-term="${esc((term+' '+meaning).toLowerCase())}"><summary>${esc(term)}</summary><p>${esc(meaning)}</p></details>`).join('')}</div><p class="student-no-term" hidden>No matching term. Try a shorter word.</p></section></div></aside>`;overlay.addEventListener('click',e=>{if(e.target===overlay||e.target.closest('[data-student-close]'))studentCloseHelp();});overlay.querySelector('#student-term-search').addEventListener('input',e=>{let count=0;overlay.querySelectorAll('[data-term]').forEach(term=>{term.hidden=!term.dataset.term.includes(e.target.value.toLowerCase().trim());if(!term.hidden)count++;});overlay.querySelector('.student-no-term').hidden=count>0;});overlay.addEventListener('keydown',e=>{if(e.key==='Escape'){e.preventDefault();e.stopPropagation();studentCloseHelp();}if(e.key==='Tab'){const nodes=Array.from(overlay.querySelectorAll('button,input,summary')).filter(el=>el.getClientRects().length);const first=nodes[0],last=nodes[nodes.length-1];if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus();}}});document.body.append(overlay);}
const studentRender=render;render=function(){studentRender();studentApply();};
