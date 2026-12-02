"""Customizable dataset charts with explicit outlier rules and correlation evidence."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from .visual_requests import execute_request
from .preprocessing import iqr_evidence
from .explore_charts import CHARTS, measurement_chart

COLORS={'purple':'#8966dc','blue':'#5b91d6','teal':'#299e91','orange':'#d79445'}


def numeric_columns(frame):
    return [c for c in frame if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]


def _scatter_axis(axis):
    low, high = map(float, axis.get_view_interval())
    locations = axis.get_majorticklocs()
    formatter = axis.get_major_formatter()
    labels = formatter.format_ticks(locations)
    return {
        'limits': [low, high],
        'ticks': [[float(value), label] for value, label in zip(locations, labels) if low <= value <= high],
        'offset': formatter.get_offset(),
    }


def detect_outliers(frame,columns,method='iqr'):
    if method not in {'iqr','zscore'}:raise ValueError('Choose IQR or Z-score outlier detection.')
    if not columns or len(columns)>20 or any(c not in numeric_columns(frame) for c in columns):
        raise ValueError('Choose 1–20 numeric columns to inspect for outliers.')
    mask=np.zeros(len(frame),dtype=bool);fields=[]
    for c in columns:
        if method=='iqr':
            flagged,detail=iqr_evidence(frame,c)
        else:
            finite=frame[c].replace([np.inf,-np.inf],np.nan)
            mean=finite.mean();std=finite.std(ddof=0)
            lower,upper=mean-3*std,mean+3*std
            if any(pd.notna(v) and not np.isfinite(v) for v in [mean,std,lower,upper]):
                raise ValueError('Outlier statistics exceed the numeric range. Review the measurement scale.')
            flagged=(((finite-mean).abs()>3*std) & finite.notna()).fillna(False).to_numpy(dtype=bool) if pd.notna(std) and std>0 else np.zeros(len(frame),dtype=bool)
            detail={'column':c,'mean':float(mean) if pd.notna(mean) else None,
                    'std':float(std) if pd.notna(std) else None,'lower':float(lower) if pd.notna(lower) else None,
                    'upper':float(upper) if pd.notna(upper) else None,'finite_count':int(finite.notna().sum()),
                    'missing_count':int(frame[c].isna().sum()),'infinite_count':int(frame[c].isin([np.inf,-np.inf]).sum()),
                    'outlier_count':int(flagged.sum()),'method':'Absolute Z-score > 3; population standard deviation (ddof=0)'}
        mask|=flagged;fields.append(detail)
    return mask,fields


def build_chart(frame,config):
    if not isinstance(config,dict):raise ValueError('Choose your chart settings.')
    if frame.empty or len(frame)>250000:raise ValueError('Dataset visuals supports 1–250,000 active rows.')
    kind=config.get('kind','scatter')
    if kind not in {'scatter','histogram','box','bar','correlation','missing'} | CHARTS.keys():raise ValueError('Choose a chart from the available tabs.')
    box_scale=config.get('box_scale','independent')
    if kind=='box' and box_scale not in {'independent','shared'}:raise ValueError('Choose independent or shared boxplot scales.')
    columns=config.get('columns',[])
    if not isinstance(columns,list) or len(set(columns))!=len(columns) or any(c not in frame for c in columns):
        raise ValueError('Choose distinct columns from the dataset.')
    if kind=='missing' and not 1<=len(columns)<=40:raise ValueError('Choose 1–40 columns for the missingness map.')
    if not columns and kind not in {'bar','missing'}:raise ValueError('Choose at least one numeric measurement.')
    color=COLORS.get(config.get('color','purple'))
    if color is None:raise ValueError('Choose one of the available chart colors.')
    opacity=config.get('opacity',.65);point_size=config.get('point_size',22)
    if isinstance(opacity,bool) or not isinstance(opacity,(int,float)) or not .1<=opacity<=1:
        raise ValueError('Opacity must be between 0.1 and 1.')
    if type(point_size) is not int or not 5<=point_size<=100:raise ValueError('Point size must be between 5 and 100.')
    titles={key:str(config.get(key,'')).strip()[:160] for key in ['title','xlabel','ylabel']}
    rule=config.get('outlier_method','iqr');show=config.get('show_outliers',True)
    if type(show) is not bool:raise ValueError('Choose whether to show outliers.')
    outlier_cols=columns if kind not in {'bar','missing'} else []
    if any(c not in numeric_columns(frame) for c in outlier_cols):raise ValueError('Choose numeric columns for this chart.')
    mask,fields=detect_outliers(frame,outlier_cols,rule) if outlier_cols else (np.zeros(len(frame),dtype=bool),[])
    flagged_positions=np.flatnonzero(mask)
    eligible_columns=outlier_cols[:20]
    positions=flagged_positions[:50]
    preview_values=json_values(frame.iloc[positions][eligible_columns])
    outliers={'method':rule,'count':int(mask.sum()),'fields':fields,
              'preview':{'columns':['Active row',*eligible_columns],'index':list(range(len(positions))),
                         'data':[[int(pos)+1,*row] for pos,row in zip(positions,preview_values)]},
              'note':'Outliers are unusual values, not confirmed errors. Counts use all active rows. Missing and infinite values are excluded from numeric outlier rules. At most 50 flagged rows are displayed.'}
    support=None;pair_table=None;missingness=None
    if kind in CHARTS:
        table,figure,axis,notes,insights=measurement_chart(frame,kind,columns,titles,color,opacity)
        title=titles['title'] or CHARTS[kind]
    elif kind=='missing':
        from matplotlib.colors import ListedColormap
        sampled_positions=np.linspace(0,len(frame)-1,min(len(frame),300),dtype=np.int64)
        sampled=frame.iloc[sampled_positions][columns].isna().to_numpy(dtype=np.uint8)
        missing_counts=frame[columns].isna().sum()
        missing_total=int(missing_counts.sum());total_cells=int(len(frame)*len(columns))
        missingness={'total_missing':missing_total,'total_cells':total_cells,
                     'percent_missing':float(missing_total/total_cells*100) if total_cells else 0.0,
                     'sampled_rows':int(len(sampled_positions)),
                     'sampled_first_row':int(sampled_positions[0])+1,
                     'sampled_last_row':int(sampled_positions[-1])+1}
        figure=Figure(figsize=(max(8,min(16,5+len(columns)*.25)),5.2),layout='constrained')
        axis=figure.add_subplot(111)
        colors=ListedColormap(['#eee8fb','#df5873'])
        image=axis.imshow(sampled,aspect='auto',interpolation='nearest',cmap=colors,vmin=0,vmax=1)
        axis.set_xticks(range(len(columns)),columns,rotation=35,ha='right')
        tick_positions=np.unique(np.linspace(0,len(sampled_positions)-1,min(6,len(sampled_positions)),dtype=np.int64))
        axis.set_yticks(tick_positions,[str(int(sampled_positions[i])+1) for i in tick_positions])
        axis.set_ylabel('Active row number · sampled evenly')
        axis.set_xlabel('Dataset column')
        colorbar=figure.colorbar(image,ax=axis,ticks=[0,1],fraction=.025,pad=.02)
        colorbar.ax.set_yticklabels(['Present','Missing'])
        table={'columns':['Column','Missing values','Missing %','Present values'],
               'index':list(range(len(columns))),
               'data':[[c,int(missing_counts[c]),float(missing_counts[c]/len(frame)*100),int(len(frame)-missing_counts[c])] for c in columns]}
        notes=[f'The map displays {len(sampled_positions):,} deterministic, evenly spaced active rows; exact missing counts and percentages use all {len(frame):,} active rows. The chart is read-only.']
        insights=[f'{missing_total:,} of {total_cells:,} selected cells are missing ({missingness["percent_missing"]:.2f}%).']
        ranked=missing_counts.sort_values(ascending=False,kind='stable')
        if missing_total:
            top=ranked[ranked>0].index[0]
            insights.append(f'Largest gap: {top} has {int(missing_counts[top]):,} missing values ({missing_counts[top]/len(frame)*100:.2f}%).')
        else:
            insights.append('No missing values were found in the selected columns.')
        title=titles['title'] or 'Missing-value map'
        support=None
    elif kind=='correlation':
        if not 2<=len(columns)<=20:raise ValueError('Choose 2–20 numeric columns for a correlation matrix.')
        method=config.get('correlation','pearson')
        if method not in {'pearson','spearman','kendall'}:raise ValueError('Choose Pearson, Spearman or Kendall correlation.')
        if method=='kendall' and len(frame)>10000:raise ValueError('Kendall is limited to 10,000 rows. Use Pearson/Spearman or a smaller dataset.')
        clean=frame[columns].replace([np.inf,-np.inf],np.nan)
        matrix=clean.corr(method=method,min_periods=2)
        figure=Figure(figsize=(10,6),layout='constrained');axis=figure.add_subplot(111)
        from matplotlib.colors import LinearSegmentedColormap
        cmap=LinearSegmentedColormap.from_list('studio_correlation',['#287ca8','#faf8ff','#9644b4'])
        cmap=cmap.with_extremes(bad='#e8e3ef')
        image=axis.imshow(np.ma.masked_invalid(matrix.to_numpy()),vmin=-1,vmax=1,cmap=cmap)
        if len(columns)<=12:
            for i in range(len(columns)):
                for j in range(len(columns)):
                    value=matrix.iloc[i,j]
                    label=axis.text(j,i,f'{value:.2f}' if pd.notna(value) else '—',ha='center',va='center',
                        fontsize=10 if len(columns)<=6 else 8,color='white' if pd.notna(value) and abs(value)>.6 else '#49385e')
                    label.set_gid('correlation-cell-label')
        axis.set_xticks(range(len(columns)),columns,rotation=40,ha='right');axis.set_yticks(range(len(columns)),columns)
        figure.colorbar(image,ax=axis,label=method.title()+' correlation')
        table={'columns':['Column',*columns],'index':list(range(len(columns))),
               'data':[[c,*[finite(v) for v in matrix.loc[c]]] for c in columns]}
        valid=clean.notna().astype('int64');counts=valid.T.dot(valid)
        support={'columns':['Column',*columns],'index':list(range(len(columns))),
                 'data':[[c,*[int(v) for v in counts.loc[c]]] for c in columns]}
        pairs=[]
        for i,a in enumerate(columns):
            for b in columns[i+1:]:
                r=finite(matrix.loc[a,b])
                pairs.append([a,b,r,int(counts.loc[a,b])])
        pairs.sort(key=lambda row:abs(row[2]) if row[2] is not None else -1,reverse=True)
        pair_table={'columns':['First measurement','Second measurement',method.title()+' correlation','Finite pairs'],
                    'index':list(range(len(pairs))),'data':pairs}
        notes=[f'{method.title()} correlation uses finite pairs per cell. Pair counts are available below. Constant or insufficient columns produce blank coefficients. Correlation does not establish causation.']
        insights=[f'{a} × {b}: {r:.3f} ({n:,} finite pairs).' for a,b,r,n in pairs[:3] if r is not None]
        if not insights:insights=['No defined correlation was found. Check constant columns, missingness and sample size.']
        title=titles['title'] or method.title()+' correlation'
    else:
        plan={**titles,'kind':'grouped' if kind=='bar' else kind,'columns':columns,
              'group':config.get('group',''),'statistic':config.get('statistic','count'),'layout':'combined',
              'bins':config.get('bins',20),'orientation':config.get('orientation','vertical'),
              'top_n':config.get('top_n',20),'order':config.get('order','descending')}
        result,figure=execute_request(frame,plan,draw=kind not in {'scatter','box'})
        table=result['table'];support=result.get('support');title=result['title']
        notes=[result['protocol']];insights=result['insights'];axis=figure.axes[0]
        if kind=='scatter':
            # Select positions rather than index labels: retained indices need not be unique.
            validmask=frame[columns].replace([np.inf,-np.inf],np.nan).notna().all(axis=1).to_numpy()
            all_positions=np.flatnonzero(validmask)
            chosen=pd.Series(all_positions).sample(n=5000,random_state=42).to_numpy() if len(all_positions)>5000 else all_positions
            if show and len(all_positions)>5000:
                # Reserve room for the most extreme flagged observations before sampling.
                extremes_arr=all_positions[mask[all_positions]]
                if len(extremes_arr)>50:
                    c0,c1=columns[0],columns[1]
                    med0=float(frame[c0].median());iqr0=max(float(frame[c0].quantile(.75)-frame[c0].quantile(.25)),1e-12)
                    med1=float(frame[c1].median());iqr1=max(float(frame[c1].quantile(.75)-frame[c1].quantile(.25)),1e-12)
                    s0=np.abs(frame[c0].to_numpy(dtype=float)[extremes_arr]-med0)/iqr0
                    s1=np.abs(frame[c1].to_numpy(dtype=float)[extremes_arr]-med1)/iqr1
                    scores=np.maximum(s0,s1)
                    top_idx=np.argsort(scores)[::-1][:50]
                    extremes=[int(extremes_arr[idx]) for idx in top_idx]
                else:
                    extremes=extremes_arr.tolist()
                reserved=set(extremes)
                chosen=np.asarray(extremes+[int(i) for i in chosen if i not in reserved][:5000-len(extremes)],dtype=int)
            points=frame.iloc[chosen][columns]
            axis.clear();normal=~mask[chosen] if show else np.ones(len(chosen),dtype=bool)
            if normal.any():axis.scatter(points.iloc[normal,0],points.iloc[normal,1],s=point_size,alpha=opacity,color=color,label='Measurements' if show else None)
            flagged=mask[chosen] if show else np.zeros(len(chosen),dtype=bool)
            if flagged.any():axis.scatter(points.iloc[flagged,0],points.iloc[flagged,1],s=point_size*1.4,alpha=min(1,opacity+.2),color='#e06a75',marker='x',label='Flagged by '+rule.upper())
            if flagged.any():axis.legend()
            if flagged.any():
                candidates=np.flatnonzero(flagged)
                ranked=sorted(candidates,key=lambda i:abs(float(points.iloc[i,1])-float(points.iloc[:,1].median()))+abs(float(points.iloc[i,0])-float(points.iloc[:,0].median())),reverse=True)[:3]
                for i in ranked:
                    axis.annotate(f'Row {int(chosen[i])+1}: {points.iloc[i,0]:g}, {points.iloc[i,1]:g}',(points.iloc[i,0],points.iloc[i,1]),xytext=(7,8),textcoords='offset points',fontsize=8,color='#a93a25',bbox={'facecolor':'#fff2d9','edgecolor':'#d58a30','alpha':.9,'pad':2})
            axis.set_xlabel(titles['xlabel'] or columns[0]);axis.set_ylabel(titles['ylabel'] or columns[1])
            notes.append(f'{len(chosen):,} complete finite pairs plotted; a deterministic sample is used above 5,000. Outliers are flagged if either axis exceeds its univariate rule, not a multivariate anomaly model.')
        elif kind=='histogram':
            for patch in axis.patches:
                patch.set_facecolor(color);patch.set_alpha(opacity);patch.set_edgecolor('white');patch.set_linewidth(1)
            median=float(frame[columns[0]].replace([np.inf,-np.inf],np.nan).median())
            axis.axvline(median,color='#258778',linewidth=1.8,label=f'Median · {median:,.4g}')
            if show:
                detail=fields[0]
                for key in ['lower','upper']:
                    bound=detail[key]
                    if bound is not None:axis.axvline(bound,color='#d95468',linestyle='--',linewidth=1.3,label='Outlier limits' if key=='lower' else None)
            axis.legend(loc='upper right')
        elif kind=='box':
            axis.clear()
            if box_scale=='shared':
                valid=[]
                for c in columns:
                    values=frame[c].replace([np.inf,-np.inf],np.nan).dropna()
                    if not values.empty:valid.append((c,values))
                axis.boxplot([s.to_numpy() for _,s in valid],tick_labels=[c for c,_ in valid],patch_artist=True,
                             showfliers=show,boxprops={'facecolor':color,'alpha':opacity},
                             medianprops={'color':'#258778','linewidth':2.3},
                             whiskerprops={'color':'#827398','linewidth':1.3},capprops={'color':'#827398'},
                             flierprops={'marker':'o','markerfacecolor':'#df6c7c','markeredgecolor':'#df6c7c','markersize':4,'alpha':.65})
                axis.set_xlabel(titles['xlabel'] or 'Measurement');axis.set_ylabel(titles['ylabel'] or 'Value');axis.tick_params(axis='x',labelrotation=25)
                if show:
                    for j,(c,series) in enumerate(valid):
                        _,details=iqr_evidence(frame,c)
                        unusual=series[(series<details['lower'])|(series>details['upper'])]
                        for idx in np.argsort(np.abs(unusual.to_numpy()-series.median()))[-2:]:
                            value=unusual.iloc[idx]
                            axis.annotate(f'{value:g}',(j+1,value),xytext=(9,2),textcoords='offset points',fontsize=9,color='#a93a25',bbox={'facecolor':'#fff2d9','edgecolor':'#d58a30','alpha':.9,'pad':2})
                notes.append('Shared-scale boxplot: all measurements use the same numeric axis, so variables with very different ranges may look compressed. Boxes and fliers use the conventional 1.5 × IQR rule.')
            else:
                # One independently scaled panel per feature keeps mixed units/ranges legible.
                # Whiskers show the ordinary 1.5-IQR extent; farther fliers are pinned to
                # the panel edge with a direction/count marker. Exact rows and values remain
                # available in the outlier table below the chart.
                panel_count=len(columns);panel_cols=2 if panel_count>1 else 1;panel_rows=int(np.ceil(panel_count/panel_cols))
                figure.clear();figure.set_size_inches(11.5,max(3.6,panel_rows*2.45),forward=True)
                axes=np.asarray(figure.subplots(panel_rows,panel_cols,squeeze=False)).ravel()
                axis=axes[0]
                box_style={'patch_artist':True,'showfliers':False,
                           'boxprops':{'facecolor':color,'alpha':opacity},
                           'medianprops':{'color':'#258778','linewidth':2.1},
                           'whiskerprops':{'color':'#827398','linewidth':1.2},
                           'capprops':{'color':'#827398','linewidth':1.1}}
                for panel,(c,ax) in enumerate(zip(columns,axes)):
                    finite_values=frame[c].replace([np.inf,-np.inf],np.nan).dropna().to_numpy(dtype=float)
                    ax.set_title(str(c),loc='left',fontsize=10,pad=7)
                    ax.title.set_gid('boxplot-panel-title')
                    ax.set_yticks([]);ax.set_ylim(.55,1.45);ax.set_axisbelow(True)
                    if not len(finite_values):
                        ax.text(.5,.5,'No finite values',transform=ax.transAxes,ha='center',va='center',color='#827398',fontsize=9)
                        ax.set_xlim(-1,1);ax.set_yticks([]);continue
                    ax.boxplot([finite_values],orientation='horizontal',positions=[1],widths=.48,**box_style)
                    ax.set_yticks([])
                    _,detail=iqr_evidence(frame,c)
                    low_fence,high_fence=detail['lower'],detail['upper']
                    whisker_low=float(finite_values[finite_values>=low_fence].min())
                    whisker_high=float(finite_values[finite_values<=high_fence].max())
                    span=whisker_high-whisker_low
                    if span>0:
                        pad=max(span*.12,float(np.spacing(max(abs(whisker_low),abs(whisker_high))))*16)
                    else:
                        pad=max(abs(whisker_low)*.08,1e-9) if whisker_low else 1.0
                    left,right=whisker_low-pad,whisker_high+pad
                    if not np.isfinite(left):left=whisker_low
                    if not np.isfinite(right):right=whisker_high
                    if left==right:left,right=whisker_low-1,whisker_high+1
                    ax.set_xlim(left,right)
                    below=int((finite_values<low_fence).sum());above=int((finite_values>high_fence).sum())
                    if show and (below or above):
                        marker_color='#df5873'
                        if below:ax.scatter([left],[1],marker='<',s=45,color=marker_color,zorder=5,clip_on=False)
                        if above:ax.scatter([right],[1],marker='>',s=45,color=marker_color,zorder=5,clip_on=False)
                        summary=[]
                        if below:summary.append(f'{below} below scale')
                        if above:summary.append(f'{above} above scale')
                        ax.text(.99,.91,' · '.join(summary),transform=ax.transAxes,ha='right',va='top',fontsize=8,color='#a93a25')
                    if panel//panel_cols==panel_rows-1:ax.set_xlabel(titles['xlabel'] or 'Value')
                    if titles['ylabel'] and panel%panel_cols==0:ax.set_ylabel(titles['ylabel'])
                for ax in axes[panel_count:]:ax.set_visible(False)
                figure.suptitle(title)
                notes.append('Independent-scale boxplots use a separate numeric axis for each selected measurement. Boxes and whiskers use the conventional 1.5 × IQR rule. Fliers beyond the visible whisker range are marked at the panel edge with their below/above counts; open the flagged-row table for exact values and row numbers. Use Shared scale when absolute magnitudes must be compared directly.')
        elif kind=='bar':
            for patch in axis.patches:
                patch.set_facecolor(color);patch.set_alpha(opacity);patch.set_edgecolor('white');patch.set_linewidth(.8)
            if len(axis.patches)<=24:
                from matplotlib.container import BarContainer
                for container in axis.containers:
                    if isinstance(container,BarContainer):
                        axis.bar_label(container,fmt=lambda v:f'{v:,.4g}' if np.isfinite(v) else '',padding=5,fontsize=9,color='#635478')
                axis.margins(y=.15 if config.get('orientation','vertical')=='vertical' else .05,
                             x=.15 if config.get('orientation')=='horizontal' else .05)
    if not (kind=='box' and box_scale=='independent'):axis.set_title(title)
    if kind=='correlation':
        if titles['xlabel']:axis.set_xlabel(titles['xlabel'])
        if titles['ylabel']:axis.set_ylabel(titles['ylabel'])
    if config.get('grid',True) and kind not in {'correlation','missing'}:
        if kind=='box' and box_scale=='independent':
            for panel_axis in figure.axes:panel_axis.grid(axis='x',alpha=.17);panel_axis.set_axisbelow(True)
        else:axis.grid(axis='y',alpha=.17);axis.set_axisbelow(True)
    interactive=None
    if kind=='scatter':
        xs=frame[columns[0]].iloc[chosen].tolist()
        ys=frame[columns[1]].iloc[chosen].tolist()
        interactive={'columns':columns,'points':[[int(pos),float(x),float(y)] for pos,x,y in zip(chosen.tolist(),xs,ys)],
            'flagged_positions':[int(pos) for pos in chosen.tolist() if show and mask[pos]],
            'note':'Up to 5,000 finite points shown. Region selection checks all active rows, including points omitted from this display.'}
    from .chart_style import style_figure
    style_figure(figure)
    if interactive is not None:
        interactive['axes'] = {'x': _scatter_axis(axis.xaxis), 'y': _scatter_axis(axis.yaxis)}
    return {'title':title,'kind':kind,'config':config,'table':table,'support':support,'pairs':pair_table,'interactive':interactive,'missingness':missingness,
            'insights':insights,'outliers':outliers,'rows':len(frame),
            'protocol':' '.join(notes)+' All chart operations are exploratory and leave the active dataset unchanged.'},figure


def finite(v):
    return float(v) if pd.notna(v) and np.isfinite(v) else None


def select_region(frame,config):
    columns=config.get('columns',[])
    if len(columns)!=2 or any(c not in numeric_columns(frame) for c in columns):raise ValueError('Choose two numeric scatter axes.')
    bounds=[config.get(k) for k in ['xmin','xmax','ymin','ymax']]
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) for v in bounds):raise ValueError('Select a finite plot region.')
    xmin,xmax,ymin,ymax=bounds
    if xmin>xmax or ymin>ymax:raise ValueError('Invalid selection bounds.')
    x,y=frame[columns[0]],frame[columns[1]]
    mask=(x.between(xmin,xmax)&y.between(ymin,ymax)).fillna(False).to_numpy(dtype=bool)
    positions=np.flatnonzero(mask).tolist();subset=frame.iloc[positions[:100]]
    return {'positions':positions,'count':len(positions),'bounds':dict(zip(['xmin','xmax','ymin','ymax'],bounds)),
        'preview':{'columns':['Active row',*frame.columns],'index':list(range(len(subset))),
                   'data':[[pos+1,*row] for pos,row in zip(positions,json_values(subset))]}}


def json_values(frame):
    rows=[]
    for row in frame.itertuples(index=False,name=None):
        values=[]
        for v in row:
            if pd.isna(v):values.append(None)
            elif isinstance(v,(float,np.floating)) and not np.isfinite(v):values.append('Infinity' if v>0 else '-Infinity')
            elif isinstance(v,(int,np.integer)):values.append(int(v))
            elif isinstance(v,(float,np.floating)):values.append(float(v))
            else:values.append(str(v))
        rows.append(values)
    return rows
