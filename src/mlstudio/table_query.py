"""Read-only positional table queries, suitable for worker execution."""
import json
import numpy as np
import pandas as pd
from .jobs import checkpoint


def _search_column(series, search):
    """Match a literal query while avoiding pandas string boxing for integer data."""
    if (pd.api.types.is_integer_dtype(series.dtype)
            and not pd.api.types.is_bool_dtype(series.dtype)
            and not any(character.isalpha() for character in search)):
        raw=series.to_numpy(copy=False)
        # Nullable extension integers may convert to float64 in NumPy and lose
        # low bits above 2**53. Keep those on pandas' exact string path.
        if raw.dtype.kind in 'iu':
            return np.char.find(raw.astype(str),search)>=0
    return series.astype('string').str.contains(search,case=False,regex=False,na=False).to_numpy(dtype=bool)


def table_page(frame, options, outlier_masks):
    positions=np.arange(len(frame))
    if options.get('outliers_only'):
        column=options.get('outlier_column')
        mask=outlier_masks.get(column)
        if mask is None:
            mask=np.logical_or.reduce(list(outlier_masks.values())) if outlier_masks else np.zeros(len(frame),dtype=bool)
        positions=positions[mask]
    search=str(options.get('search',''))
    if search:
        matched=np.zeros(len(positions),dtype=bool)
        for column in frame:
            checkpoint()
            matched |= _search_column(frame[column].iloc[positions],search)
        positions=positions[matched]
    column=options.get('sort')
    if column in frame:
        checkpoint()
        s=frame[column].iloc[positions].reset_index(drop=True)
        ordered=s.sort_values(ascending=not options.get('descending',False),kind='stable',key=lambda s:s.astype(str) if s.dtype=='object' else s).index
        positions=positions[ordered]
    total=len(positions);page=min(max(0,int(options.get('page',0))),max(0,(total-1)//100))
    positions=positions[page*100:(page+1)*100]
    return {'preview':json.loads(frame.iloc[positions].to_json(orient='split',date_format='iso')),
            'positions':positions.tolist(),'table_page':page,'filtered_rows':total}
