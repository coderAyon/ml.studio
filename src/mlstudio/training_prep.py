"""Preparation choices fitted exclusively on training rows, including outlier fences."""
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin

from .preparation_options import (CATEGORY_ENCODINGS, DEFAULT_PREPARATION, MAX_CATEGORY_LEVELS,
                                  NO_PREPROCESSING, PROJECTION_METHODS, RANKING_METHODS,
                                  assert_evaluation_ready, validate_preparation)


def encoded_width_bound(frame, preparation=None):
    """Conservative dense width before reduction, without learning any statistics.

    Count possible numeric missing indicators and the same one-hot cap used by
    build_pipeline. This is an element budget, not a peak-process-RAM guarantee.
    """
    p = validate_preparation(preparation)
    numeric = list(frame.select_dtypes(include='number').columns)
    width = len(numeric)
    if p['missing_indicators']:
        width += sum(bool(frame[c].isna().any()) for c in numeric)
    for c in frame:
        if c not in numeric:
            method = p['categorical_encodings'].get(c, 'one_hot')
            if method == 'tfidf':
                width += p['text_max_features']
            elif method == 'ordinal':
                width += 1
            else:
                # A training-fold imputer can add one category for absent values.
                width += min(MAX_CATEGORY_LEVELS, max(1, frame[c].nunique() + int(frame[c].isna().any())))
    return width


def numeric_pipeline(preparation, training_rows=100, seed=42):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer,KNNImputer
    from sklearn.preprocessing import StandardScaler,RobustScaler,MinMaxScaler,MaxAbsScaler,Normalizer,KBinsDiscretizer,QuantileTransformer
    p=validate_preparation(preparation);steps=[]
    if p['outliers']=='cap_iqr':steps.append(('outliers',FoldIQRCapper()))
    if p['imputation']=='knn':imputer=KNNImputer(n_neighbors=p['knn_neighbors'],add_indicator=p['missing_indicators'],keep_empty_features=True)
    elif p['imputation']!='none':imputer=SimpleImputer(strategy=p['imputation'],fill_value=p['constant_value'] if p['imputation']=='constant' else None,
                               add_indicator=p['missing_indicators'],keep_empty_features=True)
    else:imputer='passthrough'
    steps.append(('imputer',imputer))
    if p['discretization']!='none':steps.append(('discretizer',KBinsDiscretizer(n_bins=p['bins'],encode='ordinal',strategy=p['discretization'],subsample=20000 if p['discretization']=='kmeans' else None,quantile_method='averaged_inverted_cdf',random_state=seed)))
    scalers={'standard':StandardScaler(),'center':StandardScaler(with_std=False),
             'robust':RobustScaler(),'minmax':MinMaxScaler(),'minmax_symmetric':MinMaxScaler(feature_range=(-1,1)),
             'maxabs':MaxAbsScaler(),'l1':Normalizer(norm='l1'),'l2':Normalizer(norm='l2'),'none':'passthrough'}
    if p['scaling'] in {'quantile_uniform', 'quantile_normal'}:
        scaler = QuantileTransformer(n_quantiles=min(100, training_rows),
                                     output_distribution=p['scaling'].removeprefix('quantile_'),
                                     random_state=seed)
    else:
        scaler = scalers[p['scaling']]
    steps.append(('scaler', scaler))
    return Pipeline(steps)


class BoundedFeatureSelector(BaseEstimator,TransformerMixin):
    """Rank encoded training features and keep their original values on transform."""
    def __init__(self,k=10,regression=False,method="f_test",seed=42):
        self.k=k
        self.regression=regression
        self.method=method
        self.seed=seed
    def fit(self,x,y):
        from sklearn.feature_selection import SelectKBest, chi2, f_classif, f_regression
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
        from functools import partial
        self.n_features_in_=x.shape[1]
        if self.method=="chi2" and self.regression:
            raise ValueError("Chi-square feature selection requires a classification outcome.")
        if self.method=="mutual_information":
            if x.size > 500_000:
                raise ValueError("Mutual information supports up to 500,000 encoded cells per training fold.")
            score = partial(mutual_info_regression if self.regression else mutual_info_classif, random_state=self.seed)
        elif self.method=="chi2":
            score = chi2
            if np.min(x)<0:
                raise ValueError("Chi-square needs nonnegative features. Use Min–Max scaling or another ranking method.")
        else:
            score = f_regression if self.regression else f_classif
        self.selector_=SelectKBest(score,k=min(self.k,x.shape[1])).fit(x,y)
        # Transform only uses scores_ and the selected mask. Avoid serializing a
        # functools.partial and preserve the constrained model bundle schema.
        if self.method=="mutual_information":
            self.selector_.score_func = mutual_info_regression if self.regression else mutual_info_classif
        return self
    def transform(self,x):return self.selector_.transform(x)
    def get_feature_names_out(self,input_features=None):
        features=np.asarray(input_features if input_features is not None else ['x'+str(i) for i in range(self.n_features_in_)],dtype=object)
        return features[self.selector_.get_support()]


class FoldTextVectorizer(BaseEstimator, TransformerMixin):
    """A bounded one-column TF-IDF transform with one fitted vocabulary."""

    def __init__(self, max_features=100):
        self.max_features = max_features

    def _documents(self, x):
        import pandas as pd

        values = np.asarray(x, dtype=object)
        if values.ndim != 2 or values.shape[1] != 1:
            raise ValueError('TF-IDF expects one text column.')
        documents = [str(value) if pd.notna(value) else '' for value in values[:, 0]]
        if sum(map(len, documents)) > 4_000_000:
            raise ValueError('A TF-IDF column supports up to four million characters per batch.')
        return documents

    def fit(self, x, y=None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(max_features=self.max_features)
        try:
            vectorizer.fit(self._documents(x))
        except ValueError as exc:
            if 'empty vocabulary' in str(exc):
                raise ValueError('This TF-IDF column has no usable words in the training rows.') from exc
            raise
        self.vectorizer_ = vectorizer
        self.n_features_in_ = 1
        return self

    def transform(self, x):
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, 'vectorizer_')
        if len(x) * len(self.vectorizer_.vocabulary_) > 5_000_000:
            raise ValueError('TF-IDF output exceeds the local memory budget. Use a smaller batch.')
        return self.vectorizer_.transform(self._documents(x)).toarray()

    def get_feature_names_out(self, input_features=None):
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, 'vectorizer_')
        name = str(input_features[0]) if input_features is not None else 'text'
        return np.asarray([f'{name}__{word}' for word in self.vectorizer_.get_feature_names_out()], dtype=object)


def fitted_preparation_summary(pipeline):
    """Actual fitted fields and dimensions, not advice pretending to be model evidence."""
    pre=pipeline.named_steps['preprocess'];numeric=pre.named_transformers_['numeric'];categorical=pre.named_transformers_['categorical']
    fields=[]
    if hasattr(numeric,'named_steps'):
        imputer=numeric.named_steps['imputer']
        statistics=getattr(imputer,'statistics_',None) if imputer!='passthrough' else None
        if statistics is not None:
            for col,value in zip(pre.transformers_[0][2],statistics):
                fields.append({'column':col,'fill_value':float(value) if np.isfinite(value) else None})
    names=pipeline[:-1].get_feature_names_out().tolist()
    ranking = None
    if 'feature_selection' in pipeline.named_steps:
        selector = pipeline.named_steps['feature_selection'].selector_
        input_names = pipeline[:list(pipeline.named_steps).index('feature_selection')].get_feature_names_out()
        scores = selector.scores_
        selected = selector.get_support()
        order = np.argsort(-np.where(np.isfinite(scores), scores, -np.inf), kind='stable')
        ranking = {
            'total': len(scores),
            'method':getattr(pipeline.named_steps['feature_selection'],'method','f_test'),
            'rows': [
                {'feature': str(input_names[i]),
                 'score': float(scores[i]) if np.isfinite(scores[i]) else None,
                 'selected': bool(selected[i])}
                for i in order[:100]
            ],
        }
    projection = pipeline.named_steps.get("pca", pipeline.named_steps.get("projection"))
    variance = getattr(projection, "explained_variance_ratio_", [])
    text_features = [{'column': columns[0], 'terms': len(transformer.vectorizer_.vocabulary_)}
                     for _, transformer, columns in pre.transformers_ if isinstance(transformer, FoldTextVectorizer)]
    return {'encoded_columns':names,'output_features':len(names),'numeric_fill_values':fields,
            'text_features':text_features,
            'feature_ranking':ranking,
            'explained_variance_ratio':[float(v) if np.isfinite(v) else None for v in variance],
            'numeric_features':list(pre.transformers_[0][2]),'categorical_features':list(pre.transformers_[1][2]),
            'steps':[name for name,_ in pipeline.steps[:-1]],
            'note':'Learned from training rows only. Feature rankings estimate association. Projection components replace original feature axes.'}


class FoldIQRCapper(BaseEstimator,TransformerMixin):
    """Clip numeric features using finite quartiles fitted on the current training split."""
    def fit(self,x,y=None):
        values=np.asarray(x,dtype=float)
        self.n_features_in_=values.shape[1]
        self.lower_=np.full(self.n_features_in_,-np.inf)
        self.upper_=np.full(self.n_features_in_,np.inf)
        for j in range(self.n_features_in_):
            s=values[:,j];s=s[np.isfinite(s)]
            if s.size:
                q1,q3=np.quantile(s,[.25,.75]);iqr=q3-q1
                if iqr>0 and np.isfinite(iqr):
                    self.lower_[j]=q1-1.5*iqr;self.upper_[j]=q3+1.5*iqr
        return self

    def transform(self,x):
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self,'lower_')
        values=np.asarray(x,dtype=float)
        if values.shape[1]!=self.n_features_in_:raise ValueError("Numeric feature count changed.")
        return np.clip(values,self.lower_,self.upper_)

    def get_feature_names_out(self,input_features=None):
        return np.asarray(input_features if input_features is not None else ['x'+str(i) for i in range(self.n_features_in_)],dtype=object)
