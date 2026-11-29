"""Preparation settings and leakage checks without loading the estimator stack."""
import numpy as np


DEFAULT_PREPARATION={"imputation":"median","scaling":"standard","outliers":"keep","excluded":[],
 "constant_value":0.,"categorical_imputation":"most_frequent","categorical_constant":"Missing",
 "knn_neighbors":5,"category_min_count":1,"missing_indicators":False,"discretization":"none","bins":5,
 "remove_constant":False,"feature_selection":"none","selection_k":10,"pca_components":2,
 "categorical_encodings":{}, "text_max_features":100}
# The workflow Preprocess node starts with no optional transformation enabled.
# Keep this separate from the guided trainer's safe defaults.
NO_PREPROCESSING={**DEFAULT_PREPARATION,"imputation":"none","categorical_imputation":"none","scaling":"none","excluded":[]}
MAX_CATEGORY_LEVELS = 100
RANKING_METHODS = {"f_test", "mutual_information", "chi2"}
PROJECTION_METHODS = {"pca", "svd", "random_projection"}
CATEGORY_ENCODINGS = {"one_hot", "drop_first", "ordinal", "tfidf"}


def validate_preparation(preparation,columns=None,target=None):
    if preparation is None:preparation={}
    if not isinstance(preparation,dict) or set(preparation)-set(DEFAULT_PREPARATION):
        raise ValueError("Invalid training preparation settings.")
    p={**DEFAULT_PREPARATION,**preparation}
    if p['imputation'] not in {'none','median','mean','most_frequent','constant','knn'} or p['scaling'] not in {'standard','center','robust','minmax','minmax_symmetric','maxabs','l1','l2','quantile_uniform','quantile_normal','none'} or p['outliers'] not in {'keep','cap_iqr'}:
        raise ValueError("Choose supported imputation, scaling and outlier settings.")
    if p['categorical_imputation'] not in {'none','most_frequent','constant'} or not isinstance(p['categorical_constant'],str) or not p['categorical_constant'].strip() or len(p['categorical_constant'])>100:
        raise ValueError('Choose no category filling, the most common category, or a nonempty label up to 100 characters.')
    if isinstance(p['constant_value'],bool) or not isinstance(p['constant_value'],(int,float)) or not np.isfinite(p['constant_value']):
        raise ValueError('Numeric fill constant must be a finite number.')
    if any(type(p[key]) is not bool for key in ['missing_indicators','remove_constant']):raise ValueError('Indicator/constant-feature options must be on or off.')
    if p['missing_indicators'] and p['imputation']=='none':raise ValueError('Enable numeric missing-value imputation before adding missing-value indicators.')
    for key,lower,upper in [('knn_neighbors',1,15),('bins',2,20),('selection_k',1,100),('pca_components',1,50),('category_min_count',1,20000)]:
        if type(p[key]) is not int or not lower<=p[key]<=upper:raise ValueError(f'{key} must be an integer from {lower} to {upper}.')
    if p['discretization'] not in {'none','uniform','quantile','kmeans'} or p['feature_selection'] not in {'none'} | RANKING_METHODS | PROJECTION_METHODS:
        raise ValueError('Choose supported discretization and feature-reduction methods.')
    if not isinstance(p['excluded'],list) or any(not isinstance(c,str) for c in p['excluded']) or len(p['excluded'])!=len(set(p['excluded'])):
        raise ValueError("Choose distinct feature columns to exclude.")
    if columns is not None and any(c not in columns for c in p['excluded']):raise ValueError("An excluded feature is no longer present. Review preprocessing.")
    if target and target in p['excluded']:raise ValueError("The outcome cannot be excluded. Review the feature exclusions in Preprocessing.")
    encodings = p['categorical_encodings']
    if (not isinstance(encodings, dict) or len(encodings) > 200
            or any(not isinstance(column, str) or not column or not isinstance(method, str) or method not in CATEGORY_ENCODINGS
                   for column, method in encodings.items())):
        raise ValueError('Choose a supported encoding for each text or category column.')
    if sum(method == 'tfidf' for method in encodings.values()) > 8:
        raise ValueError('Choose at most eight TF-IDF columns.')
    if type(p['text_max_features']) is not int or not 10 <= p['text_max_features'] <= 500:
        raise ValueError('text_max_features must be an integer from 10 to 500.')
    return {**p,'excluded':list(p['excluded']),'categorical_encodings':dict(encodings)}


def assert_evaluation_ready(dataset, *, allow_exploratory=False):
    active_log=dataset.log[:dataset.index]
    from .preprocessing import EXPLORATORY_OPERATIONS, active_normalizations, transformation_steps
    operations={op['operation'] for op in transformation_steps(active_log)}
    if not active_normalizations(active_log):
        operations.discard("Normalize feature")
    applied=operations & EXPLORATORY_OPERATIONS
    if applied and not allow_exploratory:
        raise ValueError("Undo full-data learned transformations or cleaning before evaluation, or explicitly confirm exploratory training. The holdout score may be optimistic because test rows influenced preprocessing.")
    return bool(applied)
