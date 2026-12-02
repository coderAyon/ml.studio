"""Tabular file import and immutable-by-convention dataset versions."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
from uuid import uuid4
import numpy as np
import pandas as pd

DATASET_FILTER = "Datasets (*.csv *.tsv *.txt *.arff *.xlsx *.xlsm *.json);;All files (*)"
EXCEL_EXTENSIONS = {'.xlsx', '.xlsm'}


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON field {key!r}.")
        result[key] = value
    return result


def _load_records(source, encoding):
    with source.open(encoding=encoding) as stream:
        payload = json.load(stream, object_pairs_hook=_unique_json_object)
    if isinstance(payload, dict) and set(payload) == {"records"}:
        payload = payload["records"]
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError('JSON datasets need an array of row objects or an object with a "records" array.')
    if any(not key.strip() or isinstance(value, (dict, list)) for row in payload for key, value in row.items()):
        raise ValueError("JSON datasets need nonempty field names and scalar values. Flatten nested fields first.")
    # Construct by column to retain exact integers when records omit an ID.
    columns = dict.fromkeys(key for row in payload for key in row)
    result = {}
    for key in columns:
        values = [row.get(key) for row in payload]
        observed = [value for value in values if value is not None]
        if observed and all(type(value) is int for value in observed):
            if min(observed) >= -(2**63) and max(observed) < 2**63:
                result[key] = pd.array(values, dtype="Int64")
            elif min(observed) >= 0 and max(observed) < 2**64:
                result[key] = pd.array(values, dtype="UInt64")
            else:
                raise ValueError(f"JSON integers in {key!r} exceed the supported integer range. Store IDs as strings.")
        elif any(type(value) is int and abs(value) > 2**53 for value in observed):
            result[key] = pd.Series(values, dtype=object)
        else:
            result[key] = values
    return pd.DataFrame(result)


def schema_fingerprint(frame):
    """Column names, dtypes and nominal domains, independently of value hashes."""
    import hashlib,json
    schema=[]
    for name in frame:
        series=frame[name]
        item={'name':str(name),'dtype':str(series.dtype)}
        if isinstance(series.dtype,pd.CategoricalDtype):
            item.update(ordered=series.cat.ordered,category_dtype=str(series.cat.categories.dtype),
                categories=[str(value) for value in series.cat.categories])
        schema.append(item)
    return hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest()


def _check_workbook(source):
    from zipfile import BadZipFile, ZipFile
    try:
        with ZipFile(source) as workbook:
            if sum(member.file_size for member in workbook.infolist()) > 500_000_000:
                raise ValueError('The expanded Excel workbook exceeds 500 MB.')
    except BadZipFile as exc:
        raise ValueError('Choose a valid .xlsx or .xlsm workbook.') from exc


def excel_sheet_names(path):
    source = Path(path)
    if source.stat().st_size > 250_000_000:
        raise ValueError('This release supports dataset files up to 250 MB. Use a smaller extract.')
    _check_workbook(source)
    with pd.ExcelFile(source, engine='openpyxl') as workbook:
        if not workbook.sheet_names:
            raise ValueError('This workbook has no data worksheets.')
        return workbook.sheet_names


def load_csv(path: str, delimiter: str | None = None, encoding: str = "utf-8-sig", header: bool = True, decimal: str = ".", sheet_name: str | None = None) -> pd.DataFrame:
    source = Path(path)
    if source.stat().st_size > 250_000_000:
        raise ValueError("This release supports dataset files up to 250 MB. Use a smaller extract.")
    suffix = source.suffix.lower()
    if suffix == '.arff':
        from .arff_io import load_arff
        return load_arff(source, encoding=encoding)
    if suffix in EXCEL_EXTENSIONS or suffix == '.json':
        if suffix == '.json':
            frame = _load_records(source, encoding)
        else:
            if sheet_name is not None and (not isinstance(sheet_name, str) or not sheet_name):
                raise ValueError('Choose a valid Excel worksheet name.')
            _check_workbook(source)
            frame = pd.read_excel(source, engine='openpyxl', header=0 if header else None,
                                  sheet_name=sheet_name if sheet_name is not None else 0)
        if frame.empty:
            raise ValueError("The dataset has no data rows or columns.")
        frame.columns = frame.columns.map(str)
        return frame
    with source.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(65536)
    if not sample.strip():
        raise ValueError("The CSV file is empty.")
    if delimiter is None and suffix == ".tsv":
        delimiter = "\t"
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
    frame = pd.read_csv(source, sep=delimiter, encoding=encoding, header=0 if header else None, decimal=decimal, on_bad_lines="error")
    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    frame.columns = frame.columns.map(str)
    if header:
        raw_names = next(csv.reader(sample.splitlines(), delimiter=delimiter))
        frame.attrs["duplicate_headers"] = sorted({name for name in raw_names if raw_names.count(name) > 1})
    return frame


@dataclass
class Transformation:
    operation: str
    columns: list[str]
    value: str = ""

    def preview(self, frame: pd.DataFrame) -> pd.DataFrame:
        from .feature_transforms import FEATURE_TRANSFORMS, transform_feature
        try:
            settings=json.loads(self.value) if self.value else {}
        except (TypeError,json.JSONDecodeError):
            settings={}
        batch=settings.get('batch_operations') if isinstance(settings,dict) else None
        if batch is not None:
            if not isinstance(batch,list) or not batch or len(batch)>500:
                raise ValueError("This saved cleaning plan is invalid or too large.")
            result=frame
            for payload in batch:
                if not isinstance(payload,dict) or set(payload)-{'operation','columns','value'}:
                    raise ValueError("This saved cleaning plan contains an invalid step.")
                result=Transformation(**payload).preview(result)
                if result.empty or not len(result.columns):
                    raise ValueError("This cleaning plan would remove every row or column.")
            return result
        if self.operation in FEATURE_TRANSFORMS:
            return transform_feature(frame, self.operation, self.columns[0], settings)
        if self.operation in {"Keep columns", "Reorder columns"}:
            if self.operation == "Reorder columns" and set(self.columns) != set(frame.columns):
                raise ValueError("List every column in the desired order.")
            return frame.loc[:, self.columns].copy(deep=True)
        if self.operation in {"Cap outliers (IQR) across columns","Remove outlier rows (IQR) across columns"}:
            from .preprocessing import apply_operation
            return apply_operation(frame,self.operation,self.columns,self.value)
        if self.operation in {"Cap outliers (IQR)","Remove outlier rows (IQR)","Drop missing rows"}:
            from .preprocessing import apply_operation
            return apply_operation(frame,self.operation,self.columns[0] if self.columns else '',self.value)
        if self.operation in {"Normalize feature", "De-normalize feature", "Discretize feature",
                              "One-hot encode", "Randomize rows", "Remove sparse feature",
                              "Remove constant feature", "Filter numeric range"}:
            from .preprocessing import apply_operation
            return apply_operation(frame, self.operation, self.columns[0] if self.columns else '', self.value)
        result = frame.copy(deep=True)
        if self.operation == 'Select row positions':
            positions=json.loads(self.value)
            if not isinstance(positions,list) or not positions or len(set(positions))!=len(positions) or any(type(p) is not int or not 0<=p<len(frame) for p in positions):raise ValueError('Choose valid distinct row positions.')
            return result.iloc[positions].reset_index(drop=True)
        if self.operation == "Remove duplicates":
            return result.drop_duplicates().reset_index(drop=True)
        if self.operation == "Drop columns":
            return result.drop(columns=self.columns)
        if self.operation == "Filter rows":
            column = self.columns[0]
            return result[result[column].astype("string").str.contains(self.value, regex=False, case=False, na=False)].reset_index(drop=True)
        if self.operation == "Rename column":
            name = self.value.strip()
            if not name or name in result.columns:
                raise ValueError("Choose a nonempty, unique column name.")
            return result.rename(columns={self.columns[0]: name})
        for column in self.columns:
            series = result[column]
            if self.operation == "Fill missing":
                numeric=pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
                datetime_column=pd.api.types.is_datetime64_any_dtype(series)
                boolean_column=pd.api.types.is_bool_dtype(series)
                try:settings=json.loads(self.value) if self.value else {}
                except (TypeError,json.JSONDecodeError):settings={}
                if not isinstance(settings,dict):settings={}
                method=settings.get('method','auto')
                if method=='auto':method='median' if numeric else 'most_frequent'
                if method=='mode':method='most_frequent'
                if method=='constant':
                    if numeric:
                        try:fill=float(settings['constant'])
                        except (KeyError,TypeError,ValueError) as exc:raise ValueError('Enter a finite numeric fill value.') from exc
                        if not math.isfinite(fill):raise ValueError('Enter a finite numeric fill value.')
                        if pd.api.types.is_integer_dtype(series) and not fill.is_integer():series=series.astype('Float64')
                    elif datetime_column:
                        try:
                            fill=pd.Timestamp(settings['constant'])
                            if series.dt.tz is not None and fill.tzinfo is None:fill=fill.tz_localize(series.dt.tz)
                            elif series.dt.tz is None and fill.tzinfo is not None:fill=fill.tz_localize(None)
                        except (KeyError,TypeError,ValueError) as exc:
                            raise ValueError('Enter a valid date for the missing values.') from exc
                    elif boolean_column:
                        raw=str(settings.get('constant','')).strip().casefold()
                        if raw not in {'true','false','yes','no','1','0'}:
                            raise ValueError('Choose True or False for this Boolean column.')
                        fill=raw in {'true','yes','1'}
                    else:
                        if 'constant' not in settings:raise ValueError('Enter the category label to use for missing values.')
                        fill=str(settings['constant']).strip()
                        if not fill or len(fill)>100:raise ValueError('Enter a category label between 1 and 100 characters.')
                elif method in {'median','mean'} and numeric:
                    fill=series.median() if method=='median' else series.mean()
                    if pd.isna(fill):raise ValueError(f'This numeric column is entirely missing and has no observed values for {method} filling. Choose a constant instead.')
                    if pd.api.types.is_integer_dtype(series) and not float(fill).is_integer():series=series.astype('Float64')
                elif method=='most_frequent':
                    mode=series.mode(dropna=True)
                    if mode.empty:
                        if settings.get('method','auto')=='auto' and not numeric:fill='Missing'
                        else:raise ValueError('This column has no observed value for most-frequent filling. Choose a constant instead.')
                    else:fill=mode.iloc[0]
                else:
                    raise ValueError('Choose Median, Mean, Most frequent, or a Constant that matches this column type.')
                if isinstance(series.dtype,pd.CategoricalDtype) and fill not in series.cat.categories:series=series.cat.add_categories([fill])
                result[column] = series.fillna(fill)
            elif self.operation == "Trim whitespace":
                result[column] = series.map(lambda x: x.strip() if isinstance(x, str) else x)
            elif self.operation == "Lowercase labels":
                result[column] = series.map(lambda x: x.lower() if isinstance(x, str) else x)
            elif self.operation == "Standardize text case":
                from .quality_rules import standardize_text_series
                cfg = settings if isinstance(settings, dict) else {}
                result[column] = standardize_text_series(
                    series,
                    case=str(cfg.get("case", "title")),
                    trim=bool(cfg.get("trim", True)),
                    clear_missing_tokens=bool(cfg.get("clear_missing_tokens", False)),
                    clear_numbers=bool(cfg.get("clear_numbers", False)),
                )
            elif self.operation == "Clean mixed numeric":
                from .quality_rules import parse_mixed_numeric
                cfg = settings if isinstance(settings, dict) else {}
                result[column] = parse_mixed_numeric(series, mode=str(cfg.get("mode", "extract")))
            elif self.operation == "Convert to numeric":
                result[column] = pd.to_numeric(series, errors="raise")
            elif self.operation == "Convert to text":
                result[column] = series.astype("string")
            elif self.operation == "Convert to category":
                result[column] = series.astype("category")
            elif self.operation == "Convert to datetime":
                result[column] = pd.to_datetime(series, errors="raise", format="mixed")
            elif self.operation == "Replace infinity with missing":
                result[column] = series.replace([float("inf"),float("-inf")],float("nan"))
            else:
                raise ValueError(f"Unsupported transformation: {self.operation}")
        return result


class DatasetVersions:
    def __init__(self, frame: pd.DataFrame):
        self.versions = [frame.copy(deep=True)]
        self._revision_ids = [uuid4().hex]
        self.index = 0
        self.log: list[dict] = []
        self._description = None
        self._outlier_mask_cache = None
        self._outlier_count_cache = None
        self._guidance = None

    @property
    def row_count(self):
        return len(self.versions[self.index])

    @property
    def column_count(self):
        return len(self.versions[self.index].columns)

    def describe(self):
        """Exact metadata, shared by views; never expose mutable cached evidence."""
        from .analyzer import profile
        from copy import deepcopy
        if self._description is None or self._description[0] != self.revision_id:
            masks={}
            description=profile(self.versions[self.index],_outlier_masks=masks)
            self._description = (self.revision_id, description)
            self._outlier_mask_cache=(self.revision_id,masks)
            combined=np.zeros(len(self.versions[self.index]),dtype=bool)
            for mask in masks.values():
                np.logical_or(combined,mask,out=combined)
            cells=sum(field['outliers']['outlier_count'] for field in description['fields']
                if field.get('outliers',{}).get('outlier_count') is not None)
            self._outlier_count_cache=(self.revision_id,int(combined.sum()),int(cells))
        return deepcopy(self._description[1])

    def outlier_masks(self):
        """Return cached positional IQR masks for the active revision.

        Arrays are read-only by contract and shared with the profile calculation;
        UI consumers should inspect them without mutation.
        """
        revision=self.revision_id
        if self._outlier_mask_cache is None or self._outlier_mask_cache[0]!=revision:
            self.describe()
        return dict(self._outlier_mask_cache[1])

    def outlier_counts(self):
        """Return the profile's cached union-row and per-cell IQR counts."""
        revision=self.revision_id
        if self._outlier_count_cache is None or self._outlier_count_cache[0]!=revision:
            self.describe()
        return self._outlier_count_cache[1:]

    def guidance(self,target,task):
        from .guidance import preprocessing_plan
        from copy import deepcopy
        key=(self.revision_id,target,task)
        if self._guidance is None or self._guidance[0]!=key:
            self._guidance=(key,preprocessing_plan(self.versions[self.index],target,task,summary=self.describe()))
        return deepcopy(self._guidance[1])

    def cache_guidance(self,target,task,value):
        """Install guidance computed alongside a new immutable dataset version."""
        from copy import deepcopy
        self._guidance=((self.revision_id,target,task),deepcopy(value))

    @property
    def current(self):
        return self.versions[self.index].copy(deep=True)

    @property
    def current_view(self):
        """Internal read-only view of the active immutable-by-convention version.

        UI readers can use this to avoid materializing another full DataFrame.
        Callers must not mutate it; use ``current`` when an owned, mutable copy
        is needed. Version-changing operations always create a new DataFrame.
        """
        return self.versions[self.index]

    @property
    def revision_id(self):
        """Identity of this retained version, independent of its history position."""
        return self._revision_ids[self.index]

    def _record_version(self, operation: Transformation, new: pd.DataFrame):
        if not isinstance(operation, Transformation):
            raise TypeError("A validated Transformation is required.")
        if not isinstance(new, pd.DataFrame) or new.empty or not len(new.columns):
            raise ValueError("This change would leave no data. Keep at least one row and column.")
        self.versions = self.versions[:self.index + 1] + [new]
        self._revision_ids = self._revision_ids[:self.index + 1] + [uuid4().hex]
        self.log = self.log[:self.index] + [{"operation":operation.operation,"columns":list(operation.columns),"value":operation.value}]
        self.index += 1
        self._description = self._outlier_mask_cache = self._outlier_count_cache = self._guidance = None

    def apply_precomputed(self, operation: Transformation, new: pd.DataFrame, *, description=None,
                          outlier_masks=None, outlier_counts=None):
        """Record a transformation result calculated on a worker thread.

        The caller transfers ownership of ``new`` and may pass profile caches that
        were computed alongside it. This keeps large dataframe copies and scans
        out of the GUI thread.
        """
        self._record_version(operation, new)
        if description is not None:
            if not isinstance(description, dict) or not isinstance(outlier_masks, dict):
                raise ValueError("A complete prepared profile cache is required.")
            if not isinstance(outlier_counts, tuple) or len(outlier_counts) != 2:
                raise ValueError("Prepared outlier counts are required with the profile cache.")
            revision=self.revision_id
            self._description=(revision,description)
            self._outlier_mask_cache=(revision,outlier_masks)
            self._outlier_count_cache=(revision,int(outlier_counts[0]),int(outlier_counts[1]))

    def apply(self, operation: Transformation):
        new = operation.preview(self.current)
        self.apply_precomputed(operation,new)

    def undo(self):
        self.index = max(0, self.index - 1)

    def redo(self):
        self.index = min(len(self.versions) - 1, self.index + 1)
