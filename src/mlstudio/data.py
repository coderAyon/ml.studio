"""CSV/ARFF loading and immutable-by-convention dataset versions."""
from dataclasses import dataclass
from pathlib import Path
import csv
from uuid import uuid4
import numpy as np
import pandas as pd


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


def load_csv(path: str, delimiter: str | None = None, encoding: str = "utf-8-sig", header: bool = True, decimal: str = ".") -> pd.DataFrame:
    source = Path(path)
    if source.stat().st_size > 250_000_000:
        raise ValueError("This release supports dataset files up to 250 MB. Use a smaller extract.")
    if source.suffix.lower() == '.arff':
        from .arff_io import load_arff
        return load_arff(source, encoding=encoding)
    with source.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(65536)
    if not sample.strip():
        raise ValueError("The CSV file is empty.")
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
        if self.operation in {"Cap outliers (IQR)","Remove outlier rows (IQR)","Drop missing rows"}:
            from .preprocessing import apply_operation
            return apply_operation(frame,self.operation,self.columns[0] if self.columns else '',self.value)
        result = frame.copy(deep=True)
        if self.operation == 'Select row positions':
            import json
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
                if numeric:
                    value=series.median()
                    if pd.isna(value):raise ValueError('This numeric column is entirely missing. Choose a constant or training-only filling instead.')
                    if pd.api.types.is_integer_dtype(series) and not float(value).is_integer():series=series.astype('Float64')
                else:
                    mode=series.mode();value=mode.iloc[0] if not mode.empty else 'Missing'
                    if isinstance(series.dtype,pd.CategoricalDtype) and value not in series.cat.categories:series=series.cat.add_categories([value])
                    if pd.api.types.is_bool_dtype(series) and mode.empty:raise ValueError('This Boolean column has no observed value. Choose a Boolean value explicitly before filling.')
                result[column] = series.fillna(value)
            elif self.operation == "Trim whitespace":
                result[column] = series.map(lambda x: x.strip() if isinstance(x, str) else x)
            elif self.operation == "Lowercase labels":
                result[column] = series.map(lambda x: x.lower() if isinstance(x, str) else x)
            elif self.operation == "Convert to numeric":
                result[column] = pd.to_numeric(series, errors="raise")
            elif self.operation == "Convert to text":
                result[column] = series.astype("string")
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

    def apply(self, operation: Transformation):
        new = operation.preview(self.current)
        if new.empty:
            raise ValueError("This change would leave no data. Keep at least one row and column.")
        self.versions = self.versions[:self.index + 1] + [new]
        self._revision_ids = self._revision_ids[:self.index + 1] + [uuid4().hex]
        self.log = self.log[:self.index] + [vars(operation)]
        self.index += 1

    def undo(self):
        self.index = max(0, self.index - 1)

    def redo(self):
        self.index = min(len(self.versions) - 1, self.index + 1)
