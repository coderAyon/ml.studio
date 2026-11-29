"""Restricted, versioned directed graphs with explicit port validation."""
from dataclasses import dataclass, field
import json
from pathlib import Path
from .data import Transformation
from .training import ALGORITHMS, train, compare, REGRESSION
from .clustering import CLUSTER_METHODS

PORTS = {"Dataset": (None, "data"), "Remove duplicates": ("data", "data"), "Fill missing": ("data", "data"), "Train model": ("data", "result")}
PORTS['Data info']=('data','data')
PORTS.update({'Prepare training':('data','data'),'Compare models':('data','result')})
PORTS.update({kind:('data','data') for kind in ['Data table','Select columns','Impute missing','Normalize']})
PORTS.update({kind:('data','view') for kind in ['Prepared output','Histogram','Scatter plot','Box plot','Bar chart','Correlation']})
PORTS['Results']=('result','result')
PORTS.update({kind:('data','data') for kind in ['Filter rows','Sample rows','Drop missing rows','Rename column','Convert numeric','Trim whitespace','PCA','Select features','Discretize']})
PORTS.update({kind:('data','view') for kind in ['Statistics','Outlier review']})
PORTS.update({"Association rules": ("data", "view"), "Cross-validation": ("data", "view"), "Confusion matrix": ("result", "view"),
              "ROC analysis": ("result", "view")})
PORTS.update({'Prediction': ('data', 'data'), 'External evaluation': ('data', 'view'),
              'Split data': ('data', 'data'), 'Fit model': ('data', 'model')})
PORTS.update({kind:('data','data') for kind in CLUSTER_METHODS})
PORTS.update({kind:('data','data') for kind in ['Merge data','Concatenate','Group by','Pivot table']})
MULTI_INPUTS = {'Merge data', 'Concatenate'}
PORTS.update({kind:('data','result') for kind in ALGORITHMS})
NAMED_INPUTS = {kind: {'model': 'model', 'data': 'data'}
                for kind in ('Prediction', 'External evaluation')}
NAMED_OUTPUTS = {'Split data': {'train': 'data', 'test': 'data'}}


def connection_ports(kind, output=False):
    named = NAMED_OUTPUTS if output else NAMED_INPUTS
    if kind in named:
        return named[kind]
    value = PORTS[kind][int(output)]
    return {('output' if output else 'input'): value} if value else {}


@dataclass
class Graph:
    nodes: dict = field(default_factory=dict)
    edges: list = field(default_factory=list)

    def connections(self):
        """Read legacy pairs and explicit [source, destination, output, input] links."""
        for edge in self.edges:
            if not isinstance(edge, (list, tuple)) or len(edge) not in (2, 4) or not all(isinstance(part, str) for part in edge):
                raise ValueError('Invalid workflow connection.')
            source, destination = edge[:2]
            if source not in self.nodes or destination not in self.nodes or source == destination:
                raise ValueError('Invalid connection endpoint.')
            source_type, dest_type = self.nodes[source]['type'], self.nodes[destination]['type']
            if len(edge) == 2 and (source_type in NAMED_OUTPUTS or dest_type in NAMED_INPUTS):
                raise ValueError('Connect the named input or output port for this step.')
            output, input_port = edge[2:] if len(edge) == 4 else ('output', 'input')
            outputs = connection_ports(source_type, output=True)
            inputs = connection_ports(dest_type)
            source_value, needed = outputs.get(output), inputs.get(input_port)
            if not source_value or not needed or (source_value != needed and (source_value, needed) != ('result', 'model')):
                raise ValueError('Incompatible port types.')
            yield source, destination, output, input_port

    def order(self,allow_disconnected=False):
        if not self.nodes:
            raise ValueError("Add a Dataset node before validating or running a workflow.")
        incoming = {key: 0 for key in self.nodes}
        for key, node in self.nodes.items():
            if node.get("type") not in PORTS:
                raise ValueError(f"Unavailable node type: {node.get('type')}")
        links = list(self.connections())
        seen = set()
        occupied = set()
        for link in links:
            a, b, _, input_port = link
            if link in seen:
                raise ValueError('Connections must be distinct.')
            seen.add(link)
            incoming[b] += 1
            if self.nodes[b]['type'] in MULTI_INPUTS:
                if incoming[b] > 2:
                    raise ValueError('This input accepts at most 2 connections.')
            elif (b, input_port) in occupied:
                raise ValueError('This port accepts at most one connection.')
            occupied.add((b, input_port))
        for key, degree in incoming.items():
            if PORTS[self.nodes[key]["type"]][0] and degree == 0 and not allow_disconnected:
                raise ValueError("A required data input is disconnected.")
            if self.nodes[key]['type'] in MULTI_INPUTS and degree != 2 and not allow_disconnected:
                raise ValueError('Connect two tables to this step.')
            if self.nodes[key]['type'] in NAMED_INPUTS and degree != len(NAMED_INPUTS[self.nodes[key]['type']]) and not allow_disconnected:
                raise ValueError('Connect every named input to this step.')
        ready = [key for key in incoming if incoming[key] == 0]
        order = []
        while ready:
            key = ready.pop(0)
            order.append(key)
            for a, b, _, _ in links:
                if a == key:
                    incoming[b] -= 1
                    if incoming[b] == 0:
                        ready.append(b)
        if len(order) != len(self.nodes):
            raise ValueError("Workflow contains a cycle.")
        return order

    def execute(self, frame, target, algorithm, preparation=None):
        supported={'Dataset','Data table','Remove duplicates','Fill missing','Prepare training',
                   'Train model','Compare models',*MULTI_INPUTS,'Group by','Pivot table'}
        order=self.order()
        for key in order:
            if self.nodes[key]['type'] not in supported:
                raise ValueError(f"Use the reactive workflow canvas to execute {self.nodes[key]['type']}; this legacy executor does not implement it.")
        results = {};summarized={}
        for key in order:
            kind = self.nodes[key]["type"]
            parents = [edge[0] for edge in self.edges if edge[1] == key]
            summarized[key]=kind in {'Group by','Pivot table'} or any(summarized[a] for a in parents)
            if kind in {'Train model','Compare models'} and summarized[key]:
                raise ValueError('Train and evaluate from a branch before grouping or pivoting.')
            data = results[parents[0]] if parents else frame.copy(deep=True)
            if kind == "Dataset":
                results[key] = data
            elif kind == 'Data table':
                results[key] = data.copy(deep=True)
            elif kind in MULTI_INPUTS:
                from .table_operations import combine_tables
                results[key]=combine_tables(results[parents[0]],results[parents[1]],kind,self.nodes[key].get('params',{}))
            elif kind in {'Group by','Pivot table'}:
                from .table_operations import summarize_table
                results[key]=summarize_table(data,kind,self.nodes[key].get('params',{}))
            elif kind == "Train model":
                results[key] = train(data, target, algorithm,preparation=preparation)
            elif kind=='Prepare training':
                from .preparation_options import validate_preparation
                validate_preparation(preparation,data.columns,target)
                results[key]=data  # Learned preparation is intentionally deferred until each fit.
            elif kind=='Compare models':
                algorithms=['Ridge','Decision Tree Regressor','Random Forest Regressor'] if algorithm in REGRESSION else ['Logistic Regression','Decision Tree','Random Forest']
                results[key]=compare(data,target,algorithms,preparation=preparation)
            elif kind == "Fill missing":
                raise ValueError("Exploratory imputation cannot precede evaluation. Training already fits imputation within the training split.")
            elif kind == 'Remove duplicates':
                results[key] = Transformation("Remove duplicates", []).preview(data)
        return results

    def save(self, path):
        Path(path).write_text(json.dumps({"version": 1, "nodes": self.nodes, "edges": self.edges}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1 or not isinstance(payload.get("nodes"), dict) or not isinstance(payload.get("edges"), list):
            raise ValueError("Unsupported workflow schema.")
        graph = cls(payload["nodes"], payload["edges"])
        graph.order()
        return graph
