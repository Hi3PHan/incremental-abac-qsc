"""Replace only the learner in an audited copy of the author's DTRM script.

The fixed native feature generator, negative elimination and Java policy
improvement are shared by all four arms. Original vendor files stay immutable.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from sklearn import tree as sklearn_tree
from src.research.dtrm_tree import BooleanCART

_names = []; _folder = None; _spec = None; _records = []


def configure(spec, folder):
    global _folder, _spec, _records
    _folder = Path(folder); _spec = spec; _records = []
    np.random.seed(spec['seed'])
    import utilities
    original = utilities.sort_features

    def capture(features, feature_names, labels):
        global _names
        names, matrix = original(features, feature_names, labels)
        _names = list(names)
        return names, matrix
    utilities.sort_features = capture


def learn(features, labels, scoring_metric):
    import read_input_data
    x = np.asarray(features, dtype=np.uint8); y = np.asarray(labels, dtype=np.uint8)
    names = list(map(str, _names))
    costs = [read_input_data.count_wsc(name) for name in names]
    start = perf_counter()
    if _spec['tie_breaker'] == 'stock_sklearn':
        model = sklearn_tree.DecisionTreeClassifier(criterion=scoring_metric, splitter='best')
        model.fit(x, y)
        artifact = dict(implementation='stock_sklearn', criterion=scoring_metric,
            feature_names=names, feature_wsc=costs, max_depth=model.get_depth(),
            nodes=[dict(feature=int(f), left=int(l), right=int(r), samples=int(n),
                        impurity=float(i), value=v.tolist())
                   for f,l,r,n,i,v in zip(model.tree_.feature,model.tree_.children_left,
                       model.tree_.children_right,model.tree_.n_node_samples,model.tree_.impurity,model.tree_.value)])
    else:
        model = BooleanCART(criterion=scoring_metric, tie_tolerance=_spec['tie_tolerance'])
        model.fit(x, y, feature_names=names, feature_wsc=costs)
        artifact = model.artifact()
    seconds = perf_counter() - start
    if not np.array_equal(model.predict(x), y):
        raise ValueError('decision tree does not exactly recover training labels')
    matrix_sha = hashlib.sha256(json.dumps(names).encode() + x.tobytes() + y.tobytes()).hexdigest()
    record = dict(partition_index=len(_records), matrix_sha256=matrix_sha, rows=len(y),
                  feature_count=len(names), positive_rows=int(y.sum()), tree_fit_seconds=seconds,
                  tree=artifact)
    _records.append(record)
    (_folder/'trees.json').write_text(json.dumps(_records, indent=2)+'\n')
    return model


def export_text(model, feature_names=None, **kwargs):
    if isinstance(model, BooleanCART):
        return model.export_text(feature_names=feature_names)
    # Keep the complete tree in every arm; the release's depth-20 text limit
    # may omit leaves. This adapter change is explicitly recorded in provenance.
    return sklearn_tree.export_text(model, feature_names=feature_names,
                                    max_depth=max(model.get_depth(), 20))
