"""Boolean CART reimplementation for the SACMAT 2020 DTRM split protocol.

Source: https://www3.cs.stonybrook.edu/~stoller/papers/sacmat2020.pdf
The author release is kept as a separate baseline. This is our implementation,
with an explicit absolute impurity tie tolerance and canonical final tie key.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


class UnexpressibleLabels(ValueError):
    """Different confirmed labels have indistinguishable feature vectors."""


@dataclass
class TreeNode:
    feature: int = -1
    left: int = -1
    right: int = -1
    label: int = -1
    samples: int = 0
    positives: int = 0
    impurity: float = 0.0
    split_impurity: float | None = None
    depth: int = 0


class BooleanCART:
    def __init__(self, *, criterion='gini', tie_tolerance=1e-12, max_nodes=200000):
        if criterion not in {'gini', 'entropy'}:
            raise ValueError('criterion must be gini or entropy')
        if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
            raise ValueError('tie tolerance must be finite and nonnegative')
        self.criterion = criterion
        self.tie_tolerance = tie_tolerance
        self.max_nodes = max_nodes
        self.nodes = []

    def _impurity(self, positives, totals):
        p = np.divide(positives, totals, out=np.zeros_like(positives, dtype=float), where=totals > 0)
        if self.criterion == 'gini':
            return 2 * p * (1 - p)
        with np.errstate(divide='ignore', invalid='ignore'):
            return -(np.where(p > 0, p * np.log2(p), 0) +
                     np.where(p < 1, (1 - p) * np.log2(1 - p), 0))

    def fit(self, features, labels, *, feature_names, feature_wsc):
        raw = np.asarray(features)
        labels = np.asarray(labels)
        if raw.ndim != 2 or labels.ndim != 1 or len(raw) != len(labels) or not len(labels):
            raise ValueError('a nonempty matrix and aligned labels are required')
        if not np.all((raw == 0) | (raw == 1)) or not np.all((labels == 0) | (labels == 1)):
            raise ValueError('Boolean CART only accepts binary features and confirmed binary labels')
        if len(feature_names) != raw.shape[1] or len(feature_wsc) != raw.shape[1]:
            raise ValueError('feature metadata must align with matrix columns')
        self.feature_names = tuple(feature_names)
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError('feature keys must be unique')
        costs = np.asarray(feature_wsc, dtype=float)
        if not np.all(np.isfinite(costs)) or np.any(costs < 0):
            raise ValueError('feature WSC must be finite and nonnegative')
        x = raw.astype(bool, copy=False); y = labels.astype(np.int64, copy=False)
        self.feature_wsc = costs.tolist(); self.nodes = [TreeNode()]
        stack = [(0, np.arange(len(y)), 0)]
        while stack:
            index, rows, depth = stack.pop()
            local_y = y[rows]; n = len(rows); positives = int(local_y.sum())
            node = self.nodes[index]
            node.samples = n; node.positives = positives; node.depth = depth
            node.impurity = float(self._impurity(np.array([positives]), np.array([n]))[0])
            if positives in {0, n}:
                node.label = int(positives == n)
                continue
            local = x[rows]
            right_n = local.sum(axis=0, dtype=np.int64); left_n = n - right_n
            valid = (right_n > 0) & (left_n > 0)
            if not valid.any():
                raise UnexpressibleLabels(f'{n} training rows at depth {depth} cannot be distinguished')
            right_p = local[local_y == 1].sum(axis=0, dtype=np.int64)
            left_p = positives - right_p
            scores = (left_n * self._impurity(left_p, left_n) +
                      right_n * self._impurity(right_p, right_n)) / n
            minimum = float(scores[valid].min())
            tied = np.flatnonzero(valid & (scores <= minimum + self.tie_tolerance))
            feature = min(tied, key=lambda i: (costs[i], self.feature_names[i]))
            if len(self.nodes) + 2 > self.max_nodes:
                raise RuntimeError(f'explicit tree node budget {self.max_nodes} exceeded')
            node.feature = int(feature); node.split_impurity = float(scores[feature])
            node.left = len(self.nodes); node.right = len(self.nodes) + 1
            self.nodes.extend([TreeNode(), TreeNode()])
            right = local[:, feature]
            stack.extend([(node.right, rows[right], depth + 1), (node.left, rows[~right], depth + 1)])
        return self

    def predict(self, features):
        x = np.asarray(features)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError('prediction matrix has incompatible shape')
        if not np.all((x == 0) | (x == 1)):
            raise ValueError('prediction features must be binary')
        result = np.empty(len(x), dtype=np.int8)
        stack = [(0, np.arange(len(x)))]
        while stack:
            index, rows = stack.pop(); node = self.nodes[index]
            if node.feature < 0:
                result[rows] = node.label
            else:
                right = x[rows, node.feature].astype(bool)
                stack.extend([(node.left, rows[~right]), (node.right, rows[right])])
        return result

    def permit_paths(self):
        stack = [(0, ())]; paths = []
        while stack:
            index, path = stack.pop(); node = self.nodes[index]
            if node.feature < 0:
                if node.label == 1: paths.append(path)
            else:
                stack.extend([(node.right, path + ((node.feature, True),)),
                              (node.left, path + ((node.feature, False),))])
        return paths

    def export_text(self, feature_names=None, **_):
        names = self.feature_names if feature_names is None else feature_names
        lines = []; stack = [(0, '')]
        # Explicit event stack avoids a Python recursion limit on long trees.
        while stack:
            event, prefix = stack.pop()
            if isinstance(event, str):
                lines.append(event); continue
            node = self.nodes[event]
            if node.feature < 0:
                lines.append(prefix + '|--- class: ' + str(node.label))
            else:
                name = names[node.feature]
                stack.extend([(node.right, prefix + '|   '),
                              (prefix + '|--- ' + name + ' >  0.50', ''),
                              (node.left, prefix + '|   '),
                              (prefix + '|--- ' + name + ' <= 0.50', '')])
        return '\n'.join(lines) + '\n'

    def artifact(self):
        return dict(implementation='dtrm_boolean_cart_reimplementation', criterion=self.criterion,
                    tie_breaker='feature_wsc_then_canonical_key', tie_tolerance=self.tie_tolerance,
                    feature_names=self.feature_names, feature_wsc=self.feature_wsc,
                    nodes=[asdict(n) for n in self.nodes], max_depth=max(n.depth for n in self.nodes))
