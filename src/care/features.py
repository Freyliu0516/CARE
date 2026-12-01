"""Pool-derived evidence for comparing two branch predictions."""
from collections import Counter
import numpy as np
from ._arrays import unit_rows


class RoutingFeatures:
    """Twelve prediction-comparison features using pool and label-name embeddings.

    Both use the same frozen semantic encoder, before hyperbolic projection.
    label_vectors maps each class identifier to its encoded label name.
    """
    def __init__(self, pool_vectors, pool_labels, label_vectors):
        self.pool = unit_rows(pool_vectors)
        self.labels = np.asarray(pool_labels)
        if len(self.pool) != len(self.labels):
            raise ValueError("pool vectors and labels must align")
        self.label_vectors = {key: unit_rows(np.asarray(value).reshape(1, -1))[0]
                              for key, value in label_vectors.items()}

    def __call__(self, query_vector, topk_prediction, volume_prediction, topk_indices):
        query = unit_rows(np.asarray(query_vector).reshape(1, -1))[0]
        def statistics(label):
            vectors = self.pool[self.labels == label]
            if len(vectors) == 0 or label not in self.label_vectors:
                raise ValueError("predicted labels must have pool examples and name embeddings")
            scores = np.sort(vectors @ query)[::-1]
            return np.array([scores[0], scores[:3].mean(), scores[:5].mean(),
                             scores[:10].mean(), self.label_vectors[label] @ query])
        indices = np.asarray(topk_indices, dtype=np.int64)
        if indices.ndim != 1 or len(indices) == 0 or np.any((indices < 0) | (indices >= len(self.pool))):
            raise ValueError("topk_indices must be a nonempty valid index vector")
        counts = Counter(self.labels[indices].tolist())
        ordered = sorted(counts.values(), reverse=True)
        first, second = ordered[0], ordered[1] if len(ordered) > 1 else 0
        a, b, n = counts[topk_prediction], counts[volume_prediction], len(indices)
        return np.r_[statistics(topk_prediction) - statistics(volume_prediction),
                     a/n, b/n, (a-b)/n, first/n, (first-second)/n,
                     int(a == first), int(b == first)]
