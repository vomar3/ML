import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ

    feature_vector = np.asarray(feature_vector)
    target_vector = np.asarray(target_vector)

    order = np.argsort(feature_vector)
    x = feature_vector[order]
    y = target_vector[order]

    n = x.shape[0]

    if n < 2:
        return np.array([]), np.array([]), None, None

    change_points = np.where(x[:-1] != x[1:])[0]

    if change_points.size == 0:
        return np.array([]), np.array([]), None, None

    thresholds = (x[change_points] + x[change_points + 1]) / 2.0

    cum_pos = np.cumsum(y == 1)
    cum_neg = np.cumsum(y == 0)

    total_pos = int(cum_pos[-1])
    total_neg = int(cum_neg[-1])

    left_size = (change_points + 1).astype(float)
    right_size = n - left_size

    pos_left = cum_pos[change_points].astype(float)
    neg_left = cum_neg[change_points].astype(float)

    pos_right = total_pos - pos_left
    neg_right = total_neg - neg_left

    p1_left = pos_left / left_size
    p0_left = neg_left / left_size
    p1_right = pos_right / right_size
    p0_right = neg_right / right_size

    H_left = 1.0 - p1_left**2 - p0_left**2
    H_right = 1.0 - p1_right**2 - p0_right**2

    total = float(n)
    w_left = left_size / total
    w_right = right_size / total
    ginis = -w_left * H_left - w_right * H_right

    best_idx = np.argmax(ginis)
    threshold_best = thresholds[best_idx]
    gini_best = ginis[best_idx]

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        n_samples, n_features = sub_X.shape

        if self._max_depth is not None and depth >= self._max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if n_samples < self._min_samples_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split_best = None, None, None, None

        for feature in range(n_features):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]

            elif feature_type == "categorical":
                values = sub_X[:, feature]
                counts = Counter(values)
                clicks = Counter(values[sub_y == 1])

                ratio = {}
                for key, total_count in counts.items():
                    click_count = clicks.get(key, 0)
                    if total_count == 0:
                        ratio[key] = 0.0
                    else:
                        ratio[key] = float(click_count) / float(total_count)

                sorted_categories = [k for k, v in sorted(ratio.items(), key=lambda x: x[1])]
                categories_map = {cat: idx for idx, cat in enumerate(sorted_categories)}
                feature_vector = np.array([categories_map[val] for val in values])

            else:
                raise ValueError

            if np.all(feature_vector == feature_vector[0]):
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None or gini is None:
                continue

            split = feature_vector < threshold
            left_count = np.sum(split)
            right_count = n_samples - left_count

            if left_count < self._min_samples_leaf or right_count < self._min_samples_leaf:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split_best = split

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = [
                        cat for cat, idx in categories_map.items() if idx < threshold
                    ]
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best

        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError

        node["left_child"], node["right_child"] = {}, {}

        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        feature_type = self._feature_types[feature]

        if feature_type == "real":
            threshold = node["threshold"]
            if x[feature] < threshold:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])

        elif feature_type == "categorical":
            categories_left = node["categories_split"]
            if x[feature] in categories_left:
                return self._predict_node(x, node["left_child"])
            else:
                return self._predict_node(x, node["right_child"])
        else:
            raise ValueError

    def fit(self, X, y):
        self._fit_node(X, y, self._tree, depth=0)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
    
    def get_params(self, deep=True):
        return {
            "feature_types": self._feature_types,
            "max_depth": self._max_depth,
            "min_samples_split": self._min_samples_split,
            "min_samples_leaf": self._min_samples_leaf,
    }

    def set_params(self, **params):
        if "feature_types" in params:
            self._feature_types = params["feature_types"]
        if "max_depth" in params:
            self._max_depth = params["max_depth"]
        if "min_samples_split" in params:
            self._min_samples_split = params["min_samples_split"]
        if "min_samples_leaf" in params:
            self._min_samples_leaf = params["min_samples_leaf"]
        return self