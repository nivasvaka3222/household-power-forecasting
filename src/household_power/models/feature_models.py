"""Feature-based regression model (histogram gradient boosting)."""

from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


def fit_hist_gradient_boosting(features, actual, max_leaf_nodes):
    """Fits a histogram gradient boosting model on rows with reliable training targets."""
    if not features.index.equals(actual.index):
        raise ValueError("Features and training targets must have the same timestamps.")
    reliable = actual.notna()
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=max_leaf_nodes,
        max_iter=150,
        learning_rate=0.06,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )
    with threadpool_limits(limits=2):
        model.fit(features.loc[reliable], actual.loc[reliable])
    return model
