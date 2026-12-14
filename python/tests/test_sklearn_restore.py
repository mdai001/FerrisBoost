"""Focused estimator restore and continuation regressions."""

import numpy as np
import pytest

import ferrisboost as fb

pytest.importorskip("sklearn")
from ferrisboost.sklearn import (  # noqa: E402
    FerrisBoostClassifier,
    FerrisBoostRanker,
    FerrisBoostRegressor,
)


def _arrays():
    x = np.arange(96, dtype=np.float32).reshape(48, 2) / 17
    y = ((x[:, 0] + x[:, 1]) > 5).astype(np.float32)
    return x, y


def _saved_model(tmp_path, objective, *, named, qid=None):
    pd = pytest.importorskip("pandas") if named else None
    x, y = _arrays()
    data = pd.DataFrame(x, columns=["signal", "noise"]) if named else x
    if objective.startswith("rank:"):
        qid = np.repeat(np.arange(12), 4) if qid is None else qid
        y = np.arange(len(y), dtype=np.float32) % 3
    model = fb.train(
        {"objective": objective, "max_depth": 2, "eta": 0.3, "seed": 4},
        data,
        label=y,
        qid=qid,
        num_boost_round=3,
        quiet=True,
    )
    path = tmp_path / (objective.replace(":", "_") + ("_named" if named else "_positional") + ".json")
    model.save_model(str(path), quiet=True)
    return model, path


@pytest.mark.parametrize(
    ("estimator_type", "objective"),
    [
        (FerrisBoostClassifier, "binary:logistic"),
        (FerrisBoostRegressor, "reg:squarederror"),
        (FerrisBoostRanker, "rank:ndcg"),
    ],
)
def test_load_model_restores_named_schema_and_replaces_stale_names(
    tmp_path, estimator_type, objective
):
    model, path = _saved_model(tmp_path, objective, named=True)
    estimator = estimator_type()
    estimator.feature_names_in_ = np.asarray(["stale"], dtype=object)
    estimator.n_features_in_ = 1

    assert estimator.load_model(path) is estimator
    assert estimator.n_features_in_ == 2
    np.testing.assert_array_equal(estimator.feature_names_in_, model.feature_names)
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(_arrays()[0], columns=model.feature_names)
    assert estimator.predict(frame).shape[0] == len(frame)


@pytest.mark.parametrize(
    ("estimator_type", "objective"),
    [
        (FerrisBoostClassifier, "binary:logistic"),
        (FerrisBoostRegressor, "reg:squarederror"),
        (FerrisBoostRanker, "rank:ndcg"),
    ],
)
def test_load_positional_model_clears_stale_feature_names(tmp_path, estimator_type, objective):
    _, path = _saved_model(tmp_path, objective, named=False)
    estimator = estimator_type()
    estimator.feature_names_in_ = np.asarray(["stale"], dtype=object)
    estimator.load_model(path)
    assert estimator.n_features_in_ == 2
    assert not hasattr(estimator, "feature_names_in_")


def test_feature_importances_use_loaded_model_feature_names(tmp_path):
    model, path = _saved_model(tmp_path, "binary:logistic", named=True)
    estimator = FerrisBoostClassifier().load_model(path)
    assert model.feature_names == ["signal", "noise"]
    score = model.get_score(importance_type="gain")
    expected = np.asarray(
        [score.get(name, 0.0) for name in model.feature_names], dtype=np.float32
    )
    if expected.sum() > 0:
        expected /= expected.sum()
    np.testing.assert_allclose(estimator.feature_importances_, expected)


def test_classifier_continuation_requires_same_classes_before_mutating_estimator():
    x, _ = _arrays()
    labels = np.resize(np.asarray(["b", "c", "d"]), len(x))
    estimator = FerrisBoostClassifier(n_estimators=2, max_depth=1, n_jobs=1).fit(x, labels)
    old_model = estimator.get_booster()
    old_classes = estimator.classes_.copy()
    old_results = estimator.evals_result_

    with pytest.raises(ValueError, match=r"classes_ exactly"):
        estimator.fit(
            x,
            np.resize(np.asarray(["a", "b", "d"]), len(x)),
            init_model=estimator,
        )

    assert estimator.get_booster() is old_model
    np.testing.assert_array_equal(estimator.classes_, old_classes)
    assert estimator.evals_result_ is old_results


def test_classifier_continuation_with_same_classes_succeeds():
    x, _ = _arrays()
    labels = np.resize(np.asarray(["b", "c", "d"]), len(x))
    estimator = FerrisBoostClassifier(n_estimators=2, max_depth=1, n_jobs=1).fit(x, labels)
    old_trees = estimator.get_booster().num_trees

    estimator.fit(x, labels, init_model=estimator)

    assert list(estimator.classes_) == ["b", "c", "d"]
    assert estimator.get_booster().num_trees > old_trees


@pytest.mark.parametrize("objective", ["binary:logistic", "rank:ndcg"])
def test_regressor_rejects_incompatible_model_without_mutating_estimator(tmp_path, objective):
    _, path = _saved_model(tmp_path, objective, named=False)
    x, y = _arrays()
    estimator = FerrisBoostRegressor(n_estimators=2, max_depth=1, n_jobs=1).fit(x, y)
    old_model = estimator.get_booster()
    old_results = estimator.evals_result_
    old_names = np.asarray(["caller-state"], dtype=object)
    estimator.feature_names_in_ = old_names

    with pytest.raises(ValueError, match="not a regression or survival model"):
        estimator.load_model(path)

    assert estimator.get_booster() is old_model
    assert estimator.evals_result_ is old_results
    assert estimator.feature_names_in_ is old_names
    assert estimator.n_features_in_ == x.shape[1]


def test_regressor_loader_preserves_quantile_survival_and_custom_objective_models(tmp_path):
    x, y = _arrays()
    models = []
    quantile = fb.train(
        {"objective": "reg:quantileerror", "quantile_alpha": [0.25, 0.75], "max_depth": 1},
        x, label=y, num_boost_round=2, quiet=True,
    )
    models.append(quantile)
    cox = fb.train(
        {"objective": "survival:cox", "max_depth": 1},
        x, label=np.where(y == 1, np.arange(len(y)) + 1, -(np.arange(len(y)) + 1)),
        num_boost_round=2, quiet=True,
    )
    models.append(cox)
    aft = fb.train(
        {"objective": "survival:aft", "max_depth": 1},
        x, label=(np.ones(len(y), dtype=np.float32), np.ones(len(y), dtype=np.float32) * 2),
        num_boost_round=2, quiet=True,
    )
    models.append(aft)

    def derivatives(margin, labels):
        return np.ascontiguousarray(margin - labels), np.ones(len(labels), dtype=np.float32)

    custom = fb.train(
        {"objective": "reg:squarederror", "custom_objective": fb.CustomObjective("restore_regression", derivatives), "max_depth": 1},
        x, label=y, num_boost_round=2, quiet=True,
    )
    models.append(custom)

    for index, model in enumerate(models):
        path = tmp_path / f"supported-{index}.json"
        model.save_model(str(path), quiet=True)
        loaded = FerrisBoostRegressor().load_model(path)
        assert loaded.get_booster().objective == model.objective
