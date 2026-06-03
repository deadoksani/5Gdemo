"""Central model registry, hyperparameter tuning, and evaluation metrics."""

import time

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold, cross_val_score

from models.gradient_boosting_classifier_model import gradient_boosting_classifier_pipeline
from models.gradient_boosting_regressor_model import gradient_boosting_regressor_pipeline
from models.knn_classifier_model import knn_classifier_pipeline
from models.knn_regressor_model import knn_regressor_pipeline
from models.linear_regression_model import linear_regression_pipeline
from models.logistic_regression_model import logistic_regression_pipeline
from models.mlp_classifier_model import mlp_classifier_pipeline
from models.mlp_regressor_model import mlp_regressor_pipeline
from models.random_forest_classifier_model import random_forest_classifier_pipeline
from models.random_forest_regressor_model import random_forest_regressor_pipeline
from models.svc_model import svc_pipeline
from models.svr_model import svr_pipeline


def get_model_registry(task_type):
    """Return default benchmark models used by the ML Lab."""
    if task_type == "regression":
        return {
            "Linear Regression": linear_regression_pipeline(),
            "Random Forest Regressor": random_forest_regressor_pipeline(),
            "Gradient Boosting Regressor": gradient_boosting_regressor_pipeline(),
            "SVR": svr_pipeline(),
            "KNN Regressor": knn_regressor_pipeline(),
            "Neural Network (MLP)": mlp_regressor_pipeline(),
        }

    return {
        "Logistic Regression": logistic_regression_pipeline(),
        "Random Forest Classifier": random_forest_classifier_pipeline(),
        "Gradient Boosting Classifier": gradient_boosting_classifier_pipeline(),
        "SVC": svc_pipeline(),
        "KNN Classifier": knn_classifier_pipeline(),
        "Neural Network (MLP)": mlp_classifier_pipeline(),
    }


def get_tuning_grid(model_name, task_type):
    """Small, thesis-friendly parameter grids that run fast in Streamlit."""
    if task_type == "regression":
        grids = {
            "Random Forest Regressor": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8, 14],
                "model__min_samples_leaf": [1, 2],
            },
            "Gradient Boosting Regressor": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
            "SVR": {
                "model__C": [1, 10, 50],
                "model__epsilon": [0.05, 0.1, 0.2],
                "model__kernel": ["rbf"],
            },
            "KNN Regressor": {
                "model__n_neighbors": [3, 5, 7, 11],
                "model__weights": ["uniform", "distance"],
            },
            "Neural Network (MLP)": {
                "model__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32)],
                "model__alpha": [0.0001, 0.001],
            },
        }
    else:
        grids = {
            "Random Forest Classifier": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8, 14],
                "model__min_samples_leaf": [1, 2],
            },
            "Gradient Boosting Classifier": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
            "SVC": {
                "model__C": [1, 10, 50],
                "model__kernel": ["rbf"],
                "model__gamma": ["scale", "auto"],
            },
            "KNN Classifier": {
                "model__n_neighbors": [3, 5, 7, 11],
                "model__weights": ["uniform", "distance"],
            },
            "Neural Network (MLP)": {
                "model__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32)],
                "model__alpha": [0.0001, 0.001],
            },
        }
    return grids.get(model_name)


def _make_cv(task_type, cv_folds):
    if task_type == "classification":
        return StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    return KFold(n_splits=cv_folds, shuffle=True, random_state=42)


def _score_model(model_name, model, x_train, x_test, y_train, y_test, task_type, run_cv, cv_folds, variant="Default", best_params=None):
    fit_start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_time = time.perf_counter() - fit_start

    pred_start = time.perf_counter()
    y_pred = model.predict(x_test)
    predict_time = time.perf_counter() - pred_start

    cv_mean = float("nan")
    cv_std = float("nan")
    if run_cv:
        scoring = "r2" if task_type == "regression" else "f1_weighted"
        cv_scores = cross_val_score(clone(model), x_train, y_train, cv=_make_cv(task_type, cv_folds), scoring=scoring)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

    row = {
        "Model": model_name,
        "Variant": variant,
        "BestParams": "" if best_params is None else str(best_params),
        "FitTimeSec": fit_time,
        "PredictTimeSec": predict_time,
        "CVMean": cv_mean,
        "CVStd": cv_std,
    }

    if task_type == "regression":
        row.update({
            "R2": r2_score(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "MAPE": mean_absolute_percentage_error(y_test, y_pred),
            "RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
        })
    else:
        row.update({
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "BalancedAccuracy": balanced_accuracy_score(y_test, y_pred),
        })
    return row, model


def evaluate_models(model_registry, x_train, x_test, y_train, y_test, task_type, run_cv=False, cv_folds=5, run_tuning=False):
    """Train default models and optionally add tuned variants to the leaderboard."""
    evaluation_rows = []
    trained_models = {}

    scoring = "r2" if task_type == "regression" else "f1_weighted"
    cv_strategy = _make_cv(task_type, cv_folds)

    for model_name, base_model in model_registry.items():
        default_row, default_model = _score_model(
            model_name, clone(base_model), x_train, x_test, y_train, y_test, task_type, run_cv, cv_folds, variant="Default"
        )
        evaluation_rows.append(default_row)
        trained_models[f"{model_name} | Default"] = default_model

        tuning_grid = get_tuning_grid(model_name, task_type)
        if run_tuning and tuning_grid:
            search = GridSearchCV(
                estimator=clone(base_model),
                param_grid=tuning_grid,
                scoring=scoring,
                cv=cv_strategy,
                n_jobs=-1,
            )
            tuned_row, tuned_model = _score_model(
                model_name,
                search,
                x_train,
                x_test,
                y_train,
                y_test,
                task_type,
                run_cv=False,
                cv_folds=cv_folds,
                variant="Tuned",
                best_params=None,
            )
            best_estimator = tuned_model.best_estimator_
            tuned_row["BestParams"] = str(tuned_model.best_params_)
            if run_cv:
                cv_scores = cross_val_score(best_estimator, x_train, y_train, cv=cv_strategy, scoring=scoring)
                tuned_row["CVMean"] = cv_scores.mean()
                tuned_row["CVStd"] = cv_scores.std()
            evaluation_rows.append(tuned_row)
            trained_models[f"{model_name} | Tuned"] = best_estimator

    results_df = pd.DataFrame(evaluation_rows)
    if task_type == "regression":
        results_df = results_df.sort_values("R2", ascending=False)
    else:
        results_df = results_df.sort_values("F1", ascending=False)

    best_row = results_df.iloc[0]
    best_key = f"{best_row['Model']} | {best_row['Variant']}"
    return results_df, best_key, trained_models[best_key]
