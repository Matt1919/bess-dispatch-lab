"""Direct multi-horizon ridge forecasting from strictly past settled price blocks."""
import numpy as np
import pandas as pd

LOOKBACK = 336
HORIZON = 48
LAGS = (1, 2, 3, 4, 48, 49, 96, 336)


def features(prices, timestamps, origin):
    if origin < LOOKBACK or origin > len(prices):
        raise ValueError("A forecast needs seven complete days of past prices")
    p = np.asarray(prices, dtype=float)
    t = pd.Timestamp(timestamps[origin])
    # Features never reference p[origin] or any later price.
    lagged = np.arcsinh(p[origin-np.array(LAGS)]/100.0)
    recent = np.arcsinh(p[origin-48:origin]/100.0)
    hour = t.hour+t.minute/60
    calendar = [np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24)]
    weekday = [float(t.dayofweek == k) for k in range(7)]
    return np.r_[lagged, recent.mean(), recent.std(), np.median(recent), calendar, weekday]


def fit_ridge(prices, timestamps, train_stop, alpha=10.0):
    p = np.asarray(prices, dtype=float)
    # Last training label must be before train_stop, including multi-step targets.
    origins = np.arange(LOOKBACK, train_stop-HORIZON+1)
    if len(origins) < 100:
        raise ValueError("Insufficient training origins")
    x = np.array([features(p, timestamps, int(i)) for i in origins])
    y = np.array([np.arcsinh(p[i:i+HORIZON]/100.0) for i in origins])
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1
    z = np.column_stack([np.ones(len(x)), (x-mean)/scale])
    penalty = np.eye(z.shape[1])*alpha
    penalty[0, 0] = 0
    weights = np.linalg.solve(z.T@z+penalty, z.T@y)
    return dict(kind="direct_asinh_ridge", alpha=alpha, horizon=HORIZON,
                feature_mean=mean.tolist(), feature_scale=scale.tolist(), weights=weights.tolist(),
                transform_scale=100.0, train_stop_index=int(train_stop),
                max_training_label_index=int(train_stop-1),
                transformed_min=float(np.arcsinh(p[:train_stop]/100).min()),
                transformed_max=float(np.arcsinh(p[:train_stop]/100).max()))


def predict(model, prices, timestamps, origin):
    x = features(prices, timestamps, origin)
    z = np.r_[1, (x-np.array(model["feature_mean"]))/np.array(model["feature_scale"])]
    transformed = z @ np.array(model["weights"])
    return 100*np.sinh(np.clip(transformed, model["transformed_min"], model["transformed_max"]))


def seasonal(prices, origin):
    if origin < HORIZON:
        raise ValueError("Seasonal persistence needs a complete prior day")
    return np.asarray(prices[origin-HORIZON:origin], dtype=float).copy()


def score_forecasts(actual, predictions):
    error = np.asarray(predictions)-np.asarray(actual)
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                first_step_mae=float(np.abs(error[:, 0]).mean()),
                first_step_rmse=float(np.sqrt(np.mean(error[:, 0]**2))))


def select_forecaster(prices, timestamps, train_stop, validation_stop):
    origins = range(train_stop, validation_stop-HORIZON+1)
    targets = np.array([prices[i:i+HORIZON] for i in origins])
    candidates, models = [], []
    for alpha in (1.0, 10.0, 100.0):
        model = fit_ridge(prices, timestamps, train_stop, alpha)
        predictions = np.array([predict(model, prices, timestamps, i) for i in origins])
        candidates.append(dict(alpha=alpha, **score_forecasts(targets, predictions)))
        models.append(model)
    selected = int(np.argmin([x["mae"] for x in candidates]))
    model = models[selected]
    model["validation_candidates"] = candidates
    model["selection"] = "Minimum validation mean absolute error over complete 48-step horizons"
    model["validation_stop_index"] = int(validation_stop)
    return model
