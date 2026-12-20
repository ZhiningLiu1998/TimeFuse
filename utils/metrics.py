import numpy as np


ALL_METRICS = [
    "mae",
    "mse",
    "rmse",
    "mape",
    "mspe",
]


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(
        np.sum((true - true.mean()) ** 2)
    )


def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(true - pred))


def MSE(pred, true):
    return np.mean((true - pred) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((true - pred) / true))


def MSPE(pred, true):
    return np.mean(np.square((true - pred) / true))


def metric(pred, true, return_dict=False):
    residual = true - pred
    mae = np.mean(np.abs(residual))
    mse = np.mean(residual ** 2)
    rmse = np.sqrt(mse)
    relative = residual / true
    del residual
    mape = np.mean(np.abs(relative))
    mspe = np.mean(np.square(relative))

    if return_dict:
        return {
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "mape": mape,
            "mspe": mspe,
        }

    return mae, mse, rmse, mape, mspe
