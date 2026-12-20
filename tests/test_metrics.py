import unittest
import warnings

import numpy as np

from utils.metrics import MAE, MAPE, MSE, MSPE, RMSE, metric


def reference(pred, true):
    return (
        np.mean(np.abs(true - pred)),
        np.mean((true - pred) ** 2),
        np.sqrt(np.mean((true - pred) ** 2)),
        np.mean(np.abs((true - pred) / true)),
        np.mean(np.square((true - pred) / true)),
    )


class TestForecastMetrics(unittest.TestCase):
    def test_all_scores_order_dtype_and_no_input_mutation(self):
        pred = np.arange(24).reshape(2, 3, 4)[:, ::-1, ::2] - 3
        true = np.arange(24).reshape(2, 3, 4)[:, ::-1, ::2] + 1
        for dtype in (np.int8, np.uint16, np.float16, np.float32, np.float64, np.complex64):
            with self.subTest(dtype=dtype):
                pred_view = pred.astype(dtype)[:, ::-1]
                true_view = true.astype(dtype)[0, ::-1]  # broadcast over forecasts
                if np.issubdtype(dtype, np.complexfloating):
                    pred_view += 2j
                    true_view -= 1j
                pred_before = pred_view.copy()
                true_before = true_view.copy()
                expected = reference(pred_view, true_view)
                scores = metric(pred_view, true_view)
                scores_dict = metric(pred_view, true_view, return_dict=True)
                self.assertIsInstance(scores, tuple)
                self.assertEqual(tuple(scores_dict), ("mae", "mse", "rmse", "mape", "mspe"))
                self.assertEqual(len(scores), len(expected))
                helpers = tuple(fn(pred_view, true_view) for fn in (MAE, MSE, RMSE, MAPE, MSPE))
                for result in (scores, tuple(scores_dict.values()), helpers):
                    for value, wanted in zip(result, expected):
                        self.assertEqual(value.dtype, wanted.dtype)
                        np.testing.assert_array_equal(value, wanted)
                np.testing.assert_array_equal(pred_view, pred_before)
                np.testing.assert_array_equal(true_view, true_before)

    def test_zero_and_nonfinite_values_keep_numpy_diagnostics(self):
        pred = np.array([0.0, 1.0, 1.0, 2.0, np.inf], dtype=np.float32)
        true = np.array([0.0, 0.0, -0.0, np.nan, 2.0], dtype=np.float32)
        with np.errstate(divide="warn", invalid="warn"):
            with warnings.catch_warnings(record=True) as before:
                warnings.simplefilter("always", RuntimeWarning)
                expected = reference(pred, true)
            with warnings.catch_warnings(record=True) as after:
                warnings.simplefilter("always", RuntimeWarning)
                scores = metric(pred, true)
        # The same invalid/divide diagnostics remain, but redundant repeats can disappear.
        def diagnostics(items):
            return {(w.category, str(w.message)) for w in items}

        self.assertTrue(before)
        self.assertEqual(diagnostics(after), diagnostics(before))
        np.testing.assert_array_equal(scores, expected)

    def test_empty_float32_forecast_preserves_nan_scores(self):
        # The NumPy empty mean warning is intentional in both implementations.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            empty = np.empty((0, 96, 7), dtype=np.float32)
            scores = metric(empty, empty)
        self.assertEqual(len(scores), 5)
        for score in scores:
            self.assertEqual(score.dtype, np.dtype("float32"))
            self.assertTrue(np.isnan(score))


if __name__ == "__main__":
    unittest.main()
