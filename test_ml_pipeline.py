import unittest
import pandas as pd
from preprocess import normalize_labels, select_threshold, metric_pack


class TestMLPipeline(unittest.TestCase):
    def test_label_normalization(self):
        labels = pd.Series(["legitimate", "phishing", "0", "1", "ham", "spam"])
        self.assertEqual(normalize_labels(labels).tolist(), [0, 1, 0, 1, 0, 1])

    def test_threshold_is_bounded(self):
        y = [0, 0, 1, 1]
        scores = [0.05, 0.4, 0.6, 0.95]
        threshold = select_threshold(y, scores)
        self.assertGreaterEqual(threshold, 0.05)
        self.assertLessEqual(threshold, 0.95)

    def test_metric_pack_counts_phishing_as_positive(self):
        result = metric_pack([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(result["recall_phishing"], 1.0)


if __name__ == "__main__":
    unittest.main()
