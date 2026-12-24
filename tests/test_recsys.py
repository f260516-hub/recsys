import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from recsys import (Baseline, FunkSVD, ImplicitALS, ItemKNN, Popularity, evaluate_ranking, load_movielens,  # noqa: E402
                    precision_recall_ndcg, rmse, split, synthetic)


class DataTests(unittest.TestCase):
    def test_synthetic_is_reproducible_and_realistic(self):
        a, b = synthetic(seed=3), synthetic(seed=3)
        self.assertTrue(np.array_equal(a.values, b.values))
        self.assertTrue(set(np.unique(a.values)) <= set(np.arange(0.5, 5.01, 0.5)))
        counts = np.bincount(a.items, minlength=a.n_items)
        self.assertGreater(counts.max(), 3 * np.median(counts))  # long-tail popularity

    def test_split_keeps_every_user_in_training(self):
        d = synthetic(n_users=100, n_items=80)
        tr, te = split(d, test_per_user=4, min_train=3)
        self.assertEqual(len(tr) + len(te), len(d))
        self.assertEqual(len(np.unique(tr.users)), d.n_users)
        pairs_tr = set(zip(tr.users.tolist(), tr.items.tolist()))
        self.assertFalse(pairs_tr & set(zip(te.users.tolist(), te.items.tolist())))

    def test_movielens_loader_remaps_ids(self):
        with tempfile.NamedTemporaryFile("w", suffix=".data", delete=False) as f:
            f.write("196\t242\t3\t881250949\n186\t302\t3\t891717742\n196\t302\t5\t0\n")
        try:
            d = load_movielens(f.name)
            self.assertEqual((d.n_users, d.n_items, len(d)), (2, 2, 3))
        finally:
            os.remove(f.name)


class MetricTests(unittest.TestCase):
    def test_ranking_metrics_on_a_known_case(self):
        p, r, n = precision_recall_ndcg([5, 3, 9, 1], {3, 1, 7}, k=4)
        self.assertEqual(p, 0.5)
        self.assertAlmostEqual(r, 2 / 3)
        ideal = 1 + 1 / np.log2(3) + 1 / np.log2(4)
        self.assertAlmostEqual(n, (1 / np.log2(3) + 1 / np.log2(5)) / ideal)
        self.assertEqual(precision_recall_ndcg([1, 2], {1, 2}, 2)[2], 1.0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()  # the same data the command-line comparison uses
        cls.train, cls.test = split(cls.data)
        cls.models = {c.__name__: c().fit(cls.train) for c in (Popularity, Baseline, ItemKNN, FunkSVD, ImplicitALS)}

    def err(self, name):
        m = self.models[name]
        return rmse(m.predict(self.test.users, self.test.items), self.test.values)

    def test_personalised_models_predict_better_than_popularity(self):
        pop = self.err("Popularity")
        for name in ("Baseline", "ItemKNN", "FunkSVD"):
            self.assertLess(self.err(name), pop, name)
        # Learning user tastes beats biases alone.
        self.assertLess(self.err("FunkSVD"), self.err("Baseline"))
        self.assertLess(self.err("ItemKNN"), self.err("Baseline"))

    def test_implicit_als_ranks_better_than_popularity(self):
        pop = evaluate_ranking(self.models["Popularity"], self.train, self.test)
        als = evaluate_ranking(self.models["ImplicitALS"], self.train, self.test)
        self.assertGreater(als["ndcg"], 1.2 * pop["ndcg"], (als, pop))
        self.assertGreater(als["coverage"], 5 * pop["coverage"])  # recommends from the long tail, not just hits

    def test_recommendations_exclude_already_rated_items(self):
        for name, m in self.models.items():
            recs = m.recommend(0, self.train, 10)
            self.assertEqual(len(set(recs.tolist())), 10, name)
            self.assertFalse(set(recs.tolist()) & set(self.train.items[self.train.users == 0].tolist()), name)

    def test_knn_similarity_is_symmetric_and_explanations_come_from_history(self):
        knn = self.models["ItemKNN"]
        self.assertTrue(np.allclose(knn.sim, knn.sim.T))
        rec = knn.recommend(3, self.train, 1)[0]
        history = set(self.train.items[self.train.users == 3].tolist())
        self.assertTrue(set(knn.explain(3, rec)) <= history)

    def test_sgd_training_reduces_error(self):
        m = FunkSVD(epochs=15).fit(self.train, self.test)
        self.assertLess(m.history[-1], m.history[0])

    def test_predictions_stay_in_the_rating_range(self):
        for name in ("Baseline", "ItemKNN", "FunkSVD"):
            p = self.models[name].predict(self.test.users, self.test.items)
            self.assertTrue(((p >= 0.5) & (p <= 5)).all(), name)


if __name__ == "__main__":
    unittest.main()
