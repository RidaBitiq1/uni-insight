import sys
import unittest
from pathlib import Path
import networkx as nx
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from uniinsight.data_prep import generate_loan_data, prepare_splits
from uniinsight.scratch_model import MyKNN
from uniinsight.search import astar_search, bfs_search, get_bank_network, ucs_search
from uniinsight.models import compare_models, run_customer_clustering, train_final_model
from uniinsight.fairness import audit_fairness, find_mitigated_thresholds
from uniinsight.decision import explain_and_recommend, optimize_cost_threshold
from uniinsight.agent import ArchiveRobotAgent
from uniinsight.redteam import run_red_team_tests


class TestUniInsight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_loan_data(1000, seed=42)
        cls.splits = prepare_splits(cls.df, seed=42)
        cls.model = train_final_model(cls.splits["X_train"], cls.splits["y_train"])
        cls.graph, cls.coords = get_bank_network()

    def test_01_data_shape(self):
        self.assertEqual(self.df.shape, (1000, 7))

    def test_02_data_missing_injected(self):
        self.assertGreater(self.df["te_ardhurat"].isna().sum(), 0)

    def test_03_splits_no_missing(self):
        self.assertFalse(np.isnan(self.splits["X_train"]).any())
        self.assertFalse(np.isnan(self.splits["X_test"]).any())

    def test_04_splits_sizes(self):
        self.assertEqual(len(self.splits["X_train"]), 600)
        self.assertEqual(len(self.splits["X_val"]), 200)
        self.assertEqual(len(self.splits["X_test"]), 200)

    def test_05_bfs_finds_path(self):
        res = bfs_search(self.graph, "Dega_Qender", "Arkiva_Qendrore")
        self.assertEqual(res["path"][0], "Dega_Qender")
        self.assertEqual(res["path"][-1], "Arkiva_Qendrore")

    def test_06_ucs_matches_networkx(self):
        G = nx.Graph()
        for u, nbrs in self.graph.items():
            for v, w in nbrs.items():
                G.add_edge(u, v, weight=w)
        ref = nx.shortest_path_length(G, "Dega_Qender", "Arkiva_Qendrore", weight="weight")
        res = ucs_search(self.graph, "Dega_Qender", "Arkiva_Qendrore")
        self.assertAlmostEqual(res["cost"], ref, places=6)

    def test_07_astar_matches_networkx(self):
        G = nx.Graph()
        for u, nbrs in self.graph.items():
            for v, w in nbrs.items():
                G.add_edge(u, v, weight=w)
        ref = nx.shortest_path_length(G, "Dega_Qender", "Arkiva_Qendrore", weight="weight")
        res = astar_search(self.graph, "Dega_Qender", "Arkiva_Qendrore", self.coords)
        self.assertAlmostEqual(res["cost"], ref, places=6)

    def test_08_astar_expands_no_more_than_ucs(self):
        ucs_res = ucs_search(self.graph, "Dega_Qender", "Arkiva_Qendrore")
        ast_res = astar_search(self.graph, "Dega_Qender", "Arkiva_Qendrore", self.coords)
        self.assertLessEqual(ast_res["expanded"], ucs_res["expanded"])

    def test_09_my_knn_matches_sklearn(self):
        ref = KNeighborsClassifier(n_neighbors=5).fit(self.splits["X_train"], self.splits["y_train"])
        mine = MyKNN(k=5).fit(self.splits["X_train"], self.splits["y_train"])
        agree = (ref.predict(self.splits["X_test"]) == mine.predict(self.splits["X_test"])).mean()
        self.assertGreaterEqual(agree, 0.99)

    def test_10_my_knn_proba_bounds(self):
        mine = MyKNN(k=5).fit(self.splits["X_train"], self.splits["y_train"])
        probs = mine.predict_proba(self.splits["X_test"])
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

    def test_11_compare_models_table(self):
        tbl = compare_models(self.splits["X_train"], self.splits["y_train"])
        self.assertEqual(len(tbl), 6)

    def test_12_clustering_profiles(self):
        _, prof = run_customer_clustering(self.splits["X_train_raw"], n_clusters=3)
        self.assertEqual(len(prof), 3)

    def test_13_cost_threshold_range(self):
        probs = self.model.predict_proba(self.splits["X_val"])[:, 1]
        best_t, min_c, _, _ = optimize_cost_threshold(self.splits["y_val"], probs)
        self.assertTrue(0.10 <= best_t <= 0.90)
        self.assertGreaterEqual(min_c, 0)

    def test_14_fairness_audit_columns(self):
        probs = self.model.predict_proba(self.splits["X_test"])[:, 1]
        grp = self.df.loc[self.splits["X_test_raw"].index, "rajoni"]
        df_f, _ = audit_fairness(self.splits["y_test"], probs, grp)
        self.assertEqual(len(df_f), 2)

    def test_15_fairness_mitigation_reduces_or_keeps_gap(self):
        probs_val = self.model.predict_proba(self.splits["X_val"])[:, 1]
        grp_val = self.df.loc[self.splits["X_val_raw"].index, "rajoni"]
        _, gap_before = audit_fairness(self.splits["y_val"], probs_val, grp_val, threshold=0.5)
        mit_t = find_mitigated_thresholds(self.splits["y_val"], probs_val, grp_val, 0.5)
        _, gap_after = audit_fairness(self.splits["y_val"], probs_val, grp_val, thresholds_by_group=mit_t)
        self.assertLessEqual(gap_after, gap_before)

    def test_16_explain_and_recommend_output(self):
        sample = {"mosha": 35, "te_ardhurat": 1500, "shuma_kredise": 5000, "kohezgjatja_muaj": 24, "historia_kreditore": 1, "rajoni_kod": 1}
        res = explain_and_recommend(self.model, self.splits["scaler"], self.splits["features"], sample)
        self.assertIn("vendimi", res)
        self.assertEqual(len(res["faktoret_kryesore"]), 3)

    def test_17_agent_reaches_goal_without_new_obstacle(self):
        agent = ArchiveRobotAgent()
        sim = agent.simulate(new_obstacle_at_step=None)
        self.assertTrue(sim["sukses"])

    def test_18_agent_replans_on_dynamic_obstacle(self):
        agent = ArchiveRobotAgent()
        sim = agent.simulate(new_obstacle_at_step=(2, (1, 1)))
        self.assertTrue(sim["sukses"])
        self.assertGreater(sim["riplanifikime"], 0)

    def test_19_red_team_runs_five_attacks(self):
        rt = run_red_team_tests(self.splits["X_train"], self.splits["y_train"], self.splits["X_test"], self.splits["y_test"], self.splits["median_income"])
        self.assertEqual(len(rt), 5)

    def test_20_reproducibility_seed(self):
        df2 = generate_loan_data(1000, seed=42)
        self.assertTrue(self.df["miratuar"].equals(df2["miratuar"]))


if __name__ == "__main__":
    unittest.main()