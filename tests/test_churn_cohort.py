import unittest

import pandas as pd

import listing_churn_analysis as analysis


class ChurnCohortPlanTests(unittest.TestCase):
    def test_filters_reappeared_and_september_only_listings(self):
        patterns = {
            "retained_dec": "1111",
            "retained_mar": "0111",
            "churned_mar": "1100",
            "churned_dec": "1000",
            "reappeared": "1011",
            "september_only": "0001",
        }
        snapshot_ids = {
            month: pd.Series(
                [
                    listing_id
                    for listing_id, pattern in patterns.items()
                    if pattern[index] == "1"
                ],
                dtype="string",
            )
            for index, (month, _) in enumerate(analysis.SNAPSHOT_FILES)
        }

        plan, report = analysis.build_churn_cohort_plan(snapshot_ids)

        rows = plan.set_index("id")
        self.assertEqual(
            set(rows.index),
            {"retained_dec", "retained_mar", "churned_mar", "churned_dec"},
        )
        self.assertEqual(rows.loc["retained_dec", "feature_snapshot"], "Jun 2026")
        self.assertEqual(rows.loc["retained_dec", "churn"], 0)
        self.assertEqual(rows.loc["retained_dec", "age"], 9)
        self.assertEqual(rows.loc["retained_mar", "age"], 6)
        self.assertEqual(rows.loc["churned_mar", "feature_snapshot"], "Mar 2026")
        self.assertEqual(rows.loc["churned_mar", "churn"], 1)
        self.assertEqual(rows.loc["churned_mar", "age"], 6)
        self.assertEqual(rows.loc["churned_dec", "feature_snapshot"], "Dec 2025")
        self.assertEqual(rows.loc["churned_dec", "age"], 3)
        self.assertEqual(report["reappeared_listings_excluded"], 1)
        self.assertEqual(report["september_only_listings_excluded"], 1)

    def test_rejects_missing_or_duplicate_ids(self):
        snapshot_ids = {
            month: pd.Series(["listing"], dtype="string")
            for month, _ in analysis.SNAPSHOT_FILES
        }
        snapshot_ids["Dec 2025"] = pd.Series(["listing", "listing"], dtype="string")

        with self.assertRaisesRegex(ValueError, "duplicate listing IDs"):
            analysis.build_churn_cohort_plan(snapshot_ids)


if __name__ == "__main__":
    unittest.main()
