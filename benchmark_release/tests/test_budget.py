from pathlib import Path
import tempfile
import unittest

from goalbench._vendor.contracts.request_ledger import RequestLedger, LedgerBlocked, LedgerBudgetExceeded


class BudgetTests(unittest.TestCase):
    def test_pending_persists_and_blocks_after_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.sqlite3"
            kw = dict(binding={"protocol": "test"}, initial_budget={"calls": 0, "conservative_cost_usd": 0, "billing_unknown": False}, max_calls=2, budget_usd=0.02)
            ledger = RequestLedger(path, create=True, **kw)
            ledger.begin({"model": "synthetic"}, 0.01)
            ledger.close()
            with RequestLedger(path, create=False, **kw) as restored:
                self.assertEqual(restored.snapshot()["pending_count"], 1)
                with self.assertRaises(LedgerBlocked):
                    restored.begin({"model": "synthetic"}, 0.01)

    def test_reservation_before_send_obeys_dollar_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            with RequestLedger(Path(folder) / "requests.sqlite3", binding={}, initial_budget={"calls": 0, "conservative_cost_usd": 0, "billing_unknown": False}, max_calls=1, budget_usd=0.001, create=True) as ledger:
                with self.assertRaises(LedgerBudgetExceeded):
                    ledger.begin({"model": "synthetic"}, 0.002)
                self.assertEqual(ledger.snapshot()["calls"], 0)
