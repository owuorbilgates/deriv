"""
Integration & Safety Tests for the Deriv Web API and BotManager.
"""

import sys
import time
from pathlib import Path
import unittest

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

from web_server import app


class TestWebServerAndSafetyGuards(unittest.TestCase):
    """Verify REST endpoints, WebSocket snapshot, safety guards, and offline simulation lifecycle."""

    def test_health_and_config_never_leak_raw_token(self):
        with TestClient(app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["ok"])

            cfg = client.get("/api/config")
            self.assertEqual(cfg.status_code, 200)
            data = cfg.json()
            self.assertIn("execution_mode", data)
            self.assertIn("masked_token", data)
            self.assertNotIn("api_token", data)

    def test_live_mode_requires_explicit_confirmation(self):
        with TestClient(app) as client:
            res = client.post("/api/bot/start", json={
                "execution_mode": "live",
                "confirm_live": False,
                "strategy_type": "EVEN_ODD",
            })
            self.assertEqual(res.status_code, 400)
            self.assertIn("explicit confirmation", res.json()["detail"].lower())

    def test_experimental_flags_blocked_in_live_mode(self):
        with TestClient(app) as client:
            res = client.post("/api/bot/start", json={
                "execution_mode": "live",
                "confirm_live": True,
                "strategy_type": "EVEN_ODD",
                "exec_test": True,
            })
            self.assertEqual(res.status_code, 400)
            self.assertIn("blocked in live mode", res.json()["detail"].lower())

    def test_offline_sim_start_stream_stop_reset(self):
        with TestClient(app) as client:
            start_res = client.post("/api/bot/start", json={
                "execution_mode": "offline_sim",
                "strategy_type": "EVEN_ODD",
                "symbol": "1HZ100V",
                "parity_min_ticks": 50,
                "exec_test": True,
                "exec_test_every": 2,
                "cooldown_seconds": 0,
            })
            self.assertEqual(start_res.status_code, 200)

            # Give the background offline sim task a moment to emit ticks
            time.sleep(1.3)
            state = client.get("/api/state").json()
            self.assertIn(state["status"], ("running", "starting", "halted"))
            self.assertGreaterEqual(len(state["recent_ticks"]), 1)

            with client.websocket_connect("/ws") as ws:
                msg = ws.receive_json()
                self.assertEqual(msg["type"], "snapshot")
                self.assertIn("risk", msg["data"])

            stop_res = client.post("/api/bot/stop")
            self.assertEqual(stop_res.status_code, 200)
            self.assertEqual(stop_res.json()["status"], "idle")

            reset_res = client.post("/api/bot/reset")
            self.assertEqual(reset_res.status_code, 200)
            self.assertEqual(reset_res.json()["trades"], [])

    def test_synthetic_backtest_endpoint(self):
        with TestClient(app) as client:
            res = client.post("/api/backtest/run", json={
                "symbol": "1HZ100V",
                "source": "synthetic",
                "ticks": 400,
                "stake": 0.35,
                "payout_multiplier": 1.8857,
                "buffer_size": 300,
                "seed": 42,
            })
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["ticks_analyzed"], 400)
            self.assertTrue(body["randomness"]["valid"])
            self.assertGreater(len(body["profiles"]), 0)


if __name__ == "__main__":
    unittest.main()
