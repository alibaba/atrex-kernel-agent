"""Focused HTTP coverage for AKA Light dashboard run selection."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from unittest.mock import patch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from observability import light_dashboard


class DashboardLogdirHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def start_server(self, source: Path, *, logdir: bool = False):
        server = light_dashboard.create_server(
            source, "127.0.0.1", 0, 1234, logdir=logdir
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop_server():
            server.shutdown()
            thread.join(2)
            server.server_close()

        self.addCleanup(stop_server)
        return f"http://127.0.0.1:{server.server_port}"

    @staticmethod
    def get_json(url: str):
        with urlopen(url) as response:
            return response.status, json.loads(response.read())

    def test_logdir_lists_only_immediate_visible_campaign_directories(self):
        campaign = self.root / "run-a"
        campaign.mkdir()
        (campaign / "campaign.json").write_text("{}", encoding="utf-8")
        linked_manifest = self.root / "linked-manifest"
        linked_manifest.mkdir()
        (linked_manifest / "campaign.json").symlink_to(campaign / "campaign.json")
        nested = self.root / "nested"
        nested.mkdir()
        (nested / "child").mkdir()
        (nested / "child" / "campaign.json").write_text("{}", encoding="utf-8")
        hidden = self.root / ".hidden"
        hidden.mkdir()
        (hidden / "campaign.json").write_text("{}", encoding="utf-8")
        if hasattr(Path, "symlink_to"):
            (self.root / "linked").symlink_to(campaign, target_is_directory=True)

        base = self.start_server(self.root, logdir=True)
        status, payload = self.get_json(base + "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"runs": [{"id": "run-a", "name": "run-a"}], "refresh_ms": 1234})

    def test_run_query_selects_discovered_campaign_and_invalid_ids_fail(self):
        campaign = self.root / "run-a"
        campaign.mkdir()
        (campaign / "campaign.json").write_text("{}", encoding="utf-8")
        base = self.start_server(self.root, logdir=True)

        with patch.object(light_dashboard, "lineage_snapshot", return_value={"ok": True}) as read:
            status, payload = self.get_json(base + "/api/lineages?run=run-a")
        self.assertEqual((status, payload), (200, {"ok": True}))
        self.assertEqual(read.call_args.args[0], campaign.resolve())

        with self.assertRaises(HTTPError) as missing:
            urlopen(base + "/api/lineages")
        missing.exception.close()
        self.assertEqual(missing.exception.code, 400)
        with self.assertRaises(HTTPError) as invalid:
            urlopen(base + "/api/lineages?run=../elsewhere")
        invalid.exception.close()
        self.assertEqual(invalid.exception.code, 400)
        with self.assertRaises(HTTPError) as linked:
            urlopen(base + "/api/lineages?run=linked")
        linked.exception.close()
        self.assertEqual(linked.exception.code, 400)

    def test_empty_logdir_is_available_before_first_campaign(self):
        base = self.start_server(self.root, logdir=True)
        status, payload = self.get_json(base + "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"runs": [], "refresh_ms": 1234})

    def test_direct_campaign_logdir_uses_current_id(self):
        (self.root / "campaign.json").write_text("{}", encoding="utf-8")
        base = self.start_server(self.root, logdir=True)
        status, payload = self.get_json(base + "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(payload["runs"], [{"id": "current", "name": self.root.name}])

    def test_legacy_source_keeps_unscoped_routes_and_current_id(self):
        (self.root / "campaign.json").write_text("{}", encoding="utf-8")
        base = self.start_server(self.root)
        status, payload = self.get_json(base + "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(payload["runs"], [{"id": "current", "name": self.root.name}])
        with patch.object(light_dashboard, "lineage_snapshot", return_value={"ok": True}) as read:
            self.assertEqual(self.get_json(base + "/api/lineages"), (200, {"ok": True}))
            self.assertEqual(self.get_json(base + "/api/lineages?run=current"), (200, {"ok": True}))
        self.assertEqual(read.call_count, 2)

    def test_captured_snapshot_has_current_id_and_keeps_unscoped_routes(self):
        snapshot = self.root / "snapshot.json"
        snapshot.write_text(
            json.dumps(
                {
                    "schema": light_dashboard.SNAPSHOT_SCHEMA,
                    "lineages": {"lineages": []},
                    "kernels": {"kernels": []},
                    "winners": {"winners": []},
                    "runtime_calls": {"calls": []},
                    "agate_calls": {"calls": []},
                }
            ),
            encoding="utf-8",
        )
        base = self.start_server(snapshot)
        status, payload = self.get_json(base + "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(payload["runs"], [{"id": "current", "name": "snapshot.json"}])
        self.assertEqual(self.get_json(base + "/api/lineages"), (200, {"lineages": []}))
        self.assertEqual(
            self.get_json(base + "/api/lineages?run=current"),
            (200, {"lineages": []}),
        )

    def test_cli_help_and_source_selection_validation(self):
        with self.assertRaises(SystemExit) as help_exit:
            light_dashboard.main(["--help"])
        self.assertEqual(help_exit.exception.code, 0)
        with self.assertRaises(SystemExit) as no_source:
            light_dashboard.main([])
        self.assertIn("exactly one", str(no_source.exception))
        with self.assertRaises(SystemExit) as both_sources:
            light_dashboard.main([str(self.root), "--logdir", str(self.root)])
        self.assertIn("exactly one", str(both_sources.exception))
        with self.assertRaises(SystemExit) as capture_logdir:
            light_dashboard.main(["--logdir", str(self.root), "--capture", "snapshot.json"])
        self.assertIn("--capture requires", str(capture_logdir.exception))


if __name__ == "__main__":
    unittest.main()
