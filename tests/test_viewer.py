"""Verify log discovery, incremental reads, and viewer endpoints."""

from __future__ import annotations

import json
import tempfile
import unittest
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from minitrain.viewer.logs import discover_runs, read_events
from minitrain.viewer.server import ViewerHandler

EVENT = b'{"scope":"step","split":"train","epoch":1,"update":50,"metrics":{"lr":[0.001,0.0001]}}\n'
EPOCH = b'{"scope":"epoch","split":"validation","epoch":1,"update":50,"metrics":{"loss":0.4}}\n'


class ViewerLogTests(unittest.TestCase):
    def test_waiting_directory_discovers_root_and_nested_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(discover_runs(root), [])
            nested = root / "group" / "run"
            nested.mkdir(parents=True)
            (nested / "metrics.jsonl").write_bytes(EPOCH)
            (root / "metrics.jsonl").write_bytes(EVENT)
            self.assertEqual(discover_runs(root), [".", "group/run"])
            self.assertEqual(
                read_events(root, "group/run", 0, "")["events"][0]["scope"], "epoch"
            )

    def test_cursor_waits_for_complete_lines_and_pages_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "metrics.jsonl"
            log.write_bytes(EVENT + EVENT + EPOCH[:-1])
            with patch("minitrain.viewer.logs.PAGE_BYTES", len(EVENT) + 10):
                first = read_events(root, ".", 0, "")
                self.assertTrue(first["more"])
                second = read_events(root, ".", first["offset"], first["identity"])
                self.assertEqual(second["offset"], 2 * len(EVENT))
                self.assertTrue(second["more"])
                partial = read_events(root, ".", second["offset"], second["identity"])
                self.assertEqual(partial["events"], [])
                self.assertEqual(partial["offset"], second["offset"])
                self.assertFalse(partial["more"])
                with log.open("ab") as source:
                    source.write(b"\n")
                final = read_events(root, ".", partial["offset"], partial["identity"])
                self.assertFalse(final["reset"])
                self.assertFalse(final["more"])
                self.assertEqual(final["events"][0]["split"], "validation")
                self.assertEqual(first["events"][0]["metrics"]["lr"], [0.001, 0.0001])

    def test_replacement_and_truncation_reset_the_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "metrics.jsonl"
            log.write_bytes(EVENT * 2)
            first = read_events(root, ".", 0, "")
            replacement = root / "replacement"
            replacement.write_bytes(EPOCH * 3)
            replacement.replace(log)
            second = read_events(root, ".", first["offset"], first["identity"])
            self.assertTrue(second["reset"])
            self.assertEqual(len(second["events"]), 3)
            log.write_bytes(EVENT)
            third = read_events(root, ".", second["offset"], second["identity"])
            self.assertTrue(third["reset"])
            self.assertEqual(third["offset"], len(EVENT))
            log.write_bytes(EPOCH * 3)
            fourth = read_events(root, ".", third["offset"], third["identity"])
            self.assertTrue(fourth["reset"])
            self.assertEqual(len(fourth["events"]), 3)

    def test_paths_cannot_escape_the_selected_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "runs"
            root.mkdir()
            (parent / "metrics.jsonl").write_bytes(EVENT)
            for name in ("..", str(parent)):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    read_events(root, name, 0, "")
            try:
                (root / "alias").symlink_to(parent, target_is_directory=True)
                (root / "metrics.jsonl").symlink_to(parent / "metrics.jsonl")
            except OSError as error:
                self.skipTest(f"Cannot create symlinks: {error}")
            self.assertEqual(discover_runs(root), [])
            for name in (".", "alias"):
                with self.subTest(name=name), self.assertRaises(OSError):
                    read_events(root, name, 0, "")

    def test_nonfinite_values_are_exposed_as_null(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "metrics.jsonl"
            log.write_bytes(
                b'{"metrics":{"loss":NaN,"lr":[Infinity,-Infinity,1e999]}}\n'
            )
            event = read_events(root, ".", 0, "")["events"][0]
            self.assertEqual(event["metrics"], {"loss": None, "lr": [None] * 3})


class ViewerHTTPTests(unittest.TestCase):
    def test_serves_the_packaged_page_and_reads_only_metrics(self) -> None:
        page = files("minitrain.viewer").joinpath("index.html").read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            handler = partial(ViewerHandler, root=root, page=page)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                worker = Thread(
                    target=server.serve_forever, kwargs={"poll_interval": 0.01}
                )
                worker.start()
                connection = HTTPConnection(*server.server_address, timeout=5)
                try:
                    connection.request("GET", "/")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(), page)
                    connection.request("GET", "/api/runs")
                    self.assertEqual(
                        json.loads(connection.getresponse().read()), {"runs": []}
                    )

                    (root / "metrics.jsonl").write_bytes(EVENT)
                    (root / "last.ckpt").write_bytes(b"checkpoint")
                    connection.request("GET", "/api/events?run=.")
                    self.assertEqual(
                        json.loads(connection.getresponse().read())["events"],
                        [json.loads(EVENT)],
                    )
                    connection.request("GET", "/last.ckpt")
                    self.assertEqual(connection.getresponse().status, 404)
                    for host in ("LOCALHOST:16006", "localhost.:16006", "[::1]:16006"):
                        with self.subTest(host=host):
                            connection.request(
                                "GET", "/api/runs", headers={"Host": host}
                            )
                            response = connection.getresponse()
                            self.assertEqual(response.status, 200)
                            self.assertEqual(
                                json.loads(response.read()), {"runs": ["."]}
                            )
                    connection.request("GET", "/", headers={"Host": "example.test"})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 403)
                    self.assertIn(
                        "SSH port forward", json.loads(response.read())["error"]
                    )
                finally:
                    connection.close()
                    server.shutdown()
                    worker.join()
