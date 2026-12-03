import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
import port

VECTORS = json.loads((ROOT / "tests/vectors/port-1.json").read_text())


def edge_from(value):
    return port.Edge(
        bytes.fromhex(value["src"]),
        bytes.fromhex(value["dst"]),
        bytes.fromhex(value["out"]),
        bytes.fromhex(value["iface"]),
        value["combine"],
    )


class PortVectors(unittest.TestCase):
    def setUp(self):
        self.pin = bytes.fromhex(VECTORS["pin_blob_hex"])
        self.iface = bytes.fromhex(VECTORS["iface"])

    def test_edge_bytes_id_and_output(self):
        raw = bytes.fromhex(VECTORS["edge_bytes_hex"])
        edge = port.Edge(raw[:32], raw[32:64], raw[64:96], raw[96:128], raw[128])
        self.assertEqual(edge.encode(), raw)
        self.assertEqual(edge.id.hex(), VECTORS["edge_id"])
        port.verify_edge(edge, bytes.fromhex("0102"))

    def test_cat_and_max_vector_heads(self):
        for combine in ("cat", "max"):
            edges = [edge_from(item) for item in VECTORS["edges"][combine]]
            levels = {
                bytes.fromhex(item["edge_id"]): bytes.fromhex(item["levels_hex"])
                for item in VECTORS["levels_raw"][combine]
            }
            head, result = port.join_cut(edges, levels, {self.iface: self.pin})
            self.assertEqual(head.hex(), VECTORS["heads"][combine]["head"])
            self.assertEqual(result.hex(), VECTORS["heads"][combine]["levels_hex"])

    def test_union_laws_and_sender_weights(self):
        a, b = (set([b"a"]), set([b"b"]))
        c = set([b"a", b"c"])
        self.assertEqual(port.join_edges(port.join_edges(a, b), c), port.join_edges(a, port.join_edges(b, c)))
        self.assertEqual(port.join_edges(a, b), port.join_edges(b, a))
        self.assertEqual(port.join_edges(a, a), port.join_edges(a))
        edges = [edge_from(item) for item in VECTORS["edges"]["cat"]]
        levels = {
            bytes.fromhex(item["edge_id"]): bytes.fromhex(item["levels_hex"])
            for item in VECTORS["levels_raw"]["cat"]
        }
        head, _ = port.join_cut(edges, levels, {self.iface: self.pin}, {edges[0].id: self.pin})
        self.assertEqual(head.hex(), VECTORS["matching_sender_weights"]["head"])
        with self.assertRaisesRegex(port.Refusal, "root_mismatch"):
            port.join_cut(edges, levels, {self.iface: self.pin}, {edges[0].id: b"sender weights"})

    def test_conflict_none_id_and_unknown_combine(self):
        cat = [edge_from(item) for item in VECTORS["edges"]["cat"]]
        maximum = [edge_from(item) for item in VECTORS["edges"]["max"]]
        all_levels = {
            bytes.fromhex(item["edge_id"]): bytes.fromhex(item["levels_hex"])
            for mode in VECTORS["levels_raw"].values()
            for item in mode
        }
        with self.assertRaisesRegex(port.Refusal, "combine_conflict"):
            port.join_cut(cat[:1] + maximum[:1], all_levels, {self.iface: self.pin})
        for combine in (port.COMBINE_NONE, port.COMBINE_ID):
            e1 = port.make_edge(b"1" * 32, self.iface, combine, b"\x01")
            e2 = port.make_edge(b"2" * 32, self.iface, combine, b"\x02")
            with self.assertRaisesRegex(port.Refusal, "no_head"):
                port.join_cut([e1, e2], {e1.id: b"\x01", e2.id: b"\x02"}, {self.iface: self.pin})
        invalid = bytearray(bytes.fromhex(VECTORS["edge_bytes_hex"]))
        invalid[-1] = 4
        with self.assertRaisesRegex(port.Refusal, "bad_edge"):
            port.parse_record(f"%port1 version=1 edge={invalid.hex()}\n")
        with self.assertRaisesRegex(port.Refusal, "bad_edge"):
            port.parse_record("%want\n")


class PortSample(unittest.TestCase):
    def test_pinned_exact_replay(self):
        path = ROOT / "samples/astronaut-64.port.txt"
        edge, levels, raw, head = port.verify_sample(path)
        manifest = json.loads((ROOT / "web.json").read_text())["port"]["records"][0]
        self.assertEqual(path.read_bytes(), port.record(edge).encode("ascii"))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest["sha256"])
        self.assertEqual(edge.id.hex(), manifest["edge_id"])
        self.assertEqual(edge.dst.hex(), manifest["dst"])
        self.assertEqual(hashlib.sha256(raw).digest(), edge.out)
        self.assertEqual(head.hex(), manifest["joined_head"])
        self.assertEqual(port.main(["verify", str(path)]), 0)
        self.assertIsInstance(levels, np.ndarray)

    def test_refuses_refitted_source_with_stale_head_pin(self):
        sample_path = ROOT / "samples/astronaut-64.port.txt"
        document = json.loads((ROOT / "web.json").read_text())
        pin = document["port"]["records"][0]
        edge = port.parse_record(sample_path.read_text("ascii"))
        source = next(
            item
            for item in document["composition"]["deep"]
            if item["head"] == edge.src.hex()
        )
        alternate_blobs = [
            (ROOT / "samples/coffee-64.web").read_bytes(),
            (ROOT / "samples/luma.web").read_bytes(),
        ]
        alternate_text = port.deep.record(alternate_blobs)
        self.assertNotEqual(port.deep.head(alternate_text), edge.src.hex())

        with tempfile.TemporaryDirectory() as directory:
            temp_root = Path(directory)

            def write(relative_path, data):
                target = temp_root / relative_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)

            write(pin["path"], sample_path.read_bytes())
            write("samples/refit.deep", alternate_text.encode("ascii"))
            write("samples/astronaut-64.web", alternate_blobs[0])
            write("samples/luma.web", alternate_blobs[1])
            write(pin["iface_path"], (ROOT / pin["iface_path"]).read_bytes())
            source["path"] = "samples/refit.deep"
            (temp_root / "web.json").write_text(json.dumps(document))

            with patch.object(port, "ROOT", temp_root), patch.object(
                port.deep, "compose", wraps=port.deep.compose
            ) as compose:
                with self.assertRaises(port.Refusal) as error:
                    port.verify_sample(temp_root / pin["path"])
                self.assertEqual(error.exception.code, "root_mismatch")
                self.assertEqual(compose.call_count, 1)


if __name__ == "__main__":
    unittest.main()
