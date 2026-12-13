import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
import bit1  # noqa: E402
import http_channel  # noqa: E402
import port  # noqa: E402

VECTORS = json.loads((ROOT / "tests/vectors/port-1.json").read_text())


def edge_from(value):
    return port.Edge(
        bytes.fromhex(value["src"]),
        bytes.fromhex(value["dst"]),
        bytes.fromhex(value["out"]),
        bytes.fromhex(value["iface"]),
        value["combine"],
    )


class HttpChannel(unittest.TestCase):
    def setUp(self):
        self.pin = bytes.fromhex(VECTORS["pin_blob_hex"])
        self.iface = bytes.fromhex(VECTORS["iface"])
        self.cat_edges = [edge_from(item) for item in VECTORS["edges"]["cat"]]
        self.cat_src = {
            bytes.fromhex(item["edge_id"]): bytes.fromhex(item["levels_hex"])
            for item in VECTORS["src_levels_raw"]["cat"]
        }
        self.max_edges = [edge_from(item) for item in VECTORS["edges"]["max"]]
        self.max_src = {
            bytes.fromhex(item["edge_id"]): bytes.fromhex(item["levels_hex"])
            for item in VECTORS["src_levels_raw"]["max"]
        }

    def test_h1_repr_digest_round_trip_and_refusals(self):
        body = b"canonical-web-payload"
        hdr = http_channel.format_repr_digest(body)
        self.assertTrue(hdr.startswith("sha-256=:"))
        self.assertTrue(hdr.endswith(":"))
        self.assertEqual(http_channel.verify_repr_digest(hdr, body), hashlib.sha256(body).digest())

        # Multi-algorithm RFC 9530 dictionary still extracts sha-256
        multi = f"sha-512=:AAAA:, {hdr};sf-param=1"
        self.assertEqual(http_channel.verify_repr_digest(multi, body), hashlib.sha256(body).digest())

        # Mutated byte -> root_mismatch
        with self.assertRaisesRegex(http_channel.Refusal, "root_mismatch"):
            http_channel.verify_repr_digest(hdr, body + b"!")

        # Malformed headers -> bad_digest
        for bad in ("", "sha-256=not-a-byte-seq", "sha-256=:!!!:", "md5=:AAAA:", "sha-256=:AAAA:"):
            with self.assertRaisesRegex(http_channel.Refusal, "bad_digest"):
                http_channel.verify_repr_digest(bad, body)

    def test_h2_428_handshake_and_q30_replay(self):
        # Empty unconditioned write returns 428 Precondition Required
        status, headers, body = http_channel.admit_port_message(
            b"",
            {},
            src_levels_by_id=self.cat_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_CAT,
            expected_iface=self.iface,
        )
        self.assertEqual(status, 428)
        self.assertEqual(headers["Cache-Control"], "no-store")
        http_channel.verify_repr_digest(headers["Repr-Digest"], body)
        chal = json.loads(body.decode("utf-8"))
        self.assertEqual(chal["iface"], self.iface.hex())
        self.assertEqual(chal["combine"], port.COMBINE_CAT)
        self.assertFalse(chal["trust_cone_required"])

        # Conditioned retry with Repr-Digest replays Q30 and matches golden joined_head
        wire = b"".join(edge.encode() for edge in self.cat_edges)
        admitted = []
        status, headers, body = http_channel.admit_port_message(
            wire,
            {"Content-Type": http_channel.MEDIA_PORT1, "Repr-Digest": http_channel.format_repr_digest(wire)},
            src_levels_by_id=self.cat_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_CAT,
            expected_iface=self.iface,
            on_admit=lambda edges, head, _levels: admitted.append((len(edges), head)),
        )
        self.assertEqual(status, 200)
        http_channel.verify_repr_digest(headers["Repr-Digest"], body)
        reply = json.loads(body.decode("utf-8"))
        self.assertTrue(reply["admitted"])
        self.assertEqual(reply["joined_head"], VECTORS["heads"]["cat"]["head"])
        self.assertEqual(len(admitted), 1)

        # Missing Repr-Digest on non-empty body also triggers 428 challenge (zero state mutation)
        status, _, _ = http_channel.admit_port_message(
            wire,
            {"Content-Type": http_channel.MEDIA_PORT1},
            src_levels_by_id=self.cat_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_CAT,
            expected_iface=self.iface,
            on_admit=lambda *_: self.fail("must not mutate on 428"),
        )
        self.assertEqual(status, 428)

    def test_h2_bit1_gate_checked_before_replay(self):
        wire = b"".join(edge.encode() for edge in self.cat_edges)
        body_digest = hashlib.sha256(wire).digest()
        challenge = b"\x11" * 32
        scope = "http428.port1"
        stamp = bit1.mint(scope, body_digest, challenge, 4)

        known = {challenge}
        used = set()

        def gate(hdrs, payload_root):
            raw = hdrs.get("X-Wetware-Bit1")
            if not raw:
                return "bad_stamp"
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return "bad_stamp"
            return bit1.verify(
                parsed,
                4,
                known,
                used,
                expected_scope=scope,
                expected_payload=payload_root,
            )

        # Missing stamp refuses 428 without mutating state
        status, _, body = http_channel.admit_port_message(
            wire,
            {"Repr-Digest": http_channel.format_repr_digest(wire)},
            src_levels_by_id=self.cat_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_CAT,
            expected_iface=self.iface,
            bit1_verifier=gate,
            on_admit=lambda *_: self.fail("must not admit without stamp"),
        )
        self.assertEqual(status, 428)
        self.assertEqual(json.loads(body)["refused"], "bad_stamp")

        # Valid stamp admits once, then replay of the same challenge refuses stale_challenge
        hdrs = {
            "Repr-Digest": http_channel.format_repr_digest(wire),
            "X-Wetware-Bit1": json.dumps(stamp, sort_keys=True, separators=(",", ":")),
        }
        status, _, _ = http_channel.admit_port_message(
            wire,
            hdrs,
            src_levels_by_id=self.cat_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_CAT,
            expected_iface=self.iface,
            bit1_verifier=gate,
        )
        self.assertEqual(status, 200)

        status, _, body = http_channel.admit_port_message(
            wire,
            hdrs,
            src_levels_by_id=self.cat_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_CAT,
            expected_iface=self.iface,
            bit1_verifier=gate,
        )
        self.assertEqual(status, 428)
        self.assertEqual(json.loads(body)["refused"], "stale_challenge")

    def test_h3_declared_view_uses_203_and_canonical_link(self):
        manifest = json.loads((ROOT / "web.json").read_text())["views"]["records"][0]
        blob = (ROOT / manifest["web"]["path"]).read_bytes()
        status, headers, body = http_channel.serve_declared_view(
            blob,
            "/tensors/engram-a-32.tmap",
            view_id=manifest["view"],
        )
        self.assertEqual(status, 203)
        self.assertEqual(headers["Content-Type"], http_channel.MEDIA_WEB1)
        self.assertIn('rel="canonical"', headers["Link"])
        self.assertIn(http_channel.MEDIA_TMAP1, headers["Link"])
        self.assertEqual(headers["ETag"], f'"{manifest["view"]}"')
        http_channel.verify_repr_digest(headers["Repr-Digest"], body)

    def test_h4_accept_negotiation_and_406_refusal(self):
        status, ctype, _ = http_channel.negotiate_media(
            f"{http_channel.MEDIA_WEB1};q=1.0, {http_channel.MEDIA_PNG};q=0.5",
            fits_web1=True,
        )
        self.assertEqual((status, ctype), (200, http_channel.MEDIA_WEB1))

        status, ctype, _ = http_channel.negotiate_media(
            http_channel.MEDIA_WEB1,
            fits_web1=True,
            is_declared_view=True,
        )
        self.assertEqual((status, ctype), (203, http_channel.MEDIA_WEB1))

        # Out-of-bounds web1 request refuses 406 and advertises exact tmap1
        status, ctype, hdrs = http_channel.negotiate_media(
            http_channel.MEDIA_WEB1,
            fits_web1=False,
            exact_uri="/tensors/weights.tmap",
        )
        self.assertEqual(status, 406)
        self.assertEqual(ctype, http_channel.MEDIA_JSON)
        self.assertIn(http_channel.MEDIA_TMAP1, hdrs["Link"])

        # Explicit tmap1 succeeds even when tensor exceeds web1 bounds
        status, ctype, _ = http_channel.negotiate_media(
            http_channel.MEDIA_TMAP1,
            fits_web1=False,
        )
        self.assertEqual((status, ctype), (200, http_channel.MEDIA_TMAP1))

    def test_h5_query_replay_and_svcb_discovery_isolation(self):
        wire = b"".join(edge.encode() for edge in self.max_edges)
        hdrs = {"Repr-Digest": http_channel.format_repr_digest(wire)}
        cone = {edge.src for edge in self.max_edges}

        post_res = http_channel.admit_port_message(
            wire,
            hdrs,
            src_levels_by_id=self.max_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_MAX,
            expected_iface=self.iface,
            trust_cone=cone,
        )
        query_res = http_channel.query_port_replay(
            wire,
            hdrs,
            src_levels_by_id=self.max_src,
            pins={self.iface: self.pin},
            expected_combine=port.COMBINE_MAX,
            expected_iface=self.iface,
            trust_cone=cone,
        )
        self.assertEqual(query_res, post_res)
        self.assertEqual(json.loads(query_res[2])["joined_head"], VECTORS["heads"]["max"]["head"])

        # DNS SVCB candidate encoding stays < 512B UDP and strictly untrusted
        edge0 = self.max_edges[0]
        param = http_channel.encode_svcb_candidate(edge0.encode())
        self.assertLess(len(param), http_channel.SVCB_UDP_BUDGET)
        decoded = http_channel.decode_svcb_candidate(param)
        self.assertEqual(decoded["kind"], "port1")
        self.assertEqual(decoded["candidate_pin"], self.iface.hex())
        self.assertFalse(decoded["trusted"])

        # Candidate alone is never auto-enrolled in local PORT_PINS -> unpinned
        status, _, body = http_channel.query_port_replay(
            edge0.encode(),
            {"Repr-Digest": http_channel.format_repr_digest(edge0.encode())},
            src_levels_by_id=self.max_src,
            pins={},  # empty local PORT_PINS despite DNS candidate
            expected_combine=port.COMBINE_MAX,
            trust_cone=cone,
        )
        self.assertEqual(status, 428)
        self.assertEqual(json.loads(body)["refused"], "unpinned")

    def test_h6_rejects_wire_signature_and_identity_headers(self):
        wire = self.cat_edges[0].encode()
        for bad_hdr in ("Authorization", "Signature", "X-Signature"):
            status, _, body = http_channel.admit_port_message(
                wire,
                {
                    "Repr-Digest": http_channel.format_repr_digest(wire),
                    bad_hdr: "opaque-token",
                },
                src_levels_by_id=self.cat_src,
                pins={self.iface: self.pin},
                expected_combine=port.COMBINE_CAT,
                expected_iface=self.iface,
                on_admit=lambda *_: self.fail("must not admit forbidden header"),
            )
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(body)["refused"], "bad_digest")

    def test_pinned_port_sample_cli(self):
        sample = ROOT / "samples/astronaut-64.port.txt"
        result = http_channel.verify_sample(sample)
        manifest = json.loads((ROOT / "web.json").read_text())["port"]["records"][0]
        self.assertEqual(result["joined_head"], manifest["joined_head"])
        self.assertEqual(http_channel.main(["verify", str(sample)]), 0)


if __name__ == "__main__":
    unittest.main()
