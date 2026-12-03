import copy
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT / "ref"))
import bit1  # noqa: E402
import git1  # noqa: E402
import surface  # noqa: E402

PINS = json.loads((ROOT / "web.json").read_text())
VECTORS = Path(ROOT, "tests", "vectors")


def read_vector(name):
    return json.loads((VECTORS / name).read_text())


def vector_graphs():
    zero = bytes(32)
    vertices = [
        git1.Vertex("alpha:1", 0, zero),
        git1.Vertex("beta:2", 1, bytes.fromhex("11" * 32)),
        git1.Vertex("gamma:3", 2, bytes.fromhex("22" * 32)),
        git1.Vertex("delta:4", 3, bytes.fromhex("33" * 32)),
        git1.Vertex("epsilon:5", 4, bytes.fromhex("44" * 32)),
    ]
    refs = [git1.Ref(vertex.vid(), vertex.rank) for vertex in vertices]
    edges = [
        git1.Edge("links", (refs[0],), (refs[1],), zero),
        git1.Edge("supports", (refs[1],), (refs[2],), bytes.fromhex("01" * 32)),
        git1.Edge("supports", (refs[2],), (refs[3],), bytes.fromhex("02" * 32)),
        git1.Edge("supports", (refs[3],), (refs[4],), bytes.fromhex("03" * 32)),
    ]
    full = git1.Graph(tuple(vertices), tuple(edges))
    previous = git1.Graph(tuple(vertices[:2]), tuple(edges[:1]))
    delta = git1.Graph(tuple(vertices[2:]), tuple(edges[1:]))
    return vertices, refs, edges, full, previous, delta


def graph_pair():
    source = git1.Vertex("deep:base", 0, bytes.fromhex("12" * 32))
    destination = git1.Vertex("surface:next", 1, bytes.fromhex("34" * 32))
    source_ref = git1.Ref(source.vid(), source.rank)
    destination_ref = git1.Ref(destination.vid(), destination.rank)
    base = git1.Graph((source,), ())
    return base, source_ref, destination, destination_ref


class Git1Vectors(unittest.TestCase):
    def test_catalog_vector_bytes_and_join_laws(self):
        vector = read_vector("git-1.json")
        vertices, refs, edges, full, previous, delta = vector_graphs()
        self.assertEqual(vector["vid"], vertices[0].vid().hex())
        self.assertEqual(vector["eid"], edges[0].eid().hex())
        self.assertEqual(vector["root"], git1.root(full).hex())
        self.assertEqual(
            [item["root"] for item in vector["trie_roots"]],
            [git1.trie(ref.vid for ref in refs[:n]).hex() for n in (0, 1, 2, 5)],
        )
        joined = git1.join_validated(previous, delta)
        step = git1.step(previous, delta)
        self.assertEqual(len(step), 108)
        self.assertEqual(step.hex(), vector["step"]["hex"])
        self.assertTrue(step.startswith(b"git1"))
        self.assertEqual(git1.root(previous).hex(), vector["step"]["previous_root"])
        self.assertEqual(git1.root(delta).hex(), vector["step"]["delta_root"])
        self.assertEqual(git1.root(joined).hex(), vector["step"]["next_root"])
        self.assertEqual(
            vector["delta_prev_reference"]["previous_vid"], refs[1].vid.hex()
        )
        self.assertFalse(vector["delta_prev_reference"]["delta_contains_previous_vertex"])
        self.assertFalse(any(vertex.vid() == refs[1].vid for vertex in delta.vertices))
        self.assertEqual(
            git1.root(joined).hex(), vector["delta_prev_reference"]["joined_root"]
        )
        law_deltas = [git1.Graph((vertex,), ()) for vertex in vertices[2:]]
        self.assertEqual(
            git1.join(git1.join(law_deltas[0], law_deltas[1]), law_deltas[2]),
            git1.join(law_deltas[0], git1.join(law_deltas[1], law_deltas[2])),
        )
        self.assertEqual(git1.join(law_deltas[0], law_deltas[1]), git1.join(law_deltas[1], law_deltas[0]))
        self.assertEqual(git1.join(law_deltas[0], law_deltas[0]), law_deltas[0])

    def test_catalog_refusal_codes_and_prejoin_shape_checks(self):
        vector = read_vector("git-1.json")
        codes = {item["code"] for item in vector["refusals"]}
        self.assertEqual(
            codes,
            {
                "rank_violation",
                "empty_sources",
                "empty_targets",
                "unknown_vertex",
                "unsorted_or_dup",
                "rank_mismatch",
                "collision",
            },
        )
        vertices, refs, _, _, _, _ = vector_graphs()
        source_refs = tuple(sorted(refs[:2], key=lambda ref: ref.vid))
        unsorted = tuple(reversed(source_refs))
        bad = git1.Edge("same-eid", unsorted, (refs[2],), bytes(32))
        good = git1.Edge("same-eid", source_refs, (refs[2],), bytes(32))
        self.assertEqual(bad.eid(), good.eid())
        hidden = next(item for item in vector["refusals"] if item["case"] == "D4_unsorted_duplicate_before_join")
        self.assertEqual(hidden["code"], "unsorted_or_dup")
        with self.assertRaises(git1.Refusal) as error:
            git1.join_validated(
                git1.Graph(tuple(vertices[:3]), (bad,)),
                git1.Graph(edges=(good,)),
            )
        self.assertEqual(error.exception.code, "unsorted_or_dup")

        rank_vertices = (
            git1.Vertex("rank:a", 1, bytes.fromhex("a1" * 32)),
            git1.Vertex("rank:b", 1, bytes.fromhex("b1" * 32)),
        )
        rank_refs = tuple(git1.Ref(v.vid(), v.rank) for v in rank_vertices)
        cases = {
            "rank_violation": git1.Graph(
                rank_vertices,
                (git1.Edge("equal", (rank_refs[0],), (rank_refs[1],), bytes(32)),),
            ),
            "empty_sources": git1.Graph(
                (vertices[0],),
                (git1.Edge("empty", (), (refs[0],), bytes(32)),),
            ),
            "empty_targets": git1.Graph(
                (vertices[0],),
                (git1.Edge("empty", (refs[0],), (), bytes(32)),),
            ),
            "unknown_vertex": git1.Graph(
                (vertices[1],),
                (git1.Edge("unknown", (git1.Ref(bytes.fromhex("77" * 32), 0),), (refs[1],), bytes(32)),),
            ),
            "unsorted_or_dup": git1.Graph(
                tuple(vertices[:3]),
                (git1.Edge("unsorted", unsorted, (refs[2],), bytes(32)),),
            ),
            "rank_mismatch": git1.Graph(
                tuple(vertices[:2]),
                (git1.Edge("wrong-rank", (refs[0],), (git1.Ref(refs[1].vid, 7),), bytes(32)),),
            ),
        }
        for code, graph in cases.items():
            with self.subTest(code=code), self.assertRaises(git1.Refusal) as error:
                git1.validate(graph)
            self.assertEqual(error.exception.code, code)
        collision = git1.Graph(
            (vertices[0], git1.Vertex("collision:other", 9, bytes.fromhex("99" * 32))),
            (),
        )
        with self.assertRaises(git1.Refusal) as error:
            git1.validate(collision, lambda _data: bytes.fromhex("cc" * 32))
        self.assertEqual(error.exception.code, "collision")

    def test_catalog_bit_vectors(self):
        vector = read_vector("bit-1.json")
        payload = bytes.fromhex(vector["payload"])
        challenge = bytes.fromhex(vector["challenge"])
        for item in vector["minted"]:
            stamp = item["stamp"]
            self.assertEqual(
                bit1.mint(stamp["scope"], payload, challenge, stamp["bits"]),
                stamp,
            )
            self.assertIsNone(
                bit1.verify(stamp, stamp["bits"], {challenge}, set())
            )
            self.assertEqual(
                bit1.work(stamp["scope"], payload, challenge, stamp["counter"]).hex(),
                item["work"],
            )

        used = set()
        stamp = vector["minted"][0]["stamp"]
        self.assertIsNone(bit1.verify(stamp, 0, {challenge}, used))
        self.assertEqual(bit1.verify(stamp, 0, {challenge}, used), "stale_challenge")
        self.assertEqual(
            {item["code"] for item in vector["refusals"]},
            {"bad_stamp", "weak_stamp", "stamp_mismatch", "stale_challenge"},
        )
        minted = vector["minted"]
        mismatch_stamp = dict(minted[2]["stamp"])
        mismatch_stamp["counter"] += 1
        while bit1.leading_zero_bits(
            bit1.work(
                "edge.demo",
                payload,
                challenge,
                mismatch_stamp["counter"],
            )
        ) >= mismatch_stamp["bits"]:
            mismatch_stamp["counter"] += 1
        stale_stamp = dict(minted[0]["stamp"])
        stale_stamp["challenge"] = "ee" * 32
        refusals = {
            "bad_stamp": lambda: bit1.verify(
                {"scope": "edge.demo"}, 0, {challenge}, set()
            ),
            "weak_stamp": lambda: bit1.verify(
                minted[1]["stamp"], 9, {challenge}, set()
            ),
            "stamp_mismatch": lambda: bit1.verify(
                mismatch_stamp, 12, {challenge}, set()
            ),
            "stale_challenge": lambda: bit1.verify(
                stale_stamp, 0, {challenge}, set()
            ),
        }
        for item in vector["refusals"]:
            with self.subTest(code=item["code"]):
                self.assertEqual(refusals[item["code"]](), item["code"])


class Git1Surface(unittest.TestCase):
    def test_incremental_delta_and_stamp_gate(self):
        previous, source_ref, destination, destination_ref = graph_pair()
        delta = git1.Graph(
            (destination,),
            (
                git1.Edge(
                    "advance",
                    (source_ref,),
                    (destination_ref,),
                    bytes.fromhex("56" * 32),
                ),
            ),
        )
        challenge = bytes.fromhex("ab" * 32)
        critic = surface.Git1Critic(minimum_bits=0, challenge_source=lambda _size: challenge)
        issued = critic.issue_challenge()
        proposal = surface.Generator.propose_git1(delta, issued, bits=0)
        self.assertEqual(len(proposal.delta.vertices), 1)
        self.assertNotIn(source_ref.vid, {vertex.vid() for vertex in proposal.delta.vertices})

        core = surface.Critic.verify
        calls = []

        def spy(prev, candidate):
            calls.append(candidate)
            return core(prev, candidate)

        bad = surface.Git1Proposal(delta, {}, issued)
        with self.assertRaises(surface.Refusal) as error:
            surface.Critic.verify(previous, bad)
        self.assertEqual(error.exception.code, "bad_stamp")
        with patch.object(surface.Critic, "verify", side_effect=spy):
            with self.assertRaises(surface.Refusal) as error:
                critic.verify(previous, bad)
            self.assertEqual(error.exception.code, "bad_stamp")
            self.assertEqual(calls, [])

            result = critic.verify(previous, proposal)
            self.assertEqual(len(calls), 1)
        self.assertEqual(len(result.step), 108)
        self.assertTrue(result.step.startswith(b"git1"))
        self.assertEqual(result.root, git1.root(result.graph))
        self.assertEqual(result.graph.vertices, tuple(sorted(result.graph.vertices, key=lambda item: item.vid())))

    def test_reused_challenge_and_stamp_payload_mismatch(self):
        previous, source_ref, destination, destination_ref = graph_pair()
        delta = git1.Graph(
            (destination,),
            (git1.Edge("advance", (source_ref,), (destination_ref,), bytes(32)),),
        )
        challenge = bytes.fromhex("cd" * 32)
        critic = surface.Git1Critic(minimum_bits=0, challenge_source=lambda _size: challenge)
        issued = critic.issue_challenge()
        proposal = surface.Generator.propose_git1(delta, issued, bits=0)
        critic.verify(previous, proposal)
        with self.assertRaises(surface.Refusal) as error:
            critic.verify(previous, proposal)
        self.assertEqual(error.exception.code, "stale_challenge")

        fresh = surface.Git1Critic(minimum_bits=0, challenge_source=lambda _size: bytes.fromhex("ef" * 32))
        challenge = fresh.issue_challenge()
        wrong_payload_stamp = bit1.mint(
            surface.GIT1_SCOPE, bytes(32), challenge, bits=0
        )
        mismatched = surface.Git1Proposal(delta, wrong_payload_stamp, challenge)
        with self.assertRaises(surface.Refusal) as error:
            fresh.verify(previous, mismatched)
        self.assertEqual(error.exception.code, "stamp_mismatch")

        weak = surface.Git1Critic(
            minimum_bits=1,
            challenge_source=lambda _size: bytes.fromhex("fe" * 32),
        )
        weak_challenge = weak.issue_challenge()
        weak_stamp = bit1.mint(
            surface.GIT1_SCOPE, git1.root(delta), weak_challenge, bits=0
        )
        with self.assertRaises(surface.Refusal) as error:
            weak.verify(
                previous,
                surface.Git1Proposal(delta, weak_stamp, weak_challenge),
            )
        self.assertEqual(error.exception.code, "weak_stamp")

    def test_concurrent_deltas_converge_independent_of_order(self):
        previous, source_ref, destination1, destination_ref1 = graph_pair()
        destination2 = git1.Vertex("surface:other", 1, bytes.fromhex("78" * 32))
        destination_ref2 = git1.Ref(destination2.vid(), destination2.rank)
        delta1 = git1.Graph(
            (destination1,),
            (git1.Edge("advance", (source_ref,), (destination_ref1,), bytes.fromhex("01" * 32)),),
        )
        delta2 = git1.Graph(
            (destination2,),
            (git1.Edge("advance", (source_ref,), (destination_ref2,), bytes.fromhex("02" * 32)),),
        )
        challenge_values = iter((bytes.fromhex("01" * 32), bytes.fromhex("02" * 32)))
        critic = surface.Git1Critic(minimum_bits=0, challenge_source=lambda _size: next(challenge_values))
        proposal1 = surface.Generator.propose_git1(delta1, critic.issue_challenge(), bits=0)
        proposal2 = surface.Generator.propose_git1(delta2, critic.issue_challenge(), bits=0)
        branch1 = critic.verify(previous, proposal1).graph
        branch2 = critic.verify(previous, proposal2).graph

        ab = git1.join_validated(git1.join_validated(previous, delta1), delta2)
        ba = git1.join_validated(git1.join_validated(previous, delta2), delta1)
        self.assertEqual(branch1, git1.join_validated(previous, delta1))
        self.assertEqual(branch2, git1.join_validated(previous, delta2))
        self.assertEqual(ab, ba)
        self.assertEqual(git1.root(ab), git1.root(ba))

    def test_pinned_git1_sample_and_cli(self):
        record = PINS["git1"]["records"][0]
        text = Path(ROOT, record["path"]).read_text("ascii")
        self.assertEqual(hashlib.sha256(text.encode("ascii")).hexdigest(), record["sha256"])
        verdict = surface.verify_git1_record(text)
        self.assertEqual(verdict.root.hex(), record["root"])
        self.assertEqual(verdict.step.hex(), record["step"])
        self.assertEqual(verdict.delta_root.hex(), record["delta_root"])
        base, delta, _, _, _ = surface.parse_git1_record(text)
        base_vid = base.vertices[0].vid()
        edge = delta.edges[0]
        self.assertEqual(edge.src[0].vid, base_vid)
        self.assertNotIn(base_vid, {vertex.vid() for vertex in delta.vertices})
        self.assertEqual(edge.eid().hex(), record["edge_id"])
        self.assertEqual(edge.tgt[0].vid.hex(), record["dst"])
        self.assertEqual(surface.main(["verify", str(Path(ROOT, record["path"]))]), 0)

    def test_git1_graph_json_requires_canonical_hex_and_reference_keys(self):
        record = PINS["git1"]["records"][0]
        original = json.loads(Path(ROOT, record["path"]).read_text("ascii"))
        mutations = {
            "uppercase payload": lambda data: data["base"]["vertices"][0].update(
                payload=data["base"]["vertices"][0]["payload"].upper()
            ),
            "extra reference key": lambda data: data["delta"]["edges"][0]["src"][0].update(
                extra="not-allowed"
            ),
            "uppercase reference vid": lambda data: data["delta"]["edges"][0]["src"][0].update(
                vid=data["delta"]["edges"][0]["src"][0]["vid"].upper()
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                data = copy.deepcopy(original)
                mutate(data)
                mutated_text = json.dumps(data, indent=2, sort_keys=True) + "\n"
                with self.assertRaises(surface.Refusal) as error:
                    surface.parse_git1_record(mutated_text)
                self.assertEqual(error.exception.code, "bad_surface")

    def test_edge_collision_trie_proof_and_no_challenge_burn(self):
        vertices, refs, _, _, _, _ = vector_graphs()
        edge_collision_digest = (
            lambda data: bytes.fromhex("ee" * 32) if data.startswith(b"git-e/1\0") else git1.b3(data)
        )
        edge_a = git1.Edge("supports", (refs[0],), (refs[1],), bytes(32))
        edge_b = git1.Edge("refutes", (refs[0],), (refs[1],), bytes(32))
        with self.assertRaises(git1.Refusal) as error:
            git1.join_validated(
                git1.Graph(tuple(vertices[:2]), (edge_a,)),
                git1.Graph((), (edge_b,)),
                edge_collision_digest,
            )
        self.assertEqual(error.exception.code, "collision")
        proof = git1.prove([ref.vid for ref in refs], refs[2].vid)
        self.assertIsNotNone(proof)
        self.assertTrue(git1.verify_proof(refs[2].vid, proof, git1.trie(ref.vid for ref in refs)))

        # Refused scope/payload mismatch must NOT burn the issued challenge (I6).
        previous, source_ref, destination, destination_ref = graph_pair()
        delta = git1.Graph(
            (destination,),
            (git1.Edge("advance", (source_ref,), (destination_ref,), bytes(32)),),
        )
        challenge = bytes.fromhex("aa" * 32)
        critic = surface.Git1Critic(minimum_bits=0, challenge_source=lambda _size: challenge)
        issued = critic.issue_challenge()
        bad_payload = bit1.mint(surface.GIT1_SCOPE, bytes(32), issued, bits=0)
        with self.assertRaises(surface.Refusal) as error:
            critic.verify(previous, surface.Git1Proposal(delta, bad_payload, issued))
        self.assertEqual(error.exception.code, "stamp_mismatch")
        self.assertNotIn(issued, critic.used_challenges)
        good_proposal = surface.Generator.propose_git1(delta, issued, bits=0)
        verdict = critic.verify(previous, good_proposal)
        self.assertEqual(verdict.root, git1.root(verdict.graph))


if __name__ == "__main__":
    unittest.main()
