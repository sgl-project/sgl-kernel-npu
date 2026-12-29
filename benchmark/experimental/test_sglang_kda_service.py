"""Protocol checks only. The HTTP fixture only binds a temporary loopback port."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from sglang_kda_service import compare_runs, consume, generate, summary


class ServiceMetricsTest(unittest.TestCase):
    def test_chunked_ids(self):
        for tail in ([4, 5], [2, 3, 4, 5]):
            row = consume([
                (1., {"output_ids": [2, 3], "meta_info": {"completion_tokens": 2}}),
                (2., {"output_ids": tail, "meta_info": {"completion_tokens": 4}}),
                (3., {"meta_info": {"completion_tokens": 4, "finish_reason": {"type": "length"}}}),
            ], 0.)
            self.assertEqual(row["output_ids"], [2, 3, 4, 5])
            self.assertEqual(row["tpot_ms"], 500.)
            self.assertIsNone(summary([row], 3.)["acceptance_rate"])

    def test_weighted_acceptance(self):
        rows = [dict(input_ids=[1], output_ids=[2, 3], correct=1, proposed=n, tpot_ms=5.)
                for n in (1, 3)]
        result = summary(rows, 2., rows)
        self.assertEqual(result["acceptance_rate"], 0.5)
        self.assertEqual(result["output_tokens_per_s"], 2.)
        self.assertEqual(result["token_agreement"], 1.)
        self.assertRaises(ValueError, summary, rows, 2., rows[:1])

    def test_answer_labels_and_counters(self):
        row = dict(output_ids=[2, 3], correct=None, proposed=None, tpot_ms=None)
        report = summary([row, row], 1., gold=[[2], [2, 4]])
        self.assertEqual(report["gold_prefix_accuracy"], 0.5)
        for labels in ([], [[]], [[True]], [[2, 3, 4]]):
            self.assertRaises(ValueError, summary, [row], 1., gold=labels)
        for c, p in ((-1, 2), (3, 2), (None, 2), (True, 1)):
            self.assertRaises(ValueError, summary, [dict(row, correct=c, proposed=p)], 1.)

    def test_paired_metrics(self):
        a = dict(input_ids=[8], output_ids=[2, 3, 4], correct=1, proposed=4, tpot_ms=5.)
        b = dict(a, input_ids=[9], proposed=None, correct=None, tpot_ms=None)
        baseline = dict(rows=[a, b], summary=dict(elapsed_s=4.))
        changed = dict(a, output_ids=[2, 0, 4], correct=2, tpot_ms=4.)
        rows = [changed, dict(b, correct=0, proposed=5, tpot_ms=10.)]
        result = compare_runs(rows, 2., baseline, [[2, 3], [2]])
        self.assertEqual(result["first_mismatch_0based"], [1, None])
        self.assertEqual(result["vs_baseline"], dict(
            throughput_ratio=2., tpot_pairs=1, median_paired_tpot_delta_ms=-1.,
            speculative_pairs=1, acceptance_delta_pp=25., accuracy_delta_pp=-50.))
        single = compare_runs([b], 1., dict(baseline, rows=[b]))["vs_baseline"]
        for key in ("median_paired_tpot_delta_ms", "acceptance_delta_pp", "accuracy_delta_pp"):
            self.assertIsNone(single[key])
        self.assertRaises(ValueError, compare_runs, [b, a], 2., baseline)

    def test_loopback(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.server.request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in [
                    dict(output_ids=[3, 4], meta_info=dict(completion_tokens=2)),
                    dict(output_ids=[5], meta_info=dict(completion_tokens=3,
                         finish_reason=dict(type="length"), spec_num_correct_drafts=1,
                         spec_num_proposed_drafts=2, spec_verify_ct=1)),
                ]:
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                row = generate(server.server_port, [1, 2], 3)
            finally:
                server.shutdown()
                worker.join()
            self.assertEqual(server.request_body["input_ids"], [1, 2])
        self.assertEqual(row["output_ids"], [3, 4, 5])
        self.assertEqual(row["first_chunk_tokens"], 2)
        self.assertEqual(summary([row], 1.)["acceptance_rate"], 0.5)

    def test_incomplete(self):
        self.assertRaises(ValueError, consume, [], 0.)
        self.assertRaises(ValueError, consume, [(1., {"output_ids": [3],
                          "meta_info": {"completion_tokens": 2}})], 0.)


if __name__ == "__main__":
    unittest.main()
