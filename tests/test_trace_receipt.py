from __future__ import annotations
import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
import m2d_trace_receipt as receipt

class TraceReceiptTests(unittest.TestCase):
    def test_exact_source_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"original.pth";p.write_bytes(b"not the pinned model")
            self.assertFalse(receipt.source_valid(p))
            with self.assertRaises(ValueError):receipt.write_receipt(Path(d)/"missing.ts",p)

    def test_receipt_shape_digest_tamper_and_missing(self):
        # Isolate receipt logic from heavyweight upstream assets, preserving checks.
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"m.ts"
            with p.open("wb") as f:f.truncate(100_000_001)
            self.assertFalse(receipt.trace_valid(p))
            with patch.object(receipt,"source_valid",return_value=True):
                receipt.write_receipt(p,Path(d)/"verified-source")
            self.assertTrue(receipt.trace_valid(p))
            r=receipt.receipt_path(p)
            data=json.loads(r.read_text(encoding="utf-8"))
            data["source_revision"]="wrong"
            r.write_text(json.dumps(data),encoding="utf-8")
            self.assertFalse(receipt.trace_valid(p))
            with patch.object(receipt,"source_valid",return_value=True):
                receipt.write_receipt(p,Path(d)/"verified-source")
            with p.open("r+b") as f:f.write(b"x")
            self.assertFalse(receipt.trace_valid(p))
            r.unlink()
            self.assertFalse(receipt.trace_valid(p))
