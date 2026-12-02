"""Run from repo root: python3 external/sarah/test_native_input_gate.py."""
import unittest
from native_input_gate import REF, NAMES, matrices, card, sections, numeric, replace_entries, format_value

TEMPLATE = """Block MODSEL
 1 1 # high scale
 2 1 # boundary
 6 1 # mixing
 12 172.89 # scale
Block MINPAR
 1 0.1 # lam1
Block SPhenoInput
 19 -2 # matching
 55 0 # loops
Block FZEEIN
 1 1 0.0 # F
Block YE2WIN
 1 1 0.0 # Y
"""

class TestCard(unittest.TestCase):
    def test_integer_tokens(self):
        self.assertEqual(format_value(0), "0")
        self.assertEqual(format_value(2), "2")
        self.assertEqual(format_value(-1), "-1")
        self.assertIn("e",format_value(0.0))
        b=REF["benchmarks"][NAMES[0]]
        text=card(TEMPLATE,b,matrices(b))
        blocks=sections(text)
        for k in (1,5):
            token=next(l.split()[1] for l in blocks["MODSEL"][1:] if int(l.split()[0])==k)
            self.assertEqual(int(token),0 if k==1 else 2)
        for k in (11,13,19,55,57,66,510,520):
            token=next(l.split()[1] for l in blocks["SPHENOINPUT"][1:] if int(l.split()[0])==k)
            self.assertEqual(int(token),1 if k==510 else 0)
        self.assertEqual(numeric(blocks["MINPAR"],1)[(1,)], b["quartics"][0])
        for stem in ("FZEE","YE2W"):
            for name in (stem+"IN","IM"+stem+"IN"):
                self.assertEqual(len(numeric(blocks[name],2)),9)
                self.assertTrue(all("#" in l for l in blocks[name][1:]))
        self.assertLess(list(blocks).index("MODSEL"),list(blocks).index("IMYE2WIN"))
        self.assertEqual(list(blocks).index("FZEEIN")+1,list(blocks).index("IMFZEEIN"))

if __name__=="__main__":
    unittest.main()
