import unittest

class TestReadFile(unittest.TestCase):

    def test_read_file(self):

        from src.utils import read_fasta_file
        records = list(read_fasta_file("dataset/example.fasta"))
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0][0], "ZymoFecal_u10000488ctg")
        for name, seq in records:
            # The sequences are joined across lines and upper-cased
            self.assertTrue(seq)
            self.assertEqual(seq, seq.upper())
            self.assertNotIn("\n", seq)