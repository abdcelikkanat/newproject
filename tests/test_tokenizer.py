"""
Check that our k-mer features are the ones SemiBin2 trains and bins with.

The reference values in tests/data were written by SemiBin2 (data.csv and data_split.csv of ZymoFecal) for a few of
its contigs: the two shortest ones, and the two shortest ones that SemiBin2 split into a positive pair.

To compare against a whole SemiBin2 output folder instead, set SEMIBIN2_DATA_DIR to a folder holding contigs.fasta,
data.csv and data_split.csv:
    SEMIBIN2_DATA_DIR=~/workspace/datasets/ZymoFecal python -m unittest tests.test_tokenizer
"""
import os
import itertools
import unittest

import numpy as np
import pandas as pd

from src.utils import read_fasta_file
from src.tokenizer import KmerTokenizer
from src.pairdataset import PairDataset


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SEMIBIN2_DATA_DIR = os.path.expanduser(os.environ.get("SEMIBIN2_DATA_DIR", ""))
# Number of contigs compared when SEMIBIN2_DATA_DIR is set (k-mer counting in Python is slow for whole assemblies)
SEMIBIN2_DATA_MAX_CONTIGS = 500


class ZeroTokenizer:
    """
    Stands in for KmerTokenizer where only the contig lengths matter
    """
    def encode(self, seq, pseudocount=0.):
        return np.zeros(136)


def semibin2_features(tokenizer, seq):
    # SemiBin2 adds 1e-5 to every k-mer count before normalizing
    return tokenizer.encode(seq, pseudocount=1e-5)


class TestKmerTokenizer(unittest.TestCase):

    def test_kmers_num(self):

        self.assertEqual(KmerTokenizer(k=3, counting_method="uncanonical").get_kmers_num(), 64)
        self.assertEqual(KmerTokenizer(k=4, counting_method="uncanonical").get_kmers_num(), 256)
        self.assertEqual(KmerTokenizer(k=4, counting_method="canonical").get_kmers_num(), 136)

    def test_canonical_reverse_complement(self):

        # A sequence and its reverse complement have the same canonical k-mer profile
        rng = np.random.default_rng(0)
        seq = "".join(rng.choice(list("ACGT"), size=2000))
        rev_comp = seq[::-1].translate(str.maketrans("ACGT", "TGCA"))
        tokenizer = KmerTokenizer(k=4, counting_method="canonical")

        np.testing.assert_allclose(tokenizer.encode(seq), tokenizer.encode(rev_comp))

    def test_skips_non_standard_bases(self):

        tokenizer = KmerTokenizer(k=4, counting_method="uncanonical")
        counts = tokenizer.encode("AAAANAAAA", normalized=False)

        # Only the two AAAA k-mers without the N are counted
        self.assertEqual(counts.sum(), 2)

    def test_pseudocount(self):

        tokenizer = KmerTokenizer(k=4, counting_method="canonical")
        # A sequence without any valid k-mer gives a uniform profile instead of a division by zero
        np.testing.assert_allclose(tokenizer.encode("NNNNNN", pseudocount=1e-5), np.full(136, 1 / 136))

    def test_uncertaingen_kmer_order(self):

        # UncertainGen numbers all of the k-mers in the order of itertools.product("ACGT")
        tokenizer = KmerTokenizer(k=4, counting_method="uncanonical")

        for kmer_id, kmer in enumerate(map("".join, itertools.product("ACGT", repeat=4))):
            self.assertEqual(np.argmax(tokenizer.encode(kmer, normalized=False)), kmer_id, kmer)

    def test_semibin2_kmer_order(self):

        # SemiBin2 numbers the canonical k-mers in the order of itertools.product("ATGC"), skipping reverse complements
        kmer2id, counter = {}, 0
        for kmer in map("".join, itertools.product("ATGC", repeat=4)):
            if kmer not in kmer2id:
                kmer2id[kmer] = counter
                kmer2id[kmer[::-1].translate(str.maketrans("ACGT", "TGCA"))] = counter
                counter += 1
        tokenizer = KmerTokenizer(k=4, counting_method="canonical")

        for kmer, kmer_id in kmer2id.items():
            self.assertEqual(np.argmax(tokenizer.encode(kmer, normalized=False)), kmer_id, kmer)


class TestSemiBin2Features(unittest.TestCase):

    def check_features(self, fasta_path, data_path, data_split_path, max_contigs=None):

        data = pd.read_csv(data_path, index_col=0)
        data_split = pd.read_csv(data_split_path, index_col=0)
        tokenizer = KmerTokenizer(k=4, counting_method="canonical")

        checked = 0
        for contig_name, seq in itertools.islice(read_fasta_file(fasta_path), max_contigs):
            # The first 136 columns are the k-mer features; data.csv has the coverage columns after them
            np.testing.assert_allclose(
                semibin2_features(tokenizer, seq), data.loc[contig_name].values[:136], rtol=0, atol=1e-12,
                err_msg=contig_name
            )
            # SemiBin2 splits a contig at len // 2
            if f"{contig_name}_1" in data_split.index:
                half = len(seq) // 2
                for suffix, part in (("_1", seq[:half]), ("_2", seq[half:])):
                    np.testing.assert_allclose(
                        semibin2_features(tokenizer, part), data_split.loc[contig_name + suffix].values[:136],
                        rtol=0, atol=1e-12, err_msg=contig_name + suffix
                    )
            checked += 1

        self.assertGreater(checked, 0)

    def test_fixture(self):

        self.check_features(
            os.path.join(DATA_DIR, "semibin2_contigs.fasta"), os.path.join(DATA_DIR, "semibin2_data.csv"),
            os.path.join(DATA_DIR, "semibin2_data_split.csv"),
        )

    @unittest.skipUnless(SEMIBIN2_DATA_DIR, "SEMIBIN2_DATA_DIR is not set")
    def test_semibin2_output(self):

        self.check_features(
            os.path.join(SEMIBIN2_DATA_DIR, "contigs.fasta"), os.path.join(SEMIBIN2_DATA_DIR, "data.csv"),
            os.path.join(SEMIBIN2_DATA_DIR, "data_split.csv"), max_contigs=SEMIBIN2_DATA_MAX_CONTIGS,
        )

    @unittest.skipUnless(SEMIBIN2_DATA_DIR, "SEMIBIN2_DATA_DIR is not set")
    def test_semibin2_pos_pair_contigs(self):

        # The contigs split into positive pairs are the same as in SemiBin2. PairDataset computes the threshold; a
        # tokenizer returning zeros skips the k-mer counting, which is slow for a whole assembly.
        fasta_path = os.path.join(SEMIBIN2_DATA_DIR, "contigs.fasta")
        contig_lens = {name: len(seq) for name, seq in read_fasta_file(fasta_path)}
        dataset = PairDataset(
            file_path=fasta_path, tokenizer=ZeroTokenizer(), pair_sampling_strategy="semibin2", verbose=False
        )
        # Python stores PairDataset's self.__min_length_to_have_pos_pair under this name
        threshold = dataset._PairDataset__min_length_to_have_pos_pair
        data_split = pd.read_csv(os.path.join(SEMIBIN2_DATA_DIR, "data_split.csv"), index_col=0, usecols=[0])

        expected = {name[:-2] for name in data_split.index}
        self.assertEqual({name for name, n in contig_lens.items() if n >= threshold}, expected)


if __name__ == '__main__':
    unittest.main()
