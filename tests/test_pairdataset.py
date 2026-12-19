"""
Check the pair construction of PairDataset, in particular that the 'semibin2' sampling follows SemiBin2's
self-supervised training (SemiBin/self_supervised_model.py:train_self).
"""
import os
import tempfile
import unittest

import numpy as np
import torch

from src.tokenizer import KmerTokenizer
from src.pairdataset import PairDataset


def write_random_fasta(path, contig_lens, seed=0):
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        for i, n in enumerate(contig_lens):
            f.write(f">contig_{i}\n{''.join(rng.choice(list('ACGT'), size=n))}\n")


def private(dataset, name):
    """
    Read a private attribute of a PairDataset, e.g. private(dataset, 'indices') for self.__indices. Python stores
    self.__name as _PairDataset__name.
    """
    return getattr(dataset, f"_PairDataset__{name}")


class TestPosPairThreshold(unittest.TestCase):
    """
    SemiBin2's threshold for splitting a contig into a positive pair (must_link_threshold in SemiBin/utils.py)
    """

    def get_threshold(self, contig_lens):
        with tempfile.TemporaryDirectory() as temp_dir:
            fasta_path = os.path.join(temp_dir, "contigs.fasta")
            write_random_fasta(fasta_path, contig_lens)
            dataset = PairDataset(
                file_path=fasta_path, tokenizer=KmerTokenizer(k=4), pair_sampling_strategy="semibin2", verbose=False
            )
        return private(dataset, "min_length_to_have_pos_pair")

    def test_minimum(self):
        # Short assemblies still need 4000 bp to split a contig
        self.assertEqual(self.get_threshold([1000, 2000, 3000, 5000]), 4000)

    def test_two_percent(self):
        # The shortest contigs reach 2% of the 1M bp total at the third contig of 10000 bp
        self.assertEqual(self.get_threshold([10_000] * 100), 10_000)
        # The four 5000 bp contigs make up 1.98% of the total, so the threshold is the next contig
        self.assertEqual(self.get_threshold([5000] * 4 + [30_000] * 33), 30_000)


class TestPairDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.fasta_path = os.path.join(cls.temp_dir.name, "contigs.fasta")
        # 900 bp contigs are dropped by min_contig_len=1000, 3000 bp contigs are kept but not split (< 4000 bp)
        cls.contig_lens = [900] * 3 + [3000] * 10 + [5000] * 6 + [8000] * 4
        write_random_fasta(cls.fasta_path, cls.contig_lens)
        cls.tokenizer = KmerTokenizer(k=4, counting_method="canonical")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def make_dataset(self, pair_sampling_strategy, seed=0, **kwargs):
        return PairDataset(
            file_path=self.fasta_path, tokenizer=self.tokenizer, neg_sample_per_pos=3, verbose=False, seed=seed,
            pair_sampling_strategy=pair_sampling_strategy, min_contig_len=1000, **kwargs
        )

    def test_pair_sampling_strategy(self):

        self.assertEqual(self.make_dataset("default").get_pair_sampling_strategy(), "default")
        self.assertEqual(self.make_dataset("semibin2").get_pair_sampling_strategy(), "semibin2")

    def test_default_splits_all_contigs(self):

        dataset = self.make_dataset("default")
        num_contigs = sum(n >= 1000 for n in self.contig_lens)
        labels = private(dataset, "labels")

        self.assertEqual(int(labels.sum()), num_contigs)
        self.assertEqual(len(dataset), num_contigs * (1 + 3))

    def test_default_pos_pair_threshold(self):

        # In 'default' mode, the given threshold is used
        dataset = self.make_dataset("default", min_length_to_have_pos_pair=4000)
        num_split = sum(n >= 4000 for n in self.contig_lens)

        self.assertEqual(int(private(dataset, "labels").sum()), num_split)

    def test_semibin2_pairs(self):

        dataset = self.make_dataset("semibin2")
        indices, labels = private(dataset, "indices"), private(dataset, "labels")
        num_whole = sum(n >= 1000 for n in self.contig_lens)
        num_split = sum(n >= 4000 for n in self.contig_lens)

        self.assertEqual(private(dataset, "min_length_to_have_pos_pair"), 4000)
        self.assertEqual(private(dataset, "num_whole"), num_whole)

        # Positive pairs: the two halves of each contig of at least the threshold
        pos = indices[:, labels == 1]
        self.assertEqual(pos.shape[1], num_split)
        np.testing.assert_array_equal(pos[0].numpy(), np.arange(num_split) + num_whole)
        np.testing.assert_array_equal(pos[1].numpy(), np.arange(num_split) + num_whole + num_split)

        # Negative pairs: as many as SemiBin2 draws (1000 per positive pair, at most 4M), between two different
        # whole contigs
        neg = indices[:, labels == 0]
        self.assertEqual(neg.shape[1], min(num_split * 1000, 4_000_000))
        self.assertTrue(bool((neg < num_whole).all()))
        self.assertTrue(bool((neg[0] != neg[1]).all()))

    def test_semibin2_ignores_given_pos_pair_threshold(self):

        # 'semibin2' computes SemiBin2's threshold instead of using the given one
        dataset = self.make_dataset("semibin2", min_length_to_have_pos_pair=2000)

        self.assertEqual(private(dataset, "min_length_to_have_pos_pair"), 4000)

    def test_semibin2_features(self):

        dataset = self.make_dataset("semibin2", kmer_pseudocount=1e-5)
        first, second, label = dataset[0]

        # The first pair is the halves of the first contig of 5000 bp, with the SemiBin2 pseudocount
        self.assertEqual(float(label), 1.)
        self.assertEqual(first.shape, (1, 136))
        self.assertAlmostEqual(float(first.sum()), 1., places=5)
        self.assertGreater(float(first.min()), 0.)

    def test_semibin2_resample_negatives(self):

        dataset = self.make_dataset("semibin2")
        labels = private(dataset, "labels")
        before = private(dataset, "indices").clone()
        dataset.resample_negatives()
        after = private(dataset, "indices")

        # The positive pairs stay, the negative pairs are drawn again
        torch.testing.assert_close(before[:, labels == 1], after[:, labels == 1])
        self.assertFalse(torch.equal(before[:, labels == 0], after[:, labels == 0]))

    def test_semibin2_seed(self):

        torch.testing.assert_close(
            private(self.make_dataset("semibin2", seed=3), "indices"),
            private(self.make_dataset("semibin2", seed=3), "indices")
        )


if __name__ == '__main__':
    unittest.main()
