import os
import tempfile
import unittest

import numpy as np
import torch

from src.tokenizer import KmerTokenizer
from src.windowdataset import WindowDataset


def write_fasta(folder: str, contigs: dict):
    """
    Write the given {name: sequence} contigs to a fasta file and return its path
    """
    path = os.path.join(folder, "contigs.fasta")
    with open(path, "w") as f:
        for name, seq in contigs.items():
            f.write(f">{name}\n{seq}\n")

    return path


def random_sequence(length: int, seed: int = 0):
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), length))


class TestWindowDataset(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.tokenizer = KmerTokenizer(k=4, counting_method='uncanonical')
        self.window_len = 32
        # Three contigs holding 2, 5 and 1 windows, and one shorter than a window
        self.contigs = {
            "two": random_sequence(2 * self.window_len, seed=1),
            "five": random_sequence(5 * self.window_len + 11, seed=2),
            "one": random_sequence(self.window_len + 3, seed=3),
            "short": random_sequence(self.window_len - 5, seed=4),
        }
        self.path = write_fasta(self.folder.name, self.contigs)

    def tearDown(self):
        self.folder.cleanup()

    def build(self, **kwargs):
        arguments = dict(
            file_path=self.path, tokenizer=self.tokenizer, window_len=self.window_len, neg_sample_per_pos=2, seed=0,
            verbose=False,
        )
        arguments.update(kwargs)

        return WindowDataset(**arguments)

    def test_only_the_contigs_of_two_windows_are_used(self):
        """
        A contig of fewer than two windows has no positive pair, so it is left out: 2 + 5 = 7 windows, and
        1 + 2 = 3 positive pairs
        """
        dataset = self.build()

        self.assertEqual(dataset.get_window_num(), 7)
        self.assertEqual(len(dataset), 3 + 3 * 2)  # 3 positive pairs, 2 negative pairs each

    def test_window_and_token_counts(self):
        dataset = self.build()

        self.assertEqual(dataset.get_window_len(), self.window_len)
        self.assertEqual(dataset.get_token_num(), self.window_len - 4 + 1)
        self.assertEqual(dataset.get_vocab_size(), self.tokenizer.get_vocab_size())

    def test_batch_shapes_and_labels(self):
        """
        A batch is the token ids of the two windows of each pair and its label, with the positive pairs first
        """
        dataset = self.build()
        left, right, labels = dataset[list(range(len(dataset)))]

        self.assertEqual(tuple(left.shape), (len(dataset), dataset.get_token_num()))
        self.assertEqual(tuple(right.shape), (len(dataset), dataset.get_token_num()))
        self.assertEqual(left.dtype, torch.long)
        self.assertEqual(labels[:3].tolist(), [1., 1., 1.])
        self.assertEqual(labels[3:].tolist(), [0.] * 6)

    def test_a_single_index(self):
        dataset = self.build()
        left, right, labels = dataset[0]

        self.assertEqual(tuple(left.shape), (1, dataset.get_token_num()))
        self.assertEqual(tuple(labels.shape), (1,))

    def test_the_windows_hold_the_bases_of_the_contig(self):
        """
        The tokens of a window must be the k-mers of the right slice of the contig: the leftover bases are split
        between the two ends, so the windows of the contig of 5 windows and 11 spare bases start at base 5
        """
        dataset = self.build()
        # The windows of 'two' come first, then those of 'five' (the order of the file)
        start = (len(self.contigs["five"]) - 5 * self.window_len) // 2
        self.assertEqual(start, 5)
        expected = self.tokenizer.encode_tokens(self.contigs["five"][start:start + self.window_len])

        # Read window 2, the first window of 'five', out of the dataset
        tokens = dataset._WindowDataset__window_tokens(torch.tensor([2]))
        self.assertEqual(tokens[0].tolist(), expected.tolist())

    def test_a_positive_pair_is_two_distinct_windows_of_one_contig(self):
        """
        The two windows of a positive pair must be different, and must belong to the same contig
        """
        dataset = self.build(neg_sample_per_pos=0)
        indices = dataset._WindowDataset__indices

        # The contig of 2 windows gives pair 0, the contig of 5 windows gives pairs 1 and 2
        contig_of_window = [0, 0, 1, 1, 1, 1, 1]
        for pair in range(indices.shape[1]):
            first, second = int(indices[0, pair]), int(indices[1, pair])
            self.assertNotEqual(first, second, "A positive pair repeats a window")
            self.assertEqual(
                contig_of_window[first], contig_of_window[second], "A positive pair crosses two contigs"
            )

    def test_resampling_draws_the_positive_windows_again(self):
        """
        The windows of the positive pairs are drawn again at each epoch, which is how the windows of a contig other
        than the ones drawn first are used at all
        """
        # A contig of many windows, so that drawing the same pair twice is unlikely
        folder = tempfile.TemporaryDirectory()
        path = write_fasta(folder.name, {"long": random_sequence(60 * self.window_len, seed=5)})
        dataset = WindowDataset(
            file_path=path, tokenizer=self.tokenizer, window_len=self.window_len, neg_sample_per_pos=0, seed=0,
            verbose=False,
        )

        before = dataset._WindowDataset__indices.clone()
        dataset.resample_negatives()
        after = dataset._WindowDataset__indices

        self.assertFalse(torch.equal(before, after))
        folder.cleanup()

    def test_resamples_pairs_each_epoch(self):
        self.assertTrue(self.build().resamples_pairs_each_epoch())

    def test_the_same_seed_gives_the_same_pairs(self):
        first, second = self.build(seed=7), self.build(seed=7)
        self.assertTrue(torch.equal(
            first._WindowDataset__indices, second._WindowDataset__indices
        ))

    def test_a_window_shorter_than_k_is_refused(self):
        with self.assertRaises(AssertionError):
            self.build(window_len=3)

    def test_no_contig_long_enough_is_refused(self):
        folder = tempfile.TemporaryDirectory()
        path = write_fasta(folder.name, {"short": random_sequence(10, seed=6)})
        with self.assertRaises(AssertionError):
            WindowDataset(
                file_path=path, tokenizer=self.tokenizer, window_len=self.window_len, seed=0, verbose=False,
            )
        folder.cleanup()

    def test_min_contig_len_leaves_contigs_out(self):
        """
        The contigs shorter than min_contig_len are not cut into windows at all
        """
        dataset = self.build(min_contig_len=3 * self.window_len)

        # Only 'five' is long enough, and it gives 5 windows and 2 positive pairs
        self.assertEqual(dataset.get_window_num(), 5)
        self.assertEqual(len(dataset), 2 + 2 * 2)


if __name__ == '__main__':
    unittest.main()
