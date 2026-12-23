import os
import tempfile
import unittest

import numpy as np
import torch

from src.halfdataset import HalfDataset
from src.model import SpectralModel
from src.tokenizer import KmerTokenizer


def write_fasta(folder, lengths, seed=0):
    """
    A fasta file of random contigs of the given lengths, and the sequences themselves
    """
    rng = np.random.default_rng(seed)
    sequences = ["".join(rng.choice(list("ACGT"), size=length)) for length in lengths]
    path = os.path.join(folder, "contigs.fasta")
    with open(path, "w") as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f">contig_{index}\n{sequence}\n")

    return path, sequences


class TestHalfDataset(unittest.TestCase):

    def setUp(self):
        self.tokenizer = KmerTokenizer(k=4, counting_method='uncanonical')
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def build(self, lengths, window_len=16, neg_sample_per_pos=1, windows_per_half=4, **kwargs):
        path, sequences = write_fasta(self.folder.name, lengths)
        dataset = HalfDataset(
            file_path=path, tokenizer=self.tokenizer, window_len=window_len,
            neg_sample_per_pos=neg_sample_per_pos, windows_per_half=windows_per_half, seed=0, verbose=False, **kwargs
        )

        return dataset, sequences

    def test_one_positive_pair_per_contig(self):
        """
        The positive pair of a contig is its two halves, one pair per contig, as PairDataset gives and against the
        one pair per two windows of WindowDataset
        """
        dataset, _ = self.build([200, 300, 400], neg_sample_per_pos=0)

        self.assertEqual(dataset.get_half_num(), 6)
        self.assertEqual(len(dataset), 3)
        self.assertTrue(bool((dataset[list(range(3))][2] == 1.).all()))

    def test_the_pair_is_the_two_halves(self):
        """
        The windows of the first element of a pair must come from the first half of the contig and those of the
        second from its second half
        """
        window_len = 16
        dataset, sequences = self.build([window_len * 6], neg_sample_per_pos=0, windows_per_half=4)
        left, right, _ = dataset[[0]]

        sequence = sequences[0]
        middle = len(sequence) // 2
        halves = (sequence[:middle], sequence[middle:])

        for side, half in zip((left, right), halves):
            expected = {
                tuple(self.tokenizer.encode_tokens(half[start:start + window_len]))
                for start in range(0, len(half) - window_len + 1)
            }
            for window in side[0]:
                self.assertIn(
                    tuple(window.tolist()), expected, "A window of a pair does not come from its own half"
                )

    def test_a_contig_without_a_window_in_each_half_is_skipped(self):
        """
        A contig whose halves do not each hold a whole window has no positive pair
        """
        window_len = 16
        # 30 bases: halves of 15, neither holding a window of 16
        dataset, _ = self.build([window_len * 4, 30], window_len=window_len, neg_sample_per_pos=0)

        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset.get_half_num(), 2)

    def test_a_short_half_is_read_whole_and_padded_with_unk(self):
        """
        A half of fewer windows than the slots gives all of them, and the slots left over are windows of UNK, which
        is how the encoder knows to leave them out
        """
        window_len, slots = 16, 4
        # The first contig has halves of 2 windows and the second halves of 4, so the batch is 4 slots wide and the
        # first contig is the one that has to be padded. The width is the longest half, never more than the slots.
        dataset, _ = self.build(
            [window_len * 4, window_len * 8], window_len=window_len, windows_per_half=slots, neg_sample_per_pos=0
        )
        left, _, _ = dataset[[0, 1]]

        unk = self.tokenizer.get_unk_token_id()
        self.assertEqual(tuple(left.shape), (2, slots, window_len - 4 + 1))
        filled = [[not bool((window == unk).all()) for window in half] for half in left]
        self.assertEqual(filled[0], [True, True, False, False], "The half of two windows should fill two slots")
        self.assertEqual(filled[1], [True, True, True, True], "The half of four windows should fill every slot")

    def test_a_long_half_is_read_through_distinct_windows(self):
        """
        A half of more windows than the slots gives one window from each of that many equal blocks, so the windows
        are distinct and spread over the half rather than drawn from its beginning
        """
        window_len, slots = 16, 4
        # Halves of 10 windows each, against 4 slots
        dataset, _ = self.build(
            [window_len * 20], window_len=window_len, windows_per_half=slots, neg_sample_per_pos=0
        )

        unk = self.tokenizer.get_unk_token_id()
        seen = set()
        for _ in range(8):
            left, _, _ = dataset[[0]]
            windows = [tuple(window.tolist()) for window in left[0]]
            self.assertFalse(any(all(token == unk for token in window) for window in windows),
                             "A half of ten windows should fill all four slots")
            self.assertEqual(len(set(windows)), slots, "The windows drawn from one half must be distinct")
            seen.update(windows)
            dataset.resample_negatives()

        self.assertGreater(len(seen), slots, "Resampling must reach windows beyond the ones drawn first")

    def test_the_windows_are_drawn_again_at_each_epoch(self):
        self.assertTrue(self.build([200], neg_sample_per_pos=0)[0].resamples_pairs_each_epoch())

    def test_negatives_are_labelled_and_counted(self):
        """
        Each positive pair gets 'neg_sample_per_pos' negative pairs, which come after the positives
        """
        dataset, _ = self.build([200, 300], neg_sample_per_pos=3)

        self.assertEqual(len(dataset), 2 + 2 * 3)
        labels = dataset[list(range(len(dataset)))][2]
        self.assertTrue(bool((labels[:2] == 1.).all()))
        self.assertTrue(bool((labels[2:] == 0.).all()))


class TestHalfDatasetWithTheModel(unittest.TestCase):
    """
    The dataset and SpectralModel together, which is what the training loop does
    """

    def setUp(self):
        self.tokenizer = KmerTokenizer(k=4, counting_method='uncanonical')
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_the_model_reads_a_batch_of_halves(self):
        window_len, slots = 16, 4
        path, _ = write_fasta(self.folder.name, [window_len * 8, window_len * 12, window_len * 6])
        dataset = HalfDataset(
            file_path=path, tokenizer=self.tokenizer, window_len=window_len, neg_sample_per_pos=1,
            windows_per_half=slots, seed=0, verbose=False
        )
        model = SpectralModel(
            vocab_size=dataset.get_vocab_size(), max_positions=dataset.get_token_num(), out_dim=8, seed=0,
            num_layers=0, d_model=16,
        )
        model.eval()

        left, right, labels = dataset[list(range(len(dataset)))]
        self.assertEqual(left.dim(), 3)
        embeddings = model.forward(left)[0]

        self.assertEqual(tuple(embeddings.shape), (len(dataset), 8))
        self.assertTrue(bool(torch.isfinite(embeddings).all()))

    def test_padded_windows_do_not_move_the_embedding(self):
        """
        The slots a half does not fill must not count: a half read through two windows must embed the same whether
        it is padded to four slots or to six
        """
        model = SpectralModel(vocab_size=257, max_positions=13, out_dim=8, seed=0, num_layers=0, d_model=16)
        model.eval()

        torch.manual_seed(0)
        windows = torch.randint(0, 256, (1, 2, 13))
        unk = torch.full((1, 1, 13), 256, dtype=torch.long)

        of_two = model.forward(windows)[0]
        of_four = model.forward(torch.cat((windows, unk, unk), dim=1))[0]
        of_six = model.forward(torch.cat((windows, unk, unk, unk, unk), dim=1))[0]

        self.assertTrue(torch.allclose(of_two, of_four, atol=1e-6), "Padding to four slots moved the embedding")
        self.assertTrue(torch.allclose(of_two, of_six, atol=1e-6), "Padding to six slots moved the embedding")

    def test_a_fragment_of_only_padding_is_finite(self):
        model = SpectralModel(vocab_size=257, max_positions=13, out_dim=8, seed=0, num_layers=0, d_model=16)
        model.eval()
        empty = torch.full((1, 3, 13), 256, dtype=torch.long)

        self.assertTrue(bool(torch.isfinite(model.forward(empty)[0]).all()))


if __name__ == '__main__':
    unittest.main()
