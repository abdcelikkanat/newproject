import math
import os
import tempfile
import unittest

import numpy as np
import torch

from src.model import (
    AttentionModel, Model, RotaryPositionalEmbedding, embed_sequence_windows, load_model, loss_func,
    rope_base_for_window, ROPE_F_MAX_CODON,
)
from src.tokenizer import KmerTokenizer


class TestRotaryPositionalEmbedding(unittest.TestCase):
    """
    The rotations themselves: what they encode (the offset between two tokens) and which periods they can hold
    """

    def test_scores_depend_only_on_the_offset(self):
        """
        The inner product of a rotated query and a rotated key must depend on the two positions only through the
        offset between them, which is what makes the encoder blind to where the window was cut out of the contig
        """
        dim, positions = 32, 48
        rope = RotaryPositionalEmbedding(dim=dim, max_positions=positions, f_max=ROPE_F_MAX_CODON, base=240.)

        # The same query and key at every position, so that any difference in the scores is positional
        torch.manual_seed(0)
        query = torch.randn(1, 1, 1, dim).expand(1, 1, positions, dim).contiguous()
        key = torch.randn(1, 1, 1, dim).expand(1, 1, positions, dim).contiguous()
        scores = rope(query)[0, 0] @ rope(key)[0, 0].T

        offsets = torch.arange(positions)[None, :] - torch.arange(positions)[:, None]
        for offset in range(-4, 5):
            of_one_offset = scores[offsets == offset]
            self.assertLess(
                (of_one_offset.max() - of_one_offset.min()).abs().item(), 1e-4,
                f"The scores of the token pairs at offset {offset} are not all equal"
            )

    def test_the_highest_band_is_the_codon_period(self):
        """
        With f_max = 2*pi/3 the fastest band must turn once every three bases, which is the periodicity the genetic
        code induces, and which the usual f_max of 1 cannot reach
        """
        dim = 32
        frequencies = ROPE_F_MAX_CODON * 240. ** (-torch.arange(0, dim, 2, dtype=torch.float) / dim)
        self.assertAlmostEqual(2 * math.pi / frequencies[0].item(), 3., places=6)

        # The usual definition cannot: its highest frequency is 1 radian per token whatever the base, so its shortest
        # period is 2*pi bases
        for base in [10., 240., 10000.]:
            standard = 1.0 * base ** (-torch.arange(0, dim, 2, dtype=torch.float) / dim)
            self.assertAlmostEqual(standard[0].item(), 1., places=6)
            self.assertGreater(2 * math.pi / standard[0].item(), 3.)

    def test_the_frequency_above_nyquist_is_refused(self):
        with self.assertRaises(AssertionError):
            RotaryPositionalEmbedding(dim=8, max_positions=16, f_max=math.pi + 0.1, base=240.)

    def test_an_odd_head_is_refused(self):
        with self.assertRaises(AssertionError):
            RotaryPositionalEmbedding(dim=7, max_positions=16, f_max=ROPE_F_MAX_CODON, base=240.)

    def test_the_base_spreads_the_bands_over_the_window(self):
        """
        The base returned for a window must put the period of the lowest band at about the window length
        """
        token_num, head_dim = 509, 32
        base = rope_base_for_window(token_num=token_num, f_max=ROPE_F_MAX_CODON, head_dim=head_dim)
        lowest = ROPE_F_MAX_CODON * base ** (-(head_dim - 2) / head_dim)
        self.assertAlmostEqual(2 * math.pi / lowest, token_num, delta=1.)


class TestAttentionModel(unittest.TestCase):

    def setUp(self):
        self.vocab_size = 257
        self.token_num = 61

    def test_forward_shape_and_tuple(self):
        """
        forward must return a tuple of one tensor, as the losses that do not read the covariance expect
        """
        model = AttentionModel(vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=32)
        model.eval()
        tokens = torch.randint(0, self.vocab_size - 1, (5, self.token_num))
        with torch.no_grad():
            output = model(tokens)

        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 1)
        self.assertEqual(tuple(output[0].shape), (5, 32))

    def test_no_covariance_encoder(self):
        """
        Only the mean encoder is built, and it is named as in Model so that the training loop finds it
        """
        model = AttentionModel(vocab_size=self.vocab_size, max_positions=self.token_num)
        self.assertTrue(hasattr(model, 'mean_encoder'))
        self.assertFalse(hasattr(model, 'cov_encoder'))

    def test_reduces_to_a_linear_map_of_the_kmer_profile(self):
        """
        With no transformer block, averaging the token embeddings gives E^T f, a linear map of the normalized k-mer
        profile f, so the attention encoder is a generalization of the model over the k-mer counts
        """
        model = AttentionModel(
            vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=8, num_layers=0, dropout=0.
        )
        model.eval()
        tokens = torch.randint(0, self.vocab_size - 1, (4, self.token_num))
        with torch.no_grad():
            got = model(tokens)[0]

            # The k-mer profile of each window, and the same linear map applied to it by hand
            profiles = torch.stack([
                torch.bincount(row, minlength=self.vocab_size).to(torch.float) / self.token_num for row in tokens
            ])
            expected = model.mean_encoder.out(profiles @ model.mean_encoder.embedding.weight)

        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_unk_tokens_are_left_out_of_the_pooling(self):
        """
        The UNK tokens take no part in the pooling, so the embedding of a window whose tail is UNK must be the one of
        the tokens before it alone. With no transformer block the pooled window is the average of the token embeddings,
        which makes the expected value a short calculation.
        """
        unk = self.vocab_size - 1
        kept = self.token_num // 2
        model = AttentionModel(
            vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=8, num_layers=0, dropout=0.
        )
        model.eval()

        tokens = torch.randint(0, unk, (1, self.token_num))
        tokens[0, kept:] = unk

        with torch.no_grad():
            got = model(tokens)[0]
            # The average over the tokens that are not UNK, and nothing else
            embeddings = model.mean_encoder.embedding(tokens[0, :kept])
            expected = model.mean_encoder.out(embeddings.mean(dim=0, keepdim=True))

        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_unk_tokens_change_what_is_read(self):
        """
        The companion of the test above: replacing real tokens by UNK must change the embedding, so that the masking is
        doing something rather than the model ignoring the tail anyway
        """
        unk = self.vocab_size - 1
        model = AttentionModel(
            vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=8, num_layers=1, dropout=0.
        )
        model.eval()

        tokens = torch.randint(0, unk, (1, self.token_num))
        masked = tokens.clone()
        masked[0, self.token_num // 2:] = unk

        with torch.no_grad():
            self.assertFalse(torch.allclose(model(tokens)[0], model(masked)[0], atol=1e-4))

    def test_a_window_of_only_unk_is_finite(self):
        """
        Every token of such a window would have no token to attend to, which softmax cannot normalize, so one token is
        kept and the embedding must at least be a number
        """
        model = AttentionModel(vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=8, dropout=0.)
        model.eval()
        tokens = torch.full((2, self.token_num), self.vocab_size - 1, dtype=torch.long)
        with torch.no_grad():
            output = model(tokens)[0]

        self.assertTrue(bool(torch.isfinite(output).all()))

    def test_the_rope_base_is_resolved_and_recorded(self):
        """
        A base of 0 means the one that spreads the bands over the window, and the model must record the number it was
        built with rather than the 0
        """
        model = AttentionModel(
            vocab_size=self.vocab_size, max_positions=self.token_num, d_model=128, num_heads=4, rope_base=0.
        )
        expected = rope_base_for_window(token_num=self.token_num, f_max=ROPE_F_MAX_CODON, head_dim=32)
        self.assertAlmostEqual(model.get_rope_base(), expected, places=6)

        given = AttentionModel(vocab_size=self.vocab_size, max_positions=self.token_num, rope_base=10000.)
        self.assertEqual(given.get_rope_base(), 10000.)

    def test_save_and_load(self):
        """
        load_model must rebuild an AttentionModel from the architecture recorded in the settings, with the same weights
        """
        model = AttentionModel(vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=16, num_layers=1)
        model.eval()
        tokens = torch.randint(0, self.vocab_size - 1, (3, self.token_num))

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pt")
            model.save(path, {'k': 4, 'window_len': self.token_num + 3})
            loaded, settings = load_model(path)

        self.assertIsInstance(loaded, AttentionModel)
        self.assertEqual(settings['architecture'], 'attention')
        self.assertEqual(settings['window_len'], self.token_num + 3)
        loaded.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(tokens)[0], loaded(tokens)[0], atol=1e-6))

    def test_a_model_without_an_architecture_is_the_perceptron(self):
        """
        The models saved before the attention encoder was added do not record the architecture, and must still load
        """
        model = Model(input_dim=16, out_dim=4)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pt")
            model.save(path, {'k': 2})
            loaded, settings = load_model(path)

        self.assertIsInstance(loaded, Model)
        self.assertNotIn('architecture', settings)


class TestLossWithoutCovariance(unittest.TestCase):

    def test_mahalanobis_accepts_a_model_without_a_covariance(self):
        """
        With include_cov=False the mahalanobis loss reads the means only, so it must accept the one element tuple
        AttentionModel returns, and give the same number as it does for a model that has a covariance encoder
        """
        torch.manual_seed(0)
        left_mean, right_mean = torch.randn(4, 8), torch.randn(4, 8)
        labels = torch.tensor([1., 1., 0., 0.])

        without = loss_func((left_mean,), (right_mean,), labels, loss_name="mahalanobis", include_cov=False)
        with_unused_cov = loss_func(
            (left_mean, torch.rand(4, 8)), (right_mean, torch.rand(4, 8)), labels,
            loss_name="mahalanobis", include_cov=False,
        )

        self.assertTrue(torch.allclose(without, with_unused_cov))


class TestEmbedSequenceWindows(unittest.TestCase):

    def setUp(self):
        self.window_len = 32
        self.tokenizer = KmerTokenizer(k=4, counting_method='uncanonical')
        self.model = AttentionModel(
            vocab_size=self.tokenizer.get_vocab_size(), max_positions=self.window_len - 4 + 1, out_dim=8,
            num_layers=1, dropout=0.,
        )
        self.model.eval()
        rng = np.random.default_rng(0)
        self.seq = "".join(rng.choice(list("ACGT"), 5 * self.window_len + 7))

    def test_the_embedding_is_the_average_over_the_windows(self):
        """
        A contig is cut into windows as in training and the embeddings of the windows are averaged
        """
        with torch.no_grad():
            got = embed_sequence_windows(
                model=self.model, tokenizer=self.tokenizer, seq=self.seq, window_len=self.window_len
            )

            # The same five windows by hand, with the leftover bases split between the two ends
            window_num = len(self.seq) // self.window_len
            start = (len(self.seq) - window_num * self.window_len) // 2
            windows = torch.from_numpy(np.stack([
                self.tokenizer.encode_tokens(self.seq[start + i * self.window_len:start + (i + 1) * self.window_len])
                for i in range(window_num)
            ])).to(torch.long)
            expected = self.model(windows)[0].mean(dim=0, keepdim=True)

        self.assertEqual(tuple(got.shape), (1, 8))
        self.assertEqual(window_num, 5)
        self.assertTrue(torch.allclose(got, expected, atol=1e-6))

    def test_a_sequence_shorter_than_a_window(self):
        """
        It is read as one window padded with UNK, which must give the embedding of its own tokens
        """
        short = self.seq[:self.window_len - 5]
        with torch.no_grad():
            got = embed_sequence_windows(
                model=self.model, tokenizer=self.tokenizer, seq=short, window_len=self.window_len
            )

        self.assertEqual(tuple(got.shape), (1, 8))
        self.assertTrue(bool(torch.isfinite(got).all()))


if __name__ == '__main__':
    unittest.main()
