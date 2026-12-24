import unittest

import numpy as np
import torch

from src.model import (
    FourierModel, FourierEncoder, period_band_edges, embed_sequence_windows, load_model, ARCHITECTURES,
    WINDOW_ARCHITECTURES, HALF_ARCHITECTURES,
)
from src.tokenizer import KmerTokenizer


class TestPeriodBandEdges(unittest.TestCase):
    """
    The bands the power spectrum is pooled into
    """

    def test_zero_frequency_is_its_own_band(self):
        band_of_bin, counts = period_band_edges(token_num=509, band_num=16)
        self.assertEqual(band_of_bin[0], 0)
        self.assertEqual(counts[0], 1, "Band 0 must hold the zero frequency alone, it being the k-mer profile.")

    def test_every_bin_is_assigned_once(self):
        for token_num in (61, 125, 509, 1021):
            band_of_bin, counts = period_band_edges(token_num=token_num, band_num=16)
            self.assertEqual(len(band_of_bin), token_num // 2 + 1)
            self.assertEqual(counts.sum(), token_num // 2 + 1, "The bands must partition the bins.")
            self.assertTrue((band_of_bin >= 0).all() and (band_of_bin < 16).all())

    def test_the_bands_are_ordered_from_the_long_periods_to_the_short(self):
        token_num, band_num = 509, 16
        band_of_bin, counts = period_band_edges(token_num=token_num, band_num=band_num)
        periods = token_num / np.arange(1, token_num // 2 + 1)

        mean_period = [periods[band_of_bin[1:] == band].mean() for band in range(1, band_num) if counts[band] > 0]
        self.assertTrue(
            all(earlier > later for earlier, later in zip(mean_period, mean_period[1:])),
            f"The bands must run from the long periods to the short ones, not {mean_period}.",
        )

    def test_the_codon_period_is_resolved(self):
        # The point of spacing the bands geometrically in the period is that the three bases of a codon get a band of
        # their own rather than being swallowed by a band covering everything from two bases upward
        token_num, band_num = 509, 16
        band_of_bin, counts = period_band_edges(token_num=token_num, band_num=band_num)
        periods = token_num / np.arange(1, token_num // 2 + 1)

        codon_band = band_of_bin[1 + int(np.argmin(np.abs(periods - 3.)))]
        in_band = periods[band_of_bin[1:] == codon_band]
        self.assertLess(
            in_band.max() / in_band.min(), 2.,
            f"The band holding the codon period covers the periods {in_band.min():.2f} to {in_band.max():.2f} tokens, "
            f"which is too wide to call it a codon band.",
        )

    def test_the_bands_are_neighbouring_bins_and_none_is_empty(self):
        # The bands must be an ordered partition into runs of neighbouring bins: a band is read as a range of periods,
        # which it is only if the bins it holds sit together
        for token_num in (61, 63, 125, 509, 1021):
            for band_num in (4, 16, 32, 64):
                if band_num > token_num // 2 + 1:
                    continue
                band_of_bin, counts = period_band_edges(token_num=token_num, band_num=band_num)
                self.assertTrue(
                    (counts > 0).all(),
                    f"{token_num} tokens and {band_num} bands leave bands {np.flatnonzero(counts == 0)} empty.",
                )
                self.assertTrue(
                    (np.diff(band_of_bin) >= 0).all(),
                    f"{token_num} tokens and {band_num} bands do not keep the bins of a band together: "
                    f"{band_of_bin}.",
                )

    def test_more_bands_than_bins_is_refused(self):
        with self.assertRaises(AssertionError):
            period_band_edges(token_num=20, band_num=16)

    def test_at_least_two_bands(self):
        with self.assertRaises(AssertionError):
            period_band_edges(token_num=509, band_num=1)


class TestFourierModel(unittest.TestCase):
    """
    The Fourier power spectrum encoder
    """

    def setUp(self):
        self.token_num = 61
        self.band_num = 8
        self.d_model = 6
        self.vocab_size = 4 ** 1 + 1
        self.model = FourierModel(
            vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=5, seed=0, num_layers=0,
            d_model=self.d_model, band_num=self.band_num,
        )
        self.encoder = self.model.mean_encoder
        self.unk = self.vocab_size - 1

    def random_tokens(self, batch_num=3, seed=0):
        generator = torch.Generator().manual_seed(seed)
        return torch.randint(0, self.vocab_size - 1, (batch_num, self.token_num), generator=generator)

    def test_the_band_power_is_the_pooled_periodogram(self):
        # The identity the model rests on: the pooled power is the squared magnitude of the discrete Fourier transform
        # of the embedded sequence, averaged over the bins of each band
        tokens = self.random_tokens()
        with torch.no_grad():
            power = self.encoder.band_power(tokens).reshape(len(tokens), self.band_num, self.d_model)

            x = self.encoder.embedding(tokens)
            spectrum = torch.fft.rfft(x.to(torch.double), dim=1)
            expected_bins = (spectrum.abs() ** 2) / self.token_num

            band_of_bin, counts = period_band_edges(token_num=self.token_num, band_num=self.band_num)
            for band in range(self.band_num):
                if counts[band] == 0:
                    continue
                bins = torch.from_numpy(np.flatnonzero(band_of_bin == band))
                expected = expected_bins[:, bins, :].mean(dim=1)
                error = (power[:, band, :].to(torch.double) - expected).abs().max().item()
                self.assertLess(
                    error / max(expected.abs().max().item(), 1e-12), 1e-5,
                    f"Band {band} does not match the periodogram pooled by hand (error {error:.3g}).",
                )

    def test_band_zero_is_the_squared_kmer_profile(self):
        # At a frequency of zero the coefficient is the sum of the token embeddings, so band 0 is the squared linear
        # map of the k-mer frequency vector that the multilayer perceptron reads, times the number of tokens. This is
        # what keeps the model an extension of the k-mer profile model rather than a different feature.
        tokens = self.random_tokens()
        with torch.no_grad():
            power = self.encoder.band_power(tokens).reshape(len(tokens), self.band_num, self.d_model)

            # The k-mer frequency vector of each window, and the linear map the embedding matrix gives it
            counts = torch.zeros(len(tokens), self.vocab_size - 1, dtype=torch.double)
            for row, window in enumerate(tokens):
                counts[row] = torch.bincount(window, minlength=self.vocab_size)[:-1].to(torch.double)
            frequencies = counts / counts.sum(dim=1, keepdim=True)
            profile_map = frequencies @ self.encoder.embedding.weight[:-1].to(torch.double)

            expected = self.token_num * profile_map ** 2
            error = (power[:, 0, :].to(torch.double) - expected).abs().max().item()
            self.assertLess(
                error / expected.abs().max().item(), 1e-5,
                f"Band 0 must be the squared linear map of the k-mer profile, scaled by the number of tokens "
                f"(error {error:.3g}).",
            )

    def test_the_power_does_not_change_when_the_window_is_shifted(self):
        # The invariance the power spectrum is taken for: a contig begins wherever the assembler cut it
        tokens = self.random_tokens(batch_num=1)
        with torch.no_grad():
            power = self.encoder.band_power(tokens)
            for shift in (1, 7, 30):
                shifted = self.encoder.band_power(torch.roll(tokens, shifts=shift, dims=1))
                self.assertLess(
                    (power - shifted).abs().max().item(), 1e-5,
                    f"A circular shift of {shift} moved the band power.",
                )

    def test_the_power_does_not_change_when_the_window_is_reversed(self):
        # The cost of discarding the phase, and the sharpest limitation of the model: the power spectrum is the
        # transform of the autocorrelation, which is the same for a sequence and its reverse, so the two are given one
        # embedding. Any statistic of three tokens or more, the 3-mer profile among them, is therefore unreachable.
        tokens = self.random_tokens(batch_num=1)
        with torch.no_grad():
            power = self.encoder.band_power(tokens)
            reversed_power = self.encoder.band_power(torch.flip(tokens, dims=[1]))

            self.assertGreater(power.abs().max().item(), 1e-3, "The power is near zero, so the check is vacuous.")
            self.assertLess(
                (power - reversed_power).abs().max().item(), 1e-5,
                "Reversing the window must leave the power spectrum alone.",
            )

    def codon_band_separation(self, token_num, band_num):
        """
        How much more power a sequence repeating every three tokens puts in the band holding that period than the same
        tokens in a random order
        """
        model = FourierModel(
            vocab_size=self.vocab_size, max_positions=token_num, out_dim=5, seed=0, num_layers=0,
            d_model=self.d_model, band_num=band_num,
        )
        periodic = torch.tensor([[(position % 3) for position in range(token_num)]])
        generator = torch.Generator().manual_seed(1)
        shuffled = periodic[:, torch.randperm(token_num, generator=generator)]

        band_of_bin, _ = period_band_edges(token_num=token_num, band_num=band_num)
        periods = token_num / np.arange(1, token_num // 2 + 1)
        codon_band = band_of_bin[1 + int(np.argmin(np.abs(periods - 3.)))]
        in_band = periods[band_of_bin[1:] == codon_band]

        with torch.no_grad():
            strong = model.mean_encoder.band_power(periodic).reshape(1, band_num, self.d_model)[0, codon_band].sum()
            weak = model.mean_encoder.band_power(shuffled).reshape(1, band_num, self.d_model)[0, codon_band].sum()

        return strong.item() / weak.item(), (in_band.min(), in_band.max())

    def test_a_periodic_sequence_lands_in_the_band_of_its_period(self):
        # The window is a multiple of the period, so that the line falls on a bin rather than leaking into its
        # neighbours, and the bands are narrow enough to hold the period apart from the rest
        ratio, covered = self.codon_band_separation(token_num=63, band_num=16)
        self.assertGreater(
            ratio, 4.,
            f"The band of period 3 covers {covered[0]:.2f}-{covered[1]:.2f} tokens and holds only {ratio:.2f} times "
            f"the power of the same tokens shuffled, which is not the separation the band is for.",
        )

    def test_too_few_bands_average_the_period_away(self):
        # Why the default is 32 bands and not 8: a band is an average over its bins, so a band wide enough to cover
        # the period of three bases together with its neighbours washes the period out. This is the cost of pooling,
        # and it grows with the window, there being more bins per band.
        wide, wide_cover = self.codon_band_separation(token_num=63, band_num=4)
        narrow, narrow_cover = self.codon_band_separation(token_num=63, band_num=16)

        self.assertLess(
            wide, narrow / 2.,
            f"Four bands cover {wide_cover[0]:.2f}-{wide_cover[1]:.2f} tokens around the period and separate it "
            f"{wide:.2f} times, sixteen bands {narrow_cover[0]:.2f}-{narrow_cover[1]:.2f} and {narrow:.2f} times: the "
            f"wider band should be the weaker one.",
        )

    def test_the_unknown_tokens_carry_nothing_but_keep_their_positions(self):
        # A k-mer holding a non-standard nucleotide is given the zero vector, so it adds nothing to the transform while
        # the tokens after it stay where they are
        tokens = self.random_tokens(batch_num=1)
        with_unk = tokens.clone()
        with_unk[0, 5] = self.unk

        with torch.no_grad():
            power = self.encoder.band_power(with_unk)

            # The same window with the embedding of that token zeroed by hand, normalised by the tokens really there
            x = self.encoder.embedding(with_unk)
            x[0, 5] = 0.
            spectrum = torch.fft.rfft(x, dim=1)
            expected_bins = (spectrum.real ** 2 + spectrum.imag ** 2) / (self.token_num - 1)
            expected = torch.matmul(self.encoder.pooling, expected_bins).reshape(1, -1)

        self.assertLess((power - expected).abs().max().item(), 1e-5)

    def test_a_window_of_nothing_but_padding_is_finite(self):
        tokens = torch.full((2, self.token_num), self.unk, dtype=torch.long)
        with torch.no_grad():
            power = self.encoder.band_power(tokens)
            embeddings = self.model.forward(tokens)[0]
        self.assertTrue(torch.isfinite(power).all() and torch.isfinite(embeddings).all())
        self.assertLess(power.abs().max().item(), 1e-12, "A window of nothing but padding carries no power.")

    def test_forward_returns_a_tuple_of_one_tensor(self):
        tokens = self.random_tokens()
        with torch.no_grad():
            output = self.model.forward(tokens)
        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 1, "Only the mean encoder is built, so --strategy mean_only is needed.")
        self.assertEqual(output[0].shape, (3, 5))

    def test_there_is_no_covariance_encoder(self):
        self.assertFalse(hasattr(self.model, 'cov_encoder'))

    def test_the_windows_of_a_fragment_are_read_together(self):
        tokens = self.random_tokens(batch_num=6).reshape(2, 3, self.token_num)
        with torch.no_grad():
            fragments = self.model.forward(tokens)[0]
            windows = self.model.forward(tokens.reshape(6, self.token_num))[0].reshape(2, 3, -1).mean(dim=1)

        self.assertEqual(fragments.shape, (2, 5))
        self.assertLess(
            (fragments - windows).abs().max().item(), 1e-5,
            "With an affine head the fragment embedding must equal the average of the window embeddings.",
        )

    def test_a_head_with_hidden_layers_does_not_commute_with_the_average(self):
        model = FourierModel(
            vocab_size=self.vocab_size, max_positions=self.token_num, out_dim=5, seed=0, num_layers=1,
            d_model=self.d_model, hidden_dim=7, band_num=self.band_num,
        )
        model.eval()
        tokens = self.random_tokens(batch_num=6).reshape(2, 3, self.token_num)
        with torch.no_grad():
            fragments = model.forward(tokens)[0]
            windows = model.forward(tokens.reshape(6, self.token_num))[0].reshape(2, 3, -1).mean(dim=1)

        self.assertGreater(
            (fragments - windows).abs().max().item(), 1e-4,
            "A hidden layer must break the commuting, which is why the windows are passed together.",
        )

    def test_the_padded_slots_of_a_fragment_do_not_move_its_embedding(self):
        tokens = self.random_tokens(batch_num=2, seed=3)
        padding = torch.full((1, self.token_num), self.unk, dtype=torch.long)

        with torch.no_grad():
            two = self.model.forward(tokens.unsqueeze(0))[0]
            padded = self.model.forward(torch.cat([tokens, padding, padding]).unsqueeze(0))[0]

        self.assertLess(
            (two - padded).abs().max().item(), 1e-5,
            "The slots a half does not fill must be left out of the average over the windows.",
        )

    def test_the_embedding_receives_a_gradient(self):
        tokens = self.random_tokens()
        self.model.forward(tokens)[0].sum().backward()
        self.assertIsNotNone(self.encoder.embedding.weight.grad)
        self.assertGreater(self.encoder.embedding.weight.grad.abs().sum().item(), 0.)

    def test_save_and_load(self):
        import tempfile, os
        tokens = self.random_tokens()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'fourier.model')
            self.model.save(path, training_settings={'k': 1, 'kmer_counting_method': 'uncanonical'})
            loaded, settings = load_model(path)

        self.assertEqual(settings['architecture'], 'fourier')
        self.assertEqual(settings['k'], 1)
        self.assertEqual(loaded.get_band_num(), self.band_num)
        with torch.no_grad():
            self.assertLess(
                (self.model.forward(tokens)[0] - loaded.forward(tokens)[0]).abs().max().item(), 1e-6,
                "The loaded model, the pooling matrix among it, must give the same embeddings.",
            )

    def test_the_architecture_is_registered(self):
        self.assertIs(ARCHITECTURES['fourier'], FourierModel)
        self.assertIn('fourier', WINDOW_ARCHITECTURES, "The contigs must be cut into windows for this encoder.")
        self.assertIn('fourier', HALF_ARCHITECTURES, "It pools over the windows, so it can read the halves of a contig.")


class TestFourierOnSequences(unittest.TestCase):
    """
    The encoder over real sequences, through the tokenizer and the window reading of the binning
    """

    def setUp(self):
        self.k = 4
        self.window_len = 64
        self.tokenizer = KmerTokenizer(k=self.k, counting_method='uncanonical')
        self.token_num = self.window_len - self.k + 1
        self.model = FourierModel(
            vocab_size=4 ** self.k + 1, max_positions=self.token_num, out_dim=5, seed=0, num_layers=0, d_model=4,
            band_num=6,
        )
        generator = np.random.default_rng(0)
        self.seq = ''.join(generator.choice(list('ACGT'), size=self.window_len * 3 + 17))

    def test_embedding_a_sequence_averages_its_windows(self):
        with torch.no_grad():
            embedding = embed_sequence_windows(self.model, self.tokenizer, self.seq, self.window_len)

            window_num = len(self.seq) // self.window_len
            start = (len(self.seq) - window_num * self.window_len) // 2
            windows = torch.from_numpy(np.stack([
                self.tokenizer.encode_tokens(self.seq[start + i * self.window_len:start + (i + 1) * self.window_len])
                for i in range(window_num)
            ])).to(torch.long)
            together = self.model.forward(windows.unsqueeze(0))[0]

        self.assertEqual(embedding.shape, (1, 5))
        self.assertLess(
            (embedding - together).abs().max().item(), 1e-5,
            "Averaging the window embeddings must equal reading the windows together, the head being affine.",
        )

    def test_a_sequence_shorter_than_one_window_is_padded(self):
        with torch.no_grad():
            embedding = embed_sequence_windows(self.model, self.tokenizer, self.seq[:30], self.window_len)
        self.assertEqual(embedding.shape, (1, 5))
        self.assertTrue(torch.isfinite(embedding).all())

    def test_the_four_mer_profile_is_recoverable_but_the_five_mer_order_is_not(self):
        # With 4-mer tokens band 0 is the 4-mer profile, so the model keeps the feature the binning runs on; the
        # reversal invariance is what it gives up. Both are checked on one real window.
        window = self.seq[:self.window_len]
        tokens = torch.from_numpy(self.tokenizer.encode_tokens(window)[None, :]).to(torch.long)
        with torch.no_grad():
            power = self.model.mean_encoder.band_power(tokens).reshape(1, 6, 4)
            reversed_tokens = torch.flip(tokens, dims=[1])
            reversed_power = self.model.mean_encoder.band_power(reversed_tokens).reshape(1, 6, 4)

            counts = torch.bincount(tokens[0], minlength=4 ** self.k + 1)[:-1].to(torch.float)
            profile = counts / counts.sum()
            expected = self.token_num * (profile @ self.model.mean_encoder.embedding.weight[:-1]) ** 2

        self.assertLess(
            (power[0, 0] - expected).abs().max().item(), 1e-4,
            "Band 0 must be the 4-mer profile of the window.",
        )
        # Reversing the tokens keeps the profile, so band 0 is unchanged, and keeps the autocorrelation, so every band
        # is unchanged: the order of the tokens beyond their pairs is not in the representation
        self.assertLess(
            (power - reversed_power).abs().max().item(), 1e-4,
            "The whole spectrum must be unchanged by reversing the window.",
        )
        self.assertFalse(
            torch.equal(tokens, reversed_tokens),
            "The window must not read the same backwards, or the check is vacuous.",
        )


if __name__ == '__main__':
    unittest.main()
