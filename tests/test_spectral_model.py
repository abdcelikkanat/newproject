import math
import os
import tempfile
import unittest

import numpy as np
import torch

from src.model import (
    SpectralModel, embed_sequence_windows, load_model, rope_base_for_window, ROPE_F_MAX_CODON,
)
from src.tokenizer import KmerTokenizer


def build(vocab_size=257, token_num=64, out_dim=8, d_model=16, num_layers=0, **kwargs):
    """
    A small SpectralModel, in evaluation mode so that the dropout of a head with hidden layers does not move the
    results
    """
    model = SpectralModel(
        vocab_size=vocab_size, max_positions=token_num, out_dim=out_dim, seed=0, num_layers=num_layers,
        d_model=d_model, **kwargs
    )
    model.eval()

    return model


class TestSpectralPooling(unittest.TestCase):
    """
    What the pooling computes: the Fourier transform of the token embeddings at the band frequencies
    """

    def test_the_pooling_is_the_fourier_transform_of_the_embeddings(self):
        """
        Averaging the rotated token embeddings must be the discrete Fourier transform of the embedding sequence at
        the frequency of each band, which is the identity the whole construction rests on
        """
        d_model, token_num, half = 16, 64, 8
        model = build(token_num=token_num, d_model=d_model)
        encoder = model.mean_encoder

        torch.manual_seed(0)
        tokens = torch.randint(0, 256, (1, token_num))
        magnitudes = encoder.band_magnitudes(tokens)[0]

        # The same transform computed directly: band r pairs coordinate r with coordinate r + d_model / 2
        embedded = encoder.embedding(tokens)[0]
        frequencies = model.get_rope_f_max() * model.get_rope_base() ** (
            -torch.arange(0, d_model, 2, dtype=torch.float) / d_model
        )
        positions = torch.arange(token_num, dtype=torch.float)
        for band in range(half):
            coefficient = (
                torch.exp(1j * positions * frequencies[band]) * (embedded[:, band] + 1j * embedded[:, band + half])
            ).mean()
            self.assertAlmostEqual(
                float(abs(coefficient)), float(magnitudes[band]), places=5,
                msg=f"Band {band} is not the Fourier coefficient of the embeddings at its frequency"
            )

    def test_a_band_detects_its_own_period(self):
        """
        The band at the codon frequency must answer far more strongly to a token sequence of period three than to one
        of the same density without a period, which is the signal the default f_max is placed on
        """
        token_num = 96
        model = build(token_num=token_num, d_model=16, rope_f_max=ROPE_F_MAX_CODON)

        periodic = torch.zeros(1, token_num, dtype=torch.long)
        periodic[0, ::3] = 1
        torch.manual_seed(0)
        aperiodic = torch.zeros(1, token_num, dtype=torch.long)
        aperiodic[0, torch.randperm(token_num)[:token_num // 3]] = 1

        encoder = model.mean_encoder
        with torch.no_grad():
            of_periodic = float(encoder.band_magnitudes(periodic)[0, 0])
            of_aperiodic = float(encoder.band_magnitudes(aperiodic)[0, 0])

        self.assertGreater(
            of_periodic, 5. * of_aperiodic,
            f"The codon band answers {of_periodic} to a period of three and {of_aperiodic} to no period"
        )

    def test_the_magnitudes_do_not_move_with_the_window_start(self):
        """
        A contig begins wherever the assembler cut it, so the representation must not turn with the offset: the
        magnitudes of a periodic sequence read from two starts a period apart must be equal, while the rotated
        average itself must not be, since its phase turns
        """
        # Whole periods of three tokens, so that the codon band sits exactly on the period of the sequence: that is
        # the band carrying a signal here, and the one whose magnitude a shift must leave alone. The other bands hold
        # almost nothing on such a sequence, so comparing them would pass whatever the pooling did.
        token_num = 63
        model = build(token_num=token_num, d_model=16, rope_f_max=ROPE_F_MAX_CODON)
        encoder = model.mean_encoder

        torch.manual_seed(0)
        repeated = torch.randint(0, 256, (3,)).repeat(30)[None, :]
        first, shifted = repeated[:, :token_num], repeated[:, 1:1 + token_num]

        with torch.no_grad():
            of_first = float(encoder.band_magnitudes(first)[0, 0])
            of_shifted = float(encoder.band_magnitudes(shifted)[0, 0])

            self.assertGreater(
                of_first, 0.05, "The codon band holds no signal here, so the comparison below would be vacuous"
            )
            self.assertAlmostEqual(
                of_first, of_shifted, places=5,
                msg="The codon band magnitude moved when the window start was shifted"
            )

            # The rotated average itself turns with the offset, which is why the magnitudes are taken
            def rotated_average(tokens):
                embedded = encoder.embedding(tokens)
                return encoder.rope(embedded.unsqueeze(1)).squeeze(1).mean(dim=1)

            self.assertFalse(
                torch.allclose(rotated_average(first), rotated_average(shifted), atol=1e-5),
                "The rotated average did not turn with the window start, so taking the magnitudes would be pointless"
            )

    def test_without_rotations_it_is_a_linear_map_of_the_kmer_profile(self):
        """
        At a frequency of zero the rotations are the identity, so the average of the token embeddings is E^T f, a
        linear map of the normalized k-mer profile. This is the reduction to the model the spectral encoder extends:
        whatever the bands add is what the order of the k-mers carries over their counts.
        """
        token_num, d_model = 64, 16
        # The smallest frequency the rotations accept, which turns by less than 10^-9 radians over the window
        model = build(token_num=token_num, d_model=d_model, rope_f_max=1e-12, rope_base=1.)
        encoder = model.mean_encoder

        torch.manual_seed(0)
        tokens = torch.randint(0, 256, (1, token_num))
        pooled = encoder.rope(encoder.embedding(tokens).unsqueeze(1)).squeeze(1).mean(dim=1)

        # E^T f, the k-mer profile read through the embedding table
        profile = torch.bincount(tokens[0], minlength=257).to(torch.float) / token_num
        self.assertTrue(
            torch.allclose(pooled[0], profile @ encoder.embedding.weight, atol=1e-5),
            "Without rotations the pooled window is not the linear map of the k-mer profile"
        )


class TestSpectralModel(unittest.TestCase):
    """
    The model around the pooling: its shape, its head, the UNK tokens and saving
    """

    def test_forward_shape_and_tuple(self):
        """
        Only the mean encoder is built, so forward returns a tuple of one tensor as the training loop expects
        """
        model = build(out_dim=8)
        output = model.forward(torch.randint(0, 256, (5, 64)))

        self.assertIsInstance(output, tuple)
        self.assertEqual(len(output), 1)
        self.assertEqual(tuple(output[0].shape), (5, 8))

    def test_no_covariance_encoder(self):
        self.assertTrue(hasattr(model := build(), 'mean_encoder'))
        self.assertFalse(hasattr(model, 'cov_encoder'))

    def test_the_windows_of_a_fragment_are_averaged(self):
        """
        Given the windows of a fragment (B x J x L) the encoder must average their band magnitudes, and with an
        affine head that is the same as averaging the embeddings of the windows one by one
        """
        model = build(out_dim=8, num_layers=0)

        torch.manual_seed(0)
        windows = torch.randint(0, 256, (2, 3, 64))
        of_fragments = model.forward(windows)[0]
        of_windows = model.forward(windows.reshape(6, 64))[0].reshape(2, 3, -1).mean(dim=1)

        self.assertEqual(tuple(of_fragments.shape), (2, 8))
        self.assertTrue(
            torch.allclose(of_fragments, of_windows, atol=1e-5),
            "An affine head must commute with the average over the windows of a fragment"
        )

    def test_a_head_with_hidden_layers_does_not_commute(self):
        """
        The commuting above is a property of the affine head, and the test records that a hidden layer removes it, so
        that the windows then have to be passed together
        """
        model = build(out_dim=8, num_layers=1)

        torch.manual_seed(0)
        windows = torch.randint(0, 256, (2, 3, 64))
        of_fragments = model.forward(windows)[0]
        of_windows = model.forward(windows.reshape(6, 64))[0].reshape(2, 3, -1).mean(dim=1)

        self.assertFalse(
            torch.allclose(of_fragments, of_windows, atol=1e-5),
            "A head with a hidden layer should not commute with the average over the windows"
        )

    def test_unk_tokens_are_left_out_but_keep_their_positions(self):
        """
        A k-mer holding a non-standard nucleotide is left out of the average, while the tokens after it keep their own
        positions: dropping it from the sequence instead would shift every offset after it and move the bands
        """
        model = build(token_num=8, d_model=16)
        encoder, unk = model.mean_encoder, model.get_unk_token_id()

        tokens = torch.tensor([[3, 7, 11, 13, 17, 19, 23, 29]])
        with_unk = tokens.clone()
        with_unk[0, 4] = unk

        # The same sequence with the token at position 4 removed rather than marked, which shifts the rest
        shifted = torch.cat((tokens[:, :4], tokens[:, 5:], tokens[:, :1]), dim=1)

        left_out = encoder.band_magnitudes(with_unk)
        self.assertFalse(
            torch.allclose(left_out, encoder.band_magnitudes(tokens), atol=1e-6),
            "Marking a token as UNK should change the pooled window, since it no longer contributes"
        )
        self.assertFalse(
            torch.allclose(left_out, encoder.band_magnitudes(shifted), atol=1e-6),
            "Leaving a token out must not be the same as removing it from the sequence, which shifts the offsets"
        )

    def test_a_window_of_only_unk_is_finite(self):
        """
        A window whose k-mers all hold a non-standard nucleotide must not divide by zero
        """
        model = build(token_num=8)
        tokens = torch.full((1, 8), model.get_unk_token_id(), dtype=torch.long)

        self.assertTrue(bool(torch.isfinite(model.forward(tokens)[0]).all()))

    def test_the_rope_base_is_resolved_and_recorded(self):
        """
        A base of zero means the one that spreads the bands over the window, computed over the whole token embedding
        since the rotations are not split between heads here
        """
        token_num, d_model = 64, 16
        model = build(token_num=token_num, d_model=d_model, rope_base=0.)

        self.assertAlmostEqual(
            model.get_rope_base(),
            rope_base_for_window(token_num=token_num, f_max=ROPE_F_MAX_CODON, head_dim=d_model),
            places=6,
        )

    def test_save_and_load(self):
        """
        A saved model must come back as a SpectralModel with the same weights, the architecture being read from the
        settings
        """
        model = build(out_dim=8, num_layers=1)
        torch.manual_seed(0)
        tokens = torch.randint(0, 256, (4, 64))
        expected = model.forward(tokens)[0]

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "spectral.model")
            model.save(path, training_settings={'k': 4, 'window_len': 67})
            loaded, settings = load_model(path)

        loaded.eval()
        self.assertIsInstance(loaded, SpectralModel)
        self.assertEqual(settings['architecture'], 'spectral')
        self.assertEqual(settings['window_len'], 67)
        self.assertTrue(torch.allclose(loaded.forward(tokens)[0], expected, atol=1e-6))


class TestEmbedSequenceWindows(unittest.TestCase):
    """
    Embedding a whole contig, which the binning needs
    """

    def test_the_embedding_is_the_average_over_the_windows(self):
        """
        With an affine head, cutting a sequence into windows and averaging their embeddings is exactly the fragment
        embedding of the notes, so training and binning apply the same function
        """
        k, window_len = 4, 16
        tokenizer = KmerTokenizer(k=k, counting_method='uncanonical')
        model = build(vocab_size=tokenizer.get_vocab_size(), token_num=window_len - k + 1, out_dim=8, num_layers=0)

        np.random.seed(0)
        sequence = "".join(np.random.choice(list("ACGT"), size=window_len * 3))
        embedding = embed_sequence_windows(model=model, tokenizer=tokenizer, seq=sequence, window_len=window_len)

        windows = torch.from_numpy(np.stack([
            tokenizer.encode_tokens(sequence[i * window_len:(i + 1) * window_len]) for i in range(3)
        ])).to(torch.long)

        self.assertEqual(tuple(embedding.shape), (1, 8))
        self.assertTrue(torch.allclose(embedding, model.forward(windows)[0].mean(dim=0, keepdim=True), atol=1e-6))
        # And the same as passing the windows of the fragment together, which is what the head commuting means
        self.assertTrue(torch.allclose(embedding, model.forward(windows.unsqueeze(0))[0], atol=1e-5))


if __name__ == '__main__':
    unittest.main()
