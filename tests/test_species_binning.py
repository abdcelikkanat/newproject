import os
import tempfile
import unittest

import numpy as np

from evaluation import species_binning


class TestReadLabelledSequences(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.temp_dir.name, "data.tsv")
        # Two sequences of 'a', one of 'b' and one short sequence of 'a'
        with open(self.path, "w") as f:
            f.write("sequence\tlabel\n")
            f.write("AAAACCCC\ta\n")
            f.write("AAAAGGGG\ta\n")
            f.write("TTTTTTTT\tb\n")
            f.write("ACGT\ta\n")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_read(self):
        sequences, labels = species_binning.read_labelled_sequences(self.path, shorten=0)

        self.assertEqual(sequences, ["AAAACCCC", "AAAAGGGG", "TTTTTTTT", "ACGT"])
        self.assertEqual(labels, ["a", "a", "b", "a"])

    def test_shorten(self):
        sequences, _ = species_binning.read_labelled_sequences(self.path, shorten=4)

        self.assertEqual(sequences, ["AAAA", "AAAA", "TTTT", "ACGT"])

    def test_min_len(self):
        sequences, labels = species_binning.read_labelled_sequences(self.path, shorten=0, min_len=8)

        self.assertEqual(sequences, ["AAAACCCC", "AAAAGGGG", "TTTTTTTT"])
        self.assertEqual(labels, ["a", "a", "b"])

    def test_min_abundance(self):
        # Only the label 'a' has at least 3 sequences
        sequences, labels = species_binning.read_labelled_sequences(self.path, shorten=0, min_abundance=3)

        self.assertEqual(labels, ["a", "a", "a"])
        self.assertEqual(sequences, ["AAAACCCC", "AAAAGGGG", "ACGT"])

    def test_min_len_is_applied_before_min_abundance(self):
        # The short sequence of 'a' is dropped first, so 'a' has 2 sequences left and is dropped as well
        sequences, labels = species_binning.read_labelled_sequences(self.path, shorten=0, min_len=8, min_abundance=3)

        self.assertEqual(sequences, [])
        self.assertEqual(labels, [])


class TestLabelsToInt(unittest.TestCase):

    def test_labels_to_int(self):
        labels = ["x", "y", "x", "z"]
        int_labels = species_binning.labels_to_int(labels)

        # The numbers themselves depend on the iteration order of a set, only the grouping is defined
        self.assertEqual(len(np.unique(int_labels)), 3)
        self.assertEqual(int_labels[0], int_labels[2])
        self.assertNotEqual(int_labels[0], int_labels[1])
        self.assertNotEqual(int_labels[1], int_labels[3])


class TestComputeSimilarityMatrix(unittest.TestCase):

    def test_mahalanobis(self):
        # exp(-0.5 * sum((m1 - m2)^2 * 0.5 / (c1 + c2))) = exp(-0.5 * 4 * 0.5 / 2) = exp(-0.5)
        features1 = (np.array([[0.]]), np.array([[1.]]))
        features2 = (np.array([[2.]]), np.array([[1.]]))

        similarity = species_binning.compute_similarity_matrix(features1, features2, metric="mahalanobis")

        self.assertAlmostEqual(similarity[0, 0], np.exp(-0.5))

    def test_l2_uses_only_the_means(self):
        # exp(-||m1 - m2||) = exp(-2), whatever the covariances are
        features1 = (np.array([[0.]]), np.array([[7.]]))
        features2 = (np.array([[2.]]), np.array([[0.5]]))

        similarity = species_binning.compute_similarity_matrix(features1, features2, metric="l2")

        self.assertAlmostEqual(similarity[0, 0], np.exp(-2.))

    def test_chunking_does_not_change_the_result(self):
        rng = np.random.default_rng(0)
        features = (rng.normal(size=(7, 3)), np.exp(rng.normal(size=(7, 3))))

        whole = species_binning.compute_similarity_matrix(features, metric="mahalanobis", chunk_size=0)
        chunked = species_binning.compute_similarity_matrix(features, metric="mahalanobis", chunk_size=2)

        np.testing.assert_allclose(whole, chunked)

    def test_unknown_metric(self):
        features = (np.zeros((1, 1)), np.ones((1, 1)))

        with self.assertRaises(ValueError):
            species_binning.compute_similarity_matrix(features, metric="cosine")


class TestKmedoid(unittest.TestCase):

    def test_separated_groups_are_found(self):
        # Three groups of 10 points, far apart from each other
        means = np.vstack([np.full((10, 2), center) for center in (-20., 0., 20.)])
        means = means + np.random.default_rng(0).normal(0, 0.01, means.shape)
        features = (means, np.ones_like(means))

        assignments = species_binning.kmedoid(features, min_similarity=0.5, min_bin_size=5, metric="mahalanobis")

        self.assertEqual(len(np.unique(assignments)), 3)
        # Every point of a group is in the same cluster, and no point is left unassigned
        self.assertTrue(np.all(assignments != -1))
        for start in (0, 10, 20):
            self.assertEqual(len(np.unique(assignments[start:start + 10])), 1)

    def test_clusters_smaller_than_min_bin_size_are_dropped(self):
        means = np.vstack([np.full((10, 2), -20.), np.full((2, 2), 20.)])
        features = (means, np.ones_like(means))

        assignments = species_binning.kmedoid(features, min_similarity=0.5, min_bin_size=5, metric="mahalanobis")

        # The group of 2 points is too small, so those points stay unassigned
        self.assertEqual(np.sum(assignments == -1), 2)
        self.assertEqual(len(np.unique(assignments[:10])), 1)


class TestAlignLabels(unittest.TestCase):

    def test_clusters_are_matched_with_the_species(self):
        true_labels = np.array([0, 0, 1, 1, 2, 2])
        predicted_labels = np.array([2, 2, 0, 0, 1, 1])

        alignment = species_binning.align_labels_via_hungarian_algorithm(true_labels, predicted_labels)

        self.assertEqual(alignment, {2: 0, 0: 1, 1: 2})


class TestSelectByVariance(unittest.TestCase):

    def test_the_most_uncertain_sequences_are_left_out(self):
        # The largest covariance of each sequence decides, so the order here is 1, 0, 2
        covs = np.array([[0.5, 2.], [0.1, 0.2], [3., 0.4]])

        selected = species_binning.select_by_variance(covs, filter_ratio=1 / 3)

        np.testing.assert_array_equal(np.sort(selected), [0, 1])

    def test_nothing_is_left_out_with_ratio_zero(self):
        covs = np.array([[0.5, 2.], [0.1, 0.2], [3., 0.4]])

        selected = species_binning.select_by_variance(covs, filter_ratio=0.)

        np.testing.assert_array_equal(np.sort(selected), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
