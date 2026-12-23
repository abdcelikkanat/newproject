import unittest

import torch

from src.model import in_batch_pairs, loss_func


def embeddings(batch_num, dim=4, seed=0, parts=1):
    torch.manual_seed(seed)

    return tuple(torch.randn(batch_num, dim, requires_grad=True) for _ in range(parts))


class TestInBatchPairs(unittest.TestCase):

    def test_the_positive_pairs_come_first_and_are_the_rows_themselves(self):
        """
        The first B pairs must be the two fragments of each pair of the batch, unchanged and labelled 1
        """
        left, right = embeddings(5), embeddings(5, seed=1)
        pair_left, pair_right, labels = in_batch_pairs(left, right, neg_per_pos=0)

        self.assertTrue(torch.equal(pair_left[0], left[0]))
        self.assertTrue(torch.equal(pair_right[0], right[0]))
        self.assertTrue(bool((labels == 1.).all()))

    def test_the_counts_and_the_labels(self):
        """
        B positive pairs and B * neg_per_pos negative ones, the negatives labelled 0
        """
        batch_num, negatives = 8, 3
        left, right = embeddings(batch_num), embeddings(batch_num, seed=1)
        _, _, labels = in_batch_pairs(left, right, neg_per_pos=negatives)

        self.assertEqual(labels.shape[0], batch_num + batch_num * negatives)
        self.assertTrue(bool((labels[:batch_num] == 1.).all()))
        self.assertTrue(bool((labels[batch_num:] == 0.).all()))

    def test_a_negative_pair_never_matches_a_pair_with_itself(self):
        """
        A negative pair must take its two fragments from two different pairs of the batch, or it would be a positive
        pair labelled 0
        """
        batch_num, negatives = 6, 5
        # Rows that identify themselves, so that a pair can be read off the embeddings
        left = (torch.arange(batch_num, dtype=torch.float).unsqueeze(1),)
        right = (torch.arange(batch_num, dtype=torch.float).unsqueeze(1),)

        for seed in range(20):
            generator = torch.Generator().manual_seed(seed)
            pair_left, pair_right, labels = in_batch_pairs(left, right, neg_per_pos=negatives, generator=generator)
            negative = labels == 0.
            self.assertFalse(
                bool((pair_left[0][negative] == pair_right[0][negative]).any()),
                "A negative pair matched a fragment with its own partner"
            )

    def test_the_negatives_are_capped_by_the_batch(self):
        """
        Only B-1 other pairs exist in a batch, so asking for more negatives than that gives B-1 of them rather than
        repeating or failing
        """
        batch_num = 4
        left, right = embeddings(batch_num), embeddings(batch_num, seed=1)
        _, _, labels = in_batch_pairs(left, right, neg_per_pos=200)

        self.assertEqual(labels.shape[0], batch_num + batch_num * (batch_num - 1))

    def test_a_batch_of_one_is_refused(self):
        left, right = embeddings(1), embeddings(1, seed=1)
        with self.assertRaises(AssertionError):
            in_batch_pairs(left, right, neg_per_pos=1)

    def test_a_covariance_is_carried_along(self):
        """
        The models that have a covariance encoder return two tensors, and both must be gathered the same way
        """
        batch_num = 5
        left, right = embeddings(batch_num, parts=2), embeddings(batch_num, seed=1, parts=2)
        pair_left, pair_right, labels = in_batch_pairs(left, right, neg_per_pos=2)

        self.assertEqual(len(pair_left), 2)
        self.assertEqual(len(pair_right), 2)
        for part in pair_left + pair_right:
            self.assertEqual(part.shape[0], labels.shape[0])

    def test_every_fragment_receives_a_gradient_once(self):
        """
        A fragment takes part in several pairs, and the point of gathering the embeddings rather than encoding them
        again is that the gradients of its uses are summed into one node
        """
        batch_num = 6
        left, right = embeddings(batch_num), embeddings(batch_num, seed=1)
        pair_left, pair_right, labels = in_batch_pairs(left, right, neg_per_pos=3)

        loss_func(pair_left, pair_right, labels, loss_name="l2").backward()

        self.assertIsNotNone(left[0].grad)
        self.assertIsNotNone(right[0].grad)
        self.assertTrue(bool((left[0].grad.abs().sum(dim=1) > 0).all()),
                        "Every left fragment of the batch should receive a gradient")
        self.assertTrue(bool((right[0].grad.abs().sum(dim=1) > 0).all()),
                        "Every right fragment of the batch should receive a gradient")

    def test_it_matches_the_loss_on_the_same_pairs_built_by_hand(self):
        """
        Building the pairs in the batch must give exactly the loss that encoding those same pairs one by one would,
        which is what makes it an optimisation rather than a different objective
        """
        batch_num = 5
        left, right = embeddings(batch_num), embeddings(batch_num, seed=1)
        generator = torch.Generator().manual_seed(3)
        pair_left, pair_right, labels = in_batch_pairs(left, right, neg_per_pos=2, generator=generator)

        # The same rows selected by hand, as a dataset of pairs would have given them
        by_hand_left = torch.stack([pair_left[0][i] for i in range(labels.shape[0])])
        by_hand_right = torch.stack([pair_right[0][i] for i in range(labels.shape[0])])

        with torch.no_grad():
            for name in ("l2", "bern_hinge_squared", "mahalanobis"):
                self.assertAlmostEqual(
                    float(loss_func(pair_left, pair_right, labels, loss_name=name)),
                    float(loss_func((by_hand_left,), (by_hand_right,), labels, loss_name=name)),
                    places=6, msg=f"The '{name}' loss differs from the one on the pairs built by hand"
                )


if __name__ == '__main__':
    unittest.main()
