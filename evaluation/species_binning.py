"""
Species-level binning of the DNABERT-S benchmark data (reference, plant and marine), used to evaluate UncertainGen.

This follows UncertainGen's evaluation (evaluation/binning.py and evaluation/utils.py of
https://github.com/abdcelikkanat/uncertaingen), which in turn adapts DNABERT-S's evaluate/eval_binning.py
(https://github.com/MAGICS-LAB/DNABERT_S); keep the numbers it computes the same when changing it. Only our own model
is supported here: the genome foundation model baselines (DNABERT-2, DNABERT-S, HyenaDNA) are not part of this
repository, so neither is the 'transformers' dependency they need.

The data directory holds one folder per species, each with clustering_<id>.tsv and binning_<id>.tsv files of
(sequence, label) rows. clustering_0.tsv is used to pick the similarity threshold of the clustering, and the species
of binning_<sample_id>.tsv are the ones counted in the results.
"""
import collections
import csv
import os
import time
from datetime import datetime

import numpy as np
import sklearn.metrics
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import distance as scipy_distance


# The sequences are cut to this length before they are embedded
MAX_SEQ_LEN = 20000
# Sequences shorter than this, and species with fewer than MIN_ABUNDANCE sequences, are left out of the binning set
MIN_SEQ_LEN = 2500
MIN_ABUNDANCE = 10
# The smallest number of sequences of a bin: the smaller ones are dropped (unbinned)
MIN_BIN_SIZE = 10
# Maximum number of clusters the k-medoid algorithm builds
MAX_ITER = 1000
# The threshold of the clustering is this percentile of the similarities between the sequences and their class center
THRESHOLD_PERCENTILE = 70
# The counts are reported for the clusters whose score is above each of these values
SCORE_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def read_labelled_sequences(data_path: str, shorten: int = MAX_SEQ_LEN, min_len: int = 0, min_abundance: int = 0):
    """
    Read a tab separated file of (sequence, label) rows, with a header line
    Arguments:
        data_path: Path of the file
        shorten: Keep only the first 'shorten' bases of each sequence (0: keep all of it)
        min_len: Drop the sequences shorter than this (0: keep all of them)
        min_abundance: Drop the sequences whose label has fewer than this many sequences (0: keep all of them)
    Returns:
        The sequences and their labels
    """
    with open(data_path, "r") as f:
        rows = list(csv.reader(f, delimiter="\t"))[1:]

    sequences, labels = [row[0] for row in rows], [row[1] for row in rows]

    if shorten:
        sequences = [seq[:shorten] for seq in sequences]

    if min_len:
        kept = [i for i, seq in enumerate(sequences) if len(seq) >= min_len]
        sequences, labels = [sequences[i] for i in kept], [labels[i] for i in kept]

    if min_abundance:
        label_counts = collections.Counter(labels)
        kept = [i for i, label in enumerate(labels) if label_counts[label] >= min_abundance]
        sequences, labels = [sequences[i] for i in kept], [labels[i] for i in kept]

    print(f"\t- After filtering, there are {len(sequences)} sequences from {len(set(labels))} classes.")

    return sequences, labels


def labels_to_int(labels: list):
    """
    Number the labels, so that they can be used as the row and column indices of a confusion matrix
    """
    label2id = {label: i for i, label in enumerate(set(labels))}

    return np.array([label2id[label] for label in labels])


def embed_sequences(model, tokenizer, sequences: list, kmer_pseudocount: float = 0.):
    """
    Embed the sequences with the model, as UncertainGen's Model.seq2emb does
    Returns:
        The mean embeddings and the covariances, each an array of shape (number of sequences) x (output dimension)
    """
    kmer_features = np.asarray([tokenizer.encode(seq, pseudocount=kmer_pseudocount) for seq in sequences])

    with torch.no_grad():
        model.eval()
        means, covs = model.forward(torch.from_numpy(kmer_features).to(torch.float))

    return means.numpy(), covs.numpy()


def compute_similarity_matrix(features1: tuple, features2: tuple = None, metric: str = "mahalanobis",
                              chunk_size: int = 100):
    """
    Compute the similarities between two sets of embeddings, in chunks of rows to bound the memory used
    Arguments:
        features1: A tuple of the mean embeddings and the covariances
        features2: The second set, the same as the first one if it is not given
        metric: 'mahalanobis' uses the generalized Mahalanobis term of UncertainGen (the means and the covariances),
            'l2' an exponential kernel over the Euclidean distance between the means
        chunk_size: Number of rows of the first set computed at a time (0: all of them at once)
    Returns:
        The similarity matrix
    """
    if features2 is None:
        features2 = features1

    if metric == "l2":

        return np.exp(-scipy_distance.cdist(features1[0], features2[0], 'minkowski', p=2.))

    elif metric == "mahalanobis":

        left_means, left_covs = features1
        right_means, right_covs = features2
        similarities = np.zeros((left_means.shape[0], right_means.shape[0]))

        for i in range(0, left_means.shape[0], chunk_size if chunk_size else left_means.shape[0]):
            end = i + (chunk_size if chunk_size else left_means.shape[0])
            left_mean = left_means[i:end, :][:, np.newaxis, :]
            left_cov = left_covs[i:end, :][:, np.newaxis, :]

            mean_squared_diff = (left_mean - right_means[np.newaxis, :, :]) ** 2 * (
                0.5 / (left_cov + right_covs[np.newaxis, :, :])
            )
            similarities[i:end, :] = np.exp(-0.5 * mean_squared_diff.sum(axis=-1))

        return similarities

    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_threshold(features: tuple, labels: np.ndarray, metric: str = "mahalanobis", chunk_size: int = 100):
    """
    Compute the similarity threshold the k-medoid algorithm needs, from a labelled set of sequences: the sequences of
    each class are compared with the center of their class, and the THRESHOLD_PERCENTILE percentile of all those
    similarities is the threshold. The covariance of a class center is 1 in every dimension.
    """
    # Sort the embeddings and the covariances by their label, so that the rows of a class are next to each other
    idx = np.argsort(labels)
    labels = labels[idx]
    embeddings, covs = features[0][idx], features[1][idx]

    # The number of sequences of each class
    n_sample_per_class = np.bincount(labels)

    # The similarity between each sequence and the center of the class it belongs to
    all_similarities = np.zeros(len(embeddings))
    count = 0
    for i in range(len(n_sample_per_class)):
        # The rows of class i
        start, end = count, count + n_sample_per_class[i]

        # The center of the class, whose covariance is 1 in every dimension
        center = (np.mean(embeddings[start:end], axis=0, keepdims=True), np.ones((1, embeddings.shape[1])))

        all_similarities[start:end] = compute_similarity_matrix(
            features1=center, features2=(embeddings[start:end], covs[start:end]), metric=metric, chunk_size=chunk_size
        ).reshape(-1)

        count = end

    all_similarities.sort()
    percentile_values = [
        all_similarities[int(percentile / 100 * len(embeddings))] for percentile in range(10, 100, 10)
    ]
    print(f"\t- Percentile values: {np.asarray(percentile_values)}")

    # percentile_values holds the percentiles 10, 20, ..., 90
    return percentile_values[THRESHOLD_PERCENTILE // 10 - 1]


def kmedoid(features: tuple, min_similarity: float, min_bin_size: int = MIN_BIN_SIZE, max_iter: int = MAX_ITER,
            metric: str = "mahalanobis", chunk_size: int = 100):
    """
    The modified k-medoid algorithm of DNABERT-S, which finds the number of clusters itself: the sequence with the
    largest total similarity starts a cluster, the cluster center is refined three times over the sequences that are
    similar enough to it and not yet assigned, and the sequences of the cluster are then taken out. The covariance of
    a cluster center is 1 in every dimension.
    Returns:
        The cluster of each sequence, -1 for the sequences of a cluster smaller than min_bin_size
    """
    # The similarities below the threshold do not contribute to the total similarity of a sequence
    similarities = compute_similarity_matrix(features, metric=metric, chunk_size=chunk_size)
    similarities[similarities < min_similarity] = 0

    assignments = -np.ones(len(features[0]), dtype=float)
    row_sum = np.sum(similarities, axis=1)

    iter_count = 1
    while np.any(assignments == -1):

        if iter_count == max_iter:
            break

        # Start from the sequence with the largest total similarity
        seed = np.argmax(row_sum)
        current_medoid = (features[0][seed], np.ones_like(features[1][seed]))

        selected_idx = None
        for _ in range(3):
            # The similarity between every sequence and the current center
            similarity = compute_similarity_matrix(
                features1=features,
                features2=(np.expand_dims(current_medoid[0], axis=0), np.expand_dims(current_medoid[1], axis=0)),
                metric=metric, chunk_size=chunk_size
            ).squeeze()

            # The sequences that are similar enough to the center and are not assigned to a cluster yet
            selected_idx = np.where(np.logical_and(similarity >= min_similarity, assignments == -1))[0]
            # Move the center to the mean of those sequences
            current_medoid = (
                np.mean(features[0][selected_idx], axis=0), np.ones(shape=(1, features[1].shape[1]))
            )

        if selected_idx is None:
            raise ValueError("No selected index")

        # Take the sequences of the new cluster out
        assignments[selected_idx] = iter_count
        row_sum -= np.sum(similarities[:, selected_idx], axis=1)
        row_sum[selected_idx] = 0

        iter_count += 1

    # Drop the clusters that are too small
    unique, counts = np.unique(assignments, return_counts=True)
    for label, count in zip(unique, counts):
        if count < min_bin_size:
            assignments[assignments == label] = -1

    return assignments


def align_labels_via_hungarian_algorithm(true_labels, predicted_labels):
    """
    Match the clusters with the true species, so that the number of sequences they agree on is the largest
    Returns:
        A dictionary mapping each cluster to the species it is matched with
    """
    true_labels, predicted_labels = np.array(true_labels, dtype=int), np.array(predicted_labels, dtype=int)

    # Build the confusion matrix of the true species and the clusters
    max_label = max(max(true_labels), max(predicted_labels)) + 1
    confusion_matrix = np.zeros((max_label, max_label), dtype=int)
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        confusion_matrix[true_label, predicted_label] += 1

    row_ind, col_ind = linear_sum_assignment(confusion_matrix, maximize=True)

    return {predicted_label: true_label for true_label, predicted_label in zip(row_ind, col_ind)}


def select_by_variance(covs: np.ndarray, filter_ratio: float):
    """
    Leave out the given fraction of the sequences the model is least certain about, i.e. the ones with the largest
    covariance (a negative ratio removes that fraction at random instead, the baseline of the filtering experiment)
    Returns:
        The indices of the sequences that are kept
    """
    if filter_ratio < 0:
        print(f"\t- Filter ratio {filter_ratio} is negative, so the sequences are selected randomly!")
        return np.random.choice(len(covs), size=int((1 + filter_ratio) * len(covs)), replace=False)

    sorted_idx = np.argsort(np.max(covs, axis=1))
    selected_idx = sorted_idx[:int((1 - filter_ratio) * len(covs))]
    print(f"\t- The data had {len(sorted_idx)} sequences and {len(selected_idx)} remained after cleaning by variances!")

    return selected_idx


def run(model, tokenizer, data_dir: str, species_list: list, sample_ids: list, output_path: str,
        kmer_pseudocount: float = 0., distance: str = "mahalanobis", chunk_size: int = 100,
        filter_strategy: str = "", filter_ratio: float = 0., confusion_matrix_path: str = ""):
    """
    Bin the sequences of each sample into species and count the clusters that match a species well enough
    Arguments:
        model: The model to embed the sequences with
        tokenizer: A KmerTokenizer, converting a sequence into its k-mer feature vector
        data_dir: Directory of the DNABERT-S data, with one folder per species
        species_list: The species folders to evaluate, e.g. ['reference', 'plant', 'marine']
        sample_ids: The samples of each species to evaluate, e.g. [5, 6]
        output_path: File the results are appended to
        kmer_pseudocount: Value added to every k-mer count before normalizing (the one used in training)
        distance: 'mahalanobis' (the means and the covariances) or 'l2' (only the means)
        chunk_size: Number of rows of a similarity matrix computed at a time
        filter_strategy: Leave the most uncertain sequences out 'before' or 'after' the clustering ('': keep all)
        filter_ratio: The fraction of the sequences left out (0: keep all of them)
        confusion_matrix_path: If given, the confusion matrix and the labels of each sample are saved with this prefix
    """
    if (filter_strategy == "" and filter_ratio != 0) or (filter_strategy != "" and filter_ratio == 0):
        raise ValueError("If filter_strategy is chosen, filter_ratio must be > 0 and vice versa")
    if filter_strategy not in ["", "before", "after"]:
        raise ValueError(f"Unknown filter strategy: {filter_strategy} (choose from 'before' and 'after')")

    for species in species_list:

        # The threshold of the clustering, computed from the labelled clustering_0.tsv of the species. It does not
        # depend on the sample, so it is computed once for all the samples of the species.
        print(f"+ Species: {species} | Distance: {distance} | Chunk size: {chunk_size}")
        print(f"\t- Computing the threshold of the clustering from clustering_0.tsv")
        init_time = time.time()
        sequences, labels = read_labelled_sequences(os.path.join(data_dir, species, "clustering_0.tsv"))
        features = embed_sequences(model, tokenizer, sequences, kmer_pseudocount)
        threshold = compute_threshold(
            features=features, labels=labels_to_int(labels), metric=distance, chunk_size=chunk_size
        )
        print(f"\t- Threshold value: {threshold} (done in {time.time() - init_time:.2f} seconds)")

        for sample_id in sample_ids:

            print(f"+ Species: {species} | Sample: {sample_id}")

            # Read the sequences of the sample, leaving out the short ones and the rare species
            init_time = time.time()
            sequences, labels = read_labelled_sequences(
                os.path.join(data_dir, species, f"binning_{sample_id}.tsv"),
                min_len=MIN_SEQ_LEN, min_abundance=MIN_ABUNDANCE,
            )
            print(f"\t- Read binning_{sample_id}.tsv in {time.time() - init_time:.2f} seconds")

            # Embed the sequences
            init_time = time.time()
            features = embed_sequences(model, tokenizer, sequences, kmer_pseudocount)
            print(f"\t- Embedded the sequences in {time.time() - init_time:.2f} seconds")

            # The sequences the model is least certain about, which are left out before or after the clustering
            selected_idx = select_by_variance(features[1], filter_ratio) if filter_ratio != 0 else None

            if filter_strategy == "before":
                print(f"\t+ Cleaning the sequences before the clustering step (Ratio: {filter_ratio})")
                features = (features[0][selected_idx], features[1][selected_idx])
                labels = [labels[i] for i in selected_idx]

            true_labels = labels_to_int(labels)

            # Cluster the sequences into species
            init_time = time.time()
            binning_results = kmedoid(
                features, min_similarity=threshold, min_bin_size=MIN_BIN_SIZE, max_iter=MAX_ITER,
                metric=distance, chunk_size=chunk_size
            )

            if filter_strategy == "after":
                # The sequences left out are unbinned, so that they do not count as false negatives of a cluster
                print(f"\t+ Cleaning the sequences after the clustering step (Ratio: {filter_ratio})")
                removed = np.setdiff1d(np.arange(len(binning_results)), selected_idx)
                print(f"\t- In total, {len(removed)} sequences have been determined as outliers by variance")
                print(f"\t- {np.sum(binning_results[removed] == -1)} sequences among them have been also determined "
                      f"as outliers by the clustering algorithm")
                binning_results[removed] = -1

            print(f"\t- Computed the binning results in {time.time() - init_time:.2f} seconds")

            # Compare the clusters with the true species, keeping only the sequences that were binned
            true_labels_bin = true_labels[binning_results != -1]
            predicted_labels = binning_results[binning_results != -1]
            print(f"\t- Number of predicted labels: {len(predicted_labels)}")

            if len(predicted_labels) == 0:
                # Every cluster was smaller than MIN_BIN_SIZE, so there is nothing to compare with the species. It
                # means the embeddings are too spread out for the threshold, usually an undertrained model.
                print(f"\t- Warning: no sequence was binned, so no species is found. The clusters were all smaller "
                      f"than {MIN_BIN_SIZE} sequences for the threshold {threshold}.")
                precision_results = recall_results = f1_results = [0] * len(SCORE_THRESHOLDS)
                _append_results(output_path, species, sample_id, recall_results, precision_results, f1_results)
                continue

            alignment = align_labels_via_hungarian_algorithm(true_labels_bin, predicted_labels)
            predicted_labels_bin = [alignment[label] for label in predicted_labels]

            # The precision, recall and F1 score of every species, sorted so that they can be counted by threshold
            precision_bin = sklearn.metrics.precision_score(
                true_labels_bin, predicted_labels_bin, average=None, zero_division=0
            )
            recall_bin = sklearn.metrics.recall_score(
                true_labels_bin, predicted_labels_bin, average=None, zero_division=0
            )
            f1_bin = sklearn.metrics.f1_score(
                true_labels_bin, predicted_labels_bin, average=None, zero_division=0
            )

            if confusion_matrix_path != "":
                prefix = f"{confusion_matrix_path}_{species}_{sample_id}"
                np.savetxt(prefix, sklearn.metrics.confusion_matrix(true_labels_bin, predicted_labels_bin),
                           delimiter="\t")
                np.savez(prefix + "_true_predicted_labels_model.npz",
                         true_labels=true_labels_bin, predicted_labels=predicted_labels_bin)

            # The number of species found at each threshold
            precision_results = [int((precision_bin > t).sum()) for t in SCORE_THRESHOLDS]
            recall_results = [int((recall_bin > t).sum()) for t in SCORE_THRESHOLDS]
            f1_results = [int((f1_bin > t).sum()) for t in SCORE_THRESHOLDS]

            print(f"+ f1_results: {f1_results}")
            print(f"+ precision_results: {precision_results}")
            print(f"+ recall_results: {recall_results} \n")

            _append_results(output_path, species, sample_id, recall_results, precision_results, f1_results)


def _append_results(output_path: str, species: str, sample_id: int, recall_results: list, precision_results: list,
                    f1_results: list):
    """
    Append the counts of a sample to the results file, in the format of UncertainGen's evaluation
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'a+') as f:
        f.write("\n")
        f.write(datetime.now().strftime("%d/%m/%Y %H:%M:%S"))
        f.write(f"model: ours, species: {species}, sample_id: {sample_id}, binning\n")
        f.write(f"recall_results: {recall_results}\n")
        f.write(f"precision_results: {precision_results}\n")
        f.write(f"f1_results: {f1_results}\n")
        f.write(f"threshold: {SCORE_THRESHOLDS[-1]}\n\n")
