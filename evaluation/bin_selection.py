import numpy as np
from evaluation.markers import NUM_SINGLE_COPY_MARKERS


# The bin selection of SemiBin2's long-read binning (SemiBin/long_read_cluster.py: get_best_bin, cluster_long_read).
# The candidate bins are visited in the same order as in SemiBin2 (clusterings in eps order, clusters in the order their
# first contig appears), so that the ties are broken in the same way.


def score_bin(contig_markers: list):
    """
    Estimate the quality of a bin from the single-copy marker genes of its contigs
    Arguments:
        contig_markers: The sets of marker genes found on each contig of the bin
    Returns:
        The F1-like score, completeness and contamination of the bin
    """
    total = sum(len(markers) for markers in contig_markers)
    distinct = len(set().union(*contig_markers))
    if total == 0:
        return 0., 0., 0.

    completeness = distinct / NUM_SINGLE_COPY_MARKERS
    # Every extra copy of a single-copy marker gene is counted as contamination
    contamination = (total - distinct) / total
    # The same expression as SemiBin2, so that equal scores compare equal in floating point
    score = 2 * completeness * (1 - contamination) / (completeness + (1 - contamination))

    return score, completeness, contamination

def get_best_bin(clusterings: dict, remaining: np.ndarray, contig_lens: np.ndarray, contig_markers: list,
                 bin_total_min_len: int, max_contaminations: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 1.)):
    """
    Find the best bin among the clusters of all clusterings, using only the remaining contigs
    Arguments:
        clusterings: A dictionary mapping each eps value to its cluster labels (one per contig), -1 means noise
        remaining: Boolean mask of the contigs that have not been assigned to a bin yet
        contig_lens: Contig lengths
        contig_markers: The sets of marker genes found on each contig
        bin_total_min_len: Minimum total length of a bin
        max_contaminations: Contamination limits, which are relaxed until a bin is found
    Returns:
        The contig indices of the best bin, or None if there is no bin satisfying the constraints
    """
    remaining_ids = np.flatnonzero(remaining)

    # Score all candidate bins once, in SemiBin2's order: the clusterings in eps order, and the clusters of each
    # clustering in the order their first contig appears
    candidates = []
    for labels in clusterings.values():
        labels = labels[remaining_ids]
        order = np.argsort(labels, kind="stable")
        cluster_labels, starts = np.unique(labels[order], return_index=True)
        clusters = [
            bin_ids for label, bin_ids in zip(cluster_labels, np.split(remaining_ids[order], starts[1:])) if label != -1
        ]
        # The contigs of a cluster are in their original order, so the first one tells where the cluster appears first
        clusters.sort(key=lambda bin_ids: bin_ids[0])
        for bin_ids in clusters:
            bin_len = contig_lens[bin_ids].sum()
            if bin_len < bin_total_min_len:
                continue
            score, _, contamination = score_bin([contig_markers[i] for i in bin_ids])
            if score > 0:
                candidates.append((score, contamination, bin_len, bin_ids))

    # Under the lowest contamination limit that has a bin, take the highest score. For equal scores, the smaller bin
    # is taken, and for equal sizes, the later one (as SemiBin2 does).
    for max_contamination in max_contaminations:
        best_score, best_len, best_bin = 0., 1e9, None
        for score, contamination, bin_len, bin_ids in candidates:
            if contamination > max_contamination:
                continue
            if score > best_score:
                best_score, best_len, best_bin = score, bin_len, bin_ids
            elif score == best_score and bin_len <= best_len:
                best_len, best_bin = bin_len, bin_ids
        if best_score > 0:
            return best_bin

    return None

def select_bins(clusterings: dict, contig_lens: np.ndarray, contig_markers: list, bin_total_min_len: int):
    """
    Greedily extract the best bins from the clusterings, removing the contigs of each selected bin from the rest
    Arguments:
        clusterings: A dictionary mapping each eps value to its cluster labels (one per contig), -1 means noise
        contig_lens: Contig lengths
        contig_markers: The sets of marker genes found on each contig
        bin_total_min_len: Minimum total length of a bin
    Returns:
        A list of the contig indices of each bin
    """
    remaining = np.ones(len(contig_lens), dtype=bool)
    bins = []
    while contig_lens[remaining].sum() >= bin_total_min_len:
        # As in SemiBin2, a single remaining contig that is long enough becomes a bin
        if remaining.sum() == 1:
            bins.append(np.flatnonzero(remaining))
            break
        best_bin = get_best_bin(clusterings, remaining, contig_lens, contig_markers, bin_total_min_len)
        if best_bin is None:
            break
        bins.append(best_bin)
        remaining[best_bin] = False

    return bins
