"""
Compare the results of sh/reproduce_uncertaingen.sh with the UncertainGen paper (arXiv:2509.26116, Table 2): the
number of species found at each F1 threshold, averaged over the seeds.

Usage (from the repo root):
    python sh/compare_uncertaingen.py [RESULTS_DIR]

RESULTS_DIR holds one '<name>.results' file per seed, as evaluation.evaluate --task dnaberts writes them
(default: sh/outputs/uncertaingen/results).
"""
import glob
import os
import re
import sys

import numpy as np


# The F1 thresholds the paper reports, and where they are in the nine thresholds of the results files
F1_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
FIRST_REPORTED = 4

# Table 2 of the paper: the mean and the standard deviation of the number of species found over five runs
PAPER_RESULTS = {
    ("reference", 5): ([179.0, 176.8, 172.6, 163.4, 150.6], [2.191, 1.720, 2.332, 1.625, 2.332]),
    ("reference", 6): ([178.6, 177.0, 171.0, 162.4, 151.2], [1.356, 1.414, 1.265, 1.625, 2.713]),
    ("plant", 5): ([76.2, 73.4, 64.2, 54.8, 43.8], [2.857, 2.059, 2.638, 1.470, 2.135]),
    ("plant", 6): ([67.8, 64.0, 58.8, 51.6, 43.4], [1.470, 1.673, 1.720, 0.490, 0.800]),
    ("marine", 5): ([233.6, 223.0, 206.4, 191.2, 174.4], [3.720, 2.449, 2.245, 2.926, 1.497]),
    ("marine", 6): ([253.2, 240.8, 224.4, 209.2, 188.8], [3.487, 4.445, 4.176, 3.124, 3.868]),
}


def read_results(results_dir: str):
    """
    Read the counts of every results file of the directory
    Returns:
        A dictionary mapping (species, sample id) to the list of the F1 counts of each run
    """
    results = dict()
    paths = sorted(glob.glob(os.path.join(results_dir, "*.results")))
    if not paths:
        raise SystemExit(f"No '*.results' file in {results_dir}")

    for path in paths:
        text = open(path).read()
        for match in re.finditer(
            r"species: (\w+), sample_id: (\d+), binning\n.*?f1_results: \[(.*?)\]", text, re.S
        ):
            species, sample_id = match.group(1), int(match.group(2))
            counts = [int(value) for value in match.group(3).split(",")]
            results.setdefault((species, sample_id), []).append(counts)

    print(f"+ Read {len(paths)} results file(s) from {results_dir}")

    return results


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "sh/outputs/uncertaingen/results"
    results = read_results(results_dir)

    header = "  ".join(f"F1>{threshold}" for threshold in F1_THRESHOLDS)
    print(f"\n{'dataset':<14} {'runs':>4}  {'source':<8}  {header}")
    print("-" * (14 + 6 + 10 + len(header)))

    for (species, sample_id), runs in sorted(results.items()):
        counts = np.asarray(runs)[:, FIRST_REPORTED:]
        mean, std = counts.mean(axis=0), counts.std(axis=0)

        name = f"{species.capitalize()} {sample_id}"
        values = "  ".join(f"{m:6.1f}" for m in mean)
        print(f"{name:<14} {len(runs):>4}  {'ours':<8}  {values}")
        values = "  ".join(f"{s:6.3f}" for s in std)
        print(f"{'':<14} {'':>4}  {'std':<8}  {values}")

        if (species, sample_id) in PAPER_RESULTS:
            paper_mean, paper_std = PAPER_RESULTS[(species, sample_id)]
            values = "  ".join(f"{m:6.1f}" for m in paper_mean)
            print(f"{'':<14} {'':>4}  {'paper':<8}  {values}")
            values = "  ".join(f"{s:6.3f}" for s in paper_std)
            print(f"{'':<14} {'':>4}  {'std':<8}  {values}")
            # How far our mean is from the paper's, in standard deviations of the paper's five runs
            difference = np.asarray(mean) - np.asarray(paper_mean)
            sigmas = difference / np.where(np.asarray(paper_std) > 0, paper_std, np.nan)
            values = "  ".join(f"{d:+6.1f}" for d in difference)
            print(f"{'':<14} {'':>4}  {'diff':<8}  {values}")
            values = "  ".join(f"{s:+6.1f}" for s in sigmas)
            print(f"{'':<14} {'':>4}  {'sigmas':<8}  {values}")
        print()

    print("'sigmas' is the difference divided by the standard deviation of the paper's five runs: a value within\n"
          "about 2 means our result is inside the spread the paper itself reports.")


if __name__ == "__main__":
    main()
