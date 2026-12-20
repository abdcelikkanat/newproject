"""
Write the DNABERT-S training pairs that UncertainGen trains on as fasta files, one per seed.

UncertainGen reads the comma separated file of sequence pairs directly and samples 'max_seq_num' of its lines
(https://github.com/abdcelikkanat/uncertaingen, src/model.py: PairDataset). Our PairDataset reads a fasta file and
splits each contig in half, so a pair is written here as one contig, its two sequences one after the other: the
training then splits it back at the same position, as long as the two sequences are of the same length or the second
one is one base longer.

The lines of a seed are the ones UncertainGen would sample with it: random.sample over the line numbers, after
random.seed(seed), exactly as src/utils.py:set_seed and PairDataset do. All the seeds are written in one pass over
the input file, which is tens of gigabytes.

Usage (from the repo root):
    python sh/sample_dnaberts_pairs.py --input train_2m.csv --output_dir DIR --seeds 1,2,3,4,5 --max_seq_num 100000
"""
import argparse
import os
import random
import time


def get_chosen_lines(num_lines: int, max_seq_num: int, seed: int):
    """
    The line numbers UncertainGen samples for a seed (all of them if max_seq_num is 0)
    """
    random.seed(seed)

    if max_seq_num <= 0:
        return list(range(num_lines))

    chosen_lines = random.sample(range(num_lines), max_seq_num)
    chosen_lines.sort()

    return chosen_lines


def count_lines(path: str):
    """
    The number of lines of the file
    """
    with open(path, "r") as f:
        return sum(1 for _ in f)


def main():
    parser = argparse.ArgumentParser(description="Sample the DNABERT-S training pairs of each seed")
    parser.add_argument('--input', type=str, required=True, help='Comma separated file of sequence pairs')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory the fasta files are written to')
    parser.add_argument('--seeds', type=str, default="1,2,3,4,5", help='Comma separated seeds')
    parser.add_argument(
        '--max_seq_num', type=int, default=100000, help='Number of pairs sampled per seed (0: all of them)'
    )
    parser.add_argument(
        '--num_lines', type=int, default=0, help='Number of lines of the input file (0: count them)'
    )
    args = parser.parse_args()

    seeds = [int(seed) for seed in args.seeds.split(",")]

    num_lines = args.num_lines
    if num_lines <= 0:
        print(f"+ Counting the lines of {args.input}")
        init_time = time.time()
        num_lines = count_lines(args.input)
        print(f"\t- {num_lines} lines, counted in {time.time() - init_time:.2f} seconds")
    if args.max_seq_num > num_lines:
        raise ValueError(f"--max_seq_num ({args.max_seq_num}) is larger than the number of lines ({num_lines})")

    # The line numbers each seed needs, and the seeds each of those lines is needed by
    print(f"+ Sampling {args.max_seq_num} of the {num_lines} lines for the seeds {seeds}")
    line2seeds = dict()
    for seed in seeds:
        for line_no in get_chosen_lines(num_lines, args.max_seq_num, seed):
            line2seeds.setdefault(line_no, []).append(seed)
    print(f"\t- {len(line2seeds)} lines are needed in total")

    os.makedirs(args.output_dir, exist_ok=True)
    output_paths = {seed: os.path.join(args.output_dir, f"train_seed={seed}.fasta") for seed in seeds}

    print(f"+ Reading {args.input} and writing the fasta files")
    init_time = time.time()
    written = {seed: 0 for seed in seeds}
    # The pairs whose halves our training would not split at the same position as UncertainGen does
    shifted = {seed: 0 for seed in seeds}
    files = {seed: open(path, "w") for seed, path in output_paths.items()}
    try:
        with open(args.input, "r") as f:
            for line_no, line in enumerate(f):

                seeds_of_line = line2seeds.get(line_no)
                if seeds_of_line is None:
                    continue

                left_seq, right_seq = line.rstrip("\r\n").split(',')
                for seed in seeds_of_line:
                    files[seed].write(f">pair_{line_no}\n{left_seq}{right_seq}\n")
                    written[seed] += 1
                    if len(left_seq) != (len(left_seq) + len(right_seq)) // 2:
                        shifted[seed] += 1
    finally:
        for f in files.values():
            f.close()
    print(f"\t- Done in {time.time() - init_time:.2f} seconds")

    expected = args.max_seq_num if args.max_seq_num > 0 else num_lines
    for seed in seeds:
        if written[seed] != expected:
            raise ValueError(f"Seed {seed}: {written[seed]} pairs were written instead of {expected}")
        print(f"\t- {output_paths[seed]}: {written[seed]} pairs, {shifted[seed]} of them split one base off")


if __name__ == "__main__":
    main()
