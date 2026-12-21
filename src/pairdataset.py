import time
import random
import torch
import numpy as np
from src.utils import set_seed, read_fasta_file
from torch.utils.data import Dataset


# Pair sampling strategies:
#   'default':  every sequence is split into halves to form a positive pair, and 'neg_sample_per_pos' random pairs of
#               halves per positive pair are the negatives. The pairs are sampled once.
#   'semibin2': SemiBin2's self-supervised training (SemiBin/self_supervised_model.py:train_self). Only contigs of at
#               least the positive pair threshold are split into the positive pairs, negatives are pairs of distinct
#               whole contigs, and new negatives are drawn at each epoch (see resample_negatives).
PAIR_SAMPLING_STRATEGIES = ['default', 'semibin2']



class PairDataset(Dataset):
    def __init__(
            self, file_path, tokenizer, pair_sampling_strategy='default', min_contig_len=0, max_contig_num=0,
            min_length_to_have_pos_pair=0, neg_sample_per_pos=1000, kmer_pseudocount=0., input_type='fasta', seed=0,
            verbose=True
    ):
        """
        Read the contigs of a fasta file, convert them into k-mer features, and construct the positive and negative
        pairs used for training. The positive pairs are the two halves of the same contig, and the negative pairs are
        random pairs of sequences (see PAIR_SAMPLING_STRATEGIES).
        Arguments:
            file_path: Path of the input file of contigs
            tokenizer: A KmerTokenizer, converting a sequence into its k-mer feature vector
            pair_sampling_strategy: Pair sampling strategy, 'default' or 'semibin2' (see PAIR_SAMPLING_STRATEGIES)
            min_contig_len: Contigs shorter than this are not used (like SemiBin2's --min-len, 1000 or 2500 bp)
            max_contig_num: If positive, the number of contigs sampled from the file (0: all contigs)
            min_length_to_have_pos_pair: Only contigs at least this long are split into a positive pair (0: every
                contig). Used in 'default' mode only: 'semibin2' computes SemiBin2's threshold from the contig lengths.
            neg_sample_per_pos: Negative pairs per positive pair ('default' only)
            kmer_pseudocount: Value added to every k-mer count before normalizing (SemiBin2: 1e-5)
            input_type: Format of the input file, only 'fasta' is supported
            seed: Seed of the random contig sampling and of the negative pairs
            verbose: Print information about the data and the constructed pairs
        """
        # Set the parameters
        self.__input_features = None # A tensor of shape N x D, storing the k-mer profiles
        self.__indices = None # A tensor of shape 2 x L, storing the indices of the positive and negative pairs
        self.__labels = None  # A tensor of shape L, storing the labels of the pairs
        self.__tokenizer = tokenizer
        self.__pair_sampling_strategy = pair_sampling_strategy
        self.__min_contig_len = min_contig_len
        self.__max_contig_num = max_contig_num
        self.__min_length_to_have_pos_pair = min_length_to_have_pos_pair
        self.__neg_sample_per_pos = neg_sample_per_pos
        self.__kmer_pseudocount = kmer_pseudocount

        ## Step 0: Reproducibility
        # Set seed
        set_seed(seed)
        # Generator for the negative pairs. 'default' keeps drawing from the global generator, so that the pairs are
        # the same as before this option was added.
        self.__generator = torch.Generator().manual_seed(seed) if self.__pair_sampling_strategy == 'semibin2' else None

        # Print the information regarding the data
        if verbose:
            print(f"+ Reading the input file.")
            print(f"\t- File path: {file_path}")
            print(f"\t- File type: {input_type}")
            print(f"\t- Pair sampling method: {self.__pair_sampling_strategy}")
            print(f"\t- Minimum contig length: {min_contig_len}")
            print(f"\t- Maximum number of contigs: {max_contig_num}")
            init_time = time.time()

        ## Step 1: Check if given data and parameters are valid.
        # Check if the given input types are right or not
        assert input_type in ['fasta'], "Input type must be fasta!"
        assert pair_sampling_strategy in PAIR_SAMPLING_STRATEGIES, f"Unknown sampling method: {pair_sampling_strategy}"

        # Get the number of sequences and their lengths
        contig_lens = [len(seq) for _, seq in read_fasta_file(fasta_file_path=file_path)]
        contig_num = len(contig_lens)
        if max_contig_num > contig_num:
            raise ValueError(
                f"The maximum number of contigs ({max_contig_num}) is larger than the number of contigs in the file "
                f"({contig_num}). Set it to {contig_num} or less, or to 0 to use all contigs."
            )

        ## Step 2: Apply the preprocessing steps
        # Firstly, if the max_contig_num is set, then we need to sample contig indices to select contigs
        if max_contig_num > 0:
            chosen_contig_indices = random.sample(range(contig_num), max_contig_num)
            chosen_contig_indices.sort()
            if verbose:
                print(f"\t- We sampled {max_contig_num} contigs out of {contig_num}.")
        # Otherwise, take all the contigs
        else:
            chosen_contig_indices = list(range(contig_num))

        # Secondly, apply the minimum contig length threshold. The remaining contigs are used as whole contigs, which
        # the negative pairs are drawn from in SemiBin2 (SemiBin2's --min-len: 1000 or 2500 bp)
        chosen_contig_indices = [idx for idx in chosen_contig_indices if contig_lens[idx] >= min_contig_len]
        if verbose:
            print(f"\t- Contigs of at least {min_contig_len} bp: {len(chosen_contig_indices)}")

        # Thirdly, the positive pair threshold: only contigs at least this long are split into a positive pair.
        # SemiBin2 computes it over all contigs of the file, before the --min-len filter (SemiBin/utils.py: load_fasta
        # and get_must_link_threshold, where it is called must_link_threshold):
        # the length of the contig at which the shortest contigs reach 2% of the total length, but at least 4000 bp.
        # In 'default' mode, the given min_length_to_have_pos_pair is used (0: every contig is split).
        if self.__pair_sampling_strategy == 'semibin2':
            if verbose and min_length_to_have_pos_pair > 0:
                print(f"\t- The given minimum length to form a positive pair ({min_length_to_have_pos_pair} bp) is "
                      f"overwritten by SemiBin2's threshold.")

            _contig_lens = np.sort(np.asarray(contig_lens))
            frac = np.cumsum(_contig_lens) / np.sum(_contig_lens)
            self.__min_length_to_have_pos_pair = int(max(_contig_lens[np.argmax(frac > 0.02)], 4000))

        if verbose:
            print(f"\t- Contigs of at least {self.__min_length_to_have_pos_pair} bp are split into positive pairs.")


        ## Step 3: Construct the k-mer features
        # Re-read the input file, and convert the contigs into kmer features
        chosen_contig_indices = set(chosen_contig_indices)
        whole_kmer_feature, left_kmer_feature, right_kmer_feature = [], [], []
        for contig_id, (contig_name, seq) in enumerate(read_fasta_file(fasta_file_path=file_path)):

            if contig_id not in chosen_contig_indices:
                continue

            # The whole contigs are used for the negative pairs in SemiBin2
            if self.__pair_sampling_strategy == 'semibin2':
                whole_kmer_feature.append(self.__tokenizer.encode(seq, pseudocount=self.__kmer_pseudocount))

            # The two halves of a long enough contig form a positive pair
            if len(seq) >= self.__min_length_to_have_pos_pair:
                half_seq_len = len(seq) // 2
                left_seq, right_seq = seq[:half_seq_len], seq[half_seq_len:]

                left_kmer_feature.append(self.__tokenizer.encode(left_seq, pseudocount=self.__kmer_pseudocount))
                right_kmer_feature.append(self.__tokenizer.encode(right_seq, pseudocount=self.__kmer_pseudocount))

        self.__num_whole = len(whole_kmer_feature)
        num_pos = len(left_kmer_feature)
        assert num_pos > 0, "No contig is long enough to be split into a positive pair!"
        if self.__pair_sampling_strategy == 'semibin2':
            assert self.__num_whole > 1, f"At least two contigs of {min_contig_len} bp or longer are needed!"

        # The rows are ordered as: whole contigs, left halves and right halves
        self.__input_features = torch.from_numpy(
            np.asarray(whole_kmer_feature + left_kmer_feature + right_kmer_feature)
        ).to(torch.float)

        ## Step 4: Construct the positive and negative pairs
        # The positive pairs are the two halves of the same contig
        self.__pos_indices = torch.vstack((
            torch.arange(num_pos, dtype=torch.long) + self.__num_whole,
            torch.arange(num_pos, dtype=torch.long) + self.__num_whole + num_pos,
        ))

        if self.__pair_sampling_strategy == 'semibin2':
            # SemiBin2 bases the number of negative pairs on the number of rows of the split file, i.e. two per
            # positive pair, and caps it at 4M
            self.__num_neg = min(2 * num_pos * 1000 // 2, 4_000_000)
        else:
            self.__num_neg = num_pos * self.__neg_sample_per_pos

        self.resample_negatives()

        if verbose:
            print(f"\t- For training, {num_pos} positive pairs were constructed.")
            print(f"\t- For training, {self.__num_neg} negative pairs were constructed.")
            print(f"\t- Completed in {time.time() - init_time:.2f} seconds.")

    def resample_negatives(self):
        """
        Draw new negative pairs and rebuild the pair indices and labels (the positive pairs stay the same).
        In 'semibin2' mode, a negative pair is two distinct whole contigs, and the training loop calls this at the
        beginning of each epoch, as SemiBin2 does. In 'default' mode, a negative pair is two rows drawn uniformly with
        replacement among all halves, and the pairs are drawn once, in the constructor.
        """
        if self.__pair_sampling_strategy == 'semibin2':
            # Two distinct whole contigs, drawn uniformly as in SemiBin2
            n = self.__num_whole
            first = torch.randint(n, (self.__num_neg,), generator=self.__generator)
            second = (first + 1 + torch.randint(n - 1, (self.__num_neg,), generator=self.__generator)) % n
            neg_indices = torch.vstack((first, second))
        else:
            # Sample 'neg_sample_per_pos' negative pair indices for each positive pair, among all halves
            temp_weights = torch.ones((self.__input_features.shape[0],), dtype=torch.float)
            neg_indices = torch.vstack((
                torch.multinomial(temp_weights, self.__num_neg, replacement=True),
                torch.multinomial(temp_weights, self.__num_neg, replacement=True),
            ))

        # Concatenate the positive and negative indices
        self.__indices = torch.hstack((self.__pos_indices, neg_indices))
        self.__labels = torch.hstack((
            torch.ones((self.__pos_indices.shape[1],), dtype=torch.float),
            torch.zeros((neg_indices.shape[1],), dtype=torch.float))
        )

    def __len__(self):
        """
        Return the number of pairs, positive and negative
        """
        return self.__indices.shape[1]

    def __getitem__(self, idx):
        """
        Return a pair of k-mer features and its label, or a batch of them
        Arguments:
            idx: Index of the pair, or a list of B indices for a batch. The positive pairs come first, then the
                negative pairs.
        Returns:
            The k-mer features of the first and the second sequence, each a tensor of shape 1 x D (B x D for a batch),
            and the label of the pair (1: positive, 0: negative), a tensor of shape B for a batch
        """
        return torch.index_select(self.__input_features, dim=0, index=self.__indices[0, idx]), torch.index_select(self.__input_features, dim=0, index=self.__indices[1, idx]), self.__labels[idx]

    def get_input_feature_dim(self):
        """
        Return the dimension D of the k-mer features, i.e. the input dimension of the model
        """
        return self.__input_features.shape[1]

    def get_pair_sampling_strategy(self):
        """
        Return the pair sampling strategy of the dataset, 'default' or 'semibin2'. The training loop uses it to draw new
        negative pairs at each epoch in 'semibin2' mode.
        """
        return self.__pair_sampling_strategy

    def resamples_pairs_each_epoch(self):
        """
        Return whether the training loop should call resample_negatives at the beginning of each epoch, which only the
        'semibin2' sampling needs: 'default' draws its pairs once, in the constructor. WindowDataset answers the same
        question, so that the training loop does not need to know which dataset it was given.
        """
        return self.__pair_sampling_strategy == 'semibin2'

