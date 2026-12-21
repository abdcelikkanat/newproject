import time
import random
import torch
import numpy as np
from src.utils import set_seed, read_fasta_file
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    def __init__(
            self, file_path, tokenizer, window_len=512, min_contig_len=0, max_contig_num=0, neg_sample_per_pos=200,
            input_type='fasta', seed=0, verbose=True
    ):
        """
        Read the contigs of a fasta file and cut them into windows of 'window_len' bases, each held as the sequence of
        the ids of its k-mers (stride 1, see KmerTokenizer.encode_tokens). The windows take the place of the k-mer
        profiles of PairDataset: the attention encoder reads a window as a sequence of tokens, so the fragments have to
        be of one length, and self-attention is quadratic in that length (see notes/attention_model.tex).

        A contig of length l is cut into n = l // window_len windows, which are paired into n // 2 positive pairs, so a
        contig of twice the window length gives one positive pair, four times gives two, and a contig shorter than twice
        the window length gives none. The two windows of a positive pair are drawn at random among the windows of their
        contig, without regard to their order, and they are drawn again at each epoch (see resample_negatives): pairing
        each window with the one next to it would make every positive pair a pair of neighbouring windows, and teach the
        encoder that nearby windows are alike rather than that windows of one genome are. The l % window_len remaining
        bases are split between the two ends of the contig, so that the end of it is not the only part left out.

        A negative pair is two windows drawn uniformly among all of the windows, as in PairDataset's 'default' sampling,
        and the pairs are drawn again at each epoch as well.
        Arguments:
            file_path: Path of the input file of contigs
            tokenizer: A KmerTokenizer, numbering the k-mers of a window
            window_len: Length of a window in bases. It must be larger than k
            min_contig_len: Contigs shorter than this are not used (like SemiBin2's --min-len, 1000 or 2500 bp)
            max_contig_num: If positive, the number of contigs sampled from the file (0: all contigs)
            neg_sample_per_pos: Negative pairs per positive pair
            input_type: Format of the input file, only 'fasta' is supported
            seed: Seed of the random contig sampling, of the positive windows and of the negative pairs
            verbose: Print information about the data and the constructed windows
        """
        # Set the parameters
        self.__tokenizer = tokenizer
        self.__window_len = window_len
        self.__min_contig_len = min_contig_len
        self.__max_contig_num = max_contig_num
        self.__neg_sample_per_pos = neg_sample_per_pos
        self.__token_num = window_len - tokenizer.get_k() + 1  # Number of tokens of a window

        ## Step 0: Reproducibility
        set_seed(seed)
        # Generator of the positive windows and of the negative pairs
        self.__generator = torch.Generator().manual_seed(seed)

        if verbose:
            print(f"+ Reading the input file.")
            print(f"\t- File path: {file_path}")
            print(f"\t- File type: {input_type}")
            print(f"\t- Window length: {window_len} bases ({self.__token_num} tokens of {tokenizer.get_k()}-mers)")
            print(f"\t- Minimum contig length: {min_contig_len}")
            print(f"\t- Maximum number of contigs: {max_contig_num}")
            init_time = time.time()

        ## Step 1: Check if given data and parameters are valid.
        assert input_type in ['fasta'], "Input type must be fasta!"
        assert window_len > tokenizer.get_k(), \
            f"The window length ({window_len}) must be larger than k ({tokenizer.get_k()})!"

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

        # Secondly, apply the minimum contig length threshold
        chosen_contig_indices = [idx for idx in chosen_contig_indices if contig_lens[idx] >= min_contig_len]
        if verbose:
            print(f"\t- Contigs of at least {min_contig_len} bp: {len(chosen_contig_indices)}")

        ## Step 3: Cut the contigs into windows and number the k-mers of each window
        # Only the contigs holding at least two windows are used, since a shorter one has no positive pair. The tokens
        # of the windows of a contig are stored one after the other, so that a window is a slice of '__tokens': the
        # k-mers of a window are those starting inside it, hence token_num = window_len - k + 1 tokens per window, and
        # the k-mers bridging two windows belong to neither.
        chosen_contig_indices = set(chosen_contig_indices)
        tokens, window_num_per_contig = [], []
        for contig_id, (contig_name, seq) in enumerate(read_fasta_file(fasta_file_path=file_path)):

            if contig_id not in chosen_contig_indices:
                continue

            window_num = len(seq) // window_len
            if window_num < 2:
                continue

            # Split the bases that do not fill a window between the two ends of the contig
            start = (len(seq) - window_num * window_len) // 2
            for window_id in range(window_num):
                window_start = start + window_id * window_len
                tokens.append(self.__tokenizer.encode_tokens(seq[window_start:window_start + window_len]))

            window_num_per_contig.append(window_num)

        self.__contig_num = len(window_num_per_contig)
        assert self.__contig_num > 0, \
            f"No contig holds two windows of {window_len} bases! Lower --window_len, or --min_contig_len."

        # The tokens of every window, one window after the other
        self.__tokens = torch.from_numpy(np.concatenate(tokens)).to(
            torch.int16 if tokenizer.get_vocab_size() <= torch.iinfo(torch.int16).max else torch.int32
        )
        self.__window_num = sum(window_num_per_contig)
        # Where the tokens of each window start in '__tokens', and the offsets used to read a window out of it
        self.__window_token_start = torch.arange(self.__window_num, dtype=torch.long) * self.__token_num
        self.__token_offsets = torch.arange(self.__token_num, dtype=torch.long)

        ## Step 4: Index the windows of each contig, to draw the positive pairs from
        # '__contig_of_pos' holds the contig of each positive pair, repeated as many times as the pairs it gives, and
        # '__window_num_of_pos' and '__first_window_of_pos' the number of windows of that contig and the index of its
        # first window in the window list.
        window_num_per_contig = torch.as_tensor(window_num_per_contig, dtype=torch.long)
        first_window_per_contig = torch.cumsum(window_num_per_contig, dim=0) - window_num_per_contig
        pos_num_per_contig = window_num_per_contig // 2
        self.__num_pos = int(pos_num_per_contig.sum())
        self.__window_num_of_pos = torch.repeat_interleave(window_num_per_contig, pos_num_per_contig)
        self.__first_window_of_pos = torch.repeat_interleave(first_window_per_contig, pos_num_per_contig)

        ## Step 5: Draw the positive and the negative pairs
        self.__num_neg = self.__num_pos * self.__neg_sample_per_pos
        self.resample_negatives()

        if verbose:
            print(f"\t- {self.__window_num} windows were cut out of {self.__contig_num} contigs.")
            print(f"\t- For training, {self.__num_pos} positive pairs were constructed.")
            print(f"\t- For training, {self.__num_neg} negative pairs were constructed.")
            print(f"\t- Completed in {time.time() - init_time:.2f} seconds.")

    def resample_negatives(self):
        """
        Draw the windows of the positive pairs and the negative pairs again, and rebuild the pair indices and labels.
        The training loop calls this at the beginning of each epoch (see resamples_pairs_each_epoch).

        The two windows of a positive pair are two distinct windows of one contig, and a negative pair is two windows
        drawn uniformly among all of the windows, as in PairDataset's 'default' sampling. A negative pair can therefore
        be two windows of the same contig, which PairDataset can draw as well; with many contigs it is rare.
        """
        # Two distinct windows of the contig of each positive pair. The second is drawn among the windows other than
        # the first one, by drawing an offset of 1 or more and wrapping it around, as PairDataset does for the
        # 'semibin2' negative pairs.
        window_num = self.__window_num_of_pos
        first = (torch.rand(self.__num_pos, generator=self.__generator) * window_num).to(torch.long)
        first = torch.minimum(first, window_num - 1)
        offset = (torch.rand(self.__num_pos, generator=self.__generator) * (window_num - 1)).to(torch.long)
        offset = torch.minimum(offset, window_num - 2)
        second = (first + 1 + offset) % window_num
        pos_indices = torch.vstack((self.__first_window_of_pos + first, self.__first_window_of_pos + second))

        # Two windows drawn uniformly among all of the windows
        neg_indices = torch.vstack((
            torch.randint(self.__window_num, (self.__num_neg,), generator=self.__generator),
            torch.randint(self.__window_num, (self.__num_neg,), generator=self.__generator),
        ))

        # Concatenate the positive and negative indices
        self.__indices = torch.hstack((pos_indices, neg_indices))
        self.__labels = torch.hstack((
            torch.ones((pos_indices.shape[1],), dtype=torch.float),
            torch.zeros((neg_indices.shape[1],), dtype=torch.float))
        )

    def resamples_pairs_each_epoch(self):
        """
        Return whether the training loop should call resample_negatives at the beginning of each epoch, which it should:
        the windows of the positive pairs are drawn again as well, which is also how the windows of a contig other than
        the ones drawn first are used at all.
        """
        return True

    def __len__(self):
        """
        Return the number of pairs, positive and negative
        """
        return self.__indices.shape[1]

    def __getitem__(self, idx):
        """
        Return a pair of windows and its label, or a batch of them
        Arguments:
            idx: Index of the pair, or a list of B indices for a batch. The positive pairs come first, then the
                negative pairs.
        Returns:
            The token ids of the first and the second window, each a tensor of shape B x (window_len - k + 1), and the
            label of the pair (1: positive, 0: negative), a tensor of shape B
        """
        idx = torch.as_tensor(idx, dtype=torch.long).reshape(-1)

        return self.__window_tokens(self.__indices[0, idx]), self.__window_tokens(self.__indices[1, idx]), \
            self.__labels[idx]

    def __window_tokens(self, window_indices: torch.Tensor):
        """
        Read the token ids of the given windows out of '__tokens'
        Arguments:
            window_indices: Indices of B windows
        Returns:
            Their token ids, a tensor of shape B x (window_len - k + 1)
        """
        token_indices = self.__window_token_start[window_indices].unsqueeze(1) + self.__token_offsets.unsqueeze(0)

        return self.__tokens[token_indices].to(torch.long)

    def get_window_len(self):
        """
        Return the length of a window in bases
        """
        return self.__window_len

    def get_token_num(self):
        """
        Return the number of tokens of a window, i.e. the sequence length the encoder reads
        """
        return self.__token_num

    def get_vocab_size(self):
        """
        Return the number of token ids, i.e. the size of the embedding table of the model
        """
        return self.__tokenizer.get_vocab_size()

    def get_window_num(self):
        """
        Return the number of windows the contigs were cut into
        """
        return self.__window_num
