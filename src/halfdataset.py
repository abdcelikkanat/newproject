import time
import random
import torch
import numpy as np
from src.utils import set_seed, read_fasta_file
from torch.utils.data import Dataset


class HalfDataset(Dataset):
    def __init__(
            self, file_path, tokenizer, window_len=512, min_contig_len=0, max_contig_num=0, neg_sample_per_pos=200,
            windows_per_half=32, input_type='fasta', seed=0, verbose=True
    ):
        """
        Read the contigs of a fasta file and hold each of them as its two halves, each half as the sequence of its
        windows of 'window_len' bases. The positive pair of a contig is its two halves, as in PairDataset, and a
        fragment is read whole rather than through a single window of it: SpectralModel averages the band magnitudes
        over the windows of a half, so every base of the half enters its embedding.

        This is the pairing the notes describe, against the one of WindowDataset, which pairs a single window with
        another single window of the same contig. The windows are an internal step of encoding one half here, not a
        subsample of it.

        A half longer than 'windows_per_half' windows is read through that many of its windows, drawn again at each
        epoch (see resample_negatives): the halves of an assembly differ in length by three orders of magnitude, and
        padding every half in a batch to the longest would spend most of the work on padding. A half of at most that
        many windows is read whole.

        A negative pair is two halves drawn uniformly among all of the halves, as in PairDataset's 'default' sampling.
        Each negative pair costs as much to encode as a positive one, so 'neg_sample_per_pos' multiplies the cost of
        an epoch; the default of 200 that the k-mer profile model uses is far too large here.
        Arguments:
            file_path: Path of the input file of contigs
            tokenizer: A KmerTokenizer, numbering the k-mers of a window
            window_len: Length of a window in bases. It must be larger than k
            min_contig_len: Contigs shorter than this are not used
            max_contig_num: If positive, the number of contigs sampled from the file (0: all contigs)
            neg_sample_per_pos: Negative pairs per positive pair
            windows_per_half: The most windows a half is read through (0: all of them, which pads to the longest half)
            input_type: Format of the input file, only 'fasta' is supported
            seed: Seed of the random contig sampling, of the windows of a half and of the negative pairs
            verbose: Print information about the data and the constructed halves
        """
        self.__tokenizer = tokenizer
        self.__window_len = window_len
        self.__neg_sample_per_pos = neg_sample_per_pos
        self.__windows_per_half = windows_per_half
        self.__token_num = window_len - tokenizer.get_k() + 1
        self.__unk_token_id = tokenizer.get_unk_token_id()

        set_seed(seed)
        self.__generator = torch.Generator().manual_seed(seed)

        if verbose:
            print(f"+ Reading the input file.")
            print(f"\t- File path: {file_path}")
            print(f"\t- File type: {input_type}")
            print(f"\t- Window length: {window_len} bases ({self.__token_num} tokens of {tokenizer.get_k()}-mers)")
            print(f"\t- Minimum contig length: {min_contig_len}")
            print(f"\t- Maximum number of contigs: {max_contig_num}")
            print(f"\t- Windows per half: {windows_per_half if windows_per_half > 0 else 'all'}")
            init_time = time.time()

        assert input_type in ['fasta'], "Input type must be fasta!"
        assert window_len > tokenizer.get_k(), \
            f"The window length ({window_len}) must be larger than k ({tokenizer.get_k()})!"

        ## Step 1: Choose the contigs, as PairDataset and WindowDataset do
        contig_lens = [len(seq) for _, seq in read_fasta_file(fasta_file_path=file_path)]
        contig_num = len(contig_lens)
        if max_contig_num > contig_num:
            raise ValueError(
                f"The maximum number of contigs ({max_contig_num}) is larger than the number of contigs in the file "
                f"({contig_num}). Set it to {contig_num} or less, or to 0 to use all contigs."
            )
        if max_contig_num > 0:
            chosen_contig_indices = random.sample(range(contig_num), max_contig_num)
            chosen_contig_indices.sort()
        else:
            chosen_contig_indices = list(range(contig_num))
        chosen_contig_indices = {idx for idx in chosen_contig_indices if contig_lens[idx] >= min_contig_len}

        ## Step 2: Cut each half into windows and number their k-mers
        # The tokens of the windows are stored one after the other, so that a window is a slice of '__tokens'. Only
        # the contigs whose two halves each hold a window are used, a shorter one having no positive pair.
        tokens, window_num_per_half = [], []
        for contig_id, (contig_name, seq) in enumerate(read_fasta_file(fasta_file_path=file_path)):

            if contig_id not in chosen_contig_indices:
                continue

            # The two halves of the contig, as PairDataset splits them
            middle = len(seq) // 2
            halves = (seq[:middle], seq[middle:])
            if any(len(half) // window_len < 1 for half in halves):
                continue

            for half in halves:
                window_num = len(half) // window_len
                # The bases that do not fill a window are split between the two ends of the half
                start = (len(half) - window_num * window_len) // 2
                for window_id in range(window_num):
                    window_start = start + window_id * window_len
                    tokens.append(self.__tokenizer.encode_tokens(half[window_start:window_start + window_len]))
                window_num_per_half.append(window_num)

        self.__half_num = len(window_num_per_half)
        assert self.__half_num > 0, (
            f"No contig holds a window of {window_len} bases in each of its halves! Lower --window_len, or "
            f"--min_contig_len."
        )

        self.__tokens = torch.from_numpy(np.concatenate(tokens)).to(
            torch.int16 if tokenizer.get_vocab_size() <= torch.iinfo(torch.int16).max else torch.int32
        )
        self.__window_num = sum(window_num_per_half)
        self.__window_token_start = torch.arange(self.__window_num, dtype=torch.long) * self.__token_num
        self.__token_offsets = torch.arange(self.__token_num, dtype=torch.long)

        # Where the windows of each half begin, and how many it holds
        self.__window_num_per_half = torch.as_tensor(window_num_per_half, dtype=torch.long)
        self.__first_window_per_half = (
            torch.cumsum(self.__window_num_per_half, dim=0) - self.__window_num_per_half
        )
        # The halves of a contig are next to each other, so the positive pairs are (0, 1), (2, 3), and so on
        self.__num_pos = self.__half_num // 2
        self.__num_neg = self.__num_pos * self.__neg_sample_per_pos
        # The most windows read out of a half, which is how wide a batch is
        self.__slot_num = int(self.__window_num_per_half.max()) if windows_per_half <= 0 else min(
            windows_per_half, int(self.__window_num_per_half.max())
        )

        ## Step 3: Draw the windows of each half and the negative pairs
        self.resample_negatives()

        if verbose:
            print(f"\t- {self.__window_num} windows were cut out of {self.__half_num} halves "
                  f"({self.__num_pos} contigs).")
            print(f"\t- A half is read through at most {self.__slot_num} of its windows.")
            print(f"\t- For training, {self.__num_pos} positive pairs were constructed.")
            print(f"\t- For training, {self.__num_neg} negative pairs were constructed.")
            print(f"\t- Completed in {time.time() - init_time:.2f} seconds.")

    def resample_negatives(self):
        """
        Draw the windows read out of each half and the negative pairs again, and rebuild the pair indices and labels.
        The training loop calls this at the beginning of each epoch (see resamples_pairs_each_epoch), which is how the
        windows of a half beyond the ones drawn first are used at all.
        """
        # The windows read out of each half. A half of at most 'slot_num' windows gives all of them, the slots left
        # over being marked by -1. A longer one is cut into 'slot_num' blocks of equal size and one window is drawn
        # from each, which keeps the windows distinct and spreads them over the half rather than leaving its middle
        # or its ends to chance.
        half_num, slots = self.__half_num, self.__slot_num
        slot = torch.arange(slots, dtype=torch.long)
        window_num = self.__window_num_per_half.unsqueeze(1)

        block_start = (slot * window_num) // slots
        block_len = (((slot + 1) * window_num) // slots - block_start).clamp(min=1)
        drawn = torch.rand(half_num, slots, generator=self.__generator)
        stratified = block_start + (drawn * block_len).to(torch.long).clamp(max=block_len - 1)

        # A half with no more windows than slots is read whole, in order
        every_window = torch.where(slot < window_num, slot.expand(half_num, slots), -1)
        chosen = torch.where(window_num > slots, stratified, every_window)

        # Index the windows of the half, and mark the empty slots
        self.__half_windows = torch.where(chosen >= 0, self.__first_window_per_half.unsqueeze(1) + chosen, -1)

        # The two halves of a contig
        pos_indices = torch.vstack((
            torch.arange(self.__num_pos, dtype=torch.long) * 2,
            torch.arange(self.__num_pos, dtype=torch.long) * 2 + 1,
        ))
        # Two halves drawn uniformly among all of the halves
        neg_indices = torch.vstack((
            torch.randint(half_num, (self.__num_neg,), generator=self.__generator),
            torch.randint(half_num, (self.__num_neg,), generator=self.__generator),
        ))

        self.__indices = torch.hstack((pos_indices, neg_indices))
        self.__labels = torch.hstack((
            torch.ones((pos_indices.shape[1],), dtype=torch.float),
            torch.zeros((neg_indices.shape[1],), dtype=torch.float),
        ))

    def resamples_pairs_each_epoch(self):
        """
        Return whether the training loop should call resample_negatives at the beginning of each epoch, which it
        should: the windows read out of each half are drawn again as well
        """
        return True

    def __len__(self):
        """
        Return the number of pairs, positive and negative
        """
        return self.__indices.shape[1]

    def __getitem__(self, idx):
        """
        Return a pair of halves and its label, or a batch of them
        Arguments:
            idx: Index of the pair, or a list of B indices for a batch. The positive pairs come first.
        Returns:
            The token ids of the windows of the first and of the second half, each a tensor of shape
            B x slot_num x (window_len - k + 1), and the label of the pair, a tensor of shape B. A slot that the half
            does not fill is a window of UNK tokens, which the encoder leaves out of the average over the windows.
        """
        idx = torch.as_tensor(idx, dtype=torch.long).reshape(-1)

        return self.__half_tokens(self.__indices[0, idx]), self.__half_tokens(self.__indices[1, idx]), \
            self.__labels[idx]

    def __half_tokens(self, half_indices: torch.Tensor):
        """
        Read the token ids of the windows of the given halves out of '__tokens'
        Arguments:
            half_indices: Indices of B halves
        Returns:
            Their token ids, a tensor of shape B x slot_num x (window_len - k + 1), the slots the half does not fill
            holding UNK tokens
        """
        windows = self.__half_windows[half_indices]
        used = windows >= 0
        token_indices = (
            self.__window_token_start[windows.clamp(min=0)].unsqueeze(-1) + self.__token_offsets
        )
        tokens = self.__tokens[token_indices].to(torch.long)

        return torch.where(used.unsqueeze(-1), tokens, self.__unk_token_id)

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
        Return the number of windows the halves were cut into
        """
        return self.__window_num

    def get_half_num(self):
        """
        Return the number of halves, i.e. twice the number of contigs used
        """
        return self.__half_num

    def get_slot_num(self):
        """
        Return the most windows a half is read through, i.e. the width of a batch
        """
        return self.__slot_num
