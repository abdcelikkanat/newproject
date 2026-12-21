import itertools
import numpy as np
from src.utils import read_fasta_file


# The order the k-mers are numbered in, which is the order of the feature columns. Each counting method follows the
# implementation it reproduces, so that our features line up with theirs column by column, and a model they trained
# can be used with our features: SemiBin2 numbers its canonical k-mers over A, T, G, C, and UncertainGen numbers all
# of the k-mers over A, C, G, T (the KmerConverter of https://github.com/abdcelikkanat/uncertaingen). Which k-mer a
# column holds does not matter for training a model from scratch, only for comparing with those implementations.
_LETTERS = {'canonical': ['A', 'T', 'G', 'C'], 'uncanonical': ['A', 'C', 'G', 'T']}
_BASE_COMPLEMENT = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

class KmerTokenizer:
    def __init__(self, k, counting_method = "canonical"):

        assert counting_method in _LETTERS, f"Invalid counting method: {counting_method}"

        # Define the letters, k-mer size, and the base complement
        self.__k = k
        # Define the k-mers
        self.__kmer2id = dict()
        kmers_num = 0
        for kmer in itertools.product(_LETTERS[counting_method], repeat=self.__k):
            kmer = "".join(kmer)
            if kmer not in self.__kmer2id:
                self.__kmer2id[kmer] = kmers_num

                if counting_method == "canonical":
                    # If kmer is not in the list, then its k-mer isn't as well.
                    kmer_reverse_complement = "".join(map(_BASE_COMPLEMENT.get, reversed(kmer)))
                    self.__kmer2id[kmer_reverse_complement] = kmers_num

                # Increment the k-mers count by 1
                kmers_num += 1

        # Set the k-mer count
        self.__kmers_num = kmers_num

        # Lookup tables for encode_tokens, which numbers the k-mers of a sequence without counting them.
        # '__base2digit' maps a nucleotide to its index in _LETTERS (255: not a standard nucleotide), so that a k-mer
        # read left to right is a base-4 number, and '__index_lut' maps that number to the k-mer id. The second table is
        # the identity for the uncanonical method, and folds each k-mer onto its reverse complement for the canonical
        # one.
        self.__base2digit = np.full(256, 255, dtype=np.uint8)
        for digit, letter in enumerate(_LETTERS[counting_method]):
            self.__base2digit[ord(letter)] = digit
        self.__index_lut = np.asarray(
            [self.__kmer2id["".join(kmer)] for kmer in itertools.product(_LETTERS[counting_method], repeat=self.__k)],
            dtype=np.int64,
        )

    def get_k(self):
        return self.__k

    def get_kmers_num(self):
        return self.__kmers_num

    def get_unk_token_id(self):
        """
        Return the id of the UNK token, the k-mers holding a non-standard nucleotide (see encode_tokens)
        """
        return self.__kmers_num

    def get_vocab_size(self):
        """
        Return the number of token ids encode_tokens can return, i.e. the k-mers plus the UNK token
        """
        return self.__kmers_num + 1

    def encode(self, seq:str, normalized:bool=True, pseudocount:float=0.):
        """
        Count the k-mers of a sequence. k-mers with non-standard nucleotides are skipped, as in SemiBin2.
        Arguments:
            seq: An upper-case DNA sequence
            normalized: Divide the counts by their sum
            pseudocount: Value added to every count before normalizing
        """
        # TODO: Decide how to handle the non-standard nucleotides
        kmer2id = [
            self.__kmer2id[seq[i:i + self.__k]] for i in range(len(seq) - self.__k + 1)
            if seq[i:i + self.__k] in self.__kmer2id
        ]

        kmer_feature = np.bincount(np.asarray(kmer2id, dtype=np.int64), minlength=self.__kmers_num)
        if pseudocount:
            kmer_feature = kmer_feature + pseudocount

        if normalized:
            kmer_feature = kmer_feature / kmer_feature.sum()

        return kmer_feature

    def encode_tokens(self, seq:str):
        """
        Number the k-mers of a sequence with stride 1, keeping their order: token t is the k-mer starting at offset t,
        so a sequence of n bases gives n - k + 1 tokens and two neighbouring tokens share k - 1 bases.

        Unlike 'encode', which counts the k-mers and skips the ones holding a non-standard nucleotide, no token is
        dropped here: such a k-mer becomes the UNK token (get_unk_token_id). Dropping it would splice two k-mers that
        are not neighbours in the genome together and shift every offset after it, and the offsets between the tokens
        are what the positional part of the attention encoder reads (see notes/attention_model.tex).
        Arguments:
            seq: An upper-case DNA sequence
        Returns:
            The token ids, an array of length max(len(seq) - k + 1, 0)
        """
        k, token_num = self.__k, len(seq) - self.__k + 1
        if token_num <= 0:
            return np.empty(0, dtype=np.int64)

        # Read the sequence as the indices of its nucleotides in _LETTERS (255: not a standard nucleotide)
        digits = self.__base2digit[np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)]

        # Read every k-mer as a base-4 number, and mark the ones holding a non-standard nucleotide. Shifted slices of
        # the sequence are used instead of a sliding window, so that only k arrays of the output length are built.
        index = np.zeros(token_num, dtype=np.int64)
        standard = np.ones(token_num, dtype=bool)
        for offset in range(k):
            window = digits[offset:offset + token_num]
            standard &= window != 255
            index = index * 4 + np.where(window == 255, 0, window)

        # Map the base-4 numbers to the k-mer ids, and the k-mers with a non-standard nucleotide to the UNK token
        return np.where(standard, self.__index_lut[index], self.get_unk_token_id())

    # def seq2kmer_feature(self, seq:list, normalized:bool=True):
    #
    #     # TODO: Decide how to handle the non-standard nucleotides
    #     kmer2id = [
    #         self.__kmer2id[seq[i:i + self.__k]] for i in range(len(seq) - self.__k + 1)
    #         if seq[i:i + self.__k] in self.__kmer2id
    #     ]
    #
    #     kmer_profile = np.bincount(kmer2id, minlength=self.__kmers_num)
    #
    #     if normalized:
    #         kmer_profile = kmer_profile / kmer_profile.sum()
    #
    #     return kmer_profile
    #
    # def fasta_file_to_kmer_feature_pairs(self, fasta_file, normalized:bool=True):
    #
    #     identifiers, features = [], []
    #
    #     for seq_identifier, seq in read_fasta_file(fasta_file):
    #
    #         half_len = len(seq) // 2
    #         seq_left, seq_right = seq[:half_len], seq[half_len:]
    #
    #         left_features = self.seq2kmer_feature(seq_left, normalized=normalized)
    #         right_features = self.seq2kmer_feature(seq_right, normalized=normalized)
    #
    #         identifiers.append(seq_identifier + "_left")
    #         features.append(left_features)
    #         identifiers.append(seq_identifier + "_right")
    #         features.append(right_features)
    #
    #     return identifiers, features