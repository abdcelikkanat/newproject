import os
import itertools
import subprocess
import tempfile
import multiprocessing


# TIGRFAM profiles of 107 bacterial single-copy marker genes, taken from SemiBin2 (MIT license)
MARKER_HMM_PATH = os.path.join(os.path.dirname(__file__), "data", "marker.hmm")
# Some profiles in marker.hmm describe the same gene, so they are merged (111 profiles -> 107 marker genes)
_MERGED_MARKERS = {"TIGR00388": "TIGR00389", "TIGR00471": "TIGR00472", "TIGR00408": "TIGR00409", "TIGR02386": "TIGR02387"}
NUM_SINGLE_COPY_MARKERS = 107


def default_process_num():
    """
    How many processes to run when the caller asks for -1.

    os.cpu_count() counts every core of the machine, which on a cluster node is far more than a job is given: the
    nodes here hold 256 to 288 cores, so an ORF finder forking one process per core inside a 16 CPU allocation runs
    hundreds of workers and is killed for using more memory than the job asked for. The allocation is read first, and
    the cores this process is allowed on second, both of which Slurm sets.
    """
    allocated = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if allocated.isdigit() and int(allocated) > 0:
        return int(allocated)
    if hasattr(os, 'sched_getaffinity'):
        return max(len(os.sched_getaffinity(0)), 1)
    return os.cpu_count() or 1


def run_prodigal(contigs: dict, output_faa_path: str, num_process: int = 1):
    """
    Predict the genes of the contigs with prodigal, running one process per chunk of the contigs
    Arguments:
        contigs: A dictionary mapping the contig names to their sequences
        output_faa_path: Output file path for the predicted protein sequences
        num_process: Number of prodigal processes to run in parallel
    """
    # Split the contigs into chunks of similar total length, assigning the longest contigs first to the lightest chunk
    chunks, chunk_lens = [[] for _ in range(num_process)], [0] * num_process
    for contig_name in sorted(contigs, key=lambda name: len(contigs[name]), reverse=True):
        lightest = chunk_lens.index(min(chunk_lens))
        chunks[lightest].append(contig_name)
        chunk_lens[lightest] += len(contigs[contig_name])

    with tempfile.TemporaryDirectory() as temp_dir:

        # Write each chunk into a separate fasta file and start a prodigal process for it
        processes, faa_paths = [], []
        for i, chunk in enumerate(chunk for chunk in chunks if chunk):
            fasta_path, faa_path = os.path.join(temp_dir, f"chunk_{i}.fna"), os.path.join(temp_dir, f"chunk_{i}.faa")
            with open(fasta_path, "w") as f:
                for contig_name in chunk:
                    f.write(f">{contig_name}\n{contigs[contig_name]}\n")
            # -p meta: gene prediction for the metagenomic sequences, -q: quiet mode, -m: do not build genes across
            # runs of N (as SemiBin2 does), -o: the gene coordinates (unused)
            processes.append(subprocess.Popen(
                ["prodigal", "-i", fasta_path, "-a", faa_path, "-p", "meta", "-q", "-m", "-o", os.devnull],
                stderr=subprocess.PIPE, universal_newlines=True
            ))
            faa_paths.append(faa_path)

        # Wait for all processes to finish
        for process in processes:
            _, stderr = process.communicate()
            if process.returncode != 0:
                raise Exception(f"Error while running prodigal: {stderr}")

        # Merge the predicted protein sequences of the chunks
        with open(output_faa_path, "w") as output_file:
            for faa_path in faa_paths:
                with open(faa_path) as f:
                    output_file.write(f.read())

# The fast-naive ORF finder, SemiBin2's default (SemiBin/naive_orffinder.py, MIT license): an ORF runs from a start codon
# to the next in-frame stop codon, is longer than 90 bp and has only A, C, G and T. ORFs cut by the start or the end of
# the contig are kept as well.
_START_CODONS, _STOP_CODONS = ("ATG", "GTG", "TTG"), ("TAA", "TAG", "TGA")
_MIN_ORF_LEN = 90
_COMPLEMENT = str.maketrans("ATGC", "TACG")
_CODON2AA = {
    a + b + c: aa for (a, b, c), aa in zip(
        itertools.product("TCAG", repeat=3), "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
    )
}


def _is_acgt(seq: str):
    return set(seq) <= set("ACGT")


def _find_orfs_forward(seq: str):
    """
    Find the ORFs on the forward strand of an upper-case sequence, as (start, end) positions
    """
    # The start position of the open ORF in each frame (-1: none). ORFs cut by the start of the sequence are open from
    # the beginning.
    orf_start = [0, 1, 2]
    orfs = []
    positions = sorted(
        i for codon in _START_CODONS + _STOP_CODONS for i in _find_all(seq, codon)
    )
    for i in positions:
        frame, codon = i % 3, seq[i:i + 3]
        if codon in _START_CODONS and orf_start[frame] == -1:
            orf_start[frame] = i
        if codon in _STOP_CODONS and orf_start[frame] != -1:
            if i - orf_start[frame] > _MIN_ORF_LEN and _is_acgt(seq[orf_start[frame]:i + 3]):
                orfs.append((orf_start[frame], i + 3))
            orf_start[frame] = -1
    # The ORFs cut by the end of the sequence
    for frame in range(3):
        start = orf_start[frame]
        if start != -1 and len(seq) - start > _MIN_ORF_LEN and _is_acgt(seq[start:]):
            orfs.append((start, len(seq) - (len(seq) - frame) % 3))

    return orfs


def _find_all(seq: str, pattern: str):
    """
    Return all (possibly overlapping) positions of a pattern in a sequence
    """
    positions, i = [], seq.find(pattern)
    while i >= 0:
        positions.append(i)
        i = seq.find(pattern, i + 1)
    return positions


def _naive_orfs_fasta(name_seq: tuple):
    """
    Return the protein sequences of the ORFs of a contig on both strands in fasta format, named as
    "<contig name>_<ORF index>" like prodigal does
    """
    name, seq = name_seq
    seq = seq.upper()
    seq_rc = seq[::-1].translate(_COMPLEMENT)
    orfs = [(start, end, False) for start, end in _find_orfs_forward(seq)]
    # The ORFs on the reverse strand, in forward strand coordinates and in the forward strand order
    orfs += [(len(seq) - end, len(seq) - start, True) for start, end in _find_orfs_forward(seq_rc)][::-1]

    records = []
    for i, (start, end, is_rc) in enumerate(orfs):
        orf_seq = seq[start:end].translate(_COMPLEMENT)[::-1] if is_rc else seq[start:end]
        protein = "".join(_CODON2AA.get(orf_seq[j:j + 3], "X") for j in range(0, len(orf_seq), 3))
        records.append(f">{name}_{i} {start}-{end} {'-1' if is_rc else '+1'}\n{protein}\n")

    return "".join(records)


def run_naive_orf_finder(contigs: dict, output_faa_path: str, num_process: int = 1):
    """
    Predict the ORFs of the contigs with the fast-naive ORF finder of SemiBin2
    Arguments:
        contigs: A dictionary mapping the contig names to their sequences
        output_faa_path: Output file path for the protein sequences of the ORFs
        num_process: Number of processes (at most 24, as in SemiBin2)
    """
    with open(output_faa_path, "w") as output_file:
        if num_process == 1:
            for name_seq in contigs.items():
                output_file.write(_naive_orfs_fasta(name_seq))
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(processes=min(num_process, 24)) as pool:
                for records in pool.imap(_naive_orfs_fasta, contigs.items(), chunksize=8):
                    output_file.write(records)


def run_hmmsearch(faa_path: str, output_domtblout_path: str, num_process: int = 1, hmm_path: str = MARKER_HMM_PATH):
    """
    Search the marker gene profiles in the predicted protein sequences
    Arguments:
        faa_path: Input file path of the predicted protein sequences
        output_domtblout_path: Output file path of the per-domain hits table
        num_process: Number of CPUs used by hmmsearch
        hmm_path: Input file path of the marker gene profiles
    """
    # --cut_tc: use the trusted cutoffs of the profiles, --noali/-o: skip the human-readable output
    process = subprocess.run(
        ["hmmsearch", "--domtblout", output_domtblout_path, "--cut_tc", "--cpu", str(num_process), "--noali",
         "-o", os.devnull, hmm_path, faa_path],
        stderr=subprocess.PIPE, universal_newlines=True
    )
    if process.returncode != 0:
        raise Exception(f"Error while running hmmsearch: {process.stderr}")

def parse_hmmsearch(domtblout_path: str, min_coverage: float = 0.4):
    """
    Get the marker genes found on each contig from the hmmsearch output
    Arguments:
        domtblout_path: Input file path of the per-domain hits table
        min_coverage: Minimum fraction of the profile that a hit must cover
    Returns:
        A dictionary mapping the contig names to the set of marker genes found on them
    """
    contig2markers = dict()
    with open(domtblout_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            # The columns: 0 the ORF name, 3 the profile name, 5 the profile length, 15-16 the profile alignment span
            fields = line.split()
            orf_name, marker, marker_len = fields[0], fields[3], int(fields[5])
            marker_start, marker_end = int(fields[15]), int(fields[16])
            # Skip the hits covering only a small part of the profile
            if (marker_end - marker_start) / marker_len <= min_coverage:
                continue
            # Prodigal names the ORFs as "<contig name>_<ORF index>"
            contig_name = orf_name.rsplit("_", 1)[0]
            contig2markers.setdefault(contig_name, set()).add(_MERGED_MARKERS.get(marker, marker))

    return contig2markers

def get_contig_markers(contigs: dict, output_dir: str, num_process: int = -1, orf_finder: str = "fast-naive",
                       reuse: bool = False):
    """
    Find the single-copy marker genes on each contig
    Arguments:
        contigs: A dictionary mapping the contig names to their sequences
        output_dir: Output directory for the predicted protein sequences and the hmmsearch hits
        num_process: Number of processes used by the ORF finder and hmmsearch (-1: the CPUs the job was given)
        orf_finder: 'fast-naive' (SemiBin2's default) or 'prodigal'
        reuse: Parse the genes and the hits already in 'output_dir' instead of finding them again
    Returns:
        A dictionary mapping the contig names to the set of marker genes found on them
    """
    if num_process == -1:
        num_process = default_process_num()

    faa_path, domtblout_path = os.path.join(output_dir, "genes.faa"), os.path.join(output_dir, "markers.domtblout")

    # The marker genes are read off the contigs alone, so they are the same for every model and every epoch binned
    # from one assembly: with 'reuse' the files of an earlier run are parsed again instead of being written anew. The
    # caller is responsible for the two having been found on the same contigs, which evaluate.py checks with a
    # manifest before it passes reuse.
    if reuse and os.path.exists(faa_path) and os.path.exists(domtblout_path):
        return parse_hmmsearch(domtblout_path=domtblout_path)

    if orf_finder == "fast-naive":
        run_naive_orf_finder(contigs=contigs, output_faa_path=faa_path, num_process=num_process)
    elif orf_finder == "prodigal":
        run_prodigal(contigs=contigs, output_faa_path=faa_path, num_process=num_process)
    else:
        raise ValueError(f"Unknown ORF finder: {orf_finder}")
    run_hmmsearch(faa_path=faa_path, output_domtblout_path=domtblout_path, num_process=num_process)

    return parse_hmmsearch(domtblout_path=domtblout_path)
