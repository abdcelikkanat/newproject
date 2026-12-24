import os
import json
import hashlib
import time
import argparse
import numpy as np
import pandas as pd
import torch
from src.model import load_model, embed_sequence_windows, WINDOW_ARCHITECTURES
from src.tokenizer import KmerTokenizer
from sklearn.cluster import DBSCAN
from sklearn.neighbors import kneighbors_graph, sort_graph_by_row_values
from src.utils import read_fasta_file, compute_coverage
from evaluation import markers
from evaluation import bin_selection
from evaluation import species_binning





def load_model_and_tokenizer(args):
    """
    Load the model, and resolve the settings it was trained with: the ones given on the command line win, the
    saved ones are used otherwise, and the models saved before the settings were recorded fall back to the
    previous defaults of this script.
    Returns:
        The model, a KmerTokenizer built from its settings, and the settings ('k', 'kmer_counting_method',
        'kmer_pseudocount' and 'distance')
    """
    # Load the model
    print(f"+ Loading model from {args.model_path}")
    model, training_settings = load_model(args.model_path)
    model.eval()

    # Use the settings the model was trained with, unless they are given. The models saved before the settings were
    # recorded fall back to the previous defaults of this script.
    print(f"+ Settings")
    previous_defaults = {'k': 4, 'kmer_counting_method': 'uncanonical', 'kmer_pseudocount': 1e-5, 'distance': 'mahalanobis'}
    settings = dict()
    for name, previous_default in previous_defaults.items():
        given, saved = getattr(args, name), training_settings.get(name)
        if given is not None:
            settings[name] = given
            if saved is not None and given != saved:
                print(f"\t- Warning: the model was trained with {name}={saved}, but --{name} {given} overrides it.")
        elif saved is not None:
            settings[name] = saved
        else:
            settings[name] = previous_default
            print(f"\t- Warning: the model file does not record {name}, so {previous_default} is assumed "
                  f"(give --{name} to change it).")
        print(f"\t- {name}: {settings[name]}")
    k, kmer_counting_method = settings['k'], settings['kmer_counting_method']
    kmer_pseudocount, distance = settings['kmer_pseudocount'], settings['distance']

    # The architecture, which the command line cannot override since the saved weights belong to one of them, and the
    # window length the encoder was trained with if it reads windows (see embed_sequence_windows)
    settings['architecture'] = training_settings.get('architecture', 'mlp')
    print(f"\t- architecture: {settings['architecture']}")
    if settings['architecture'] in WINDOW_ARCHITECTURES:
        settings['window_len'] = training_settings.get('window_len')
        if settings['window_len'] is None:
            raise ValueError(
                f"{args.model_path} holds a {settings['architecture']} encoder but does not record the window length "
                f"it was trained with, so the contigs cannot be cut as in training."
            )
        print(f"\t- window_len: {settings['window_len']}")

    # Define the tokenizer
    print(f"+ Defining tokenizer (counting method={kmer_counting_method})")
    tokenizer = KmerTokenizer(k=k, counting_method=kmer_counting_method)


    return model, tokenizer, settings


def check_shared_dir(shared_dir: str, contig_names: list, contig_lens, inputs: dict):
    """
    Record what the shared artefacts of a sample were computed from, or check that they still hold.

    The coverage values and the marker genes in a shared directory are reused without being recomputed, so a
    directory holding the artefacts of one sample must never be read for another, nor after the contigs kept have
    changed: a stale cache would be read as if it were this run's own and the bins would be wrong without anything
    failing. Everything the two steps depend on is therefore written beside them the first time and compared every
    time after, and a mismatch stops the run instead of being worked around.
    Arguments:
        shared_dir: The directory holding coverage.npz, genes.faa and markers.domtblout
        contig_names: The contigs kept, in FASTA order
        contig_lens: Their lengths
        inputs: The input paths and the settings the artefacts depend on
    """
    manifest_path = os.path.join(shared_dir, "manifest.json")
    manifest = {
        **inputs,
        "contig_num": len(contig_names),
        "total_bases": int(np.sum(contig_lens)),
        # The names themselves, so that a different set of contigs of the same count and length is caught too
        "contig_names_sha256": hashlib.sha256("\n".join(contig_names).encode()).hexdigest(),
    }

    if not os.path.exists(manifest_path):
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        return

    with open(manifest_path) as f:
        recorded = json.load(f)

    differing = sorted(
        key for key in set(manifest) | set(recorded) if manifest.get(key) != recorded.get(key)
    )
    if differing:
        raise ValueError(
            f"{shared_dir} holds the coverage values and marker genes of another run: "
            + "; ".join(f"{key} is {manifest.get(key)!r} here but {recorded.get(key)!r} there" for key in differing)
            + f". Give --shared_dir a directory of its own for this sample, or delete {shared_dir} to compute them "
              f"again."
        )


def run_long_read_binning(args, model, tokenizer, kmer_pseudocount, distance, architecture='mlp', window_len=None):
    """
    SemiBin2's long read binning of the contigs of an assembly: embed the contigs, cluster them together with
    their coverage, and select the bins using the single-copy marker genes (see the README).
    """
    contig_file_path = args.contig_file_path
    bam_file_path = args.bam_file_path
    output_dir = args.output_dir
    # Constraints
    min_contig_len = args.min_contig_len
    if min_contig_len is None:
        # SemiBin2's minimum contig length (SemiBin/utils.py:load_fasta): 1000 bp, or 2500 bp if the contigs of
        # 1000-2500 bp make up at least 'ratio' of the assembly
        total_len, len_1000_2500 = 0, 0
        for _, seq in read_fasta_file(fasta_file_path=contig_file_path):
            total_len += len(seq)
            if 1000 <= len(seq) <= 2500:
                len_1000_2500 += len(seq)
        min_contig_len = 1000 if len_1000_2500 / total_len < args.ratio else 2500
    print(f"+ Minimum contig length: {min_contig_len} bp")
    edge_len = args.edge_len
    # DBSCAN parameters
    dbscan_max_neighbors = args.dbscan_max_neighbors
    dbscan_min_samples = args.dbscan_min_samples
    dbscan_eps_values = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
    # Bin selection parameters
    bin_total_min_len = args.bin_total_min_len

    # If the output directory doesn't exist, create it
    os.makedirs(output_dir, exist_ok=True)

    # The coverage values and the marker genes are read off the contigs and the bam file alone, never off the model,
    # so they are the same for every epoch and every architecture binned from one sample: --shared_dir keeps them
    # outside the output directory and computes them once. Reusing them is only safe while the inputs they were
    # computed from are the same, which check_shared_dir verifies before anything is read back.
    shared_dir = args.shared_dir
    if shared_dir != "":
        os.makedirs(shared_dir, exist_ok=True)

    # Get the contig names and embeddings
    print(f"+ Reading the input fasta file and getting the embeddings of contigs.")
    init_time = time.time()
    contig_names, contig_lens, contig_embs, contig_seqs = [], [], [], dict()
    with torch.no_grad():
        for contig_name, seq in read_fasta_file(fasta_file_path=contig_file_path):

            # Skip the short contigs
            if len(seq) < min_contig_len:
                continue

            contig_names.append(contig_name)
            contig_lens.append(len(seq))
            contig_seqs[contig_name] = seq
            if architecture in WINDOW_ARCHITECTURES:
                # These encoders read windows of one length, so the contig is cut into windows as in training and the
                # embeddings of the windows are averaged
                contig_embs.append(embed_sequence_windows(
                    model=model, tokenizer=tokenizer, seq=seq, window_len=window_len
                ))
            else:
                kmer_feature = torch.from_numpy(
                    tokenizer.encode(seq, pseudocount=kmer_pseudocount)
                ).to(torch.float).unsqueeze(0)
                emb = model.forward(kmer_feature)
                contig_embs.append(torch.cat(emb, dim=1) if distance == "mahalanobis" else emb[0])

    contig_embs = torch.cat(contig_embs, dim=0)
    contig_lens = np.asarray(contig_lens)
    # Everything read back from the shared directory below must have been computed from these same contigs
    if shared_dir != "":
        check_shared_dir(
            shared_dir=shared_dir, contig_names=contig_names, contig_lens=contig_lens,
            inputs={
                "bam_file": os.path.abspath(bam_file_path), "edge_len": edge_len,
                "contig_file": os.path.abspath(contig_file_path), "min_contig_len": int(min_contig_len),
                "orf_finder": args.orf_finder,
            },
        )

    # Construct a pandas data frame for the embeddings
    if distance == "mahalanobis":
        _columns = [f"{name}_dim_{d}" for name in ["mean", "cov"] for d in range(contig_embs.shape[1]//2)]
    else:
        _columns = [f"dim_{d}" for d in range(contig_embs.shape[1])]
    contig_embs_df = pd.DataFrame(data=contig_embs.numpy(), index=contig_names, columns=_columns)
    print(f"\t- Done in {time.time() - init_time} seconds.")

    # Get the coverage features, indexed by the contig name
    print(f"+ Reading the bam file to calculating coverage values.")
    init_time = time.time()
    coverage_path = os.path.join(shared_dir, "coverage.npz") if shared_dir != "" else ""
    if coverage_path != "" and os.path.exists(coverage_path):
        # What compute_coverage returned for this bam, saved by an earlier run over the same sample
        cached = np.load(coverage_path, allow_pickle=False)
        bam_contig_names = [name for name in cached["names"]]
        contig_depth_means, contig_depth_vars = cached["means"], cached["vars"]
        print(f"\t- Read from {coverage_path}, the bam file being the one it was computed from.")
    else:
        bam_contig_names, contig_depth_means, contig_depth_vars = compute_coverage(
            bam_file_path=bam_file_path, edge_len=edge_len
        )
        if coverage_path != "":
            # float64 as compute_coverage returned it, so that reading it back changes no digit
            np.savez(
                coverage_path, names=np.asarray(bam_contig_names, dtype=np.str_),
                means=np.asarray(contig_depth_means, dtype=np.float64),
                vars=np.asarray(contig_depth_vars, dtype=np.float64),
            )
            print(f"\t- Written to {coverage_path} for the other epochs of this sample.")
    # As SemiBin2, add 1e-5 to the coverage values, so that the contigs with zero coverage are binned as well
    # (SemiBin/generate_coverage.py), and clip them before the log (SemiBin/long_read_cluster.py)
    depth_df = pd.DataFrame(
        data={
            "mean": np.log(np.clip(np.asarray(contig_depth_means) + 1e-5, 1e-6, None)),
            "var": np.log(np.clip(np.asarray(contig_depth_vars) + 1e-5, 1e-6, None)),
        },
        index=bam_contig_names
    )
    print(f"\t- Done in {time.time() - init_time} seconds.")

    # Match the features by the contig name: keep only contigs present in all inputs, in the FASTA order
    print(f"+ Contigs in the fasta file and the bam file are being matching.")
    init_time = time.time()
    embs = contig_embs_df.join(depth_df, how="inner")

    # Check whether there is any contig in the given fasta but doesn't appear in the bam file
    missing = contig_embs_df.index.difference(embs.index)
    if len(missing):
        raise ValueError(f"{len(missing)} contigs have no coverage information!")
    print(f"\t- Done in {time.time() - init_time} seconds.")

    # Build the clustering features
    print(f"+ Clustering started.")
    print(f"\t- Features for clustering is being constructed.")
    init_time = time.time()
    clustering_features = np.concatenate((contig_embs_df.to_numpy(), embs[["mean"]].to_numpy()), axis=1)

    # Build a sparse k-nearest neighbor distance graph so that DBSCAN does not need the full distance matrix
    print(f"\t- kNN distance graph is being constructed.")
    if distance == "mahalanobis":

        def custom_metric(x, y):

            assert x.ndim == 1, "It must be a vector!"

            x_mean, x_cov = x[:len(x) // 2], x[len(x) // 2:]
            y_mean, y_cov = y[:len(y) // 2], y[len(y) // 2:]

            return np.sqrt(((x_mean - y_mean) ** 2 / (x_cov + y_cov)).sum())


        # Reorder the columns as [mean embedding, log coverage, covariance embedding, 1]: custom_metric splits each
        # row in half, so the log coverage gets the variance 1
        _dim = (clustering_features.shape[1] -1 ) // 2
        emb_new = np.hstack((
            np.hstack(( clustering_features[:, :_dim], clustering_features[:, [-1]])),
            np.hstack(( clustering_features[:, _dim:-1], np.ones(shape=(clustering_features.shape[0], 1)) )),
        ))

        dist_matrix = kneighbors_graph(
            emb_new, n_neighbors=min(dbscan_max_neighbors, emb_new.shape[0] - 1),
            mode='distance', metric=custom_metric,
            n_jobs=-1
        )

    else:
        dist_matrix = kneighbors_graph(
            clustering_features, n_neighbors=min(dbscan_max_neighbors, clustering_features.shape[0] - 1),
            mode="distance", p=2,
            n_jobs=-1  # use all jobs
        )
    # Sort the neighbors of each row by distance once, instead of DBSCAN doing it for every eps value
    dist_matrix = sort_graph_by_row_values(dist_matrix, warn_when_not_sorted=False)

    # Run DBSCAN for each eps value, weighting each contig by its length
    print(f"\t- Running DBSCAN for different epsilon values.")
    clusterings = dict()
    for eps in dbscan_eps_values:
        print(f"\t\t- Current epsilon={eps}")
        labels = DBSCAN(eps=eps, min_samples=dbscan_min_samples, metric="precomputed", n_jobs=-1).fit(
            dist_matrix, sample_weight=contig_lens
        ).labels_
        clusterings[eps] = labels
        print(f"\t\t- {labels.max() + 1} clusters were found and {np.sum(labels == -1)} unclustered contigs")

    # Find the single-copy marker genes on each contig
    print(f"\t- Getting the single-copy marker genes.")
    init_time = time.time()
    contig2markers = markers.get_contig_markers(
        contigs=contig_seqs, output_dir=shared_dir if shared_dir != "" else output_dir,
        num_process=args.num_process, orf_finder=args.orf_finder, reuse=shared_dir != "",
    )
    contig_markers = [contig2markers.get(contig_name, set()) for contig_name in contig_names]
    print(f"\t\t- {sum(len(m) > 0 for m in contig_markers)} contigs have at least one marker gene")
    print(f"\t\t- Done in {time.time() - init_time} seconds.")

    # Select the bins from all clusterings using the marker genes
    print(f"\t- Bin selection started.")
    init_time = time.time()
    bins = bin_selection.select_bins(
        clusterings=clusterings, contig_lens=contig_lens,
        contig_markers=contig_markers, bin_total_min_len=bin_total_min_len
    )
    print(f"\t\t- {len(bins)} bins are selected")
    print(f"\t\t- Done in {time.time() - init_time} seconds.")

    # Save the bins as fasta files and the bin of each contig
    print(f"+ Saving the output bins.")
    init_time = time.time()
    bins_dir = os.path.join(output_dir, "bins")
    os.makedirs(bins_dir, exist_ok=True)
    with open(os.path.join(output_dir, "contig_bins.tsv"), "w") as contig_bins_file:
        contig_bins_file.write("contig_name\tbin\n")
        for bin_id, contig_ids in enumerate(bins):
            with open(os.path.join(bins_dir, f"bin_{bin_id}.fa"), "w") as bin_file:
                for i in contig_ids:
                    bin_file.write(f">{contig_names[i]}\n{contig_seqs[contig_names[i]]}\n")
                    contig_bins_file.write(f"{contig_names[i]}\tbin_{bin_id}\n")
    print(f"\t- Done in {time.time() - init_time} seconds.")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Evaluation')
    parser.add_argument(
        '--task', type=str, default="long-read", choices=["long-read", "dnaberts"],
        help="What to bin: 'long-read' bins the contigs of an assembly into genomes, as SemiBin2's long read binning "
             "does, and 'dnaberts' bins the sequences of the DNABERT-S benchmark data into species, as UncertainGen's "
             "evaluation does"
    )
    parser.add_argument(
        '--model_path', type=str, help='Model file path', required=True
    )
    # The arguments of the 'long-read' task
    parser.add_argument(
        '--contig_file_path', type=str, default=None, help="Contig file path ('long-read')",
    )
    parser.add_argument(
        '--bam_file_path', type=str, default=None, help="Bam file path ('long-read')",
    )
    parser.add_argument(
        '--output_dir', type=str, default=None, help="Output directory ('long-read')"
    )
    # The arguments of the 'dnaberts' task
    parser.add_argument(
        '--data_dir', type=str, default=None,
        help="Directory of the DNABERT-S data, with one folder per species ('dnaberts')"
    )
    parser.add_argument(
        '--species', type=str, default="reference,plant,marine",
        help="Comma separated species folders to evaluate ('dnaberts')"
    )
    parser.add_argument(
        '--sample_ids', type=str, default="5,6",
        help="Comma separated samples of each species to evaluate ('dnaberts')"
    )
    parser.add_argument(
        '--output', type=str, default=None, help="File the results are appended to ('dnaberts')"
    )
    parser.add_argument(
        '--chunk_size', type=int, default=100,
        help="Number of rows of a similarity matrix computed at a time ('dnaberts')"
    )
    parser.add_argument(
        '--filter_strategy', type=str, default="", choices=["", "before", "after"],
        help="Leave the sequences the model is least certain about out 'before' or 'after' the clustering, the "
             "filtering experiment of the UncertainGen paper ('': keep all of them) ('dnaberts')"
    )
    parser.add_argument(
        '--filter_ratio', type=float, default=0.,
        help="The fraction of the sequences --filter_strategy leaves out (0: keep all of them) ('dnaberts')"
    )
    parser.add_argument(
        '--confusion_matrix_path', type=str, default="",
        help="If given, the confusion matrix and the labels of each sample are saved with this path as prefix "
             "('dnaberts')"
    )
    # The next four arguments default to the settings the model was trained with, which are saved in the model file.
    # Giving them overrides the saved settings.
    parser.add_argument(
        '--k', type=int, default=None, help='k value (default: the one used in training)'
    )
    parser.add_argument(
        '--kmer_counting_method', type=str, default=None, choices=["canonical", "uncanonical"],
        help='The approach to design k-mer features (default: the one used in training)'
    )
    parser.add_argument(
        '--min_contig_len', type=int, default=None,
        help="Contigs shorter than this are not binned. By default, it is chosen as in SemiBin2 (see --ratio)"
    )
    parser.add_argument(
        '--ratio', type=float, default=0.05,
        help="Used if --min_contig_len is not given: if the contigs of 1000-2500 bp make up less than this fraction "
             "of the assembly, the minimum contig length is 1000 bp, otherwise 2500 bp (SemiBin2's --ratio)"
    )
    parser.add_argument(
        '--kmer_pseudocount', type=float, default=None,
        help="Value added to every k-mer count before normalizing (default: the one used in training)"
    )
    parser.add_argument(
        '--orf_finder', type=str, default="fast-naive", choices=["fast-naive", "prodigal"],
        help="ORF finder used to find the marker genes (SemiBin2's default: fast-naive)"
    )
    parser.add_argument(
        '--edge_len', type=int, default=75, help='Edge length to trim contigs while computing coverage'
    )
    parser.add_argument(
        '--shared_dir', type=str, default="",
        help="Directory for the results of the steps that read the contigs and the bam file but not the model: the "
             "coverage values and the single-copy marker genes. They are the same for every epoch and every "
             "architecture binned from one sample, so pointing the runs of one sample at one directory computes them "
             "once instead of once per run, which is most of the time a run takes. A directory holds the artefacts of "
             "one sample and one setting of --min_contig_len, --edge_len and --orf_finder, and the run stops rather "
             "than read back anything computed from different inputs (default: compute them in --output_dir)"
    )
    parser.add_argument(
        '--num_process', type=int, default=-1,
        help="Processes for the ORF finder and hmmsearch (-1: the CPUs the job was given, which on a cluster node is "
             "far fewer than its cores)"
    )
    parser.add_argument(
        '--dbscan_max_neighbors', type=int, default=200, help='Maximum number of neighbors to use for DBSCAN'
    )
    parser.add_argument(
        '--dbscan_min_samples', type=int, default=5, help='Minimum number of samples to use for DBSCAN'
    )
    parser.add_argument(
        '--bin_total_min_len', type=int, default=200_000, help='Total minimum length of bin'
    )
    parser.add_argument(
        '--distance', type=str, default=None, choices=["l2", "mahalanobis"],
        help="Distance to cluster the contigs with: 'mahalanobis' uses the mean and covariance encoders, 'l2' only the "
             "mean encoder (default: 'mahalanobis' if the covariance encoder was trained, 'l2' otherwise)"
    )

    args = parser.parse_args()

    # Check that the arguments of the chosen task are given
    required = {
        "long-read": ["contig_file_path", "bam_file_path", "output_dir"],
        "dnaberts": ["data_dir", "species", "sample_ids", "output"],
    }[args.task]
    missing = [name for name in required if getattr(args, name) in (None, "")]
    if missing:
        parser.error(f"--{', --'.join(missing)} must be given for the '{args.task}' task")

    # Load the model and the settings it was trained with, which both tasks embed the sequences with
    model, tokenizer, settings = load_model_and_tokenizer(args)

    if args.task == "dnaberts" and settings["architecture"] in WINDOW_ARCHITECTURES:
        # species_binning embeds the sequences through the mean and the covariance encoders, which these encoders do
        # not have, and the sequences of that benchmark are of one length anyway, so they would be read as windows
        # rather than cut into them
        parser.error(
            f"the 'dnaberts' task does not support --architecture {settings['architecture']} yet: it embeds the "
            f"sequences through both encoders, and this encoder has no covariance encoder."
        )

    if args.task == "dnaberts":
        species_binning.run(
            model=model, tokenizer=tokenizer, data_dir=args.data_dir, species_list=args.species.split(","),
            sample_ids=[int(sample_id) for sample_id in args.sample_ids.split(",")], output_path=args.output,
            kmer_pseudocount=settings["kmer_pseudocount"], distance=settings["distance"],
            chunk_size=args.chunk_size, filter_strategy=args.filter_strategy, filter_ratio=args.filter_ratio,
            confusion_matrix_path=args.confusion_matrix_path,
        )
    else:
        run_long_read_binning(
            args, model=model, tokenizer=tokenizer, kmer_pseudocount=settings["kmer_pseudocount"],
            distance=settings["distance"], architecture=settings["architecture"],
            window_len=settings.get("window_len"),
        )
