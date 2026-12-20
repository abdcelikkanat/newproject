## UncertainGen Adaptation for SemiBin2 Implementation

#### TODO List
- Check SummaryWriter can be also used for saving the output logs

### Setting up the environment
The evaluation needs three command-line tools besides the Python packages: `bedtools` (coverage), `prodigal` (gene
prediction) and `hmmer` (marker gene search). They are not available on pip, so we use either conda or Docker.

#### Conda
The `environment.yml` file installs Python, the command-line tools (from bioconda) and the packages in `requirements.txt`:
```
conda env create -f environment.yml
conda activate mysemibin
```
PyTorch from the default pip index ships with GPU support on Linux (CUDA) and macOS (MPS). On a Linux machine
without a GPU, you can avoid the large CUDA download by adding the CPU-only wheel index of PyTorch while creating the
environment, so that pip picks the CPU build (`torch==2.14.1+cpu`):
```
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu conda env create -f environment.yml
```

#### Docker
The image is CPU-only by default. For NVIDIA GPUs, pass the CUDA wheel index of PyTorch while building
(see https://pytorch.org/get-started/locally for the available CUDA versions):
```
docker build -t mysemibin .                                                                   # CPU
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 -t mysemibin . # GPU
```
The image contains the code and the tools, but not the data: `dataset`, `models` and `output` are left out by
`.dockerignore`. Mounting the root folder makes them available, keeps the results on the host and lets you edit the
code without rebuilding the image (rebuild only after changing `requirements.txt` or the `Dockerfile`):
```
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)":/workdir -it mysemibin bash            # Open a shell
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)":/workdir --gpus all -it mysemibin bash # Open a shell, GPU build
```
Running the image without a command prints the arguments of the evaluation script. See [Evaluation](#evaluation) for
a full command.

On Docker Desktop, give the virtual machine enough memory (Settings > Resources), since the evaluation loads the whole
assembly and the coverage of the BAM file.

Without Docker Desktop, [Docker Sandboxes](https://docs.docker.com/ai/sandboxes/) (`sbx`) provides a Docker daemon in a
microVM. Its network policy has to allow the PyTorch hosts for the build:
```
sbx create --name mysemibin --memory 16g --cpus 6 shell .
sbx policy allow network download.pytorch.org:443,download-r2.pytorch.org:443 --sandbox mysemibin
sbx exec -it mysemibin bash
```
The last command opens a shell inside the sandbox. There, go to the root folder (it has the same absolute path as on
the host) and use the `docker` commands in this file as they are.

### Datasets
We first need the ```gdown``` package to get the data. 
```
pip install gdown
```

Then, please run the following commands to download the training dataset:
```
gdown 1p59ch_MO-9DXh3LUIvorllPJGLEAwsUp
unzip dnabert-s_train.zip
```
and the evaluation datasets can be retrieved similarly.
```
gdown 1I44T2alXrtXPZrhkuca6QP3tFHxDW98c
unzip dnabert-s_eval.zip
```

### Training
You can train the model by setting the required parameters. Run it from the root folder; an example is given below:
```
python -m src.model --input CONTIGS.fasta --output MODEL_PATH --device cpu
```
`--max_seq_num` (default 100000) is the number of contigs sampled randomly from the file. It cannot be larger than the
number of contigs in the file; set it to 0 to use all contigs.

For more details, you can run the following command:
```
python -m src.model --help
```

#### SemiBin2 setup
The defaults of `src.model` are UncertainGen's (sigmoid, 1 hidden layer, 256 dimensions, mahalanobis loss, sequential
strategy, 50 epochs, batch size 100000). To train the model as SemiBin2 does in its self-supervised mode, so that the
results can be compared with SemiBin2, run `sh/train_semibin2.sh`, which sets every argument to SemiBin2's value:
```
bash sh/train_semibin2.sh CONTIGS.fasta MODEL_PATH                      # or: sbatch --partition=<name> sh/train_semibin2.sh ...
```
The minimum contig length is SemiBin2's `--min-len` (2500 bp if the contigs of 1000-2500 bp make up at least 5% of the
assembly, 1000 bp otherwise), unless it is given as a third argument.

With `--sampling semibin2`, only the contigs above SemiBin2's positive pair threshold (the length at which the shortest
contigs reach 2% of the assembly, at least 4000 bp) are split into positive pairs, and the negatives are
`min(1000 x positives, 4M)` pairs of distinct whole contigs, drawn again at each epoch. The other parts of SemiBin2's
training have their own arguments: the k-mer pseudocount (`--kmer_pseudocount 1e-5`), the learning rate decay
(`--lr_decay 0.9`) and dropping the last incomplete batch (`--drop_last_batch 1`). For evaluation, pass
`--min_contig_len` with the same length.

The model file records the settings the model was trained with (`k`, k-mer counting method, pseudocount, and the
distance to bin with: Mahalanobis if the covariance encoder was trained, L2 otherwise), and the evaluation uses them.
Giving `--k`, `--kmer_counting_method`, `--kmer_pseudocount` or `--distance` overrides them, with a warning when the
value differs from training.

#### UncertainGen setup
The defaults are already UncertainGen's, so reproducing the paper (arXiv:2509.26116) only needs the two training
phases and the right input. `sh/train_uncertaingen.sh` runs both: the mean encoder for 50 epochs, then the covariance
encoder for 25 more epochs starting from that checkpoint.
```
bash sh/train_uncertaingen.sh PAIRS.fasta MODEL_DIR SEED   # or: sbatch --partition=<name> sh/train_uncertaingen.sh ...
```
UncertainGen trains on the DNABERT-S pair file, where each line holds the two sequences of a positive pair, while our
`PairDataset` reads a fasta file and splits each contig in half. `sh/sample_dnaberts_pairs.py` bridges the two: it
samples the lines a seed would use and writes each pair as one contig, its two sequences one after the other, so that
the training splits it back at the same position.
```
python sh/sample_dnaberts_pairs.py --input train_2m.csv --output_dir DIR --seeds 1,2,3,4,5 --max_seq_num 100000
```
The k-mer columns follow the implementation being reproduced: uncanonical counting numbers the k-mers over A,C,G,T
as UncertainGen does, and canonical counting over A,T,G,C as SemiBin2 does. With the same seed, our training then
builds the same pairs and the same features as UncertainGen, and reaches the same loss.

`sh/reproduce_uncertaingen.sh` does all of it on a Slurm cluster: it samples the pairs, then trains and evaluates one
model per seed. `sh/compare_uncertaingen.py` averages the results over the seeds and prints them next to the numbers
published in the paper.

### Evaluation
The evaluation script bins either the contigs of an assembly into genomes (`--task long-read`, the default) or the
sequences of the DNABERT-S benchmark into species (`--task dnaberts`). Both embed the sequences with the same model
and the settings it was trained with; they differ in the data they read and in how they cluster.

#### Long-read binning
This follows the long-read binning of SemiBin2 exactly: it combines the contig embeddings with the log
mean coverage, runs DBSCAN for several `eps` values, and greedily selects the bins using the single-copy marker genes,
found with SemiBin2's default `fast-naive` ORF finder (`--orf_finder prodigal` for prodigal). As in SemiBin2, the
minimum contig length is 1000 or 2500 bp depending on the assembly (`--min_contig_len` to set it), and the contigs with
zero coverage are binned as well.
Run it from the root folder, passing the model, the contigs, the BAM file and the output folder:
```
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)":/workdir mysemibin \
    python -m evaluation.evaluate \
    --model_path MODEL_PATH \
    --contig_file_path dataset/PaPr00000116MP_contigs.fasta \
    --bam_file_path dataset/PaPr00000116MP_1-NP.bam \
    --output_dir output
```
Inside the conda environment, run the same `python -m evaluation.evaluate` command directly. The other arguments
have default values; add `--help` to list them.

The output folder contains the selected bins (`bins/*.fa`), the bin of each contig (`contig_bins.tsv`) and the
intermediate marker gene files.

#### DNABERT-S species binning
This follows UncertainGen's evaluation, which adapts DNABERT-S's `eval_binning.py`: the sequences of each sample are
embedded and clustered into species with the modified k-medoid algorithm, which finds the number of clusters itself.
The similarity threshold it needs is the 70th percentile of the similarities between the sequences of `clustering_0`
and the center of their species. The clusters are then matched with the true species, and the number of species found
at each F1 threshold is appended to the results file.
```
python -m evaluation.evaluate --task dnaberts \
    --model_path MODEL_PATH \
    --data_dir dataset/dnaberts_eval \
    --species reference,plant,marine \
    --sample_ids 5,6 \
    --output results.txt
```
`--data_dir` holds one folder per species, each with `clustering_0.tsv` and `binning_<sample_id>.tsv`. The distance
comes from the model as above: Mahalanobis (the means and the covariances) for a model whose covariance encoder was
trained, L2 (only the means) otherwise. `--filter_strategy` and `--filter_ratio` run the filtering experiment of the
paper, leaving the sequences with the largest covariance out before or after the clustering.

The marker gene profiles in `evaluation/data/marker.hmm` (107 bacterial single-copy genes from TIGRFAM) are taken from
[SemiBin2](https://github.com/BigDataBiology/SemiBin) (MIT license).
