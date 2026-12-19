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

### Evaluation
The evaluation script follows the long-read binning of SemiBin2 exactly: it combines the contig embeddings with the log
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

The marker gene profiles in `evaluation/data/marker.hmm` (107 bacterial single-copy genes from TIGRFAM) are taken from
[SemiBin2](https://github.com/BigDataBiology/SemiBin) (MIT license).
