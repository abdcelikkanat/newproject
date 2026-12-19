import os
import time
import torch
import argparse
from torch import device
from functools import partial
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, BatchSampler, RandomSampler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from src.utils import set_seed
from src.tokenizer import KmerTokenizer
from src.pairdataset import PairDataset


# Activations of the hidden layers: UncertainGen uses Sigmoid, SemiBin2 uses LeakyReLU
ACTIVATIONS = {'sigmoid': torch.nn.Sigmoid, 'leaky_relu': torch.nn.LeakyReLU}


class Model(torch.nn.Module):
    def __init__(
            self, input_dim:int, out_dim:int=100, seed:int=0, num_layers:int=1, hidden_dim:int=512,
            activation:str="sigmoid"
    ):
        """
        Initialize the model
        Arguments:
            num_layers: Number of hidden layers of each encoder (SemiBin2 uses 2)
            hidden_dim: Size of each hidden layer (SemiBin2 uses 512)
            activation: Activation of the hidden layers, 'sigmoid' (UncertainGen) or 'leaky_relu' (SemiBin2)
        The defaults of 'num_layers', 'hidden_dim' and 'activation' give UncertainGen's architecture, so that the models
        saved before these arguments were added are loaded as they were trained.
        """
        super(Model, self).__init__()

        # Set the parameters
        self.__input_dim = input_dim
        self.__out_dim = out_dim
        self.__seed = seed
        self.__num_layers = num_layers
        self.__hidden_dim = hidden_dim
        self.__activation = activation

        assert num_layers >= 1, "The model needs at least one hidden layer!"
        assert activation in ACTIVATIONS, f"Unknown activation: {activation} (choose from {list(ACTIVATIONS)})"

        # Set the seed
        set_seed(self.__seed)

        # Define the layers
        self.mean_encoder = self.__build_encoder()
        self.cov_encoder = self.__build_encoder()

    def __build_encoder(self):
        """
        Hidden blocks of Linear, BatchNorm, activation and Dropout, followed by a linear output layer
        (the same as UncertainGen's encoders with the defaults, and as Semi_encoding_single of SemiBin2 with
        num_layers=2 and activation='leaky_relu')
        """
        layers, in_dim = [], self.__input_dim
        for _ in range(self.__num_layers):
            layers += [
                torch.nn.Linear(in_dim, self.__hidden_dim, dtype=torch.float),
                torch.nn.BatchNorm1d(self.__hidden_dim, dtype=torch.float),
                ACTIVATIONS[self.__activation](),
                torch.nn.Dropout(0.2),
            ]
            in_dim = self.__hidden_dim
        layers.append(torch.nn.Linear(in_dim, self.__out_dim, dtype=torch.float))

        return torch.nn.Sequential(*layers)

    def forward(self, input: torch.Tensor):
        """
        Forward pass
        """
        mean_embs, cov_embs = self.mean_encoder(input), torch.exp(self.cov_encoder(input))

        return (mean_embs, cov_embs)

    def get_input_dim(self):
        """
        Return the input dimension
        """
        return self.__input_dim

    def get_out_dim(self):
        """
        Return the output dimension
        """
        return self.__out_dim

    def get_seed(self):
        """
        Return the seed value
        """
        return self.__seed

    def get_num_layers(self):
        """
        Return the number of hidden layers
        """
        return self.__num_layers

    def get_hidden_dim(self):
        """
        Return the hidden layer size
        """
        return self.__hidden_dim

    def get_activation(self):
        """
        Return the activation of the hidden layers
        """
        return self.__activation

    def save(self, path:str, training_settings:dict=None):
        """
        Save the model as [kwargs, state_dict, training_settings]: Model(**kwargs) rebuilds the model, and
        training_settings records how it was trained, so that the evaluation can use the same settings (see load_model)
        """
        torch.save([
            {'input_dim': self.get_input_dim(), 'out_dim': self.get_out_dim(), 'seed': self.get_seed(),
             'num_layers': self.get_num_layers(), 'hidden_dim': self.get_hidden_dim(),
             'activation': self.get_activation()},
            self.state_dict(),
            training_settings if training_settings is not None else {},
        ], path)


def load_model(path:str):
    """
    Load a model saved by Model.save
    Returns:
        The model, and the settings it was trained with: k, kmer_counting_method, kmer_pseudocount, loss_name,
        strategy, sampling, and distance, the distance to bin with ('mahalanobis' if the covariance encoder was trained,
        'l2' otherwise). The models saved before the settings were recorded give an empty dictionary.
    """
    saved = torch.load(path, map_location=torch.device("cpu"))
    kwargs, state_dict = saved[0], saved[1]
    training_settings = saved[2] if len(saved) > 2 else {}

    model = Model(**kwargs)
    model.load_state_dict(state_dict)

    return model, training_settings


def loss_func(
        left_embs: torch.Tensor, right_embs: torch.Tensor, labels: torch.Tensor,
        loss_name:str = "mahalanobis", threshold: float = 1.0, include_cov: bool = False,
):
    """
    Definition of the loss functions
    """

    if loss_name == "l2":

        left_mean, right_mean = left_embs[0], right_embs[0]

        squared_dist = torch.norm(left_mean - right_mean, dim=1) ** 2
        output = labels * squared_dist - (1 - labels) * torch.log(1 - torch.exp(-squared_dist) + 1e-6)
        return output.mean()

    elif loss_name == "bern_hinge_squared":

        left_mean, right_mean = left_embs[0], right_embs[0]

        # This loss is the function used in SemiBin2 implementation
        dist = torch.norm(left_mean - right_mean, p=2, dim=1)
        squared_dist = torch.square(dist)
        squared_margin = torch.square(torch.nn.functional.relu(1 - dist))
        output = labels * squared_dist + (1 - labels) * squared_margin

        return output.mean()

    elif loss_name == "mahalanobis":

        left_mean, left_cov = left_embs
        right_mean, right_cov = right_embs

        # Compute the term (m_i - m_j)^2
        squared_diff = (left_mean - right_mean) ** 2

        if not include_cov:

            # Compute the log expectation
            log_expectation = -squared_diff.sum(dim=1) / 4.

        else:

            # Compute the term (m_i - m_j)^2 / (s_i + s_j)
            squared_diff = squared_diff / (left_cov + right_cov)

            # Compute the log expectation
            log_expectation = -squared_diff.sum(dim=1) / 1.

        output = -labels * log_expectation - (1 - labels) * torch.log(
            1 - torch.exp(torch.nn.functional.threshold(log_expectation, -threshold, 0)) + 1e-6)
        return output.mean()

    else:
        raise ValueError(f"Unknown loss function name: {loss_name}")


def train_batch(model, criterion, optimizer, left_kmers: torch.Tensor, right_kmers: torch.Tensor, labels: torch.Tensor):
    # Zero your gradients since PyTorch accumulates gradients on subsequent backward passes.
    optimizer.zero_grad()

    # Get the embeddings
    left_embs = model.forward(left_kmers)
    right_embs = model.forward(right_kmers)

    # Compute the loss and backpropagate
    batch_loss = criterion(left_embs, right_embs, labels)
    batch_loss.backward()

    # Update the model parameters
    optimizer.step()

    return batch_loss

def train_single_epoch(device, model, criterion, optimizer, data_loader):

    epoch_loss = 0.
    for data in data_loader:

        left_kmers, right_kmers, labels = data
        left_kmers = left_kmers.reshape(-1, left_kmers.shape[-1]).to(device)
        right_kmers = right_kmers.reshape(-1, right_kmers.shape[-1]).to(device)
        labels = labels.reshape(-1).to(device)

        # Run the training for the current batch
        batch_loss = train_batch(
            model=model, criterion=criterion, optimizer=optimizer,
            left_kmers=left_kmers, right_kmers=right_kmers, labels=labels
        )

        # Get the epoch loss for reporting (as a number, so that the computation graphs of the batches are not kept)
        epoch_loss += batch_loss.item()

    # Get the average epoch loss
    average_epoch_loss = epoch_loss / len(data_loader)

    return average_epoch_loss

def train(
        device, distributed, model, strategy, lr, loss_name, loss_threshold, data_loader, epoch_num: int, save_every:int,
        output_path, summary_writer, lr_decay: float = 1.0, training_settings: dict = None
):
    # Check the strategy name
    assert strategy in ["sequential", "mean_only", "cov_only", "together"], f"Unknown strategy name: {strategy}"
    assert not distributed, "Distributed training is currently not supported."
    # Only the mahalanobis loss uses the covariance encoder, so the other losses can only train the mean encoder.
    # (With 'sequential', the covariance stage would have nothing to learn, and backward() would fail since the mean
    # encoder is frozen then.)
    if loss_name != "mahalanobis" and strategy != "mean_only":
        raise ValueError(
            f"The '{strategy}' strategy trains the variance (covariance) encoder, but the '{loss_name}' loss cannot be "
            f"used to train it, since it only uses the mean embeddings. Use the 'mean_only' strategy, or the "
            f"'mahalanobis' loss."
        )

    # 'semibin2' sampling draws new negative pairs at each epoch, as SemiBin2 does
    resample_negatives = data_loader.dataset.get_pair_sampling_strategy() == "semibin2"

    def make_scheduler(optimizer):
        # Multiply the learning rate by lr_decay after each epoch (SemiBin2: 0.9, 1.0: no decay).
        # The decay restarts when the sequential strategy switches to the covariance parameters.
        if lr_decay != 1.0:
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=lr_decay)
        return None

    def get_training_settings():
        # The settings saved with the model. The covariance encoder is used for binning only once it is trained, so the
        # checkpoints of the first half of the sequential strategy are binned with the L2 distance.
        return {**(training_settings or {}), 'distance': 'mahalanobis' if include_cov else 'l2'}

    ### Define the optimizer
    # At the beginning, we will not train the standard deviation parameters if the strategy is "sequential" or "mean_only"
    include_cov = False if strategy in ["sequential", "mean_only"] else True
    # Get the model parameters to train
    model_params = []
    for name, param in model.named_parameters():
        if 'cov' in name and (strategy in ["sequential", "mean_only"]):
            param.requires_grad = False
        elif 'mean' in name and strategy in ["cov_only"]:
            param.requires_grad = False
        else:
            model_params.append(param)

    ### Define the loss function.
    # Since we won't train the cov weights at the beginning, we will not include them in the loss function
    criterion = partial(loss_func, loss_name=loss_name, threshold=loss_threshold, include_cov=include_cov)
    # Define the optimizer
    optimizer = torch.optim.Adam(model_params, lr=lr)
    scheduler = make_scheduler(optimizer)

    ### Start training
    print(f"+ Training started.")

    # Set the correct training/evaluation modes
    if strategy in ["mean_only", "sequential"]:
        model.mean_encoder.train()
        model.cov_encoder.eval()
    elif strategy == "cov_only":
        model.cov_encoder.train()
        model.mean_encoder.eval()
    elif strategy == "together":
        model.mean_encoder.train()
        model.cov_encoder.train()
    else:
        raise ValueError(f"Unknown strategy name: {strategy}")

    for current_epoch in range(epoch_num):

        # Set the epoch for the sampler
        if distributed:
            data_loader.sampler.sampler.set_epoch(current_epoch)

        # For the second half of the training, we will also train the std weights if the strategy is "sequential"
        if (current_epoch + 1) > epoch_num * (1. / 2) and include_cov == False and strategy == "sequential":

            # # Set the gradient of the std weights to True
            std_params = []
            for name, param in model.named_parameters():
                param.requires_grad = False
                if 'cov' in name:
                    param.requires_grad = True
                    std_params.append(param)

            # Set the include_std to True
            include_cov = True
            # Define the optimizer
            optimizer = torch.optim.Adam(std_params, lr=lr)
            scheduler = make_scheduler(optimizer)
            # Define the loss function
            criterion = partial(loss_func, threshold=loss_threshold, loss_name=loss_name, include_cov=include_cov)
            if (distributed and device == 0) or (not distributed):
                print(f"   - Only the covariance parameters are included in the optimizer now! (lr = {lr})")

            # Set the correct model modes
            model.mean_encoder.eval()
            model.cov_encoder.train()


        # Draw new negative pairs. The first epoch uses the ones drawn when the dataset was built, as in SemiBin2.
        if resample_negatives and current_epoch > 0:
            data_loader.dataset.resample_negatives()

        # Run the training for the current epoch
        init_time = time.time()
        loss = train_single_epoch(
            device=device, model=model, criterion=criterion, optimizer=optimizer, data_loader=data_loader
        )
        if scheduler is not None:
            scheduler.step()
        loss_time = time.time() - init_time
        if distributed:
            if device == 0:
                if summary_writer is not None:
                    summary_writer.add_scalar('Loss/train', loss, current_epoch)
                    summary_writer.add_scalar('Time/epoch', loss_time, current_epoch)
                print(f"\t- Epoch: {current_epoch+1}/{epoch_num} - Loss: {loss} ({loss_time:.2f} secs)")
        else:
            if summary_writer is not None:
                summary_writer.add_scalar('Loss/train', loss, current_epoch)
                summary_writer.add_scalar('Time/epoch', loss_time, current_epoch)
            print(f"\t- Epoch: {current_epoch+1}/{epoch_num} - Loss: {loss} ({loss_time:.2f} secs)")

        ## Save the checkpoint if necessary
        if save_every > 0 and (current_epoch + 1) % save_every == 0:

            # Get the folder path of the output file and define the checkpoint path
            checkpoint_path = os.path.join(output_path+f".epoch_{current_epoch+1}.checkpoint")
            if distributed:
                if device == 0:
                    # Get the target folder path and if it does not exist, create it
                    if not os.path.exists(os.path.dirname(output_path)):
                        os.makedirs(os.path.dirname(output_path))

                    model.module.save(checkpoint_path, get_training_settings())
            else:
                # Get the target folder path and if it does not exist, create it
                if not os.path.exists(os.path.dirname(output_path)):
                    os.makedirs(os.path.dirname(output_path))

                model.save(checkpoint_path, get_training_settings())

    if distributed:
        if device == 0:
            model.module.save(output_path, get_training_settings())
            print(f"Model saved to {output_path}")
    else:
        model.save(output_path, get_training_settings())
        print(f"+ Model saved to {output_path}")
    print(f"\t- Completed (Device {device}).")


def main_worker(
        device, world_size, distributed:bool, training_dataset: PairDataset, output_path: str, checkpoint: str,
        out_dim: int, strategy: str, lr:float, epoch_num:int, batch_size:int, loss_name: str, loss_threshold:float,
        workers_num: int, save_every: int, log_dir:str, seed: int, num_layers: int = 1, hidden_dim: int = 512,
        activation: str = "sigmoid", lr_decay: float = 1.0, drop_last_batch: bool = False, training_settings: dict = None,
):
    ### Initialize the device
    if distributed:
        # Set the environment variables for distributed training if not already set
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "localhost"
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = "12355"
        print(f"+ Device: {device} | MASTER_ADDR: {os.environ['MASTER_ADDR']} | MASTER_PORT: {os.environ['MASTER_PORT']}")
        torch.cuda.set_device(device)
        torch.distributed.init_process_group(backend='nccl', rank=device, world_size=world_size)

    # Define a DataLoader that iterates through batches of data. Each batch is fetched with one call of
    # PairDataset.__getitem__ with the list of its pair indices, instead of one call per pair: the batches are the same
    # as with DataLoader(batch_size=batch_size, shuffle=True), which builds the same samplers internally.
    pair_sampler = DistributedSampler(training_dataset) if distributed else RandomSampler(training_dataset)
    training_loader = DataLoader(
        training_dataset, batch_size=None, num_workers=workers_num, pin_memory=True,
        # SemiBin2 drops the last incomplete batch
        sampler=BatchSampler(pair_sampler, batch_size=batch_size, drop_last=drop_last_batch),
    )

    ### Define the model
    model = Model(
        input_dim=training_dataset.get_input_feature_dim(), out_dim=out_dim, seed=seed, num_layers=num_layers,
        hidden_dim=hidden_dim, activation=activation,
    )
    if checkpoint != "":
        print(f"+ Loading the model from the checkpoint: {checkpoint}")
        # Load the model from the checkpoint
        model, _ = load_model(checkpoint)

    # Move the model to the device
    if distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model.to(f"cuda:{device}"), device_ids=[device], find_unused_parameters=True)
    else:
        model.to(device)

    ### Define the log writer
    summary_writer = None
    if log_dir != "":
        summary_writer = SummaryWriter(log_dir=log_dir)

    ### Train the model
    train(
        device=device, distributed=distributed, model=model, strategy=strategy, lr=lr, loss_name=loss_name,
        loss_threshold=loss_threshold, data_loader=training_loader, epoch_num=epoch_num, save_every=save_every,
        output_path=output_path, summary_writer=summary_writer, lr_decay=lr_decay,
        training_settings=training_settings,
    )

    # Close the summary writer
    if summary_writer is not None:
        summary_writer.close()

    # Terminate the processes
    if distributed:
        # Wait for all processes to complete
        torch.distributed.barrier()
        # Release the distributed training resources
        torch.distributed.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train the model')
    parser.add_argument(
        '--input', type=str, help='Input DNA sequences file', required=True
    )
    parser.add_argument(
        '--input_type', type=str, help='Input file type (fasta, kmer)', required=False, default='fasta'
    )
    parser.add_argument(
        '--output', type=str, help='Model file path to save', required=True
    )
    parser.add_argument(
        '--checkpoint', type=str, default="", help='Checkpoint file path to load'
    )
    parser.add_argument(
        '--k', type=int, default=4, help='k value'
    )
    parser.add_argument(
        '--tokenizer_method', type=str, default="uncanonical", help="Tokenizer method ('canonical', 'uncanonical'). SemiBin2: canonical"
    )
    parser.add_argument(
        '--out_dim', type=int, default=256, help='Output dimension value (SemiBin2: 100)'
    )
    parser.add_argument(
        '--neg_sample_per_pos', type=int, default=200, help='Negative samples count per positive'
    )
    parser.add_argument(
        '--max_seq_num', type=int, default=100000, help='Number of contigs to sample randomly from the file (0: all). It cannot be larger than the number of '
             'contigs in the file. SemiBin2: 0'
    )
    parser.add_argument(
        '--epoch', type=int, default=50, help='Epoch number (SemiBin2: 15)'
    )
    parser.add_argument(
        '--lr', type=float, default=0.001, help='Learning rate'
    )
    parser.add_argument(
        '--lr_decay', type=float, default=1.0,
        help='Factor multiplying the learning rate after each epoch (1.0: no decay). SemiBin2: 0.9'
    )
    parser.add_argument(
        '--loss_name', type=str, default="mahalanobis",
        help='Loss function (l2, bern_hinge_squared, mahalanobis). SemiBin2: bern_hinge_squared'
    )
    parser.add_argument(
        '--loss_threshold', type=float, default=1.0, help='Loss threshold value'
    )
    parser.add_argument(
        '--strategy', type=str, default="sequential",
        help='Learning starting strategy (sequential, mean_only, cov_only, together). The strategies other than '
             'mean_only train the covariance encoder, so they need the mahalanobis loss. SemiBin2: mean_only'
    )
    parser.add_argument(
        '--sampling', type=str, default="default",
        help="Pair sampling (default, semibin2). 'semibin2' follows SemiBin2's self-supervised training: only the "
             "contigs above the positive pair threshold are split into positive pairs, and the negatives are pairs of "
             "whole contigs drawn again at each epoch"
    )
    parser.add_argument(
        '--kmer_pseudocount', type=float, default=0.,
        help='Value added to every k-mer count before normalizing. SemiBin2: 1e-5'
    )
    parser.add_argument(
        '--min_contig_len', type=int, default=0,
        help="Contigs shorter than this are not used (0: all contigs). SemiBin2's --min-len: 1000 or 2500 bp"
    )
    parser.add_argument(
        '--num_layers', type=int, default=1, help='Number of hidden layers of the encoders (SemiBin2: 2)'
    )
    parser.add_argument(
        '--hidden_dim', type=int, default=512, help='Size of the hidden layers (SemiBin2: 512)'
    )
    parser.add_argument(
        '--activation', type=str, default="sigmoid",
        help="Activation of the hidden layers (sigmoid, leaky_relu). SemiBin2: leaky_relu"
    )

    parser.add_argument(
        '--batch_size', type=int, default=100000, help='Batch size (0: no batch). SemiBin2: 2048'
    )
    parser.add_argument(
        '--drop_last_batch', type=int, default=0, help='Drop the last incomplete batch of each epoch (0: no, 1: yes). SemiBin2: 1'
    )
    parser.add_argument(
        '--save_every', type=int, default=5, help='Save checkpoint every x epochs (0 for no checkpoint)'
    )
    parser.add_argument(
        '--distributed', type=int, default=0, help='Use distributed training (0: no, 1: yes)'
    )
    parser.add_argument(
        '--device', type=str, default='cpu', help='Device to use (cpu, mps or gpu)'
    )
    parser.add_argument(
        '--workers', type=int, default=0, help='Number of data loading workers'
    )
    parser.add_argument(
        '--log_dir', type=str, default="", help='Path directory to save the log file'
    )
    parser.add_argument(
        '--seed', type=int, default=1, help='Seed for random number generator'
    )

    args = parser.parse_args()

    # Define the world size, i.e. total number of processes participating in the distributed training job
    world_size = None
    if args.distributed:
        assert torch.cuda.is_available(), "Distributed training requires CUDA"
        nodes_num = 1
        world_size = torch.cuda.device_count() * nodes_num
    else:
        if args.device == "gpu":
            assert torch.cuda.is_available(), "GPU is not available"
            device = torch.device(f"cuda")
        elif args.device == "mps":
            assert torch.backends.mps.is_available(), "MPS is not available"
            device = torch.device("mps")
        else:
            device = torch.device("cpu")


    print(f"+ Information")
    # Get the model name from the output path
    print(f"\t- k value: {args.k}")
    print(f"\t- Tokenizer method: {args.tokenizer_method}")
    print(f"\t- Loss name: {args.loss_name}")
    print(f"\t- Loss threshold value: {args.loss_threshold}")
    print(f"\t- Epoch number: {args.epoch}")
    print(f"\t- Batch size: {args.batch_size}")
    print(f"\t- Learning rate: {args.lr} (decay per epoch: {args.lr_decay})")
    print(f"\t- Drop the last incomplete batch: {bool(args.drop_last_batch)}")
    print(f"\t- k-mer pseudocount: {args.kmer_pseudocount}")
    print(f"\t- Output dimension: {args.out_dim}")
    print(f"\t- Negative sample per positive pair: {args.neg_sample_per_pos}")
    print(f"\t- Maximum number of sequence pairs to use: {args.max_seq_num}")
    if args.checkpoint != "":
        print(f"\t- Checkpoint file: {args.checkpoint}")
    print(f"\t- Learning starting strategy: {args.strategy}")
    print(f"\t- Pair sampling: {args.sampling}")
    print(f"\t- Hidden layers: {args.num_layers} x {args.hidden_dim} ({args.activation})")
    if args.distributed:
        print(f"\t- Distributed training is activated with {world_size} GPUs")
    else:
        print(f"\t- No distributed training")
        print(f"\t- Device: {device}")
    print(f"\t- Number of data loading workers: {args.workers}")
    print(f"\t- Seed value: {args.seed}")
    print(f"\t- Output model name: {os.path.basename(args.output)}")

    ### Read the dataset and construct the tokenizer
    tokenizer = KmerTokenizer(k=args.k, counting_method = args.tokenizer_method)
    training_dataset = PairDataset(
        file_path=args.input, tokenizer=tokenizer, neg_sample_per_pos=args.neg_sample_per_pos,
        input_type=args.input_type, max_contig_num=args.max_seq_num, seed=args.seed,
        pair_sampling_strategy=args.sampling, min_contig_len=args.min_contig_len, kmer_pseudocount=args.kmer_pseudocount,
    )

    # The settings saved with the model, which the evaluation needs to embed the contigs as in training
    training_settings = {
        'k': args.k, 'kmer_counting_method': args.tokenizer_method, 'kmer_pseudocount': args.kmer_pseudocount,
        'loss_name': args.loss_name, 'strategy': args.strategy, 'sampling': args.sampling,
    }

    # Define the arguments for the main worker function
    arguments = (
        world_size, args.distributed, training_dataset, args.output, args.checkpoint, args.out_dim, args.strategy,
        args.lr, args.epoch, args.batch_size, args.loss_name, args.loss_threshold, args.workers, args.save_every,
        args.log_dir, args.seed, args.num_layers, args.hidden_dim, args.activation, args.lr_decay, bool(args.drop_last_batch),
        training_settings,
    )
    if args.distributed:
        torch.multiprocessing.spawn(main_worker, nprocs=world_size, join=True, args=arguments)
    else:
        main_worker(*((device,) + arguments))
    print("+ Completed.")
