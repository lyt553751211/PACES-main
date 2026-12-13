"""PACES method components corresponding to the model and Algorithm 1."""

from collections import Counter
from copy import copy

from torch.utils.data import ConcatDataset, DataLoader

from datasets_DT import DTDataset
from model_DT import GPT, MLPUserSimulator
from paces_protocol import generate_counterfactuals


def calculate_popularity_dict(sequences):
    counts = Counter()
    for sequence in sequences:
        for item, feedback in sequence:
            if item <= 0 or feedback not in (0, 1):
                raise ValueError('Expected positive item IDs and binary exposure feedback.')
            counts[item] += feedback
    if not counts:
        raise ValueError('The original training exposure log is empty.')
    low, high = min(counts.values()), max(counts.values())
    popularity = {item: (count - low) / (high - low) if high > low else 1.0
                  for item, count in counts.items()}
    return counts, popularity

def build_shared_models(config, catalog, device):
    """Connect the MLP simulator to the recommender's GRU and item embeddings."""
    config = copy(config)
    config.encoder_type = 'GRU'
    config.share_encoder = True
    config.share_para4decoder = False
    config.detach_encoder = True
    config.paces = True
    config.paces_catalog = catalog.to(device)
    model = GPT(config).to(device)
    simulator = MLPUserSimulator(config).to(device)
    simulator.state_encoder = model.state_encoder
    return model, simulator


def curriculum_threshold(epoch, epochs, tau_max, tau_min):
    """Linear threshold schedule in Eq. 19 for a zero-based epoch."""
    return tau_max - (tau_max - tau_min) * epoch / epochs


def co_train_epoch(recommender_trainer, simulator_trainer, original, catalog,
                   popularity, epoch, args, device):
    """Show the method-level sequence of steps from Algorithm 1."""
    model, simulator = recommender_trainer.model, simulator_trainer.model
    tau = curriculum_threshold(epoch, args.epochs, args.tau_max, args.tau_min)
    augmented = generate_counterfactuals(
        model, simulator, original, catalog, popularity, tau, args, device,
    )
    observed = DTDataset(
        original, args.context_length, args.encoder_length, relabel=True,
        pop_dict=popularity, lambda_val=args.lambda_val, discount=args.discount,
    )
    simulated = DTDataset(
        augmented, args.context_length, args.encoder_length, relabel=True,
        pop_dict=popularity, lambda_val=args.lambda_val, is_augmented=True, discount=args.discount,
    )
    mixed = DataLoader(
        ConcatDataset((observed, simulated)), batch_size=args.batch_size, shuffle=True,
    )
    recommender_trainer.train_dataloader = mixed
    simulator_trainer.train_dataloader = mixed
    recommender_trainer.train(epoch)
    simulator_trainer.train(epoch)
    return tau, len(augmented)
