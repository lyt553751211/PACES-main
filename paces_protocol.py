"""PACES candidate generation, curriculum filtering and full-ranking metrics."""

import random

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from datasets_DT import DTDataset
from long_tail_metrics import calculate, item_groups


def inference_batch(histories, desired_returns, args, popularity, device):
    # A dummy action lets the original dataset encode the entire known prefix.
    # The real target and its feedback never enter this dataset.
    dataset = DTDataset([row + [(0, 0)] for row in histories], args.context_length,
                        args.encoder_length, relabel=True, pop_dict=popularity,
                        lambda_val=args.lambda_val, discount=args.discount)
    batch = [tensor.to(device) for tensor in default_collate(list(dataset))]
    _, _, states, _, actions, rtgs, timesteps, lengths, behaviours, *_ = batch
    positions = torch.arange(args.context_length, device=device)
    steps = (lengths.gt(0).sum(1, keepdim=True) - 1 - positions).clamp_min(0)
    remaining = torch.as_tensor(desired_returns, dtype=rtgs.dtype, device=device)
    rtgs = rtgs + (args.discount ** steps * remaining[:, None]).unsqueeze(-1)
    return {
        'states': states, 'behaviours': behaviours,
        'timesteps': timesteps.clamp_max(args.max_timestep), 'seq_len': lengths,
    }, actions, rtgs


@torch.no_grad()
def generate_counterfactuals(model, simulator, original, catalog, popularity, threshold, args, device):
    """Apply Eqs. 18–21 before adding any generated event to a history."""
    strategy = getattr(args, 'augment_strategy', 'bootstrap')
    if strategy not in ('bootstrap', 'random_exposed'):
        raise ValueError('Expected bootstrap or random_exposed candidate generation.')
    catalog_ids = catalog.nonzero(as_tuple=True)[0]
    if not catalog_ids.numel():
        raise ValueError('Candidate generation requires a nonempty training catalog.')
    eligible = [sequence for sequence in original if len(sequence) > args.aug_length]
    budget = int(args.aug_ratio * sum(map(len, eligible))) // args.aug_length
    sampled = random.choices(eligible, k=budget) if budget else []
    model.eval()
    simulator.eval()
    embedding = model.state_encoder.embedding
    prefixes = {}
    for start in range(0, len(sampled), args.batch_size):
        rows = sampled[start:start + args.batch_size]
        histories = [list(row[:-args.aug_length]) for row in rows]
        remaining = [args.target_return] * len(rows)
        replaced = set()
        for offset in range(args.aug_length):
            attempts = [i for i in range(len(rows)) if random.random() < args.replace_prob]
            if not attempts:
                continue
            inputs, actions, rtgs = inference_batch(
                [histories[i] for i in attempts], [remaining[i] for i in attempts],
                args, popularity, device,
            )
            if strategy == 'bootstrap':
                scores = model.predict(**inputs, actions=actions[:, :-1], rtgs=rtgs)
                proposed = scores.masked_fill(~catalog, -torch.inf).argmax(1)
            else:
                # Both policies use the same catalog, threshold and simulator.
                choices = torch.randint(len(catalog_ids), (len(attempts),), device=device)
                proposed = catalog_ids[choices]
            original_ids = torch.tensor(
                [rows[i][offset - args.aug_length][0] for i in attempts], device=device
            )
            difficulty = 1 - F.cosine_similarity(embedding(original_ids), embedding(proposed))
            accepted = ((difficulty >= threshold) & (original_ids != proposed)).nonzero(as_tuple=True)[0]
            if not accepted.numel():
                continue
            valid_inputs = {name: tensor[accepted] for name, tensor in inputs.items()}
            items = proposed[accepted]
            candidate_actions = actions[accepted].clone()
            last = valid_inputs['seq_len'].gt(0).sum(1) - 1
            candidate_actions[torch.arange(len(accepted), device=device), last, 0] = items
            feedback = simulator.predict(**valid_inputs, actions=candidate_actions)
            for index, item, click in zip(accepted.tolist(), items.tolist(), feedback.tolist()):
                row = attempts[index]
                histories[row].append((item, click))
                reward = float(click) * (1 + args.lambda_val * (1 - popularity[item]))
                remaining[row] = max(0.0, (remaining[row] - reward) / args.discount)
                replaced.add(row)
        for row in sorted(replaced):
            sequence = histories[row]
            for end in range(1, len(sequence)):
                if sequence[end][1] == 1:
                    # Enumerate prefixes and truncate their non-click suffixes and excess length.
                    prefixes[tuple(sequence[max(0, end - args.max_timestep):end + 1])] = None
    return list(prefixes)


@torch.no_grad()
def evaluate_paces(model, sequences, counts, catalog, popularity, args, device):
    model.eval()
    positive = [row for row in sequences if len(row) > 1 and row[-1][1] == 1]
    records = []
    catalog_ids = set(counts)
    for start in range(0, len(positive), args.batch_size):
        batch = positive[start:start + args.batch_size]
        histories = [[(item if item in counts else 0, click) for item, click in row[:-1]]
                     for row in batch]
        inputs, actions, rtgs = inference_batch(histories, [args.target_return] * len(batch),
                                                args, popularity, device)
        scores = model.predict(**inputs, actions=actions[:, :-1], rtgs=rtgs)
        scores = scores.masked_fill(~catalog, -torch.inf)
        for i, history in enumerate(histories):
            seen = {item for item, _ in history if item in counts}
            if len(catalog_ids) - len(seen) < 20:
                raise ValueError('PACES evaluation requires at least 20 eligible items for each history.')
            scores[i, sorted(seen)] = -torch.inf
        top = scores.topk(20, dim=1).indices.tolist()
        records.extend((start + i, row[-1][0], ranking) for i, (row, ranking) in enumerate(zip(batch, top)))
    _, tail = item_groups(counts, catalog_ids)
    return calculate(records, counts, catalog_ids, tail)
