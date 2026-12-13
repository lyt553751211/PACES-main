"""Compute common full-ranking and long-tail metrics without third-party packages."""
import math


def item_groups(counts, catalog, head_fraction=0.2):
    ordered = sorted(catalog, key=lambda item: (-counts[item], item))
    size = min(len(ordered) - 1, math.ceil(head_fraction * len(ordered)))
    return set(ordered[:size]), set(ordered[size:])


def calculate(records, counts, catalog, tail, ks=(5, 10, 20)):
    if not records:
        raise ValueError('No test samples.')
    seen_samples = set()
    for sample, target, ranking in records:
        if sample in seen_samples:
            raise ValueError('Duplicate sample_id: ' + str(sample))
        seen_samples.add(sample)
        if target <= 0 or len(ranking) < max(ks) or len(ranking) != len(set(ranking)):
            raise ValueError('Invalid target or short/duplicate recommendation list.')
        if set(ranking) - catalog:
            raise ValueError('Ranking contains reserved IDs or IDs outside the common training catalog.')
    tail_n = sum(target in tail for _, target, _ in records)
    rows = []
    for k in ks:
        hit = ndcg = tail_hit = tail_ndcg = tail_slots = popularity_sum = 0
        covered = set()
        for _, target, ranking in records:
            top = ranking[:k]
            if target in top:
                gain = 1 / math.log2(top.index(target) + 2)
                hit += 1
                ndcg += gain
                if target in tail:
                    tail_hit += 1
                    tail_ndcg += gain
            tail_recs = set(top) & tail
            covered.update(tail_recs)
            tail_slots += len(tail_recs)
            popularity_sum += sum(counts[item] for item in top)
        rows.append({'K': k, 'Recall': hit / len(records), 'NDCG': ndcg / len(records),
                     'TailRecall': tail_hit / tail_n if tail_n else None,
                     'TailNDCG': tail_ndcg / tail_n if tail_n else None,
                     'TailCoverage': len(covered) / len(tail),
                     'TailShare': tail_slots / (len(records) * k),
                     'ARP': popularity_sum / (len(records) * k),
                     'test_samples': len(records), 'tail_target_samples': tail_n})
    return rows
