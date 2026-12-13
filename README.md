# PACES

**Popularity-Aware Counterfactual Enhancement for Sequential Recommendation**

This prepublication source snapshot documents how PACES implements its return-conditioned recommender, shared GRU and MLP user simulator, self-improving counterfactual augmentation, and joint training objectives.

## Data

[Tenrec QB-video](data/Tenrec/QB-video.csv) is included as the raw dataset file. The [dataset notes](data/Tenrec/README.md) record the source and license. PACES operates on prepared sequences of exposure item IDs and binary feedback.

## Method

Start with the [manuscript-to-code map](METHOD_MAP.md). It identifies the implementation of the problem definition, numbered equations, and Algorithm 1.

- [datasets_DT.py](datasets_DT.py) builds the history windows, next-click targets, reward conditions, and source labels.
- [model_DT.py](model_DT.py) implements the shared state encoder, return-conditioned transformer, user simulator, and the two-view contrastive loss.
- [paces_protocol.py](paces_protocol.py) applies cosine-distance curriculum screening to self-improving proposals and computes rankings under the shared evaluation protocol.
- [trainer_DT.py](trainer_DT.py) implements the recommender and simulator updates. [co_training.py](co_training.py) shows how they are connected within one round.

## Repository scope

The snapshot exposes the method components for inspection. The benchmark runner, exact preprocessing and data splits, original experiment configurations, checkpoints and output records remain in the research workspace. The published components and raw CSV can support an independent implementation, while the original result tables require the corresponding experimental inputs.

## References

The implementation retains components from the [CaseRec reference implementation](https://github.com/ZiqiZhao1/CaseRec) accompanying [Zhao et al., SIGIR 2025](https://doi.org/10.1145/3726302.3730005). The upstream project credits [S³-Rec](https://github.com/RUCAIBox/CIKM2020-S3Rec) and [DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO). The transformer source retains its original MIT notice.
