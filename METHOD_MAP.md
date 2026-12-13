# PACES 论文与源码对照

对照《面向序列推荐的流行度感知反事实增强方法》2026 年 12 月 2 日稿件的当前保存版本。PACES-S 自改进策略对应第 4 节及算法 1；随机候选是第 5 节的对照接口。

本表定位可阅读、可作方法级核验的函数。公开入口不执行完整实验，训练、评估及历史数值表所需材料的状态见 [README](README.md) 和 [核验说明](REVIEW_STATUS.md)。

| 论文位置 | 源码位置 | 核对内容 |
| --- | --- | --- |
| 3.1 式（1）–（2） | [datasets_DT.py](datasets_DT.py)：`DTDataset.__getitem__`；[model_DT.py](model_DT.py)：`GPT.forward` | 曝光物品和二元反馈组成历史；目标为当前位置之后首次点击物品，没有后续点击时以 `0` 屏蔽监督。 |
| 3.2 式（3） | 问题定义；相关输入见 `DTDataset`，反馈估计见 `MLPUserSimulator` | 概率分解属于问题定义，不单独引入一个曝光分布估计器。真实日志反馈与模拟反馈分别处理。 |
| 3.3 式（4） | [paces_protocol.py](paces_protocol.py)：`generate_counterfactuals`；[co_training.py](co_training.py)：`co_train_epoch` | 增强序列做前缀枚举、长度截断和内部去重；`ConcatDataset` 合并两个来源，内容相同的原始与增强样本仍分别保留。 |
| 4.1 框架概述 | [co_training.py](co_training.py)：`build_shared_models`、`co_train_epoch` | 共享 GRU 与物品表连接推荐器和模拟器，再按算法 1 组织单轮方法流程。训练器使用 `paces=True` 的本稿损失路径。 |
| 4.2.1 式（5）–（7） | [model_DT.py](model_DT.py)：`Seq2SeqEncoder.forward`、`encode_state_windows` | 物品和行为嵌入逐元素相加，再由 GRU 编码；样本、时间位置和有效历史长度保持对应。 |
| 4.2.2 式（8）–（9） | [co_training.py](co_training.py)：`calculate_popularity_dict` | 只统计原始训练日志的点击次数，包含曝光但未点击的物品；作 Min-Max 归一化。点击频次全相同时采用 `1.0` 的数值退化处理。 |
| 4.2.2 式（10）–（11） | [datasets_DT.py](datasets_DT.py)：`DTDataset.__getitem__` | 基础奖励为点击 `1`、未点击 `0`，仅对点击加流行度补偿；折扣回报按原始曝光事件顺序计算，二元反馈另存为 BCE 标签。 |
| 4.2.3 式（12）–（16） | [model_DT.py](model_DT.py)：`GPT.forward`、`GPT.predict` | 回报、状态和动作嵌入交错输入因果 Transformer；过去的重标记动作需在点击实际发生后才可见。线性分数配合交叉熵等价实现 Softmax 概率训练；最大分数与最大概率的候选选择一致。 |
| 4.3.1 式（17） | [model_DT.py](model_DT.py)：`MLPUserSimulator.forward`、`predict` | 拼接共享状态与候选嵌入，执行两层线性映射和 ReLU；`[0,z]` 双分数的点击 Softmax 严格等价于 `sigmoid(z)`。 |
| 4.3.2 式（18） | [paces_protocol.py](paces_protocol.py)：`generate_counterfactuals` | 共享物品嵌入的 `1-cosine` 定义差异度；`d >= tau` 且候选不同于原物品时，才调用模拟器。 |
| 4.3.2 式（19） | [co_training.py](co_training.py)：`curriculum_threshold` | 按 `tau_max-(tau_max-tau_min)*e/E` 计算。零起始轮次的端点约定见核验说明。 |
| 4.3.2 式（20）–（21） | [paces_protocol.py](paces_protocol.py)：`generate_counterfactuals`；`MLPUserSimulator.predict` | PACES-S 在训练目录内取最大分数候选；接受后按点击概率严格 `>0.5` 生成反馈，并更新历史及后续回报条件；拒绝候选不写入序列。 |
| 4.4.1 式（22） | [model_DT.py](model_DT.py)：`GPT.forward` | `paces=True` 时在共同训练目录中计算有效下一点击目标的交叉熵，忽略目标 `0`，按有效目标数平均。 |
| 4.4.1 式（23）–（27） | [model_DT.py](model_DT.py)：`GPT.contrastive_loss`；[trainer_DT.py](trainer_DT.py)：`DTTrainer.iteration` | 对同一批物品嵌入独立 Dropout，保留批次维度后展平、归一化，计算单向 InfoNCE，并按 `beta` 合并推荐损失。填充嵌入先屏蔽。 |
| 4.4.2 式（28） | [model_DT.py](model_DT.py)：`MLPUserSimulator.forward`；[trainer_DT.py](trainer_DT.py)：`RewardTrainer.iteration` | BCE 只使用真实来源的二元曝光反馈；增强样本标签置为 `-1`，流行度奖励和模拟点击不作为真实监督标签。 |
| 4.4.2 式（29）–（32） | [trainer_DT.py](trainer_DT.py)：`mmd_loss`、`RewardTrainer.iteration` | 在有效原始/增强样本的模拟点击概率上计算包含对角项的高斯核平方 MMD；按 `eta` 合并 BCE。缺少任一来源的批次不计算跨来源 MMD。 |
| 4.4.3 算法 1 | [co_training.py](co_training.py)：`co_train_epoch`；两类训练器 | 候选生成及筛选 → 带来源合并 → 推荐器更新 → 模拟器更新。模拟器使用更新后的共享表示，梯度在共享 GRU 和物品表处截断，优化器只更新 MLP。 |
| 4.5 式（33）–（35） | `generate_counterfactuals`、`curriculum_threshold` | 计算差异度和单调不增阈值；嵌入固定条件下的接受集合包含关系属于论文推导。 |
| 4.5 式（36）–（37） | `mmd_loss` 对应的核与模拟输出 | 训练实现返回平方 MMD；理论段的 MMD 为其平方根。RKHS 上界是数学命题，方法测试不替代证明。 |
| 4.5 式（38）–（39） | `DTDataset.__getitem__` | 同点击反馈下，低流行度物品获得较高补偿；这不保证其最终排名必然更高。 |
| 4.5 式（40）–（41） | `GPT.contrastive_loss` | 双视图相似度和单向 InfoNCE 对应式（23）–（26）的计算对象。 |
| 5.1.4、5.4 | [paces_protocol.py](paces_protocol.py)：`evaluate_paces`；[long_tail_metrics.py](long_tail_metrics.py)：`item_groups`、`calculate` | 留出的目标不进入模型输入；共同训练候选目录完整排序并过滤历史物品。长尾按训练点击频次定义，输出 Recall、NDCG、长尾命中与排序、覆盖率、推荐占比及平均推荐流行度。 |
| 5.8、5.9 的 PACES-R 对照接口 | `generate_counterfactuals` 的 `random_exposed` 分支 | 随机候选来自同一训练目录，沿用与自改进策略相同的课程筛选和模拟反馈；当前补充实现不验证历史表格中的 PACES-R 数值。 |

## 稿件中的历史实验

第 5 节数值表对应各自的实验运行。本仓库未发布完整数据划分、基线与消融的实验编排、选模记录、噪声及用户分组配置、历史权重与结果文件。公开的损失系数、阈值和评价函数可以作方法核验，不能据此声称已经重新获得这些表格数值。

## 入口与保留类

[run_paces.py](run_paces.py) 保留主入口和参考参数，当前只支持帮助及状态查看，训练和评估返回退出码 `3`。它不分发完整实验后端。

`RewardTransformer`、`VanillaGPT`、`RTAugmenter` 与 `AugDataset` 是兼容研究接口的保留类，不替代上表指定的本稿主路径。原始研究工程中的其他运行脚本不随本次公开包发布。
