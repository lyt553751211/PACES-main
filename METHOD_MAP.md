# PACES 论文与源码对照

对照《面向序列推荐的流行度感知反事实增强方法》2026 年 12 月 2 日稿件的当前保存版本。PACES 方法路径以自改进策略为准。

| 论文位置 | 源码位置 | 核对内容 |
| --- | --- | --- |
| 3.1 式（1）–（2） | [datasets_DT.py](datasets_DT.py)、[model_DT.py](model_DT.py) | DTDataset 接收按时间排列的物品与二元反馈，构造历史窗口和首次后续点击目标。GPT 根据历史预测下一点击物品。 |
| 3.2 式（3） | [datasets_DT.py](datasets_DT.py)、[paces_protocol.py](paces_protocol.py) | 真实反馈来自记录的曝光事件。候选反馈由模拟器估计，式（3）的概率分解用于定义问题。 |
| 3.3 式（4） | [paces_protocol.py](paces_protocol.py)、[co_training.py](co_training.py) | 生成样本枚举前缀、截断并在增强数据内部去重。原始与增强样本分别标记后拼接，同一序列可以从两个来源进入训练。 |
| 4.1 框架概述 | [co_training.py](co_training.py) | build_shared_models 将模拟器连接至推荐器的共享状态编码器及物品表。co_train_epoch 展示一轮内的增强与交替更新。 |
| 4.2.1 式（5）–（7） | [model_DT.py](model_DT.py) | Seq2SeqEncoder 将物品与行为嵌入逐元素相加，由 GRU 编码。encode_state_windows 按样本及时间位置对齐输入和有效长度。 |
| 4.2.2 式（8）–（11） | [co_training.py](co_training.py)、[datasets_DT.py](datasets_DT.py) | calculate_popularity_dict 统计原始曝光日志的点击频次并进行 Min-Max 归一化。DTDataset 仅对点击事件加入补偿，并按曝光时间顺序递推折扣回报。 |
| 4.2.3 式（12）–（16） | [model_DT.py](model_DT.py)、[paces_protocol.py](paces_protocol.py) | GPT 将回报、状态与动作嵌入交错输入因果 Transformer，线性投影得到物品分数。损失使用结合 LogSoftmax 的交叉熵，候选生成直接对分数取最大值，二者分别对应概率训练和最大概率选择。 |
| 4.3.1 式（17） | [model_DT.py](model_DT.py)、[co_training.py](co_training.py) | MLPUserSimulator 将共享状态与候选物品嵌入拼接，使用两层线性映射和 ReLU。点击分数经 Sigmoid 等价于双输出的点击概率。 |
| 4.3.2 式（18）–（21） | [co_training.py](co_training.py)、[paces_protocol.py](paces_protocol.py) | curriculum_threshold 按训练轮次线性更新阈值。generate_counterfactuals 用共享物品嵌入求余弦差异，候选通过筛选后才调用模拟器。预测点击概率严格大于 0.5 记为一次模拟点击。 |
| 4.4.1 式（22）–（27） | [model_DT.py](model_DT.py)、[trainer_DT.py](trainer_DT.py) | 有效下一点击目标参与推荐交叉熵。contrastive_loss 对同一批物品嵌入做两次独立 Dropout，展平归一化后计算单向 InfoNCE。DTTrainer 合并两项损失。 |
| 4.4.2 式（28）–（32） | [model_DT.py](model_DT.py)、[trainer_DT.py](trainer_DT.py) | RewardTrainer 将模拟反馈位置从 BCE 中屏蔽，原始与增强位置的有效模拟输出用于高斯核平方 MMD。模拟器的梯度在共享编码器和物品嵌入处截断，优化器更新 MLP。 |
| 4.4.3 算法 1 | [co_training.py](co_training.py)、[trainer_DT.py](trainer_DT.py) | co_train_epoch 按候选生成与筛选、合并数据、更新推荐器、更新模拟器的顺序组织一轮训练。两个更新使用同一份带来源标签的混合数据。 |
| 4.5 式（33）–（41） | [paces_protocol.py](paces_protocol.py)、[trainer_DT.py](trainer_DT.py)、[datasets_DT.py](datasets_DT.py)、[model_DT.py](model_DT.py) | 候选接受集合、平方 MMD、补偿奖励和对比表示分别对应相应计算。集合包含关系与上界属于论文推导。 |
| 5.1.4 与 5.4 | [paces_protocol.py](paces_protocol.py)、[long_tail_metrics.py](long_tail_metrics.py) | 在共同候选目录中做完整排序，按训练点击频次定义长尾。计算 Recall、NDCG、长尾命中与排序、覆盖率、推荐占比及平均推荐流行度。 |

## 稿件中的历史实验

图 1 的增强子图及第 5.1.3、5.8 和 5.9 节仍包含早期候选策略说明或历史对照结果。这里的 PACES 方法路径对应自改进配置。第 5 节数值表对应各自的实验运行，专用配置、完整选模流程、数据划分和历史模型权重保存在原实验目录。
