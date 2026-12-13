# PACES

**Popularity-Aware Counterfactual Enhancement for Sequential Recommendation**

面向序列推荐的流行度感知反事实增强方法

## 发布状态

本仓库是论文发表前的**方法源码核验版**。公开内容用于核对模型结构、奖励、候选筛选、损失函数和算法 1 的更新顺序。

**当前发布包不开放完整训练、测试或论文结果复现。** `run_paces.py` 提供主入口、参数帮助和运行接口说明；训练与评估请求会明确提示发布限制，并以退出码 `3` 结束。这个入口不包含完整实验执行后端，安装依赖、补入同名数据文件或改变命令参数均不会启用训练。

论文实验使用的预处理流程、精确数据划分、物品映射、完整实验配置、实验编排脚本、模型权重和结果记录未随本版本发布。仓库内的原始 CSV 不能代替这些材料。方法函数保留正常实现，可逐项阅读和核验；本仓库不承诺阻止第三方根据公开源码自行补全其他实现。

## 环境与依赖

参考工程使用 Python 3.9+ 和 PyTorch。需要检查方法模块时，可在独立环境中安装依赖：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 指定 `torch>=1.13,<3`、`numpy>=1.21,<2`、SciPy、scikit-learn 和 tqdm。安装依赖不会解除当前版本的执行限制。查看入口帮助和发布状态仅需 Python 标准库：

```bash
python run_paces.py --help
python run_paces.py --release-status
```

## 主入口与命令

研究工程的运行顺序为：数据预处理 → 预训练 DT → 预训练 RT → PACES 联合训练。DT、RT 的预训练命令沿用参考工程，最终训练使用 PACES-S 自改进策略。当前公开核验版未提供预处理和 DT/RT 运行脚本；最终训练入口保持上文说明的执行限制。

### 1. 数据预处理

将 `QB-video.csv` 放入 `data/Tenrec/`。参考脚本按当前工作目录读写文件，因此先进入数据目录运行，完成后返回项目根目录：

```bash
cd data/Tenrec
python data_process_Tenrec.py
cd ../..
```

### 2. 预训练 DT（推荐器）

```bash
python run_DT.py --data_name='Tenrec' --ckp=0 --batch_size=512 --epochs=400 --hidden_size=64 --lr=0.005 --dro_reg=0 --debias_evaluation_k=0 --use_exposure_data=0 --action_relabel
```

### 3. 预训练 RT（用户模拟器）

```bash
python run_RT.py --data_name='Tenrec' --ckp=0 --batch_size=512 --epochs=400  --hidden_size=64 --lr=0.005 --dro_reg=0 --debias_evaluation_k=0 --use_exposure_data=0
```

### 4. 训练 PACES（自改进策略）

联合训练过程包含在线反事实增强，最终训练接口如下：

```bash
python run_paces.py \
    --data_name Tenrec \
    --epochs 400 \
    --batch_size 512 \
    --hidden_size 64 \
    --learning_rate 0.005 \
    --lambda_val 0.03 \
    --beta 0.01 \
    --eta 0.01 \
    --tau_max 0.5 \
    --tau_min 0.1 \
    --aug_ratio 0.6 \
    --augment_strategy bootstrap \
    --action_relabel \
    --eval_freq 50
```

多行命令中的 `\` 是 Bash 续行符；在 PowerShell 中可将命令合并为一行。

## 主要参数与论文对应

| 参数 | 接口默认值 | 对应内容 |
| --- | --- | --- |
| `--epochs` | `400` | 训练轮数；第 5.1.3 节 |
| `--batch_size` | `512` | 批次大小；第 5.1.3 节 |
| `--hidden_size` | `64` | 物品嵌入与共享状态维度 |
| `--nlayers` / `--nhead` | `2` / `8` | 决策 Transformer 层数与注意力头数 |
| `--context_length` / `--encoder_length` | `10` / `10` | 决策上下文与状态历史窗口 |
| `--aug_length` | `10` | 增强后缀长度 |
| `--learning_rate` | `0.005` | 学习率；AdamW 更新 |
| `--lambda_val` | `0.03` | 流行度补偿；式（8）–（11） |
| `--beta` | `0.01` | 对比学习权重；式（22）–（27） |
| `--eta` | `0.01` | 平方 MMD 权重；式（28）–（32） |
| `--tau_max` / `--tau_min` | `0.5` / `0.1` | 课程阈值；式（19） |
| `--aug_ratio` | `0.6` | 增强采样预算比例 |
| `--seed` | `42` | 随机种子；第 5.1.3 节 |

其余选项见 `--help`。`max_timestep=200`、`target_return=1.0`、`discount=1.0`、`replace_prob=1.0` 和核带宽 `1.0` 来自参考接口，不构成论文全部实验的逐项配置记录。

## 数据接口

[Tenrec QB-video 原始 CSV](data/Tenrec/QB-video.csv) 已包含；来源和许可见 [数据说明](data/Tenrec/README.md)。论文还使用 ZhihuRec 与 KuaiRand 数据，但本发布包未提供其原始数据及实验划分。

参考工程接受按时间排列的曝光序列。每行由空格分隔的 `item_id:click` 组成，物品编号为正整数，反馈为 `0` 或 `1`；编号 `0` 保留作填充。各划分共用物品映射，验证和测试序列以留出的点击事件结尾。

| 参考输入 | 含义 | 当前状态 |
| --- | --- | --- |
| `ori_Exposure_Train4RT.txt` | 原始训练曝光序列 | 未发布 |
| `Valid.txt` | 验证序列及选模输入 | 未发布 |
| `Test.txt` | 测试序列 | 未发布 |
| 精确预处理、划分、映射及实验配置 | 保持论文实验条件一致 | 未发布 |
| 实验编排后端、checkpoint 与结果记录 | 完整运行及论文表格复现 | 未发布 |

## 方法实现与核验

完整位置索引见 [论文与源码对照](METHOD_MAP.md)，本次核验范围见 [核验说明](REVIEW_STATUS.md)。

| 文件 | 可核验内容 |
| --- | --- |
| `datasets_DT.py` | 曝光历史窗口、后续首次点击目标、流行度奖励、折扣回报和来源标记 |
| `model_DT.py` | 共享 GRU、回报条件因果 Transformer、两层 MLP 模拟器、双 Dropout 单向 InfoNCE |
| `paces_protocol.py` | 自改进与随机候选、余弦差异筛选、模拟反馈、增强前缀处理、共同目录完整排序 |
| `trainer_DT.py` | 推荐交叉熵与对比损失、真实反馈 BCE、平方 MMD、模拟器阶段的梯度隔离 |
| `co_training.py` | 共享模型连接、课程调度、增强与来源合并、先推荐器后模拟器的单轮方法流程 |
| `long_tail_metrics.py` | Recall、NDCG、长尾命中与排序、覆盖率、推荐占比和平均推荐流行度 |
| `run_paces.py` | 预发表主入口、参数帮助与明确的执行限制 |

论文第 4.5 节的集合包含关系和 RKHS 上界属于数学推导；源码展示其计算对象。方法级核验不证明这些定理，也不验证第 5 节的历史数值表。消融批量运行、其他基线、噪声与用户分组实验、实际耗时和显存测量的编排材料未公开。

`RewardTransformer`、`VanillaGPT`、`RTAugmenter` 和 `AugDataset` 等保留类来自兼容研究接口。本稿第 4 节的方法路径以 `co_training.py`、`GPT`、`MLPUserSimulator` 和 `paces_protocol.py` 为准，具体函数见对照表。

## 来源与引用

实现保留了 [CaseRec 参考工程](https://github.com/ZiqiZhao1/CaseRec) 的部分组件，对应 [Zhao 等人的 SIGIR 2025 论文](https://doi.org/10.1145/3726302.3730005)。上游工程还引用了 [S³-Rec](https://github.com/RUCAIBox/CIKM2020-S3Rec) 和 [DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO)。Transformer 源码中的原 MIT 许可声明予以保留。
