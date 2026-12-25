# CRAFT 复现修改记录

基线为 09c9283，工作分支为 repro/mixer。可用 git diff 09c9283 -- craft_model.py 审核全部模型改动。

## 第一次修改：修复 TokenSubspaceMixer

原路径 fc1 → 固定八倍 SwiGLU → fc2 在倍率为 4 时把 4D 传给要求 D 的层。删除外层 fc1、fc2，由已有 SwiGLU 类承担门控投影，使用构造参数 hidden_mult。重排、前后归一化、Dropout 和残差沿用基线。默认倍率为 4，此时投影为 D → 8D，分成两个 4D 分支，门控相乘后投影回 D。

论文第 4.3 节描述归一化 SwiGLU 通道混合。单个 SwiGLU 与倍率 4 是本次复现选择。旧 Mixer 权重与新参数结构不兼容。

## 验证记录

在本目录运行 /workspace/craft-venv/bin/python -B verify_mixer.py。固定种子 42，CPU，训练模式，单批 2 个合成样本。模型宽度 420、嵌入宽度 64、4 个头、每域 2 个 Intent、SwiGLU 序列编码器、2 个 Block。合成输入使用一个行为域、10 个上下文 token，混合 token 总数为 12，420 可被 12 整除。

完整 CRAFTModel 前向通过，分类输出 [2,1]、辅助输出 [2]。对两个输出构造平方均值损失并反向传播，两层 Mixer 的门控投影均收到有限非零梯度。合成整数特征只覆盖一个字段，会触发内置字段顺序长度提醒。真实配对特征、数据划分和论文 AUC 仍待验证。

## 真实样本验证：等待数据

论文附录引用 https://huggingface.co/datasets/TAAC2026/second_round_sample_1000 。工作区内未找到比赛样本。从当前环境访问该数据集目录 API 返回 HTTP 403，重试后结果相同，数据集页面和预览服务亦返回 403。本次真实样本数为 0，前向、损失和反向传播均待验证。取得样本分片及其字段定义后，从字段映射开始继续。

已收到 demo_1000.parquet 的附件引用。附件传入执行工作区时超过 32 MiB 的单文件上限，未读取行或运行模型。可从原文件保留全部列，导出首批 8 行的独立 Parquet 后继续。

## 真实样本验证：通过

在 CPU 用上传的 demo_8.parquet 全部 8 行跑通两层 CRAFTModel 的训练模式前向和一次反向。沿用宽度 420、4 头、每域 2 个 Intent、SwiGLU 序列编码器、倍率 4。四域最大序列长度为 957、1524、736、3119，按域补齐且不截断。模型使用 22 个上下文 token 和 8 个 Intent，覆盖全部 10 个配对字段。分类输出 [8,1]，辅助输出 [8]，诊断损失 6.167177。所有已生成梯度均有限，两层 Mixer 的门控投影梯度均非零。

新增 verify_real_batch.py，模型代码沿用 c75f2c3。运行命令为 `/workspace/craft-venv/bin/python -B verify_real_batch.py <Parquet 路径>`。该环境新增 PyArrow 27.0.0 用于读取数据。复现脚本按仓库内置字段顺序提取用户字段，额外用户整数列及顶层原始 ID 未纳入。类别在批内重编码，缺失值按模型输入编码补齐。时间列按观测值识别并以 UTC 派生时间特征，时间桶和间隔桶使用缺失占位。压缩 token 数取用户 2、物品 1，使混合 token 总数 30 整除 420。这些是验证设定，仍待和原始预处理核对。

8 行的 label_type 均为 1。诊断损失使用 logits 平方均值和基于真实标签时间差的 Smooth L1，未运行参数更新或评估 AUC。真实训练需确认标签语义、时间桶规则和训练集词表，并用含两类标签的独立验证集计算 AUC。

## 公开复赛样本：真实标签短训练

输入为用户提供的 demo_part_01.parquet 至 demo_part_10.parquet，共 1,000 行。参照参赛仓库 2.0.1 归档的官方 baseline dataset.py 第 512 行，label_type=2 为正例，1 为负例。用固定盐 42 对 user_id 取 SHA-256，按桶保留约 20% 验证样本。检查用户无交集。训练 802 行（53 正例），验证 198 行（16 正例）。

运行 `/workspace/craft-venv/bin/python -B train_public_sample.py /workspace/attachments/*/demo_part_*.parquet`。模型使用修复后的双层 CRAFT，宽度 420，保留 Mixer 和倍率 4。训练集拟合类别词表和可变长整数特征宽度，验证集复用，未见 ID 使用保留标记。每个域使用请求时刻以前至多 32 个最新行为，按时间倒序补齐。时间字段和缺失时间桶沿用之前的验证映射。UTC、32 条上限、按用户哈希划分和仅使用分类 BCE 都是公开样本实验的设定。训练使用 CPU、AdamW、学习率 0.0003、批大小 8、随机种子 42、12 次参数更新。

运行通过。验证 BCE 从 0.670169 变为 0.679681，ROC-AUC 从 0.438187 变为 0.471497。第 1 步训练批次 BCE 为 0.669502，第 12 步为 0.549351，两步使用不同批次。分类层权重实际更新且有限。12 次更新只用于验证训练链路，约消耗 96 条训练样本，不能据此判断收敛、模型优劣或论文成绩。归档的样本 schema 与线上 schema 均给出四域时间戳字段 39、67、27、26。

## 公开复赛样本：完整一轮与同划分基线

沿用上一节的 802/198 用户隔离划分、词表、类别标签和每域 32 条行为的上限。运行 `/workspace/craft-venv/bin/python -B train_public_sample.py --full-epoch --compare --batch-size 16 /workspace/attachments/*/demo_part_*.parquet`。两模型分别从随机初始化训练，使用固定种子 42、相同的样本顺序、AdamW 学习率 0.0003 与分类 BCE。每组各覆盖全部 802 条训练样本一次，51 次参数更新。表中的验证指标按同一 198 条样本计算。

轻量基线复用 CRAFT 的特征 tokenizer、逐域序列池化、IntentGenerator 和分类头，设置 0 个 CRAFT Block，因此可用相同输入比较有无两个 Block 的整体差异。参数量也随之变化。它是本地对照，和比赛官方基线的结构不同。此轮将批次排列随机数与模型随机数分开，便于两模型使用完全相同的批次。若需精确重跑此前的 12 步短训练，请使用当时的提交 26cebab。

| 模型 | 参数量 | 随机初始化验证 AUC | 一轮后验证 AUC | 一轮后验证 BCE |
| --- | ---: | ---: | ---: | ---: |
| 两层 CRAFT | 195,391,921 | 0.438187 | 0.418613 | 0.342651 |
| 零 Block 对照 | 165,683,219 | 0.563187 | 0.496909 | 0.439100 |
| 固定训练集正例率 53/802 | 0 | 0.500000 | 0.500000 | 0.282386 |

两个模型均完成 51 次更新、各覆盖 802 条训练样本，分类层参数更新且保持有限。两层 CRAFT 的验证 BCE 低于零 Block 对照，但 AUC 也更低。两个训练模型的 AUC 和 BCE 都没有超过固定正例率参考。这次结果只覆盖单一种子与固定划分的 16 个验证正例，无力支持架构优劣或论文分数的结论。

运行环境为 PyTorch 2.8.0+cpu、PyArrow 27.0.0。运行日志在 /workspace/scratch/craft-public-epoch-seed42.log。将分片按文件名排序，用一行“文件名、空格、文件 SHA-256、换行”生成的清单 SHA-256 为 8c922c1aba065ba0313cfd64b81e2166f7aa902499a2def2d0f7e9cf258964cf。

## Mixer 对照：保留两层外部 FC

比较当前单 SwiGLU 与恢复外部 FC 的 Mixer。后者保留原代码中 SwiGLU 后、fc2 前的 Dropout。外层 fc1 从 420 投影到 1680，内部 SwiGLU 在 1680 维上接收和输出张量，外层 fc2 投影回 420。重排、归一化和残差沿用同一实现。

单 SwiGLU 门控宽度为 1680。保留 FC 的方案用 140 维门控瓶颈，因此两组线性矩阵权重总数相等。对于模型宽度 D、外部宽度 H=4D、窄门控宽度 G，单 SwiGLU 的权重数为 3DH，带外部 FC 的权重数为 2DH+3HG，所以取 G=D/3。含偏置和归一化参数时，每个 Mixer 分别为 2,121,420 和 2,121,700 个参数，差 280。CPU 随机张量测试确认后一种 Mixer 的输入输出均为 [2,30,420]，各参数均获得有限梯度。

沿用公开复赛样本预处理和 802/198 用户隔离划分。每组各跑一整轮，批大小 32，AdamW 学习率 0.0003，种子 42 与 43。每个种子内共享样本顺序和 Mixer 以外的模型初始权重。运行命令如下。

```bash
for seed in 42 43; do
  /workspace/craft-venv/bin/python -B train_public_sample.py \
    --full-epoch --compare-mixers --batch-size 32 --seed "$seed" \
    /workspace/attachments/*/demo_part_*.parquet
done
```

这个对照检验的是近似等参数预算下的两种 Mixer。保留 FC 的同时缩小了门控隐藏宽度，实验不能单独归因于增加两层 FC，也没有测量保留原内部八倍倍率时的表现。

| 种子 | 单 SwiGLU 验证 AUC | 保留 FC 验证 AUC | 单 SwiGLU 验证 BCE | 保留 FC 验证 BCE |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.482143 | 0.485234 | 0.450441 | 0.465533 |
| 43 | 0.452610 | 0.503091 | 0.408049 | 0.349844 |
| 平均 | 0.467376 | 0.494162 | 0.429245 | 0.407688 |

四次运行各覆盖 802 条训练样本，完成 26 次有效参数更新。保留 FC 的方案在两个种子下分别提高 AUC 0.003091、0.050481，验证 BCE 一升一降。验证集只有 16 个正例，且两次种子使用同一划分，结果仅提供方向性证据。日志在 /workspace/scratch/craft-mixer-seed42.log 和 /workspace/scratch/craft-mixer-seed43.log。

## 零 Block 对照：共享初始化

分支按结构重命名。原 repro/mixer 改为 repro/mixer-direct-swiglu，原本地 repro/mixer-projections 改为 repro/mixer-outer-fc。之前记录的旧名称对应当时的分支。

与保留 FC 的实验使用相同的 Parquet 分片、802/198 用户划分、训练集词表、每域 32 条行为、批大小 32、种子 42 和 43、AdamW 学习率 0.0003、分类 BCE，以及相同的一轮训练批次顺序。确认输入分片的清单哈希与前面记录一致。每个种子先构造同一个双 Block 模型以完全对齐所有共享层初始权重，然后移除两个 Block，保留 tokenizer、序列池化、IntentGenerator 和分类头。保留 FC 的实验在替换 Mixer 后恢复随机数状态，因此两组移除或替换模块后以同一随机数状态开始训练。各模型实际执行的 Dropout 操作及参数规模会随架构变化。

运行方式与上节相同，将 `--compare-mixers` 替换为 `--matched-zero-block` 即可。该对照测量整个双 Block 架构的差异，Mixer 单项影响应使用上节两种双 Block 方案的对照。

| 种子 | 零 Block 验证 AUC | 保留 FC 验证 AUC | 零 Block 验证 BCE | 保留 FC 验证 BCE |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.520948 | 0.485234 | 0.502487 | 0.465533 |
| 43 | 0.459478 | 0.503091 | 0.402042 | 0.349844 |
| 平均 | 0.490213 | 0.494162 | 0.452264 | 0.407688 |

两次零 Block 训练均完成 26 次更新，各覆盖全部 802 条训练样本。保留 FC 的方案相对零 Block 的平均 AUC 提高 0.003949，但两个种子的差异方向相反。两次验证 BCE 均下降。验证集只有 16 个正例。日志在 /workspace/scratch/craft-matched-zero-seed42.log 和 /workspace/scratch/craft-matched-zero-seed43.log。
