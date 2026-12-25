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
