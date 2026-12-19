# 神经语音解码：总计划（文献 → 数据 → 复现 → 结论）

负责人：Weiyu Chen　|　日期：2026-11-20　|　状态：文献调研已完成，待执行

## 0. 一句话方案

在**同一份公开 ECoG 数据、同一套解码器、同一套指标**下，比较三类解码目标：
(A) 直接声学特征（mel 谱）、(B) 音素、(C) 预训练语音模型特征（wav2vec2 / HuBERT / Whisper）。
另外用两个公开基线各复现一次 A 和 B 的代表方法，保证我们的数字可以和文献对上。
最后回答课题的核心问题：**哪种表征最容易从脑信号中解出，以及结果多大程度依赖预训练先验。**

## 1. 文献调研

### 1.1 三条技术路线

| 路线 | 代表工作 | 做法 | 要点 |
|---|---|---|---|
| A 直接声学重建 | Pasley 2012 (PLoS Biol)；Akbari 2019 (Sci Rep)；Angrick 2019 (J Neural Eng)；Verwoert 2022 (Sci Data)；Chen 2024 (Nat Mach Intell)；Wairagkar 2025 (Nature) | 神经信号 → 谱图或声码器参数 → 波形 | 线性回归即可得到与谱图相关的重建；DNN + 声码器明显提高可懂度。Chen 2024 用可微语音合成器参数作中间量，48 名被试，代码公开（flinkerlab/neural_speech_decoding），数据未确认公开 |
| B 音素 / 文本 | Moses 2021 (NEJM)；Willett 2023 (Nature)；Card 2024 (NEJM)；Brain-to-Text Benchmark '24 / '25 | 神经信号 → GRU + CTC → 音素序列 → n-gram / LLM 语言模型 → 文本 | 目前准确率最高的路线，但大量收益来自语言模型先验。'24 基准：基线 WER 9.7%，冠军 5.8%，前四名全部是双向 GRU |
| C 预训练语音表征 | Défossez 2023 (Nat Mach Intell)；Metzger 2023 (Nature)；Li 2025 (eLife，声学 + 语言双通路)；Chen 2025 (NYU 博士论文，HuBERT token) | 神经信号 → wav2vec2 / HuBERT 潜空间（回归、对比学习或离散 unit）→ 检索或 unit 声码器合成 | Défossez：对比学习对齐 wav2vec2，MEG 上 3 秒片段检索 top-10 最高约 70%，且深层表征目标优于 mel 目标。HuBERT unit 不含说话人信息，合成的是通用嗓音 |

中间路线：Anumanchipalli 2019 (Nature) 用发音运动学作中间表征，本计划不复现（需要发音反演模型，成本高）。

### 1.2 文献留下的空白（本项目的切入点）

1. A、B、C 三条路线几乎从未在**同一数据、同一解码器容量**下直接比较；各论文的数据、电极、指标都不同。
2. "预训练先验贡献了多少"通常没有被单独量化（语言模型、声码器、SSL 特征各占多少）。
3. 数据量很小时（每人 30 分钟量级），哪种目标更稳，缺少公开可复现的结论。

### 1.3 可用公开数据（已核实可访问）

| 数据 | 模态 / 任务 | 规模 | 适合的路线 | 结论 |
|---|---|---|---|---|
| **Podcast ECoG**（Zada 2025, Sci Data；OpenNeuro ds005574） | ECoG，听 30 分钟英文播客 | 9 人，1330 电极；自带 high-gamma 预处理、原始音频、词级转录、音素特征、80 维 mel、Whisper 特征 | A + B + C 全部 | **主数据集** |
| **SingleWordProductionDutch**（Verwoert 2022；OSF nrgx6） | sEEG，朗读荷兰语单词，同步录音 | 10 人，1103 电极；自带线性重建脚本 | A | **复现 1** |
| **Brain-to-Text '25**（Card 2024；Dryad dncjsxm85） | 微电极阵列，尝试说话 | 1 人，10948 句，45 个 session；自带 GRU 基线代码和预训练权重 | B（无音频） | **复现 2** |
| LibriBrain（PNPL 2025；HuggingFace） | MEG，听有声书 | 1 人，50+ 小时，约 50 GB | B、C | 备选，本轮不做 |
| Gwilliams MEG-MASC 等 | MEG / EEG | Défossez 用的四个数据集 | C | 备选，本轮不做 |

选 Podcast ECoG 作主数据集的理由：唯一一份同时提供侵入式信号、原始音频、音素标注的公开数据，英文刺激可直接用现成预训练模型，预处理好的文件每人约 365 MB，下载和训练都快。
它的局限：是**感知**（听）而非**产生**（说），每人只有 30 分钟。产生侧由复现 1 补充。

## 2. 实验设计

### 2.1 复现 1：直接声学重建（Verwoert 2022）

- 运行官方 `extract_features.py` + `reconstruction_minimal.py`：high-gamma → 线性回归 → mel 谱，10 折交叉验证，Griffin-Lim 合成。
- 验收：10 名被试的谱图相关系数与论文结果图一致。
- 扩展一步：把线性回归换成小型 CNN/GRU，看非线性模型带来多少增益。

### 2.2 复现 2：音素解码（Card 2024 / Brain-to-Text '25 基线）

- 先用官方预训练 GRU 权重在验证集上算音素错误率（PER），与仓库训练日志对上。
- 再在 A40 上从头训练一次基线，确认能复现相同 PER。
- 只评 PER，不接 n-gram 语言模型（需要 Redis 和大内存 LM，而且会混入语言先验）。
- 备用：如果 Dryad 无法脚本下载，改用 Brain-to-Text '24（Willett 2023）数据和 PyTorch 基线。

### 2.3 核心实验：三类目标的同条件比较（Podcast ECoG）

**输入**：官方 high-gamma 信号，降采样到 50–100 Hz，按被试分别建模。

**目标**：

| 编号 | 目标 | 来源 |
|---|---|---|
| A | 80 维 mel 谱 | 数据集自带 / 从 `podcast.wav` 重算 |
| B | 39 类音素（逐帧） | 数据集 `stimuli/phonetic`；若无时间对齐则用 torchaudio 强制对齐 |
| C1 | wav2vec2-base 各层 | HuggingFace |
| C2 | HuBERT-base 各层 | HuggingFace |
| C3 | Whisper encoder | 数据集自带（whisper-medium） |

**解码器**（每个目标都跑同样两档）：
1. 带时间滞后的岭回归（线性基线）。
2. 小型卷积 + GRU 网络；A、C 用回归损失和对比损失（Défossez 的 CLIP 损失）各一版，B 用交叉熵。

**划分**：按时间连续分块的 5 折交叉验证，块之间留间隔，避免时间自相关泄漏。
**对照**：打乱神经信号与刺激对齐的置换基线，给出每个指标的随机水平。

**指标**：

| 指标 | 适用 | 作用 |
|---|---|---|
| 3 秒片段检索 top-1 / top-10 | A、C | **跨目标统一指标**（与 Défossez 可比） |
| 从预测表征线性读出音素的准确率 | A、B、C | 第二个统一指标：解出的表征里保留了多少语音学信息 |
| 逐维 Pearson r | A、C | 与 Pasley / Verwoert 可比 |
| 逐帧音素准确率、PER | B | 与路线 B 文献可比 |
| 重合成后 STOI 与 Whisper 识别 WER | A（HiFi-GAN）、C2（unit 声码器） | 可懂度；预期在 30 分钟数据下接近不可懂，如实报告 |

### 2.4 新想法（只做 3 个，全部复用 2.3 的管线）

1. **层扫描**：wav2vec2 / HuBERT 每一层分别作目标，看哪一层最可解码（浅层声学 vs 深层语音学）。
2. **数据量曲线**：用 5 / 10 / 20 / 全部训练数据重复 2.3，比较 A 与 C 的斜率，直接量化"数据少时预训练表征是否更有优势"。
3. **电极区域消融**：只用颞上回电极 vs 其余电极，看各类目标的信息来自哪里。

## 3. 执行步骤

| 阶段 | 内容 | 产出 |
|---|---|---|
| 1 | micromamba 建环境（PyTorch、MNE、transformers、torchaudio）；下载三份数据 | `env.yml`、`data/` |
| 2 | 复现 1 | 每个被试的相关系数表、与论文对照图 |
| 3 | Podcast 数据管线：读取、对齐、提取全部目标特征、划分 | 缓存的特征文件、对齐检查图 |
| 4 | 核心实验的岭回归档 | 第一版完整对比表 |
| 5 | 核心实验的神经网络档 + 置换基线 | 最终对比表 |
| 6 | 复现 2 | PER 对照 |
| 7 | 三个新想法 | 三张图 |
| 8 | 写结论报告 | `report.md` + 图表 + 音频样例 |

顺序这样排是为了第 4 阶段结束时就已经有一份可用的结论，后面的阶段都是加固和扩展。

**资源**：当前节点 1 块 A40（46 GB）足够；磁盘约 30 GB，全部放在本项目目录下；长训练用 `sbatch` 提交到 naplab 分区，每次只占 1 块 GPU。

**预设的决策（执行中不再询问）**：
- 某个数据集下载失败 → 用上面写的备用方案，报告中注明。
- 某个被试听觉区电极太少、所有目标都在随机水平 → 保留在表里并标注，不剔除。
- 神经网络档不优于岭回归 → 如实报告，不反复调参（每个模型的超参搜索限定在一个固定的小网格内）。
- 复现数字与论文对不上 → 报告差异和已排查的原因，不改指标定义去凑。

## 4. 最终结论的形式

报告将用一张主表（行 = 目标表征，列 = 统一指标，含随机水平和被试间误差）回答：

1. **哪种表征最可解码？** A、B、C 在片段检索和音素读出上的排序，是否跨被试一致。
2. **预训练先验的作用有多大？** C 相对 A 的增益；该增益随数据量如何变化；哪一层最好。
3. **非线性解码器值不值？** 神经网络相对岭回归的增益，在哪类目标上最大。
4. **与文献是否一致？** 两个复现的数字对照，以及 Défossez "深层表征目标优于 mel" 的结论在 ECoG 上是否成立。
5. **局限**：感知而非产生；每人 30 分钟；Brain-to-Text 只有 1 名被试且无音频；重合成可懂度预期很低。

## 参考来源

- Zada et al. 2025, Podcast ECoG dataset: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11844552/ （数据：OpenNeuro ds005574）
- Verwoert et al. 2022: https://www.nature.com/articles/s41597-022-01542-9 ；数据 https://osf.io/nrgx6 ；代码 https://github.com/neuralinterfacinglab/SingleWordProductionDutch
- Card et al. 2024 代码与数据说明: https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text
- Brain-to-Text Benchmark '24 总结: https://arxiv.org/html/2412.17227v1
- Chen et al. 2024: https://doi.org/10.1038/s42256-024-00824-8 ；代码 https://github.com/flinkerlab/neural_speech_decoding
- Défossez et al. 2023: https://www.nature.com/articles/s42256-023-00714-5
- Li et al. 2025 (eLife 双通路): https://elifesciences.org/reviewed-preprints/109400
- LibriBrain / PNPL 2025: https://arxiv.org/abs/2506.10165
- 颅内语言 BCI 综述与评测模板 (2026): https://arxiv.org/pdf/2603.12279

未在本次调研中联网核实、凭既有知识引用的条目：Pasley 2012、Akbari 2019、Angrick 2019、Anumanchipalli 2019、Moses 2021、Willett 2023、Metzger 2023、Wairagkar 2025。写正式报告前会逐条核对。
