# 执行状态（2026-11-20 晚更新）

- 已全部完成并写入 `report.md`：Podcast ECoG 主实验（岭回归、卷积+GRU 网络、错位对照、层扫描、数据量曲线、电极消融、重合成）和复现 1（Verwoert 2022）。
- 复现 2（LibriBrain MEG 音素）已按论文自己的配置重做并成功：100 样本平均时测试集平衡准确率 0.604 ± 0.035（10 种子），与论文"超过 60%"一致；结果在 `results/libribrain/avg/` 和 `report.md`。最初按 Colab 教程跑的 0.085 是教学模型，已在报告中注明。
- 新增 Podcast ECoG 多次平均音素分类（`code/podcast/avg_phoneme.py`），结果在 `report.md`。
- 现在没有任何后台进程在运行。
- 未做：Brain-to-Text '25（Dryad 需要登录令牌）；HuBERT unit 声码器重合成；与 Verwoert 论文图中数值的逐一核对。
- Python 环境、LibriBrain 原始数据（56 GB）和分组文件在节点本地盘，作业结束后可能被清；用 `code/setup_env.sh <前缀>` 重建，并相应修改 `code/env.sh`；LibriBrain 数据用 `code/libribrain/libribrain_download.py` 重下（约 6 分钟），分组用 `code/libribrain/prep_groups.py` 重建（约 3 分钟）。特征缓存已镜像到 `data/podcast_cache/`。

## 2026-11-22 更新（节点 ax22）
- 新增语音重合成 demo（Dutch sEEG + Vocos 声码器），结果在 `results/demo/` 和 `report.md` 的 Demo 一节：可听、时序和频谱形状对，但 Whisper 认不出任何解码词。
- 未做：声学污染检查（Roussel et al. 2020），对语音产生数据很重要。
- 本地环境已在 ax22 重建（`code/setup_env.sh` 后另装了 `vocos`）；作业结束后同样会被清。

## 2026-11-22 晚更新（节点 ax01，RTX 2080 Ti）
- 新增英语 ECoG（HB02，Flinker 实验室公开数据）：50 词分类 5 折嵌套交叉验证 top-1 21%（随机 2%）；"先识别再合成"在官方测试集上让 16% 的词可被识别；不用标签的逐帧重建仍在随机水平。见 `report.md` 和 `results/hb02/`。
- 盲听材料：`results/hb02/audio/blind_reconstruction/`，答案在 `results/hb02/audio/blind_reconstruction_ANSWER_KEY.csv`。

## 2026-11-23 上午更新（节点 ax12，A40）：T15 brain-to-voice（Wairagkar 2025）

- 数据：Dryad doi:10.5061/dryad.2280gb64f（CC0），用户上传到 `data/`。对照实验包（0.71 GB）完整；`t15_neural_data.zip`（26158469306 字节，sha256 26e40f7a…）重传中。
- 环境：`code/b2v/setup_b2v.sh <本地目录>`（TF 2.10.1 pip + conda CUDA 11.2/cuDNN 8.1；keras-self-attention 只有源码包；LPCNet 需 `--disable-shared`）。编好的声码器备份在 `tools/lpcnet_demo`。Whisper 评测用原来的 `code/setup_env.sh` 环境。
- 对照实验（day 482，10 个 block × 24 句，50 词词表；每个 block 的解码器没见过该 block）：作者预训练解码器 → LPCNet → Whisper large-v3-turbo 自由转写。
  - 神经合成：每句 WER 中位 33.3%，句对 WER 中位 37.5%，合并 WER 41.0%，PER 中位 37.5%；16% 的句子全对。论文（人工听写 30 句）：WER 43.6%，PER 37.1%。
  - 残余语音（听诊器麦克风）：WER 中位 100%（只转出 "mm mm"）；论文 100%。
  - 错配对照（转写对比其他句子的提示）：WER 中位 100%。
  - 结果：`results/b2v/control/asr_control.csv`、`asr_summary_control.csv`；音频 `results/b2v/control/wav/`。
- 断点续跑：`code/b2v/synth_b2v.py` 每个 block/session 写 `parts/*.csv`，重跑自动跳过已完成部分。
- 下一步：大包传完 → 校验 sha256 → 用各 session 自带解码器（只用更早 session 训练）合成全部评测句 → Whisper 评测。

### 11:55 进度：全会话合成已挂后台自动链（等待上传）
- 上传进度：11:53 时 11.0/26.2 GB，约 4.9 MB/s，预计 12:45 左右传完。
- `code/b2v/run_sessions.sh` 已用 nohup setsid 在后台运行，会话断开不影响。步骤依次为：
  1. 等待上传完成。
  2. 校验 sha256（标记文件 results/b2v/sessions/stages/sha_ok）。
  3. 解压到 $LOCAL/b2v_data（本地标记 .neural_extracted）。
  4. 逐会话合成（results/b2v/sessions/parts/，做完的会话会跳过）。
  5. Whisper 评估。
  - 日志：results/b2v/sessions/chain.log。
- **断点续跑**：重新执行 `nohup setsid bash code/b2v/run_sessions.sh > results/b2v/sessions/chain.log 2>&1 &` 即可，已完成的阶段和会话自动跳过。
  - 如果换了节点，先跑 `code/b2v/setup_b2v.sh $LOCAL`，并确保 $LOCAL/env 里有 Whisper 和 g2p_en。

### 13:40 进度：上传第二次中断，已从部分 zip 中恢复数据并开始合成
- 上传在 13:06 停在 21.23/26.16 GB（81%）。
- 用 `code/b2v/salvage_zip.py` 按本地文件头逐个解出完整文件并做 CRC 校验，不需要 zip 末尾的目录。这个 zip 在 macOS 上打包，用了 data descriptor，所以采用流式解压。
  - 结果：117 个文件 OK，截断点在 t15_day041_neural_data.mat。
  - 解压位置：$LOCAL/b2v_partial/Dryad_T15_all（软链接 t15_neural_data）。
- 有解码器、且数据完整的会话共 7 个：
  - day110：初步评估 110 个试次。
  - day172–188：正式评估 748 个试次，另有 free response / mimed / spelling 若干。
  - 论文共 956 个评估句，缺 day193/195。
- 合成只处理 "Evaluation*" 试次。只要有闭环实时音频（brain2voice_pred_audio_16kHz）就另存为 closedloop 条件。
  - 运行脚本：results/b2v/sessions/run_partial.sh；日志：partial.log；按会话保存进度。
- test_idx.mat：random_test_idx（90 个）和 video_test_idx（38 个）是全局试次编号，对应论文人工听辨的基准句。
  - 要换算成具体会话，需要所有会话的试次数，缺失会话的 .mat 还没拿到。
- 完整 zip 传完后，运行 run_sessions.sh 补齐剩余会话（已改为能识别 Dryad_T15_all 目录）。

### 17:50 结果：T15 评估会话（7 个会话，970 个评估试次；用部分 zip 恢复的数据）
- 方法：
  - 用作者在每个会话闭环时用的解码器（只用之前的会话训练），离线重新合成语音，记为 neural。
  - 同时直接取数据里存的实验当时实时合成的音频，记为 closedloop。
  - 两者都用 Whisper large-v3-turbo 开放转写。
- 主评估集是 "Evaluation trial"，共 748 句（day172–188；论文 956 句，缺 day193/195）：

  | 条件 | 中位句 WER | 句对 WER | 合并 WER | 中位 PER | 完全正确 |
  |---|---|---|---|---|---|
  | 离线重合成 (neural) | 50.0% | 53.3% | 58.5% | 46.2% | 5.7% |
  | 作者实时音频 (closedloop) | 50.0% | 50.0% | 58.5% | 46.7% | 4.4% |
  | 对照（拿别的句子当答案） | 100% | | | | |

  论文：人工听写中位 WER 43.75%。
- 其他试次类型：
  - day110 初步评估：WER 40%（closedloop 33%）。
  - free response：65%。
  - mimed：67%。
  - spelling：100%（Whisper 本来就不适合识别拼读字母）。
- 结论：
  - 离线重合成和作者实时音频的 WER 几乎一样，说明我们的流程忠实复现了作者的系统。
  - 和论文 43.75% 的差距，主要来自转写方式不同（Whisper 不如人耳会利用上下文）以及缺 2 个会话。
  - 逐句 WER 的相关只有 0.29：同一句话离线和实时版本细节不同，Whisper 的结果也有随机性。
- 文件：
  - results/b2v/sessions/asr_sessions.csv、asr_summary_sessions.csv。
  - 示例与图：results/b2v/sessions/demo/（examples_sessions.wav/.txt、wer_sessions.png）。
  - 对照实验的同类文件在 results/b2v/control/demo/。

### 18:47 数据：day193/day195 已上传并整理
- 上传完成：data/t15_extra/t15_day193、t15_day195，每个会话 4 个文件齐全（day195 的 neural_data 在 18:41 传完）。所有 .mat / .h5 都能正常读取，没有截断。
- day193：432 个试次，其中 Evaluation trial 86 个；解码器 brain2voice_t15_day188.h5。
- day195：305 个试次，其中 Evaluation trial 130 个；解码器 brain2voice_t15_day193.h5。
- 已复制到本地 $LOCAL/b2v_partial/Dryad_T15_all/t15_day193、t15_day195（大小已核对一致；共享盘上的原件保留）。还没有跑合成和评估。

### 19:09 结果：完整评估集（8 个会话 day172–195，964 句 "Evaluation trial"；论文 956 句）

| 条件 | 中位句 WER | 句对 WER | 合并 WER | 中位 PER | 完全正确 |
|---|---|---|---|---|---|
| 离线重合成 (neural) | 50.0% | 53.3% | 57.2% | 45.5% | 6.2% |
| 作者实时音频 (closedloop) | 50.0% | 50.0% | 57.5% | 45.0% | 4.8% |
| 对照（拿别的句子当答案） | 100% | | | | |

- 论文：人工听写中位 WER 43.75%。
- 我们用 Whisper 转写，比论文约高 6–9 个百分点。离线重合成和作者实时音频的结果一致。
- 中位数受短句 WER 取值离散的影响，bootstrap 置信区间退化为 [0.5, 0.5]，所以合并 WER 更有参考价值。
- 补齐 day193/195 前的 7 会话结果另存为 *_7sess.csv。
- 示例与图已更新：results/b2v/sessions/demo/。

## 2026-12-03 更新（节点 ax12，A40）：T15 Transformer 解码器重跑前三个数据集
- 代码：`code/t15dec/`。`voiceformer.py` 是 T15 解码器（Wairagkar 2025）的 PyTorch 移植；`podcast_t15.py`、`hb02_t15.py`、`libribrain_t15.py`（+ `run_libribrain_t15.sh`）、`resynth_t15.py`；`summarize_t15.py` 生成 `results/t15dec_comparison.md`。
- 结果：只有 HB02 逐帧重建改善（2 选 1 0.727 → 0.783，4 选 1 0.455 → 0.539，逐词配对 p ≈ 0.005），已写入报告第 4、5、7、8 节；Podcast、LibriBrain、HB02 分类都没有改善，报告保留原结果。
- 环境与数据在本节点本地盘（会被清）：`code/setup_env.sh` 重建后另装 `vocos pnpl torchmetrics huggingface_hub`；HB02.h5 从 Mendeley 公共 API 重下（sha256 018294…aa5d）；LibriBrain 用 `libribrain_download.py` 重下，`prep_groups.py` 分 k=100 和 k=10 两次跑（k=10 一次要约 30 GB 显存）。
- 日志：`logs/t15dec/`；报告修改前的版本：`logs/t15dec/report_english_datasets.before_t15.md`。

## 2026-12-03 更新（节点 ax22，A40）：T15 解码器移植修正后全部重跑（取代上一条的结论）
- 移植错误：`voiceformer.py` 第一版每个 Transformer 块末尾少了 T15 的 LayerNorm（brain2voice.py 的 "post-layer norm 3"），初始化用的是 PyTorch 默认值。第二版补上 LayerNorm，按 Keras 2.10 默认初始化（Glorot 均匀，偏置 0；注意力核按 3 维形状算 fan）。第一版结果存档在 `results/t15dec_v1_noLN3/`。
- 结果（`results/t15dec_comparison.md`）：三个数据集都没有显著改善。HB02 逐帧重建 2 选 1 0.747 / 4 选 1 0.504（对照 0.645 / 0.350），与卷积 + GRU 逐词配对 p = 0.27 / 0.10，上一条"HB02 改善"不成立，报告第 4、5、7、8 节已改回。LibriBrain k=100 0.572（官方 CNN 0.604，p = 0.045），k=10 0.156，单次 0.037。Podcast 对比损失 top-10 0.51–0.78（卷积 + GRU 0.69–0.78）。
- Podcast 回归崩溃：hubert:1、hubert:9、wav2vec2:7、whisper:12 的 Huber 回归在前约 40 步内最后一层 512 个 ReLU 全部失活，输出恒定。诊断结果：原因是 Keras 的零偏置初始化，不是 LayerNorm。按原设置保留，报告中注明。
- Podcast 改为按折拆分：`podcast_t15.py --tag a --targets ... --folds K`（每折一个 GPU 任务，burst 分区），完成后 `--tag a --merge`。中间结果在 `results/podcast/parts/`。burst 分区可被抢占，任务加了 `--requeue`，已完成的折会跳过。
- LibriBrain 验证集选的噪声增强：k=100 和 k=10 都是关。
- 报告修改前的版本：`logs/t15dec/report_english_datasets.before_v2.md`；日志：`logs/t15dec/`（中断的那次 Podcast 运行在 `logs/t15dec/v2_aborted/`，第一版日志在 `logs/t15dec/v1_noLN3/`）。
