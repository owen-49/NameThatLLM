# Name That LLM — 18-way 模型溯源

根据一段 40–250 词的文本，判断它由 18 个前沿 LLM 中的哪一个生成。评估指标为
balanced accuracy（每类 recall 的等权平均）。

## 数据洞察

- 训练集 2,699 条：150 个 prompt × 18 个模型，几乎完整的交叉乘积。
- 每条 prompt 由全部 18 个模型各回答一次，`prompt_id` 是天然的分组变量。
- 测试集约 4,000 条，prompt 未见过；按相同生成协议推断，约为 220 个 prompt × 18 个模型
  （部分缺失），因此测试同样存在 prompt 分组结构。
- 文本长度与模型无强相关（ANOVA p≈0.06），不能靠长度作弊。

## 验证策略

使用 `StratifiedGroupKFold(5, shuffle=True, random_state=42)`，按 `prompt_id` 分组。
普通 StratifiedKFold 会让同一 prompt 的 18 条文本同时出现在训练和验证集，导致
CV 虚高；分组 CV 模拟"未见 prompt"的线上条件。

## 已验证结果（balanced accuracy；除注明外为 5-fold OOF）

| 模型 | argmax BA | +prompt assignment |
|---|---|---|
| Char TF-IDF (2–5) + LR | 0.3101 | 0.3878 |
| Word TF-IDF (1–2) + LR | 0.2793 | 0.3397 |
| Char+Word union + LR | 0.3193 | 0.4178 |
| Stylometry + LightGBM | 0.3030 | 0.3638 |
| Stylometry + SVD128 + LightGBM | 0.3241 | 0.4101 |
| Prompt-mean residual SVD512 + LR | 0.3467 | 0.3619 |
| **Track A 加权融合** | **0.3930** | **0.4412** |
| DeBERTa-v3-base, 1 epoch (fold 0) | 0.1778 | — |
| DeBERTa-v3-base, 2 epochs (fold 0) | 0.2148 | — |
| DeBERTa-v3-base, 3 epochs (fold 0) | 0.2704 | — |
| DeBERTa 3-epoch embeddings + LR (fold 0) | 0.3907 | — |
| DeBERTa 3-epoch residual embeddings (CLS+mean) + LR (fold 0) | 0.4593 | — |
| **DeBERTa 3-epoch residual embeddings (mean pooling) + LR, C=3 (fold 0)** | **0.4796** | — |
| Track A + 1-epoch DeBERTa (fold 0 混合) | 0.4148 | 0.4352 |
| **Track A + B2 (fold 0, α=0.4)** | **0.5093** | **0.5852** |

> 表中标注 `fold 0` 的行为单折验证（本机 24GB / 电池限制，未跑完 5-fold
> DeBERTa）；其余为 5-fold OOF。

DeBERTa 在 fold 0 上的学习曲线为 0.1778 → 0.2148 → 0.2704（1/2/3 epochs，
loss 2.66→2.22→1.97，仍在快速提升），因此 Kaggle notebook 使用 8 epochs。
更重要的是，把 3-epoch encoder 的 pooled embedding 拿出来、减去 prompt 均值后
再训一个 LogisticRegression，fold 0 上达到 **0.4796**（mean pooling、C=3；
CLS+mean 拼接为 0.4593，raw embedding 0.3907），
显著高于 encoder 自己的分类头（0.2704）。这说明 encoder 的表征里含有大量
prompt-invariant 的模型风格信息，只是分类头在少样本下没有充分学出来。
该 **Track B2（residual embedding probe）** 已加入 notebook，成本只是每折一次
前向 + 一个 LR。

在 fold 0 上把 Track A 与 Track B2 按 0.6/0.4 混合，argmax 达 0.5093、
assignment 后达 **0.5852**（Track A 单独为 0.4019 / 0.4185）。这是目前最强的
单折结果，说明 residual embedding probe 与文体学特征高度互补。
即使只训练 1 个 epoch 的 DeBERTa，混合后也有 +1.7 分（0.4185→0.4352），
方向一致。

Track A 的 log-loss 最优权重约为：residual 0.57、stylo-LGBM 0.22、stylo+SVD 0.21，
纯 TF-IDF 线性模型权重为 0。若加上按 balanced accuracy 调优的 18 类乘数，
assignment 后为 **0.4423**（in-sample）。

但 nested CV 检验显示这两个后处理在 OOF 上并不泛化：

- 18 类乘数：in-sample 0.4412 → 0.4423，nested CV **0.4412 → 0.4412（+0.0）**；
- 直接按 BA 优化融合权重：in-sample 0.4412 → 0.4482，nested CV 仅 **+0.0007**。

因此默认流程使用 log-loss 融合权重、关闭类别乘数（`USE_MULTIPLIERS=False`），
避免在 2,699 条样本上过拟合决策边界。

## 关键发现：测试集 prompt 分组 + 匈牙利约束

训练集是 prompt × model 的完全交叉结构。测试集虽不提供 `prompt_id`，但同一 prompt 的
18 条回答在内容上高度相似，可以无监督恢复：

- Char TF-IDF + SVD256 + KMeans(k≈n/18) 恢复 prompt 分组，ARI = **0.965**，
  150 个簇中 123 个恰好大小为 18。
- 在每个簇内用匈牙利算法强制 18 个类别互不重复，直接提升 balanced accuracy：
  - 弱基线 char TF-IDF：0.3101 → 0.3878（**+7.8 分**）
  - Track A 融合：0.3930 → 0.4412（**+4.8 分**）
- 模拟测试集缺失 10%/20%/30%/50% 的样本，匈牙利约束仍有 +6.0/+5.6/+5.4/+3.4 分。
- 部署路径验证：fold 0 上 Track A+B2 融合后，用**恢复的簇**做约束得 0.5815，
  仅比用真实 prompt_id 的 0.5852 低 0.4 分；验证折的簇纯度为 1.0。
- 过聚类是安全的：把同一 prompt 拆成更小的簇，簇内仍然"每个模型至多一条"，
  约束依然成立。训练集上 k=130–180 时效果稳定。
- 若簇大于 18（欠聚类），在 SVD 空间递归二分到 ≤18 再 assignment。

推理流程：

1. 对测试文本做 char TF-IDF + SVD + KMeans，`k = round(1.2 * n_test / 18)`。
2. 大于 18 的簇递归拆分。
3. 对每个 2–18 条的簇，用最终融合概率做 `linear_sum_assignment(-log p)`。
4. 单条簇或异常簇保持 argmax。

## 三路模型架构

- **Track A（已实现并验证）**：412 维文体学特征（标点密度、破折号/引号习惯、
  句长/词长分布、TTR、功能词/话语标记频率、Markdown 痕迹、大小写比例等）
  + char/word TF-IDF 线性模型 + LightGBM + prompt-mean 残差模型。
- **Track B（已实现，Kaggle 上跑 5-fold）**：DeBERTa-v3-base，保留原始大小写与标点，
  CLS+mean pooling、LLRD(0.9)、multi-sample dropout、label smoothing、5-fold。
  M4 Pro 上 1 epoch/fold 约 2.5 分钟；Kaggle T4/P100 上 5-fold×8 epochs 预计 2–4 小时。
- **Track B2（已实现）**：复用 Track B 每折的 encoder，提取 CLS+mean pooled
  embedding，训练集/验证集按 prompt 均值做残差、测试集按恢复的簇均值做残差，
  再训 LogisticRegression(C=3.0)。mean pooling + residual 在 fold 0 上 3-epoch
  即达 0.4796，成本约为
  一次前向 + 一个 LR，已加入 notebook 的融合。
- **Track C（未纳入主流程）**：7–9B decoder + LoRA 的上限可能更高，但在 Kaggle
  9 小时限制下，5-fold QLoRA 训练 7B 模型风险很大，且 2.7k 样本上相对 DeBERTa
  的增益不确定。主流程优先保证可复现与按时提交；若有 A100/更长时间，可再试。

## Kaggle 离线提交（Code Competition 必须关闭 Internet）

如果提交时报 `Your Notebook cannot use internet access in this competition`，
按以下步骤处理：

0. 上传/覆盖 `notebooks/name_that_llm_offline.ipynb`（纯代码单元版本，避免
   `Code Competition has no internet...` 被当代码执行的 SyntaxError）。
1. Notebook 编辑器 → **Settings → Internet → Off**（这是竞赛硬性要求）。
2. 把本项目的 `models/deberta-v3-base/` 整个文件夹上传为 Kaggle Dataset：
   - UI：Kaggle → Datasets → New Dataset → 拖入整个文件夹（不要只传 zip，
     除非确认平台已解压）；
   - CLI：`kaggle datasets create -p models/deberta-v3-base`。
   目录内包含 `config.json`、`pytorch_model.bin`、`spm.model`、`tokenizer.json`、
   `tokenizer_config.json`、`special_tokens_map.json`。有 `tokenizer.json`
   后运行时不依赖 `sentencepiece` 的在线转换。
3. 在 notebook 里 **+ Add Input** 添加该 Dataset；notebook 会在
   `/kaggle/input` 下自动找到它（也可以手动设置 `MODEL_DIR`）。
4. **Save Version** → 提交。notebook 已强制
   `HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1`，不会尝试联网。
5. 如果 Dataset 没挂上，notebook 会打印
   `WARNING: no offline DeBERTa model found ...` 并只跑 Track A：
   仍能产出合法 `submission.parquet`，但分数会明显低于完整方案。

## 运行方式

本地：

```bash
python3 scripts/track_a_stylo.py          # Track A 5-fold OOF
python3 scripts/train_encoder.py --model microsoft/deberta-v3-base \
    --folds 0,1,2,3,4 --epochs 8 --batch-size 4 --grad-accum 4
python3 scripts/embed_resid_cv.py        # B2: residual embedding probe from fold checkpoints
python3 scripts/calibrate.py --oof work/oof_linear_union.npy work/oof_lgb_stylo_svd.npy \
    work/oof_resid_cluster.npy work/deberta_base/oof.npy
```

本地已整理好 `models/deberta-v3-base/`（含 `tokenizer.json`，可完全离线加载）：
运行完整 pipeline 时设 `MODEL_DIR=models/deberta-v3-base`。

Kaggle：上传 `notebooks/name_that_llm.ipynb`，把 `models/deberta-v3-base/` 作为
Kaggle Dataset 挂载（**Internet 必须关闭**），notebook 会自动在 `/kaggle/input`
下找到它。notebook 会：

1. 训练 Track A 与 Track B 的 5-fold OOF；
2. 用 OOF log loss 拟合融合权重；
3. 可选地调 18 类乘数（默认关闭，nested CV 无增益）；
4. 对测试集恢复 prompt 簇并做匈牙利约束；
5. 写出 `submission.parquet`（含 id/model 校验）。

## 文件

- `scripts/train_encoder.py` — DeBERTa-v3 微调、OOF、测试概率
- `scripts/track_a_stylo.py` — 文体学 + TF-IDF + LightGBM 5-fold
- `scripts/track_a_resid_cluster.py` — prompt-mean 残差模型（部署路径）
- `scripts/calibrate.py` — 融合权重、类别乘数、nested CV
- `scripts/final_blend.py` — 最终 OOF 融合与真实/恢复簇 assignment 评估
- `scripts/embed_resid_cv.py` — B2 residual embedding probe 5-fold
- `scripts/prompt_utils.py` — prompt 聚类、拆分、匈牙利 assignment
- `scripts/pair_prompt.py` — 同 prompt 配对分类器（k 估计/簇质量门控）
- `scripts/encoder_embed_probe.py` — 冻结 DeBERTa embedding 的线性探测
- `scripts/track_c_lora.py` — 可选 Track C（Qwen2.5 LoRA，未验证）
- `requirements.txt` — 依赖
- `scripts/kaggle_pipeline.py` — 完整 Kaggle 流程（cell-marked）
- `scripts/make_notebook.py` — 生成 `notebooks/name_that_llm.ipynb`
- `notebooks/submit_variant.ipynb` — 加载已保存的测试概率，快速测试
  assignment on/off 等变体（约 1 分钟）
- `notebooks/name_that_llm_offline.ipynb` — **推荐上传 Kaggle**：纯代码单元，
  所有说明都是 `#` 注释，避免 markdown 单元被当代码执行导致 SyntaxError
- `notebooks/name_that_llm.ipynb` — 带 markdown 的可读版本
- `work/` — OOF 概率、日志、模型检查点

## 已知 Kaggle 环境问题

- **DeBERTa 权重是 fp16 checkpoint**（`pytorch_model.bin` 约 354MB）。Kaggle 新版
  transformers 会按 checkpoint dtype 加载，而分类头是 fp32，训练第一步会报
  `mat1 and mat2 must have the same dtype, but got Half and Float`，导致 Track B
  被跳过、只剩 Track A。notebook 已强制
  `AutoModel.from_pretrained(..., torch_dtype=torch.float32)` 并在模型创建后
  `.float()`；如果你看到 `Track B failed`，确认用的是包含这两处修复的最新版。
- tokenizer 的 `incorrect regex pattern` 警告来自新版 transformers，当前不影响
  Track B；若 Track B 的 val BA 异常低，可改用 `use_fast=False` 的慢 tokenizer。

## 0.374 之后的诊断（最新）

最新一版完整 pipeline 的 OOF 是 **0.4712 argmax / 0.5242 assignment**，
但公榜只有 **0.374**。这说明线上测试集很可能**不是按 prompt 分组**，或者测试簇
质量差：匈牙利约束、以及 `resid_svd`/`deberta_emb` 的簇均值残差，在错误分组上
反而伤害分数。参考 0.730 方案也完全不用 prompt assignment。

已做的调整：

- `USE_ASSIGNMENT=False` 设为默认；
- 新增 `deberta_emb_raw`（raw embedding + LR，不做 prompt-mean 残差），
  作为测试无分组时的安全 fallback；
- 保留 `deberta_emb`（residual，OOF 0.4334）和 `resid_svd`（OOF 0.3523）。

**重要修正**：普通 version run 的 test.csv 只是可见样本（1–3 行），所以
`/kaggle/working` 里的 `test_ids.npy` / `test_tracks.npz` 只有 3 行。Kaggle 的
hidden scoring rerun 不会把这些 artifacts 暴露出来。因此 `submit_variant.ipynb`
**不能用于 hidden test 的 A/B**，只适合查看 OOF 权重；提交它只会产生 3 行
submission，缺 id 会被拒。

hidden test 的 A/B 只能重新跑完整 pipeline 并提交：

1. 最新版默认 `USE_ASSIGNMENT=False`，直接跑完整 5-fold/8-epoch 并提交，
   预期公榜接近 OOF argmax **~0.47**；
2. 如果仍接近 0.374，说明 residual/簇均值也在伤害，下一次把
   `resid_svd` 和 `deberta_emb` 从融合中排除（保留新加的 `deberta_emb_raw`）；
3. 想省时间可以先设 `EPOCHS=3` 做一次约 1 小时的 quick run 验证 assignment，
   但最终分数用完整 8 epochs。

### B2 multi-depth 升级（fold 0 已验证）

原先 B2 用的是最后一层（layer 12）的 mean embedding。逐层测试发现中间层明显更好：

| embedding | residual LR BA (fold 0) |
|---|---|
| layer 12 mean（原方案） | 0.4796 |
| layer 11 mean | 0.5481 |
| layer 9 mean | 0.5444 |
| mean(layer 7,9,11) | **0.5667** |
| mean(layer 8,9,10,11) | 0.5611 |
| mean(7,9,11) raw（不减 prompt 均值） | 0.4259 |

现在 notebook 的 `embed_ids()` 使用 **58% / 75% / 92% 深度**的三层 mean pooling
平均（DeBERTa-base 即 layer 7/9/11），residual B2 用 C=3，raw B2 用 C=1。
这是零额外训练成本的升级，预期把 B2 OOF 从 0.433 推到 0.52+，融合 OOF 从
0.471 推到 ~0.50，公榜从 0.400 继续上升。

## 0.353 后的推进计划（最新）

multi-depth B2 在 fold 0 上从 0.480 提到 0.567，但全量 8-epoch 提交后公榜从
**0.400 退到 0.353**。这是典型的 OOF 过拟合训练 prompt 分布：中间层在 3-epoch
checkpoint 上好看，8-epoch 全量训练后不一定迁移到未见 prompt。

已回滚到 0.400 的配置：

- `B2_MULTIDEPTH=False`（B2 回到最后一层 mean）；
- `B2_RAW_C=0.1`；
- `USE_ASSIGNMENT=False`；
- 新增 `SKIP_ENCODER` 诊断开关。

最新 0.353 的 log 证实了原因：

- `OOF deberta_emb = 0.5272`（multi-depth），`deberta_emb_raw = 0.4034`；
- 融合权重：`deberta_emb = 0.826`，`deberta_emb_raw = 0.0`，`resid_svd = 0.13`；
- `OOF argmax = 0.5346`，`OOF + assignment = 0.6068`；
- 公榜 **0.353**（上一版 layer-12 B2 / OOF 0.4712 是 0.400）。

也就是说：OOF 提升来自 multi-depth residual B2 的过拟合，融合又把 82.6% 权重给了
这个在 hidden 上不可靠的 track；raw B2 这个更安全的信号完全没进融合。
这也说明 **log-loss 融合权重本身会过拟合 OOF**，后续需要 weight cap / uniform
shrinkage，或者直接排除 residual tracks。

### 后续顺序

1. **确认 baseline**：用回滚后的 notebook 跑一版，确认回到 ~0.40（可选，2.2h）。
2. **Track A-only 诊断**（15 分钟）：设 `SKIP_ENCODER=True` 提交，看 Track A 单独
   在 hidden 上的分数。若 ~0.39，Track A 可迁移；若 ~0.30，说明 hidden 分布本身
   和 train 差很多，继续调 B2/融合意义不大。
3. **接公开 readers（推荐）**：cl5 四模型 OOF ~0.639、cl6 ~0.60，且是在更大的
   public pool 上训练的，泛化性比我们 2.7k 本地训练强。attach
   `name-that-llm-cl5-selected-tpu` / `name-that-llm-cl5-bases-cpu` /
   `name-that-llm-cl6-llama3b-lora24-tpu`，用参考 code 做 inference + 融合。
4. **或直接 fork 0.730**：如果目标是名次，这是最确定的路径。

### 当前阶段的纪律

- **OOF 不再作为 hidden 的可靠代理**；每次提交只改一个变量，记录配置和公榜。
- 不要继续在本地 OOF 上叠 assignment / multi-depth / tie-break 等技巧，它们已经
  多次证明不迁移。
- 真正的瓶颈是 **2.7k/150 prompt 的训练数据**和 reader 强度；解决方式是 public
  pool/cl5/cl6，而不是继续调 B2 的取层。

## 提交分数偏低时的诊断（例如 0.312）

本地参考：Track A 0.393 argmax / 0.441 assignment；Track A+B2 fold-0 0.509 / 0.585。
公榜 0.312 明显低于这些，先别换模型，按顺序查：

1. 版本日志里搜索：
   - `offline encoder: /kaggle/input/...`：模型数据集挂载成功；
   - `Track B done`：DeBERTa 跑完；
   - `OOF deberta_emb: ...`：B2 跑完；
   - `blend weights` 是否包含 `deberta_emb`；
   - `OOF argmax BA` / `OOF BA + assignment`。
   若出现 `WARNING: no offline DeBERTa model` 或 `Track B failed`，说明只跑了
   Track A，需要挂模型数据集后重跑。
2. 下载 `submission.parquet`，看 `model.value_counts()` 是否严重偏斜；偏斜会拉低
   balanced accuracy。
3. **A/B assignment（最高优先级）**：如果隐藏测试不是按 prompt 分组，匈牙利约束
   会反而伤害分数。用完整 run 的 `/kaggle/working` 输出（`test_ids.npy`、
   `test_mix.npy`、`test_clusters.npy`、`classes.json`）创建一个 Kaggle Dataset，
   然后打开 `notebooks/submit_variant.ipynb`，把 `USE_ASSIGNMENT` 设为 `False`，
   Save Version 提交。这个 notebook 不训练、不联网，约 1 分钟。
   - 若分数明显上升 → 关闭 assignment；同时 Track A residual / B2 的簇均值也可能
     失效，下一步把测试残差改成全局限均值或直接去掉残差模型。
   - 若分数不变或更低 → assignment 没问题，回去查 Track B 是否真的跑了。

## OOF / 可见样本检查工作流（注意：不能替代 hidden A/B）

1. 完整 pipeline 现在会在 `/kaggle/working` 额外保存：
   `test_ids.npy`、`test_mix.npy`、`test_clusters.npy`、
   `test_tracks.npz`（每个模型对测试集的概率）、`oof_tracks.npz`、
   `y.npy`、`prompt_labels.npy`、`classes.json`、`metrics.json`、
   `submission_argmax.parquet`。
2. 从该 version 的 Output 创建 Kaggle Dataset。
3. 用 `notebooks/submit_variant.ipynb` 加载这些概率，快速查看 OOF 权重、
   可见样本预测和不同 track 子集的 OOF BA（约 1 分钟）。
   **但它不能用于 hidden test 的 A/B**：普通 version 的 `test_ids.npy` /
   `test_tracks.npz` 只有可见样本的 1–3 行；hidden scoring rerun 的 artifacts
   不会暴露。提交它只会产生 3 行 submission。
4. hidden test 的 A/B 必须重跑完整 pipeline 并提交；可以用 `EPOCHS=3` 做约
   1 小时的 quick run，但最终分数用完整 8 epochs。

## 参考 0.730 方案的升级路线

本地 `0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb` 是公开 0.730 方案的复现，依赖
47 个公开数据集/模型/notebook，核心包括：

- **cl5/cl6 readers**：Llama-3.2-3B、OLMo-2-1B/7B、SmolLM2-1.7B、Qwen3-4B
  等小型 LLM 微调分类器（单模型 OOF ~0.57–0.60，cl5 四模型 ~0.639）；
- **Qwen3-8B/14B/27B** 等更强 readers；
- **PB115 prefix features** + 逻辑回归/LightGBM；
- **GLM-5.3/Flash likelihood** + 40% coverage queue/ramp（0.50→0.60）；
- **sibling tie-break / house-first / stack**；
- 2×T4，8.8 小时 deadline。

我们的 Track A + DeBERTa + B2 本地 OOF 约 0.45–0.50，差距主要来自 readers 和
训练数据，不是后处理。本机实验显示：house-first 和 sibling tie-break 在 Track A
OOF 上只有 ±0.001，**弱 ensemble 上做这些没有意义**。

### 升级阶梯

| 步骤 | 做法 | 预期 |
|---|---|---|
| 0 | 修复 fp16/fp32 dtype，跑完整 Track A + DeBERTa + B2 | 先拿到真实 baseline（≥0.45） |
| 1 | 接入公开 **cl5 readers**（不用重训，attach 权重/base + 跑 inference） | 0.55–0.65 |
| 2 | 接入 **cl6** 和 **PB115 features**，再做 LightGBM stack | 0.65–0.70 |
| 3 | GLM likelihood + 全量 stack | 只有直接 fork 0.730 方案才现实 |

如果目标是最高分：直接 fork 公开 notebook
`aikhmelnytskyy/0-730-glm-queue-ramp-tiebreak-cl6-cl5`，Copy & Edit，T4×2，
Internet Off。它的 FAST_COMMIT 会在可见样本上写一个快速提交，scoring rerun 才跑
全量。需要 attach 的 47 个 sources 在 notebook 的 `KaggleInputs.SOURCES` 里列全了。

如果要升级我们自己的 pipeline，第一步是 attach：
`name-that-llm-cl5-selected-tpu` 输出、`name-that-llm-cl5-bases-cpu` 输出、
`name-that-llm-cl6-llama3b-lora24-tpu` 输出、`lumibee/ntl-prefixb-full-115`，然后把参考 notebook 里的
`cl1_load.py` / `cl5_infer_worker.py` / `cl6_worker.py` 接进来，和现有 tracks 融合。

## 注意事项

- 本机为 24GB M4 Pro，本地只完整跑完 fold 0（分类头 0.2704；B2 script 0.4778，
  见 `work/deberta_5fold_3ep.log`）。完整 5-fold 由 Kaggle notebook 执行；
  `submission.parquet` 是 fold-0 B2 的 3 行 demo，仅用于格式校验。
  若要本地跑完整 5-fold，用 `scripts/train_encoder.py --folds 0,1,2,3,4`，
  再用 `scripts/embed_resid_cv.py` 和 `scripts/final_blend.py`。
  notebook 以 Kaggle GPU 为目标。本地 fold 0 验证了 1/2/3 epochs：
  17.8% → 21.5% → 27.0%（见 `work/deberta_probe3ep.log`）。
- 匈牙利约束依赖"测试集同样按 prompt 分组"这一假设。若线上测试是每条文本独立
  prompt（无分组），该步骤会失效；代码仅对 2–18 条的簇做约束，簇过于破碎时
  影响有限，但仍建议用 `pair_prompt.py` 的簇质量分数做门控。
- 纯 TF-IDF 线性模型在融合中权重为 0，但保留它们可增加 OOF 稳定性；若线上
  文本域发生漂移，可改用等权融合。
