# CCSA-Net: 基于CLIP引导的跨模态语义变化感知遥感变化检测网络

![Python](https://img.shields.io/badge/python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-orange?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-11.8-green?logo=nvidia)
![CLIP](https://img.shields.io/badge/CLIP-1.0-9cf)
![License](https://img.shields.io/badge/license-Apache%202.0-blue)

> 👥 **作者**: Chen Fang, Shuli Cheng\*, Liejun Wang\*

## 📑 目录

- [🏗️ 网络架构](#-网络架构)
- [📁 目录结构](#-目录结构)
- [🚀 快速开始](#-快速开始)
  - [1. 克隆仓库](#1-克隆仓库)
  - [2. 环境配置](#2-环境配置)
  - [3. 数据集准备](#3-数据集准备)
  - [4. CLIP提示生成](#4-clip提示生成)
  - [5. 训练](#5-训练)
  - [6. 推理与可视化](#6-推理与可视化)
- [🧪 实验结果](#-实验结果)
- [📄 许可证](#-许可证)

## 🏗️ 网络架构

CCSA-Net利用CLIP的视觉-语言表示来引导双时相遥感图像的变化检测。模型包含三个核心阶段：

1. **CLIP编码器**: 使用RN50（默认）或ViT-B/16提取预/后影像的多尺度视觉特征，并编码Top-K类别文本提示
2. **CCSA融合模块**，包含两项核心创新：
   - **MTCTA**（多时相变化感知文本对齐器）: 将文本嵌入与双时相视觉上下文对齐，产生语义Gain/Loss变化图
   - **CAQA**（变化感知查询注意力）: 核化线性注意力，结合视觉变化门控和全局视觉/文本特征的联合Q调制
3. **SwinUNet解码器**: 使用Swin Transformer模块和PixelShuffle上采样进行多尺度特征重建，配合深度监督

### 🖼️ 整体框架

<p align="center">
  <img src="./imgs/framework.jpg" alt="CCSA-Net整体框架" width="900"/>
</p>

> CCSA-Net整体架构。共享权重的CLIP骨干网络提取多尺度视觉特征，并编码由Top-K零样本类别先验构建的提示文本。MTCTA将变化感知的视觉-语言语义注入深层特征，而CAQA在每个尺度上融合双时相特征。SwinUNet解码器通过跳跃连接逐步上采样融合表示，在深度监督下预测变化图。

### Multi-Temporal Change-aware Text Aligner (MTCTA)

<p align="center">
  <img src="./imgs/mtcta.jpg" alt="MTCTA" width="900"/>
</p>

> 多时相变化感知文本对齐器（MTCTA）流程。(a) 上下文条件对齐：A_t^τ和A_v预测动态门控和融合权重来调制跨模态对齐，得到T_g^τ。(b) Gain-Loss语义：余弦响应产生多通道类别张量M_cls^τ，ReLU差分形成S_i^change和M_i^cls。Max算子表示对M_i^cls的类别维度进行通道级最大池化，生成用于辅助监督的2D前景证据图。阶段(a)和(b)级联，其中(b)以(a)的输出作为输入。

### Change-Aware Query Attention (CAQA)

<p align="center">
  <img src="./imgs/caqa.jpg" alt="CAQA" width="900"/>
</p>

> 变化感知查询注意力（CAQA）流程。(a) 可靠性估计：全局语义和空间特征被标记化并通过自注意力处理，为每个时相分支生成空间可靠性图W_τ。(b) 变化感知检索与融合：使用变化提示Δ_i（幅度和方向感知）生成查询，通过高效的线性注意力从每个分支检索增强特征。检索到的响应通过可靠性引导的交叉抑制和对抗差分融合，再使用可学习权重α与对称证据基组合，输出变化增强表示F_i。

---

## 📁 目录结构

```text
ccsa/
├── models/
│   ├── __init__.py            # 初始化模型包
│   ├── model.py               # 组装 CCSA-Net，并选择完整模型或消融变体
│   ├── encoder.py             # 提取多尺度 CLIP 视觉特征并编码类别提示
│   ├── mtcta.py               # 利用时相上下文对齐文本，并计算语义增益与损失图
│   ├── caqa.py                # 实现变化查询、线性注意力和视觉可靠性门控
│   ├── fusion.py              # 在各尺度组织 MTCTA 与 CAQA 的融合
│   └── decoder_swin_text.py   # 对融合特征解码，生成带深度监督的变化图
├── ablation/
│   ├── fusion.py              # 组装模块级消融变体
│   ├── text.py                # 提供消融用的文本对齐器和共用组件
│   ├── attn_blocks.py         # 实现消融变体用的线性注意力和交叉注意力
│   └── decoder_swin_text.py   # 提供消融变体使用的 SwinUNet 解码器
├── data_process/
│   ├── __init__.py            # 导出预处理模块
│   └── clip_infer.py          # 离线生成逐图 CLIP logits 和类别索引 JSON
├── tools/
│   ├── __init__.py            # 导出共用工具模块
│   ├── dataloader.py          # 加载训练和推理用的双时相图像、掩膜与类别提示
│   ├── rscls.txt              # 离线 CLIP 打分和模型文本编码共用的类别词表
│   ├── utils.py               # 定义优化器、学习率调度和损失函数
│   ├── metric_tool.py         # 根据混淆矩阵计算 F1、IoU、OA 和 Kappa
│   ├── logger.py              # 写入日志并统计参数量、FLOPs 和推理速度
│   ├── timer.py               # 统计已用时长并估算剩余训练时间
│   └── visualize.py           # 生成模型特征热力图并叠加到输入图像上
├── imgs/
│   ├── framework.jpg          # CCSA-Net 整体架构图
│   ├── mtcta.jpg              # MTCTA 流程图
│   └── caqa.jpg               # CAQA 流程图
├── main.py                    # 解析参数并启动训练或推理
├── train.py                   # 执行训练、验证和权重筛选
├── infer.py                   # 加载模型权重并评估测试集
├── train.sh                   # 训练命令的 Shell 启动脚本
├── requirements.txt           # 列出运行环境的安装依赖
├── .gitignore                 # 将下载的数据、权重和本地输出排除在 Git 之外
├── README.md                  # 英文项目说明
└── README_zh.md               # 中文项目说明
```

`main.py` 根据 `--mode` 调用 `train.py` 或 `infer.py`。两者都通过 `models/model.py` 构建模型，并使用 `tools/dataloader.py` 读取数据。权重与类标的下载和解压路径见「推理与可视化」。

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/Jhin1215/ccsa.git
cd ccsa
```

### 2. 环境配置

核心依赖：

```
python=3.10
pytorch=2.0.1
cuda=11.8
```

```bash
pip install -r requirements.txt
```

### 3. 数据集准备

以WHU-CD数据集为例，项目期望以下目录结构：

```
WHU-CD/
├── train/
│   ├── A/           # 时相一图像
│   ├── B/           # 时相二图像
│   ├── label/       # 变化真值掩膜
│   └── list/
│       └── train.txt
├── val/
│   ├── A/
│   ├── B/
│   ├── label/
│   └── list/
│       └── val.txt
└── test/
    ├── A/
    ├── B/
    ├── label/
    └── list/
        └── test.txt
```

#### 生成 `list/*.txt`（若不存在）

```bash
# 以训练集为例
mkdir -p train/list
basename -a train/A/*.png > train/list/train.txt
```

#### 数据集路径配置

默认从 `./datasets/<dataset_name>` 读取数据集。可通过 `--data_root /path/to/WHU-CD` 指定实际数据集目录。

### 4. CLIP提示生成

CCSA-Net 利用 CLIP 的零样本图像分类为每张图像生成语义文本提示。四个数据集可以直接使用[已发布的提示 JSON](#6-推理与可视化)，也可以按下面的步骤离线生成。

> **前置依赖**: 通过 `pip install git+https://github.com/openai/CLIP.git` 安装OpenAI CLIP（已包含在 `requirements.txt` 中）。

该流程包含三个部分：

#### 4.1 类别名称词汇表（`tools/rscls.txt`）

遵循ChangeCLIP范式，CCSA-Net使用一组预定义的遥感语义类别名称作为CLIP零样本分类的文本词汇表。`tools/rscls.txt` 中每行包含一个英文类别名称和可选的中文描述：

```
airport, 飞机场
bare land, 裸地
forest, 森林
lake, 湖泊
farmland, 农田
...
```

这些类别名称覆盖了遥感场景中常见的土地覆盖和人造目标类别。CLIP通过 `clip.tokenize()` 将每个类别名称转换为文本token，实现无需任务特定标签微调的零样本语义分类。

#### 4.2 离线CLIP Logit提取（`data_process/clip_infer.py`）

该脚本对每张图像执行零样本推理，生成带有原始logit分数的类别预测排序列表：

**工作原理：**

1. **模型加载**: 通过 `clip.load()` 加载预训练CLIP模型（如ViT-B/16）。返回的 `preprocess` 变换包含CLIP的标准归一化参数（均值和标准差），这些参数被提取并传递给数据加载器，确保离线提示生成与训练之间的一致性：
   ```python
   mean, std = preprocess.transforms[-1].mean, preprocess.transforms[-1].std
   dataloader_train = get_dataloader(args, split='train', mean=mean, std=std)
   dataloader_val   = get_dataloader(args, split='val',   mean=mean, std=std)
   dataloader_test  = get_dataloader(args, split='test',  mean=mean, std=std)
   ```
2. **文本标记化**: 将所有类别名称标记化为CLIP文本token：`text_tokens = clip.tokenize(class_names)`。
3. **逐图像推理**: 对 `{split}/{A|B}/` 中的每张图像，预处理为CLIP输入格式，然后通过CLIP前向传播：`logits_per_image, _ = model(img, text_tokens)`。输出是长度为C（类别数）的向量，每个值为图像嵌入与对应类别文本嵌入之间的原始余弦相似度logit。
4. **排序与存储**: 类别按logit值降序排列，每张图像保存完整的排序字典 `{class_name: logit_value}`。

**为什么使用原始logit（而非softmax概率）:** 原始logit值被刻意存储为**未经softmax归一化**的形式。模型在 `models/encoder.py` 中构造文本提示时再进行 softmax 归一化：

```python
w = torch.softmax(scores, dim=1).unsqueeze(-1)   # (B, K, 1)
```

这一设计选择保留了CLIP相似度分数的完整动态范围。在训练期间，原始logit被转换为Top-K类别的概率分布，结果权重用于计算聚合多个类别语义信息的先验加权文本嵌入。在推理阶段归一化会丢弃类别间相对置信度差异的信息，而这对下游融合模块是有价值的。

```json
// 示例: assets/json/WHU-CD/train/A.json
{
  "image_001.png": {
    "forest": "28.543210",
    "farmland": "25.120000",
    "bare land": "18.765432",
    ...
  },
  ...
}
```

**运行脚本：**

```bash
python data_process/clip_infer.py \
    --src_path ./datasets/WHU-CD \
    --dataset_name WHU-CD \
    --model_name ViT-B/16 \
    --device cuda:0 \
    --split train val test \
    --img_split A B
```

生成以下输出结构：

```
assets/
├── json/
│   └── {dataset_name}/
│       ├── train/
│       │   ├── A.json    # 时相一CLIP类别logit
│       │   └── B.json    # 时相二CLIP类别logit
│       ├── val/
│       │   ├── A.json
│       │   └── B.json
│       └── test/
│           ├── A.json
│           └── B.json
└── label2idx.json        # 类别名称到索引的映射
```

#### 4.3 训练时的提示加载（`tools/dataloader.py`）

训练期间，`CDDataset` 加载预计算的JSON文件并为每个样本提取Top-K提示：

```python
# tools/dataloader.py
self.prompt_a_dict = json.load(open('./assets/json/{dataset}/{split}/A.json'))
self.prompt_b_dict = json.load(open('./assets/json/{dataset}/{split}/B.json'))
self.label2idx = json.load(open('./assets/label2idx.json'))
```

对于每张图像，`_make_prompt()` 选择logit分数最高的Top-K个类别，并返回其索引和分数：

```python
def _make_prompt(self, sd):
    items = list(sd.items())[:self.top_k]              # 选择Top-K
    idxs = [self.label2idx[name] for name, _ in items] # 类别索引
    scores = [float(s) for _, s in items]               # CLIP logit
    return idxs, scores
```

这些Top-K索引和logit分数以 `(idx_t1, idx_t2, sc_t1, sc_t2)` 的形式传递给模型，由MTCTA模块用于文本-视觉对齐和语义变化计算。

### 5. 训练

用下面的命令训练完整 CCSA-Net。也可用 `bash train.sh` 加相同参数启动。

```bash
python main.py --mode train --gpu 0 --net cdclip --topk 5 --dataset_name WHU-CD
```

### 6. 推理与可视化

CCSA-Net 模型权重、CLIP 零样本分类生成的类别提示 JSON，以及 CLIP RN50 和 ViT-B/16 的预训练权重，均可通过下方链接下载：\
https://pan.baidu.com/s/1C252r9SCAkAVOqBrSduT8A?pwd=t6y2 提取码: t6y2

#### 6.1 放置下载文件

把分享文件夹里的内容按原目录结构复制到 `main.py` 所在的仓库根目录。

```text
ccsa/
├── weights/
│   └── <checkpoint_subdir>/best_model.pth
├── assets/
│   ├── label2idx.json
│   └── json/<dataset_name>/<split>/{A,B}.json
├── RN50.pt
└── ViT-B-16.pt
```

`assets/` 包含类别索引，以及 `train`、`val`、`test` 各划分中两个时相的预生成类别分数。图像、变化掩膜和样本列表按[数据集准备](#3-数据集准备)中的结构另行放置。

#### 6.2 推理时的权重加载流程

1. `--net cdclip` 先从仓库根目录读取 `RN50.pt`，用预训练的 OpenAI CLIP RN50 初始化 CCSA-Net。
2. `infer.py` 再把对应数据集的 `best_model.pth` 加载到整个网络。训练 CCSA-Net 时对 CLIP 视觉骨干做了部分微调，微调后的参数已保存在完整 checkpoint 中。因此，这一步会恢复推理实际使用的 CLIP 权重。
3. 测试数据加载器读取 `assets/json/<dataset_name>/test/` 下的 `A.json`、`B.json` 和 `assets/label2idx.json`，为每对图像构造 Top-5 类别提示。

发布的四份完整模型权重均使用 RN50 骨干。`ViT-B-16.pt` 用于离线提示生成和 `--net base_vit` 变体的 CLIP 初始化。如果使用 `base_vit` 做 CCSA-Net 推理，需要加载对应变体训练出的完整 checkpoint。

#### 6.3 运行推理

在仓库根目录运行以下命令。

```bash
python main.py --mode infer --gpu 0 --net cdclip --topk 5 \
    --dataset_name WHU-CD --data_root ./datasets/WHU-CD \
    --checkpoint_root ./weights/whu
```

`--checkpoint_root` 指向包含 `best_model.pth` 的目录。如果本地已有 `checkpoints/` 目录，WHU-CD 可使用 `./checkpoints/whu`。`--data_root` 指向对应的数据集目录。

| `--dataset_name` | 下载目录对应的 `--checkpoint_root` |
| --- | --- |
| `WHU-CD` | `./weights/whu` |
| `LEVIR-CD` | `./weights/levir` |
| `CDD` | `./weights/cdd` |
| `GZ-CD` | `./weights/gz-cd` |

评估指标写入 `results-WHU-CD-cdclip/infer_log.txt`，热力图保存在 `results-WHU-CD-cdclip/heatmaps/`。

## 🧪 实验结果

### WHU-CD、LEVIR-CD、CDD和GZ-CD数据集对比

最佳结果以<b>粗体</b>（第一）标注，次优结果以<i>斜体</i>（第二）标注，第三优结果以<u>下划线</u>（第三）标注。所有数值均为百分比（%）。`--` 表示该方法在该数据集上使用官方发布的代码和训练设置无法可靠复现。

<table>
<colgroup span="2">
</colgroup>
<colgroup span="4">
</colgroup>
<colgroup span="4" style="border-left: 2px solid #999;">
</colgroup>
<colgroup span="4" style="border-left: 2px solid #999;">
</colgroup>
<colgroup span="4" style="border-left: 2px solid #999;">
</colgroup>
  <thead style="border-top:1px solid #999">
    <tr>
      <th rowspan="2">类型</th>
      <th rowspan="2">方法</th>
      <th colspan="4" align="center">WHU-CD</th>
      <th colspan="4" align="center">LEVIR-CD</th>
      <th colspan="4" align="center">CDD</th>
      <th colspan="4" align="center">GZ-CD</th>
    </tr>
    <tr>
      <th>F1</th><th>IoU</th><th>OA</th><th>&kappa;</th>
      <th>F1</th><th>IoU</th><th>OA</th><th>&kappa;</th>
      <th>F1</th><th>IoU</th><th>OA</th><th>&kappa;</th>
      <th>F1</th><th>IoU</th><th>OA</th><th>&kappa;</th>
    </tr>
  </thead>
  <tbody style="border-bottom:1px solid #999">
    <tr>
      <td rowspan="4"><b>CNN-Based</b></td>
      <td>FC-EF</td>
      <td>72.09</td><td>56.36</td><td>97.11</td><td>70.58</td>
      <td>86.31</td><td>75.91</td><td>98.63</td><td>85.58</td>
      <td>73.10</td><td>57.60</td><td>94.73</td><td>70.31</td>
      <td>69.89</td><td>53.71</td><td>95.55</td><td>67.60</td>
    </tr>
    <tr>
      <td>FC-Siam-Diff</td>
      <td>75.06</td><td>60.07</td><td>97.50</td><td>73.75</td>
      <td>88.42</td><td>79.24</td><td>98.85</td><td>87.81</td>
      <td>75.50</td><td>60.64</td><td>95.10</td><td>72.88</td>
      <td>70.34</td><td>54.25</td><td>95.63</td><td>68.10</td>
    </tr>
    <tr>
      <td>FC-Siam-Conc</td>
      <td>77.86</td><td>63.74</td><td>98.02</td><td>76.82</td>
      <td>89.29</td><td>80.64</td><td>98.92</td><td>88.72</td>
      <td>74.63</td><td>59.52</td><td>94.84</td><td>71.84</td>
      <td>70.45</td><td>54.38</td><td>95.62</td><td>68.20</td>
    </tr>
    <tr>
      <td>A2Net</td>
      <td>94.66</td><td>89.87</td><td>99.51</td><td>94.41</td>
      <td>91.73</td><td>84.72</td><td>99.17</td><td>91.29</td>
      <td><u>97.00</u></td><td><u>94.18</u></td><td><u>99.23</u></td><td><u>96.56</u></td>
      <td><i>91.32</i></td><td><i>84.03</i></td><td><i>98.48</i></td><td><i>90.49</i></td>
    </tr>
    <tr>
      <td rowspan="3"><b>Transformer-Based</b></td>
      <td>BIT</td>
      <td>85.89</td><td>75.27</td><td>98.71</td><td>85.21</td>
      <td>90.25</td><td>82.23</td><td>99.03</td><td>89.74</td>
      <td>94.46</td><td>89.51</td><td>98.70</td><td>93.73</td>
      <td>81.73</td><td>69.11</td><td>96.91</td><td>80.05</td>
    </tr>
    <tr>
      <td>CAIFNet</td>
      <td>94.58</td><td>89.72</td><td>99.51</td><td>94.32</td>
      <td>91.63</td><td>84.55</td><td>99.16</td><td>91.18</td>
      <td>96.72</td><td>93.65</td><td>99.16</td><td>96.24</td>
      <td>88.55</td><td>79.45</td><td>98.00</td><td>87.46</td>
    </tr>
    <tr>
      <td>RHightNet</td>
      <td>90.30</td><td>82.32</td><td>99.13</td><td>89.85</td>
      <td>90.91</td><td>83.33</td><td>99.09</td><td>90.43</td>
      <td>97.00</td><td>94.17</td><td>99.29</td><td>96.59</td>
      <td align="center">--</td><td align="center">--</td><td align="center">--</td><td align="center">--</td>
    </tr>
    <tr>
      <td rowspan="2"><b>Mamba-Based</b></td>
      <td>CDMamba</td>
      <td>91.75</td><td>84.75</td><td>99.26</td><td>91.36</td>
      <td>90.56</td><td>82.74</td><td>99.06</td><td>90.06</td>
      <td>95.34</td><td>91.09</td><td>98.94</td><td>94.72</td>
      <td>84.63</td><td>73.36</td><td>97.40</td><td>83.22</td>
    </tr>
    <tr>
      <td>BSSMamba</td>
      <td>94.77</td><td>90.06</td><td>99.52</td><td>94.52</td>
      <td><b>92.25</b></td><td><b>85.61</b></td><td><b>99.21</b></td><td><b>91.83</b></td>
      <td><b>97.80</b></td><td><b>95.72</b></td><td><b>99.48</b></td><td><b>97.52</b></td>
      <td><u>90.61</u></td><td><u>82.83</u></td><td><u>98.36</u></td><td><u>89.71</u></td>
    </tr>
    <tr>
      <td rowspan="4"><b>Foundation-Model-<br>Assisted</b></td>
      <td>ChangeCLIP</td>
      <td>94.82</td><td>90.16</td><td>99.52</td><td>94.57</td>
      <td>91.44</td><td>84.23</td><td>99.14</td><td>90.99</td>
      <td>96.17</td><td>92.63</td><td>99.10</td><td>95.66</td>
      <td>90.12</td><td>82.01</td><td>98.24</td><td>89.15</td>
    </tr>
    <tr>
      <td>MdaCD</td>
      <td><u>94.85</u></td><td><u>90.20</u></td><td><u>99.52</u></td><td><u>94.60</u></td>
      <td>91.56</td><td>84.43</td><td>99.15</td><td>91.11</td>
      <td>96.62</td><td>93.47</td><td>99.20</td><td>96.17</td>
      <td>90.11</td><td>81.99</td><td>98.26</td><td>89.15</td>
    </tr>
    <tr>
      <td>DA<sup>2</sup>-Net</td>
      <td><i>95.48</i></td><td><i>91.36</i></td><td><i>99.57</i></td><td><i>95.26</i></td>
      <td><u>91.99</u></td><td><u>85.17</u></td><td><u>99.19</u></td><td><u>91.57</u></td>
      <td>94.01</td><td>88.69</td><td>98.52</td><td>93.16</td>
      <td>90.53</td><td>82.69</td><td>98.30</td><td>89.60</td>
    </tr>
    <tr>
      <td><b>CCSA-Net (Ours)</b></td>
      <td><b>95.66</b></td><td><b>91.68</b></td><td><b>99.60</b></td><td><b>95.45</b></td>
      <td><i>92.04</i></td><td><i>85.26</i></td><td><i>99.20</i></td><td><i>91.62</i></td>
      <td><i>97.13</i></td><td><i>94.41</i></td><td><i>99.32</i></td><td><i>96.72</i></td>
      <td><b>92.02</b></td><td><b>85.23</b></td><td><b>98.61</b></td><td><b>91.26</b></td>
    </tr>
  </tbody>
</table>

---

## 📄 许可证

本项目基于 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) 协议发布。
