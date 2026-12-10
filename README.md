# CCSA-Net: A CLIP-Guided Change Semantics Awareness Network for Remote Sensing Change Detection

![Python](https://img.shields.io/badge/python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-orange?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-11.8-green?logo=nvidia)
![CLIP](https://img.shields.io/badge/CLIP-1.0-9cf)
![License](https://img.shields.io/badge/license-Apache%202.0-blue)

> 👥 **Authors**: Chen Fang, Shuli Cheng\*, Liejun Wang\*

## 📑 Table of Contents

- [🏗️ Network Architecture](#-network-architecture)
- [📁 Directory Structure](#-directory-structure)
- [🚀 Getting Started](#-getting-started)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Environment Setup](#2-environment-setup)
  - [3. Dataset Preparation](#3-dataset-preparation)
  - [4. CLIP Prompt Generation](#4-clip-prompt-generation)
  - [5. Training](#5-training)
  - [6. Inference & Visualization](#6-inference--visualization)
- [🧪 Experimental Results](#-experimental-results)
- [📄 License](#-license)

## 🏗️ Network Architecture

CCSA-Net leverages CLIP's vision-language representations to guide change detection in bitemporal remote sensing images. The model consists of three core stages:

1. **CLIP Encoder**: Extracts multi-scale visual features from pre/post images using RN50 (default) or ViT-B/16, and encodes top-K class text prompts
2. **CCSA Fusion** with two key innovations:
   - **MTCTA** (Multi-Temporal Change-aware Text Aligner): Aligns text embeddings with bi-temporal visual context, producing semantic Gain/Loss change maps
   - **CAQA** (Change-Aware Query Attention): Kernelized linear attention with visual change gating and joint Q-modulation from global visual/text features
3. **SwinUNet Decoder**: Multi-scale upsampling with Swin Transformer blocks and deep supervision

### 🖼️ Overall Framework

<p align="center">
  <img src="./imgs/framework.jpg" alt="CCSA-Net Overall Framework" width="900"/>
</p>

> Overall architecture of the proposed CCSA-Net. A weight-sharing CLIP backbone extracts multi-scale visual features and encodes prompt texts constructed from Top-K zero-shot category priors. MTCTA injects change-aware vision-language semantics into deep-level features, while CAQA fuses bi-temporal features at each scale. A SwinUNet Decoder progressively upsamples the fused representations with skip connections to predict the change map under deep supervision.

### Multi-Temporal Change-aware Text Aligner (MTCTA)

<p align="center">
  <img src="./imgs/mtcta.jpg" alt="MTCTA" width="900"/>
</p>

> Pipeline of the proposed Multi-Temporal Change-Aware Text Aligner (MTCTA). (a) Context-conditioned alignment: A_t^τ and A_v predict dynamic gates and fusion weights to modulate cross-modal alignment, yielding T_g^τ. (b) Gain-loss semantics: cosine responses produce the multi-channel category tensor M_cls^τ, and ReLU differencing forms S_i^change and M_i^cls. The Max operator denotes channel-wise max pooling over the category dimension of M_i^cls, producing a 2D foreground evidence map for auxiliary supervision. Stages (a) and (b) are cascaded, where (b) takes the outputs of (a) as inputs.

### Change-Aware Query Attention (CAQA)

<p align="center">
  <img src="./imgs/caqa.jpg" alt="CAQA" width="900"/>
</p>

> Pipeline of the proposed Change-Aware Query Attention (CAQA). (a) Reliability estimation: global semantics and spatial features are tokenized and self-attended to produce a spatial reliability map W_τ for each temporal branch. (b) Change-aware retrieval and fusion: a change prompt Δ_i (magnitude- and direction-aware) is used to generate the query, which retrieves enhanced features from each branch via an efficient linear attention. The retrieved responses are then fused by reliability-guided cross-suppression and adversarial differencing, and further combined with a symmetric evidence base using a learnable weight α to output the change-enhanced representation F_i.

---

## 📁 Directory Structure

```text
ccsa/
├── models/
│   ├── __init__.py            # Initializes the models package
│   ├── model.py               # Builds CCSA-Net and selects the model or ablation variant
│   ├── encoder.py             # Extracts multi-scale CLIP image features and encodes class prompts
│   ├── mtcta.py               # Aligns text with temporal context and computes semantic gain and loss maps
│   ├── caqa.py                # Implements change queries, linear attention, and visual reliability gating
│   ├── fusion.py              # Combines MTCTA and CAQA across feature scales
│   └── decoder_swin_text.py   # Decodes fused features into change maps with deep supervision
├── ablation/
│   ├── fusion.py              # Assembles the module-level ablation variants
│   ├── text.py                # Provides the text aligner and shared layers used by the ablations
│   ├── attn_blocks.py         # Implements linear attention and cross-attention for the ablation variants
│   └── decoder_swin_text.py   # Provides the SwinUNet decoder used by the ablation variants
├── data_process/
│   ├── __init__.py            # Exposes the preprocessing modules
│   └── clip_infer.py          # Generates per-image CLIP logits and the class-to-index JSON
├── tools/
│   ├── __init__.py            # Exposes shared utilities
│   ├── dataloader.py          # Loads image pairs, masks, and prompts for training and inference
│   ├── rscls.txt              # Shared class vocabulary for CLIP scoring and text encoding
│   ├── utils.py               # Defines optimizers, learning-rate schedules, and losses
│   ├── metric_tool.py         # Computes F1, IoU, OA, and Kappa from confusion matrices
│   ├── logger.py              # Writes logs and profiles parameters, FLOPs, and inference speed
│   ├── timer.py               # Tracks elapsed time and estimates the remaining training time
│   └── visualize.py           # Renders model feature heatmaps on the input images
├── imgs/
│   ├── framework.jpg          # Overview of the CCSA-Net architecture
│   ├── mtcta.jpg              # MTCTA pipeline figure
│   └── caqa.jpg               # CAQA pipeline figure
├── main.py                    # Parses arguments and launches training or inference
├── train.py                   # Runs training, validation, and checkpoint selection
├── infer.py                   # Loads a checkpoint and evaluates the test set
├── train.sh                   # Shell launcher for the training command
├── requirements.txt           # Lists dependencies for the documented environment
├── .gitignore                 # Excludes downloaded data, checkpoints, and local outputs from Git
├── README.md                  # English project documentation
└── README_zh.md               # Chinese project documentation
```

`main.py` uses `--mode` to call `train.py` or `infer.py`. Both build the model through `models/model.py` and load data through `tools/dataloader.py`. See Inference & Visualization for checkpoint and prompt file locations.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Jhin1215/ccsa.git
cd ccsa
```

### 2. Environment Setup

Core dependencies:

```
python=3.10
pytorch=2.0.1
cuda=11.8
```

```bash
pip install -r requirements.txt
```

### 3. Dataset Preparation

Using the WHU-CD dataset as an example, the project expects the following directory structure:

```
WHU-CD/
├── train/
│   ├── A/           # Pre-change images
│   ├── B/           # Post-change images
│   ├── label/       # Ground truth change masks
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

#### Generate `list/*.txt` (if missing)

```bash
# Example for train split
mkdir -p train/list
basename -a train/A/*.png > train/list/train.txt
```

#### Dataset Path Configuration

The default dataset directory is `./datasets/<dataset_name>`. Set `--data_root /path/to/WHU-CD` to use a different directory.

### 4. CLIP Prompt Generation

CCSA-Net uses CLIP's zero-shot image classification to generate semantic text prompts for each image. Use the [released prompt JSON files](#6-inference--visualization) for the four benchmark datasets, or follow the offline preprocessing steps below to generate them.

> **Prerequisite**: Install OpenAI CLIP via `pip install git+https://github.com/openai/CLIP.git` (included in `requirements.txt`).

The pipeline consists of three parts:

#### 4.1 Class Name Vocabulary (`tools/rscls.txt`)

Following the ChangeCLIP paradigm, CCSA-Net uses a predefined set of remote sensing semantic class names as the text vocabulary for CLIP zero-shot classification. Each line in `tools/rscls.txt` contains a class name (English) followed by an optional description:

```
airport, 飞机场
bare land, 裸地
forest, 森林
lake, 湖泊
farmland, 农田
...
```

These class names cover common land-cover and man-made object categories in remote sensing scenes. CLIP converts each class name into a text token via `clip.tokenize()`, enabling zero-shot semantic classification without fine-tuning on any task-specific labels.

#### 4.2 Offline CLIP Logit Extraction (`data_process/clip_infer.py`)

The script performs zero-shot inference for every image, producing a ranked list of class predictions with their raw logit scores:

**How it works:**

1. **Model loading**: Loads a pretrained CLIP model (e.g., ViT-B/16) via `clip.load()`. The returned `preprocess` transform includes CLIP's canonical normalization parameters (mean and std), which are extracted and passed to the dataloader to ensure consistency between offline prompt generation and training:
   ```python
   mean, std = preprocess.transforms[-1].mean, preprocess.transforms[-1].std
   dataloader_train = get_dataloader(args, split='train', mean=mean, std=std)
   dataloader_val   = get_dataloader(args, split='val',   mean=mean, std=std)
   dataloader_test  = get_dataloader(args, split='test',  mean=mean, std=std)
   ```
2. **Text tokenization**: Tokenizes all class names into CLIP text tokens: `text_tokens = clip.tokenize(class_names)`.
3. **Image-by-image inference**: For each image in `{split}/{A|B}/`, preprocess to CLIP input format, then forward through CLIP: `logits_per_image, _ = model(img, text_tokens)`. The output is a vector of length `C` (number of classes), where each value is the raw cosine similarity logit.
4. **Sorting and storage**: Classes are sorted by logit value (descending), and the full ranked dictionary `{class_name: logit_value}` is saved per image.

**Why raw logits (not softmax probabilities):** The raw logit values are deliberately stored **without softmax normalization**. The encoder applies softmax when building text prompts in `models/encoder.py`:

```python
w = torch.softmax(scores, dim=1).unsqueeze(-1)   # (B, K, 1)
```

This design choice preserves the full dynamic range of CLIP's similarity scores. During training, the raw logits are converted to a probability distribution over the top-K classes, and the resulting weights are used to compute a prior-weighted text embedding that aggregates semantic information from multiple classes. Normalizing during offline scoring would discard information about the relative confidence gaps between classes, which is valuable for the downstream fusion module.

```json
// Example: assets/json/WHU-CD/train/A.json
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

**Running the script:**

```bash
python data_process/clip_infer.py \
    --src_path ./datasets/WHU-CD \
    --dataset_name WHU-CD \
    --model_name ViT-B/16 \
    --device cuda:0 \
    --split train val test \
    --img_split A B
```

This generates the following output structure:

```
assets/
├── json/
│   └── {dataset_name}/
│       ├── train/
│       │   ├── A.json    # Pre-change image CLIP class logits
│       │   └── B.json    # Post-change image CLIP class logits
│       ├── val/
│       │   ├── A.json
│       │   └── B.json
│       └── test/
│           ├── A.json
│           └── B.json
└── label2idx.json        # Class name to index mapping
```

#### 4.3 Prompt Loading During Training (`tools/dataloader.py`)

During training, `CDDataset` loads the pre-computed JSON files and extracts top-K prompts for each sample:

```python
# tools/dataloader.py
self.prompt_a_dict = json.load(open('./assets/json/{dataset}/{split}/A.json'))
self.prompt_b_dict = json.load(open('./assets/json/{dataset}/{split}/B.json'))
self.label2idx = json.load(open('./assets/label2idx.json'))
```

For each image, `_make_prompt()` selects the top-K classes with the highest logit scores and returns their indices and scores:

```python
def _make_prompt(self, sd):
    items = list(sd.items())[:self.top_k]              # Select top-K
    idxs = [self.label2idx[name] for name, _ in items] # Class indices
    scores = [float(s) for _, s in items]               # CLIP logits
    return idxs, scores
```

These top-K indices and logit scores are passed to the model as `(idx_t1, idx_t2, sc_t1, sc_t2)` and used by the MTCTA module for text-visual alignment and semantic change computation.

### 5. Training

Train the full CCSA-Net with the command below. You can also pass the same options to `bash train.sh`.

```bash
python main.py --mode train --gpu 0 --net cdclip --topk 5 --dataset_name WHU-CD
```

### 6. Inference & Visualization

The trained CCSA-Net weights, prompt JSON files generated by zero-shot CLIP classification, and pretrained CLIP weights for RN50 and ViT-B/16 are available at the link below.\
https://pan.baidu.com/s/1C252r9SCAkAVOqBrSduT8A?pwd=t6y2 Extraction code: t6y2

#### 6.1 Place the downloaded files

Copy the contents of the shared folder into the repository root, alongside `main.py`.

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

`assets/` contains the class index and the precomputed prompt scores for both image dates in each `train`, `val`, and `test` split. Prepare the images, change masks, and split lists separately using the [dataset layout](#3-dataset-preparation).

#### 6.2 How inference loads the weights

1. `--net cdclip` constructs CCSA-Net with the pretrained OpenAI CLIP RN50 backbone, loading `RN50.pt` from the repository root.
2. `infer.py` then loads the dataset's `best_model.pth` into the entire network. During training, the CLIP visual backbone is partially fine-tuned with CCSA-Net. The full checkpoint includes those fine-tuned parameters, so this second load restores the trained CLIP weights used for inference.
3. The test loader reads `A.json` and `B.json` from `assets/json/<dataset_name>/test/`, along with `assets/label2idx.json`, to construct the Top-5 class prompts for each image pair.

The four released checkpoints use the RN50 backbone. `ViT-B-16.pt` initializes CLIP for offline prompt generation and the `--net base_vit` variant. To run CCSA-Net inference with `base_vit`, use a full checkpoint trained with that variant.

#### 6.3 Run inference

Run the following command from the repository root.

```bash
python main.py --mode infer --gpu 0 --net cdclip --topk 5 \
    --dataset_name WHU-CD --data_root ./datasets/WHU-CD \
    --checkpoint_root ./weights/whu
```

`--checkpoint_root` takes the directory containing `best_model.pth`. For an existing `checkpoints/` layout, the WHU-CD path is `./checkpoints/whu`. Set `--data_root` to the corresponding dataset folder.

| `--dataset_name` | `--checkpoint_root` in the downloaded layout |
| --- | --- |
| `WHU-CD` | `./weights/whu` |
| `LEVIR-CD` | `./weights/levir` |
| `CDD` | `./weights/cdd` |
| `GZ-CD` | `./weights/gz-cd` |

Metrics are written to `results-WHU-CD-cdclip/infer_log.txt`. Heatmaps are saved under `results-WHU-CD-cdclip/heatmaps/`.

## 🧪 Experimental Results

### Comparison on WHU-CD, LEVIR-CD, CDD, and GZ-CD

The best results are in <b>bold</b> (1st), the second-best in <i>italic</i> (2nd), and the third-best <u>underlined</u> (3rd). All values are in %. Results marked as <em>--</em> indicate that the corresponding method could not be reliably reproduced on this dataset using the officially released code and training settings.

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
      <th rowspan="2">Type</th>
      <th rowspan="2">Methods</th>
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

## 📄 License

This project is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
