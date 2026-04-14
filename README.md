# MTMGen

Contrastive Learning and Conformation Fusion for Enhancing Cross-Docking Generalization in Multi-Target Structure-Conditioned 3D Molecular Generation.

## Overview

This repository provides the source code, example data, and evaluation scripts for our paper:

> **[Pocket Contrastive Learning and Conformation Fusion for Enhancing Cross-Docking Generalization in Multi-Target Structure-Conditioned 3D Molecular Generation]**  
> [Huan Liua, Yijie Dingb,*, Xiaoyi Guoc,*, Hongjie Wua,]  
> [Journal]

Our method is designed for **structure-conditioned 3D molecular generation** under receptor conformational variation, with a focus on **multi-target drug design**.  
It leverages pocket-aware structural information to generate 3D molecules compatible with protein binding environments and supports training, sampling, and evaluation in a reproducible workflow.

## Dataset

### Public dataset

Our work is built upon the publicly available **CrossDocked2020** dataset.

- Official download link:  
  `https://github.com/gnina/models/tree/master/data/CrossDocked2020`

We further process the public dataset to construct the training data used in this project.

### Data processing

Starting from the original CrossDocked2020 release, our preprocessing pipeline mainly includes the following steps:

1. **Grouping by docking protocol and ligand name**  
   The raw data are reorganized according to docking scheme and ligand identity.

2. **Pocket processing and extraction**  
   For each protein–ligand complex, the receptor structure is processed and the corresponding binding pocket region is extracted.

3. **Processed dataset construction**  
   The processed pocket structures and ligand information are reorganized into the format required by our training pipeline.

4. **Dataset split before training**  
   Before training, the processed data are further split according to sample names.

### Processed data

The processed dataset used in this project will be released separately.

- Processed dataset download link:  
  `[To be added]`

- Additional intermediate files / processed results:  
  `[To be added]`

### Preprocessing scripts

The scripts used for each preprocessing step will also be provided here.

- Grouping script:  
  `[To be added]`

- Pocket extraction / processing script:  
  `[To be added]`

- Dataset split script:  
  `[To be added]`

### Model checkpoints

The trained model checkpoints will also be released separately.

- Pretrained model / checkpoint download link:  
  `[To be added]`


## Environment Setup

Please first create and activate the project environment, and then install the required packages.

Example:

```bash
conda create -n mtmgen python=3.10 -y
conda activate mtmgen
pip install -r requirements.txt



---

## 3. Running the Code

这里我按你说的核心流程来写：`train.py -> sample.py -> evaluation.py`，以及多任务时运行 `.sh`。

```markdown
## Running the Code

The main workflow of this project consists of three stages:

1. **Training**
2. **Sampling**
3. **Evaluation**

### Training

Run the training script:

```bash
python train.py



---

## 4. Code Structure

你说这部分暂时空着，那我建议别完全留白，不然 README 视觉上会有点断。可以先放一个占位标题：

```markdown
## Code Structure

[To be added]


## Citation

If you find this repository useful, please cite our paper:

```bibtex
@article{liu2025mtmgen,
  title={Contrastive Learning and Conformation Fusion for Enhancing Cross-Docking Generalization in Multi-Target Structure-Conditioned 3D Molecular Generation},
  author={Liu, Huan and Ding, Yijie and Guo, Xiaoyi and Wu, Hongjie},
  journal={[Journal]},
  year={[Year]}
}
