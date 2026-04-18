# MTMGen

Contrastive Learning and Conformation Fusion for Enhancing Cross-Docking Generalization in Multi-Target Structure-Conditioned 3D Molecular Generation.

## Overview

This repository provides the source code, example data, and evaluation scripts for our paper:

> **[Pocket Contrastive Learning and Conformation Fusion for Enhancing Cross-Docking Generalization in Multi-Target Structure-Conditioned 3D Molecular Generation]**  
> [Huan Liu, Yijie Ding*, Xiaoyi Guo*, Hongjie Wu*]  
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
  `[https://drive.google.com/drive/folders/1KqrAK0wXpHbrlnxjUPrBYkBrHfu3q2Tk?usp=drive_link]`

### Preprocessing scripts

The scripts used for each preprocessing step will also be provided here.

- Grouping script:  
  `[To be added later]`

- Pocket extraction / processing script:  
  `[others/pocket10.py]`

- Dataset split script:  
  `[others/split.py]`

### Model checkpoints

The trained model checkpoints will also be released separately.

- Pretrained model download link:  
  `[https://drive.google.com/drive/folders/1KqrAK0wXpHbrlnxjUPrBYkBrHfu3q2Tk?usp=drive_link]`


## Environment Setup

We provide a conda environment file for reproducing the runtime environment of this project.

### Option 1: Create the environment from `environment.yaml`

```markdown
mamba env create -f environment.yaml
conda activate mtgen
```



---

## 3. Running the Code

## Running the Code

### Training

Run the training script:

python train.py



---

## 4. Code Structure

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
