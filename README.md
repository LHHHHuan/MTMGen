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
  `[others/classification.py]`

- Pocket extraction / processing script:  
  `[others/pocket10.py]`

- Dataset split script:  
  `[others/split.py]`

### Model checkpoints

The trained model checkpoints will also be released separately.

- Pretrained model download link:  
  `[https://drive.google.com/drive/folders/1KqrAK0wXpHbrlnxjUPrBYkBrHfu3q2Tk?usp=drive_link]`


## Environment Setup

You may create the environment manually:

```bash
mamba create -n mtgen python=3.8.13 -y
conda activate mtgen
```

Then install the main dependencies:

```bash
mamba install pytorch=1.10.1 torchvision=0.11.2 torchaudio=0.10.1 cudatoolkit=11.3.1 -c pytorch -y
mamba install pyg=2.0.4 pytorch-scatter=2.0.9 pytorch-sparse=0.6.13 pytorch-cluster=1.6.0 pytorch-spline-conv=1.2.1 -c pyg -y
mamba install rdkit=2022.03.2 biopython=1.79 numpy=1.22.3 pandas=1.4.2 scipy=1.8.0 pyyaml=5.4.1 tqdm=4.64.0 scikit-learn=1.1.0 networkx=2.8 -c conda-forge -y
```

If needed, you can additionally install the remaining Python packages with:

```bash
pip install easydict yacs tensorboard lmdb python-lmdb
```

### Important note

Some paths in the current project are written as **absolute paths**.  
Before running the code, please manually modify the corresponding paths in the configuration files.

In most cases, you only need to update the `.yaml` files under `config/` or `configs/` to match your local environment.

### Additional note for evaluation

For docking-based evaluation in the later stage, please make sure that **AutoDock Vina** is installed separately.


---

## Running the Code

### Training

Run the training script:

```bash
python train.py
```

### Sampling

Run the sampling script:

```bash
python sample.py ...
```

### Evaluation

Run the evaluation script:

```bash
python evaluate.py ...
```

### Batch

If sampling or evaluation is organized into multiple jobs, please run the corresponding shell scripts instead:

```bash
bash batch_sample.sh
bash batch_eval.sh
```




---

## Code Structure

```text
MTMGen/
├── README.md
├── train.py
├── sample_for_pdb.py
├── sample_for_testpdb.py
├── eval_testoutputs.py
├── batch_sample.sh
├── environment.yaml
├── configs/
│   ├── train.yaml
│   ├── sample.yaml
│   └── ...
├── evaluation/
│   ├── evaluate.py
│   ├── docking.py
│   └── ...
├── models/
│   ├── maskfill.py
│   ├── common.py
│   └── ...
├── utils/
│   ├── data.py
│   ├── protein_ligand.py
│   └── ...
├── others/
│   ├── pocket10.py
│   ├── split.py
│   └── ...
└── ...
```

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@article{liu2025mtmgen,
  title={Contrastive Learning and Conformation Fusion for Enhancing Cross-Docking Generalization in Multi-Target Structure-Conditioned 3D Molecular Generation},
  author={Liu, Huan and Ding, Yijie and Guo, Xiaoyi and Wu, Hongjie},
  journal={[Journal]},
  year={[Year]}
}
