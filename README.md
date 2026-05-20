
---

# Protein Function Prediction using Deep Learning

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)]()
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)  

This repository contains a deep learning model for predicting protein functions, including EC numbers and Gene Ontology (GO) terms, from amino acid sequences.  
The model is designed for accurate functional annotation in computational biology research, drug discovery, and protein engineering.

---

## 📌 Features

* Multi-label prediction of protein functions
* Embeddings for protein sequences
* Supports GPU acceleration with PyTorch
* Pre-trained model available for use

---

## 🛠️ Installation

1. Clone the repository:

```bash
git clone https://github.com/yaan-jang/emo.git
cd eimo
```

2. Create a Python virtual environment:

```bash
conda create -n eimo python=3.9 -y
conda activate eimo
```

3. Install dependencies:

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
conda install numpy scikit-learn biopython tqdm -c conda-forge
```

---

## 🚀 Usage

### Predicting with pre-trained model

For example, predicting enzyme number for given proteins
```bash
python predict.py --config=default_config.yml --kind=ECN --params=checkpoints/ECN.pt --input_list=list_of_protein_ids --input_path=path_features 
```

---

## 📈 Model Architecture

* **Embedding Layer:** Encodes amino acids
* **Convolutional / Transformer Layers:** Capture sequence motifs
* **Fully Connected Layers:** Map features to function classes
* **Output Layer:** Multi-label probabilities via sigmoid activation

---

## 🧪 Requirements

* Python >= 3.9
* PyTorch >= 2.0
* NumPy, Scikit-learn
* Biopython

---

## ⚖️ License

This repository is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.

---

## 🔬 Citation

If you use this repository in your research, please cite:

```text
Your Name, et al., "Protein Function Prediction Using Deep Learning", Nature Machine Intelligence (Year)
```