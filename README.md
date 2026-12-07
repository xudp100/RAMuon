# RAMuon: Row-Adaptive Muon for Accelerating LLM Training

## Introduction

**RAMuon** (Row-Adaptive Muon) is a novel optimizer designed to accelerate large language model (LLM) training through adaptive row-wise preconditioning and update rescaling.

**This work has been accepted by AAAI 2027 (AAAI-27).**

This repository provides the implementation of RAMuon and its experimental evaluation on GPT models using the OpenWebText dataset.

## Project Structure

```text
RAMuon/
├── configurator.py
├── model.py
├── optimizer/
│   ├── Muon.py
│   └── RAMuon.py
├── data/
│   └── openwebtext/
│       ├── prepare.py
│       └── readme.md
├── train_openweb.py
└── README.md
```

## Installation

Requires Python and PyTorch:

```bash
pip install torch numpy transformers datasets tiktoken tensorboard tqdm
```

The main dependencies include:

* [PyTorch](https://pytorch.org/)
* [NumPy](https://numpy.org/)
* [Transformers](https://huggingface.co/docs/transformers/)
* [Hugging Face Datasets](https://huggingface.co/docs/datasets/)
* [tiktoken](https://github.com/openai/tiktoken)
* [TensorBoard](https://www.tensorflow.org/tensorboard)

## Running Experiments

**Data Preparation**

Download and preprocess the OpenWebText dataset:

```bash
python data/openwebtext/prepare.py
```

## Acknowledgements

We sincerely thank Andrej Karpathy for open-sourcing [nanoGPT](https://github.com/karpathy/nanoGPT). This project builds upon the GPT model implementation and training framework provided by nanoGPT.
