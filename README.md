# DINOv2 Oxford-IIIT Pets Classifier

Fine-tuning DINOv2 on the Oxford-IIIT Pets dataset for 37-class breed classification.

## Approach

- Frozen DINOv2 ViT-B/14 backbone pretrained by Meta
- Single linear classification head trained on top of frozen features

## Setup

Install dependencies:

```bash
pip install torch torchvision
```

Run training:

```bash
python pets.py
```

## Dataset

Oxford-IIIT Pets — 37 cat and dog breeds, ~7000 images total. Downloaded via torchvision.