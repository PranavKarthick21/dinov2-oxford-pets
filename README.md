# DINOv2 Oxford-IIIT Pets Classifier

Fine-tuning DINOv2 on the Oxford-IIIT Pets dataset for 37-class breed classification.

## Approach

The backbone is a frozen DINOv2 ViT-B/14 pretrained by Meta using self-supervised learning on a curated dataset of 142 million images. DINOv2 is trained without any labels — it learns rich visual features purely from the structure of images themselves using a self-distillation objective. This makes its features highly transferable to downstream tasks.

Rather than fine-tuning the entire backbone, only a single linear classification head (`nn.Linear(768, 37)`) is trained on top of the frozen DINOv2 features. The 768-dimensional CLS token output from the ViT-B backbone serves as the image representation. This approach works well because DINOv2 was explicitly designed so that its frozen features are linearly separable for a wide range of visual tasks — making a linear probe a strong and compute-efficient baseline.

Oxford-IIIT Pets is a fine-grained classification benchmark, meaning the model has to distinguish between visually similar breeds like Beagles and Basset Hounds. This makes it a good test of feature quality — a weak backbone would struggle, but DINOv2's rich semantic features handle it well.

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

Oxford-IIIT Pets — 37 cat and dog breeds, ~7000 images total. Downloaded automatically via torchvision on first run. No manual setup needed.