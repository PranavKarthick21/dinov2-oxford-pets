import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ── 1. Transforms ────────────────────────────────────────────────────────────

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),  # random crop for augmentation
    transforms.RandomHorizontalFlip(),  # randomly flip image horizontally
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),   # fixed crop for val, no randomness
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── 2. Datasets ───────────────────────────────────────────────────────────────

train_dataset = datasets.OxfordIIITPet(
    root='./data',
    split='trainval',
    target_types='category',
    transform=train_transform,
    download=True
)

val_dataset = datasets.OxfordIIITPet(
    root='./data',
    split='test',
    target_types='category',
    transform=val_transform,
    download=True
)

# ── 3. DataLoaders ────────────────────────────────────────────────────────────

# DataLoader wraps the dataset and serves it in batches during the training loop
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=8)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=8)

# ── 4. Model ──────────────────────────────────────────────────────────────────

backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

for param in backbone.parameters():
    param.requires_grad = False  # freeze backbone

class DINOClassifier(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(768, num_classes)

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)  # [B, 768]
        return self.head(features)       # [B, 37]

device = torch.device('cuda')
model = DINOClassifier(backbone, num_classes=37).to(device)

# ── 5. Optimizer and Loss ─────────────────────────────────────────────────────

optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# ── 6. Training Loop ──────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total

# ── 7. Validation Loop ────────────────────────────────────────────────────────

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total

# ── 8. Run Training ───────────────────────────────────────────────────────────

num_epochs = 20

for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc = validate(model, val_loader, criterion, device)

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")