"""
Detailed Evaluation Script for CIFAKE Models
Compatible with main_cifake.py checkpoints
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import os
import argparse
import json
import warnings
warnings.filterwarnings(
    "ignore",
    message="torch.meshgrid: in an upcoming release"
)

# Parse arguments
parser = argparse.ArgumentParser(description='Evaluate CIFAKE Model')
parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
parser.add_argument('--arch', type=str, default='efficientnet_b0', help='Model architecture')
parser.add_argument('--data', type=str, default='../data', help='Path to dataset')
parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
parser.add_argument('--aug', type=str, default='', choices=['weak', 'strong'], help='Augmentation type used during training')
parser.add_argument('--gpu', type=int, default=0, help='GPU id')
args = parser.parse_args()

# Setup
device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create results directory
RESULT_DIR = os.path.join(
    'eval_results',
    f"{args.aug}_aug",
    args.arch
)
os.makedirs(RESULT_DIR, exist_ok=True)

# Data transforms
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

# Load dataset
print("\n📁 Loading test dataset...")
test_dataset = datasets.ImageFolder(
    root=os.path.join(args.data, 'test'),
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print(f"   Test samples: {len(test_dataset):,}")
print(f"   Classes: {test_dataset.classes}")

# Load model
print(f"\n🏗️  Loading {args.arch} model...")

arch = args.arch.lower()

# ================= CNN =================
if arch == "vgg16":
    model = models.vgg16(weights=None)
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, 2)

elif arch.startswith("resnet"):
    model = models.__dict__[arch](weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 2)

elif arch.startswith("densenet"):
    model = models.__dict__[arch](weights=None)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, 2)

elif arch == "efficientnet_b0":
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    
elif arch.startswith("mobilenet_v3"):
    model = models.__dict__[arch](weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)

# ================= TRANSFORMER =================
elif arch.startswith("swin"):
    model = models.__dict__[arch](weights=None)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, 2)

elif arch.startswith("maxvit"):
    model = models.__dict__[arch](weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)

else:
    raise NotImplementedError(f"❌ Unsupported architecture: {args.arch}")


# Modify last layer based on architecture
if 'vgg' in args.arch or 'alexnet' in args.arch:
    num_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_features, 2)
elif 'resnet' in args.arch:
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)
elif 'densenet' in args.arch:
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, 2)
elif 'efficientnet' in args.arch:
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, 2)
elif 'mobilenet' in args.arch:
    num_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_features, 2)
elif 'convnext' in args.arch:
    num_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(num_features, 2)
elif 'vit' in args.arch:
    num_features = model.heads.head.in_features
    model.heads.head = nn.Linear(num_features, 2)
elif 'swin' in args.arch:
    num_features = model.head.in_features
    model.head = nn.Linear(num_features, 2)
elif 'maxvit' in args.arch:
    num_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(num_features, 2)

# Load checkpoint
if os.path.isfile(args.checkpoint):
    print(f"   Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    print(f"   Checkpoint epoch: {checkpoint['epoch']}")
    print(f"   Best accuracy: {checkpoint['best_acc1']:.2f}%")
else:
    print(f"❌ Checkpoint not found: {args.checkpoint}")
    exit(1)

model = model.to(device)
model.eval()

# Evaluation
print("\n🔍 Evaluating model...")
all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs = np.array(all_probs)

# Metrics
print("\n" + "="*70)
print("📊 EVALUATION RESULTS")
print("="*70)

# Accuracy
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(all_labels, all_preds)
print(f"\nOverall Accuracy: {accuracy*100:.2f}%")

# Classification Report
print("\n📋 Classification Report:")
print(classification_report(all_labels, all_preds, 
                          target_names=test_dataset.classes,
                          digits=4))

# ===== SAVE PRECISION / RECALL / F1-SCORE =====
report = classification_report(
    all_labels,
    all_preds,
    target_names=test_dataset.classes,
    digits=4,
    output_dict=True
)

metrics_path = os.path.join(RESULT_DIR, f"{args.arch}_precision_recall_f1.json")
with open(metrics_path, "w") as f:
    json.dump(report, f, indent=4)

print(f"✅ Saved Precision / Recall / F1 to {metrics_path}")


# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
print("\n📊 Confusion Matrix:")
print(cm)

# Per-class metrics
print("\n📈 Per-class Metrics:")
for i, class_name in enumerate(test_dataset.classes):
    class_acc = cm[i, i] / cm[i].sum() * 100
    print(f"   {class_name}: {class_acc:.2f}%")

# ROC Curve
fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
roc_auc = auc(fpr, tpr)
print(f"\n🎯 AUC-ROC Score: {roc_auc:.4f}")

# Visualizations
print("\n📊 Creating visualizations...")

# 1. Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=test_dataset.classes,
            yticklabels=test_dataset.classes,
            cbar_kws={'label': 'Count'})
plt.title(f'Confusion Matrix - {args.arch.upper()} on CIFAKE\nAccuracy: {accuracy*100:.2f}%', 
          fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/{args.arch}_confusion_matrix.png', dpi=300)
plt.close()
print(f"   ✅ Saved: {args.arch}_confusion_matrix.png")

# 2. Normalized Confusion Matrix
plt.figure(figsize=(10, 8))
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens',
            xticklabels=test_dataset.classes,
            yticklabels=test_dataset.classes,
            cbar_kws={'label': 'Percentage'})
plt.title(f'Normalized Confusion Matrix - {args.arch.upper()}', 
          fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/{args.arch}_confusion_matrix_normalized.png', dpi=300)
plt.close()
print(f"   ✅ Saved: {args.arch}_confusion_matrix_normalized.png")

# 3. ROC Curve
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title(f'ROC Curve - {args.arch.upper()} on CIFAKE', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/{args.arch}_roc_curve.png', dpi=300)
print(f"   ✅ Saved: {args.arch}_roc_curve.png")

# 4. Confidence Distribution
plt.figure(figsize=(14, 6))

for i, class_name in enumerate(test_dataset.classes):
    plt.subplot(1, 2, i+1)
    class_probs = all_probs[all_labels == i][:, i]
    plt.hist(class_probs, bins=50, alpha=0.7, color=['steelblue', 'coral'][i], 
             edgecolor='black')
    plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Threshold')
    plt.title(f'Confidence Distribution - {class_name}', fontsize=12, fontweight='bold')
    plt.xlabel('Confidence Score', fontsize=11)
    plt.ylabel('Frequency', fontsize=11)
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/{args.arch}_confidence_distribution.png', dpi=300)
plt.close()
print(f"   ✅ Saved: {args.arch}_confidence_distribution.png")

# 5. Summary Plot
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
            xticklabels=test_dataset.classes,
            yticklabels=test_dataset.classes)
axes[0, 0].set_title('Confusion Matrix', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('True Label')
axes[0, 0].set_xlabel('Predicted Label')

# ROC Curve
axes[0, 1].plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {roc_auc:.4f}')
axes[0, 1].plot([0, 1], [0, 1], 'r--', linewidth=2)
axes[0, 1].set_xlabel('False Positive Rate')
axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].set_title('ROC Curve', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Per-class Accuracy
class_accs = [cm[i, i] / cm[i].sum() * 100 for i in range(len(test_dataset.classes))]
axes[1, 0].bar(test_dataset.classes, class_accs, color=['steelblue', 'coral'])
axes[1, 0].set_ylabel('Accuracy (%)')
axes[1, 0].set_title('Per-class Accuracy', fontsize=12, fontweight='bold')
axes[1, 0].set_ylim([0, 105])
for i, v in enumerate(class_accs):
    axes[1, 0].text(i, v + 1, f'{v:.2f}%', ha='center', fontweight='bold')

# Prediction Distribution
pred_counts = [np.sum(all_preds == i) for i in range(len(test_dataset.classes))]
true_counts = [np.sum(all_labels == i) for i in range(len(test_dataset.classes))]
x = np.arange(len(test_dataset.classes))
width = 0.35
axes[1, 1].bar(x - width/2, true_counts, width, label='True', color='steelblue')
axes[1, 1].bar(x + width/2, pred_counts, width, label='Predicted', color='coral')
axes[1, 1].set_ylabel('Count')
axes[1, 1].set_title('Label Distribution', fontsize=12, fontweight='bold')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(test_dataset.classes)
axes[1, 1].legend()

plt.suptitle(f'{args.arch.upper()} Evaluation Summary\nAccuracy: {accuracy*100:.2f}% | AUC: {roc_auc:.4f}',
             fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(f'{RESULT_DIR}/{args.arch}_evaluation_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {args.arch}_evaluation_summary.png")

print("\n" + "="*70)
print("✅ EVALUATION COMPLETED!")
print("="*70)
print(f"Results saved in: {RESULT_DIR}")
print("="*70)