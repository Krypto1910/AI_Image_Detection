"""
CIFAKE Dataset
Based on PyTorch ImageNet training example
"""

import argparse
import os
import random
import shutil
import time
import warnings
import json
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from io import BytesIO
from PIL import Image
import numpy as np

# Import for progress bar and visualization
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("Warning: tqdm not installed. Install with: pip install tqdm")

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

import warnings
warnings.filterwarnings(
    "ignore",
    message="torch.meshgrid: in an upcoming release"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHECKPOINT_ROOT = os.path.join(BASE_DIR, "checkpoints")
BEST_MODEL_ROOT = os.path.join(BASE_DIR, "best_models")
PLOT_ROOT = os.path.join(BASE_DIR, "training_plots")


# ANSI color codes for terminal
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# Available model architectures
model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch CIFAKE Training (Enhanced)')
parser.add_argument('data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('-a', '--arch', metavar='ARCH', default='vgg16',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: vgg16)')
parser.add_argument('-j', '--workers', default=1, type=int, metavar='N',
                    help='number of data loading workers (default: 1)')
parser.add_argument('--epochs', default=20, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=64, type=int,
                    metavar='N',
                    help='mini-batch size (default: 64)')
parser.add_argument('--lr', '--learning-rate', default=0.0002, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('--opt', '--optimizer', dest='optimizer', default='adamw', choices=['sgd', 'adam', 'adamw', 'rmsprop'],
                    help='optimizer (sgd | adam | adamw | rmsprop)')
parser.add_argument('-p', '--print-freq', default=100, type=int,
                    metavar='N', help='print frequency (default: 100)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')
parser.add_argument('--pretrained', dest='pretrained', action='store_true',
                    help='use pre-trained model')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training.')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')
parser.add_argument('--no-plots', action='store_true',
                    help='disable plot generation')
parser.add_argument("--aug", default="weak", choices=["weak", "strong"],
                    help="data augmentation strength (weak | strong)")
parser.add_argument('--scheduler', default='cosine', choices=['cosine', 'none'], help='learning rate scheduler (cosine | none)')
    
# ================= AVERAGE METER =================
best_acc1 = 0
training_history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': [],
    'epoch_times': [],
    'lr': []
}

# ================= CUSTOM AUGMENTATION =================
class RandomJPEGCompression:
    def __init__(self, quality=(50, 90), p=0.5):
        self.quality = quality
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buffer = BytesIO()
        q = random.randint(*self.quality)
        img.save(buffer, format="JPEG", quality=q)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

def build_model(arch: str, num_classes: int, pretrained: bool):
    # Load weights đúng chuẩn torchvision >=0.13
    weights = models.get_model_weights(arch).DEFAULT if pretrained else None
    model = models.get_model(arch, weights=weights)

    # ================= CNN =================
    if arch.startswith("vgg"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        
    elif arch.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        
    elif arch.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        
    elif arch.startswith("densenet"):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)

    elif arch.startswith("convnext"):
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)

    elif arch.startswith("mobilenet_v3"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    elif arch.startswith("shufflenet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    # ================= TRANSFORMER =================
    elif arch.startswith("vit"):
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)

    elif arch.startswith("swin"):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

    elif arch.startswith("maxvit"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        
    elif arch.startswith("deit"):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

    else:
        raise NotImplementedError(f"Unsupported architecture: {arch}")

    return model

# ================= MAIN TRAINING LOOP =================
def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably!')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    main_worker(args.gpu, args)


def main_worker(gpu, args):
    global best_acc1, training_history
    args.gpu = gpu
    freeze_backbone = True
    early_stop = True
    epochs_no_improve = 0
    patience = 5  
    
    
    # Print header
    print_header()

    if args.gpu is not None:
        print(f"{Colors.CYAN}🎮 Using GPU: {args.gpu} for training{Colors.ENDC}")
        if torch.cuda.is_available():
            print(f"{Colors.GREEN}✓ GPU: {torch.cuda.get_device_name(args.gpu)}{Colors.ENDC}")
            print(f"{Colors.GREEN}✓ Memory: {torch.cuda.get_device_properties(args.gpu).total_memory / 1024**3:.2f} GB{Colors.ENDC}")

    # Create model
    print(f"\n{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.HEADER}🏗️  MODEL CONFIGURATION{Colors.ENDC}")
    print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.CYAN}=> Creating model '{args.arch}', pretrained={args.pretrained}{Colors.ENDC}")

    model = build_model(
        arch=args.arch,
        num_classes=2,
        pretrained=args.pretrained
    )

    # ===== FREEZE BACKBONE (2–3 EPOCH) =====
    if freeze_backbone and args.pretrained and args.start_epoch < 2:
        print(f"{Colors.YELLOW}🔒 Freezing backbone {Colors.ENDC}")
        for name, param in model.named_parameters():
            if args.arch.startswith("resnet"):
                if "fc" not in name:
                    param.requires_grad = False
            elif args.arch.startswith("vit") or args.arch.startswith("swin") or args.arch.startswith("deit"):
                if "head" not in name:          
                    param.requires_grad = False
            elif args.arch.startswith("maxvit"):
                if "classifier" not in name:
                    param.requires_grad = False
            else:
                if "classifier" not in name:
                    param.requires_grad = False

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{Colors.CYAN}📊 Total parameters: {total_params:,}{Colors.ENDC}")
    print(f"{Colors.GREEN}📊 Trainable parameters: {trainable_params:,}{Colors.ENDC}")

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    optimizer_cls = {
        'sgd': torch.optim.SGD,
        'adam': torch.optim.Adam,
        'adamw': torch.optim.AdamW,
        'rmsprop': torch.optim.RMSprop
    }[args.optimizer]

    optimizer = optimizer_cls(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Scheduler
    scheduler = None
    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs - args.start_epoch,
            eta_min=1e-6
        )

    #  Resume checkpoint
    if args.resume and os.path.isfile(args.resume):
        print(f"{Colors.YELLOW}=> Loading checkpoint '{args.resume}'{Colors.ENDC}")
        
        checkpoint = torch.load(
            args.resume,
            map_location=f'cuda:{args.gpu}',
            weights_only=True
        )

        args.start_epoch = checkpoint['epoch']
        best_acc1 = float(checkpoint['best_acc1'])

        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])

        if scheduler is not None and checkpoint.get('scheduler') is not None:
            scheduler.load_state_dict(checkpoint['scheduler'])

        training_history = checkpoint.get('history', training_history)

        print(f"{Colors.GREEN}✓ Resumed from epoch {args.start_epoch}{Colors.ENDC}")
    
    # Enable cuDNN benchmark
    cudnn.benchmark = True

    # Data loading
    print(f"\n{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.HEADER}📁 DATA LOADING{Colors.ENDC}")
    print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}")
    
    traindir = os.path.join(args.data, 'train')
    valdir = os.path.join(args.data, 'test')
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    if args.aug == "strong":
        train_transform = transforms.Compose([
            RandomJPEGCompression(
                quality=(50, 95),
                p=0.5
            ),
            
            transforms.RandomResizedCrop(
                224, 
                scale=(0.8, 1.0), 
                ratio=(0.9, 1.1)
            ),
            
            transforms.RandomHorizontalFlip(),

            transforms.ColorJitter(brightness=0.1, contrast=0.1),
           
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),                
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])

    train_dataset = datasets.ImageFolder(traindir, train_transform)


    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)

    val_loader = torch.utils.data.DataLoader(
        datasets.ImageFolder(valdir, transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    print(f"{Colors.GREEN}✓ Train samples: {len(train_dataset):,}{Colors.ENDC}")
    print(f"{Colors.GREEN}✓ Test samples: {len(val_loader.dataset):,}{Colors.ENDC}")
    print(f"{Colors.CYAN}✓ Classes: {train_dataset.classes}{Colors.ENDC}")
    print(f"{Colors.CYAN}✓ Batch size: {args.batch_size}{Colors.ENDC}")
    print(f"{Colors.CYAN}✓ Train batches per epoch: {len(train_loader)}{Colors.ENDC}")
    print(f"{Colors.CYAN}✓ Val batches per epoch: {len(val_loader)}{Colors.ENDC}")

    if args.evaluate:
        print(f"\n{Colors.BOLD}{'='*80}{Colors.ENDC}")
        print(f"{Colors.HEADER}🔍 EVALUATION MODE{Colors.ENDC}")
        print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}\n")
        validate(val_loader, model, criterion, args, epoch=0, is_eval_mode=True)
        return

    # Training
    print(f"\n{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.HEADER}🚀 STARTING TRAINING{Colors.ENDC}")
    print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.CYAN}Model: {args.arch}{Colors.ENDC}")
    print(f"{Colors.CYAN}Epochs: {args.epochs}{Colors.ENDC}")
    print(f"{Colors.CYAN}Learning Rate: {args.lr}{Colors.ENDC}")
    print(f"{Colors.CYAN}Weight Decay: {args.weight_decay}{Colors.ENDC}")
    print(f"{Colors.CYAN}Optimizer: {args.optimizer}{Colors.ENDC}")
    print(f"{Colors.CYAN}Scheduler: {args.scheduler}{Colors.ENDC}")
    print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}\n")

    start_training_time = time.time()

    for epoch in range(args.start_epoch, args.epochs):
        # ===== UNFREEZE BACKBONE AFTER 2 EPOCHS =====
        if epoch == 2 and args.pretrained:
            print(f"{Colors.GREEN}🔓 Unfreezing backbone (fine-tuning full model){Colors.ENDC}")
            for param in model.parameters():
                param.requires_grad = True

        epoch_start_time = time.time()
        
        # Train for one epoch
        train_loss, train_acc = train(train_loader, model, criterion, optimizer, epoch, args)

        # Evaluate on validation set
        val_loss, val_acc = validate(val_loader, model, criterion, args, epoch)

        # Save history
        epoch_time = time.time() - epoch_start_time
        training_history['train_loss'].append(float(train_loss))
        training_history['train_acc'].append(float(train_acc))
        training_history['val_loss'].append(float(val_loss))
        training_history['val_acc'].append(float(val_acc))
        training_history['epoch_times'].append(epoch_time)
        training_history['lr'].append(optimizer.param_groups[0]['lr'])

        # Print epoch summary
        print(f"\n{Colors.BOLD}{'─'*80}{Colors.ENDC}")
        print(f"{Colors.HEADER}📊 EPOCH {epoch + 1}/{args.epochs} SUMMARY{Colors.ENDC}")
        print(f"{Colors.BOLD}{'─'*80}{Colors.ENDC}")
        print(f"{Colors.CYAN}⏱️  Time: {epoch_time:.2f}s{Colors.ENDC}")
        print(f"{Colors.BLUE}📉 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%{Colors.ENDC}")
        print(f"{Colors.GREEN}📈 Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%{Colors.ENDC}")
        
        # ===== EARLY STOPPING LOGIC =====
        is_best = val_acc > best_acc1
        if is_best:
            best_acc1 = val_acc
            epochs_no_improve = 0
            print(f"{Colors.GREEN}{Colors.BOLD}⭐ NEW BEST ACCURACY: {best_acc1:.2f}%{Colors.ENDC}")
        else:
            epochs_no_improve += 1
            print(f"{Colors.YELLOW}⚠  No improvement for {epochs_no_improve} epoch(s){Colors.ENDC}")

        # Update learning rate
        if scheduler is not None:
            scheduler.step()


        # Save checkpoint
        save_checkpoint({
            'epoch': epoch + 1,
            'arch': args.arch,
            'state_dict': model.state_dict(),
            'best_acc1': best_acc1,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            'history': training_history,
        }, is_best, args.arch, args.aug)

        # ===== TRIGGER EARLY STOP =====
        if early_stop and (epochs_no_improve >= patience) :
            print(f"\n{Colors.RED}{Colors.BOLD}🛑 EARLY STOPPING TRIGGERED{Colors.ENDC}")
            print(f"{Colors.RED}No validation accuracy improvement for {patience} consecutive epochs.{Colors.ENDC}")
            break
        
        # ================= PLOTTING =================
        # Generate plots
        if not args.no_plots:
            plot_training_progress(training_history, args.arch, epoch + 1, args.aug, args.epochs)

        print(f"{Colors.BOLD}{'─'*80}{Colors.ENDC}\n")

    total_training_time = time.time() - start_training_time
    
    # Final summary
    print(f"\n{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.HEADER}✅ TRAINING COMPLETED!{Colors.ENDC}")
    print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.GREEN}🏆 Best Validation Accuracy: {best_acc1:.2f}%{Colors.ENDC}")
    print(f"{Colors.CYAN}⏱️  Total Training Time: {total_training_time/60:.2f} minutes{Colors.ENDC}")
    print(f"{Colors.CYAN}💾 Models saved: checkpoint_{args.arch}.pth.tar, model_best_{args.arch}.pth.tar{Colors.ENDC}")
    print(f"{Colors.BOLD}{'='*80}{Colors.ENDC}\n")

class AddGaussianNoise:
    """Add Gaussian noise to tensor image"""
    def __init__(self, std=25.0, p=0.5):
        """
        Args:
            std: Standard deviation in [0, 255] range
            p: Probability of applying the transform
        """
        self.std = std / 255.0  # Normalize to [0, 1] range
        self.p = p
    
    def __call__(self, tensor):
        if random.random() > self.p:
            return tensor
        
        noise = torch.randn_like(tensor) * self.std
        noisy_tensor = tensor + noise
        return torch.clamp(noisy_tensor, 0.0, 1.0)
    
    def __repr__(self):
        return f'{self.__class__.__name__}(std={self.std*255:.1f}, p={self.p})'

def train(train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')

    model.train()

    end = time.time()
    
    if TQDM_AVAILABLE:
        pbar = tqdm(train_loader, desc=f'{Colors.BLUE}Epoch {epoch+1} [TRAIN]{Colors.ENDC}', 
                    ncols=100, leave=False)
    else:
        pbar = train_loader

    for i, (images, target) in enumerate(pbar):
        data_time.update(time.time() - end)

        if args.gpu is not None:
            images = images.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        # Compute output
        output = model(images)
        loss = criterion(output, target)

        # Measure accuracy and record loss
        acc1 = accuracy(output, target, topk=(1,))[0]
        losses.update(loss.item(), images.size(0))
        #top1.update(acc1[0], images.size(0))
        top1.update(acc1.item(), images.size(0))


        # Compute gradient and do optimizer step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # Update progress bar
        if TQDM_AVAILABLE:
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{top1.avg:.2f}%'
            })

    if TQDM_AVAILABLE:
        pbar.close()

    return losses.avg, top1.avg


def validate(val_loader, model, criterion, args, epoch=0, is_eval_mode=False):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')

    model.eval()

    with torch.no_grad():
        if TQDM_AVAILABLE:
            desc = f'{Colors.GREEN}Evaluation{Colors.ENDC}' if is_eval_mode else f'{Colors.GREEN}Epoch {epoch+1} [VAL]{Colors.ENDC}'
            pbar = tqdm(val_loader, desc=desc, ncols=100, leave=False)
        else:
            pbar = val_loader

        end = time.time()
        for i, (images, target) in enumerate(pbar):
            if args.gpu is not None:
                images = images.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)

            # Compute output
            output = model(images)
            loss = criterion(output, target)

            # Measure accuracy and record loss
            acc1 = accuracy(output, target, topk=(1,))[0]
            losses.update(loss.item(), images.size(0))
            #top1.update(acc1[0], images.size(0))
            top1.update(acc1.item(), images.size(0))

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            # Update progress bar
            if TQDM_AVAILABLE:
                pbar.set_postfix({
                    'loss': f'{losses.avg:.4f}',
                    'acc': f'{top1.avg:.2f}%'
                })

        if TQDM_AVAILABLE:
            pbar.close()

        if is_eval_mode:
            print(f'\n{Colors.GREEN}{Colors.BOLD}🎯 Final Accuracy: {top1.avg:.2f}%{Colors.ENDC}')
            print(f'{Colors.CYAN}📉 Final Loss: {losses.avg:.4f}{Colors.ENDC}\n')

    return losses.avg, top1.avg


def save_checkpoint(state, is_best, arch, aug):
    checkpoint_dir = os.path.join(CHECKPOINT_ROOT, f"{aug}_aug")
    best_model_dir = os.path.join(BEST_MODEL_ROOT, f"{aug}_aug")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir, f"checkpoint_{arch}.pth.tar"
    )

    torch.save(state, checkpoint_path)

    if is_best:
        best_path = os.path.join(
            best_model_dir, f"model_best_{arch}.pth.tar"
        )
        shutil.copyfile(checkpoint_path, best_path)
        

def plot_training_progress(history, arch, current_epoch, aug, planned_epochs):
    """Generate training progress plots with best epoch marker"""
    try:
        # Create directory with aug parameter
        plot_dir = os.path.join(PLOT_ROOT, f"{aug}_aug")
        os.makedirs(plot_dir, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # ===== Epochs =====
        epochs = list(range(1, current_epoch + 1))
        
        # ===== Early stopping title =====
        if current_epoch < planned_epochs:
            title_suffix = f"Early stopped at epoch {current_epoch}"
        else:
            title_suffix = f"{current_epoch} epochs"
        
        # ===== ENSURE ALL DATA IS CPU FLOAT (FIX CUDA → NUMPY ERROR) =====
        train_loss = [float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
                      for x in history['train_loss']]
        val_loss = [float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
                    for x in history['val_loss']]
        train_acc = [float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
                     for x in history['train_acc']]
        val_acc = [float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
                   for x in history['val_acc']]
        # ================================================================

        # Find best epoch (highest validation accuracy)
        best_epoch_idx = val_acc.index(max(val_acc))
        best_epoch = best_epoch_idx + 1
        best_val_acc = val_acc[best_epoch_idx]
        best_train_acc = train_acc[best_epoch_idx]
        best_val_loss = val_loss[best_epoch_idx]
        best_train_loss = train_loss[best_epoch_idx]

        # Loss plot
        axes[0].plot(epochs, train_loss, 'b-o', label=f'Train Loss (Best: {best_train_loss:.4f})', linewidth=2, markersize=4)
        axes[0].plot(epochs, val_loss, 'r-s', label=f'Val Loss (Best: {best_val_loss:.4f})', linewidth=2, markersize=4)
        axes[0].axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, 
                        label=f'Best Epoch ({best_epoch})', alpha=0.7)
        axes[0].set_title(f'Loss - Train vs Val ({title_suffix})', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        # Set x-axis to show only integer epochs
        from matplotlib.ticker import MaxNLocator
        axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
        
        # Accuracy plot
        axes[1].plot(epochs, train_acc, 'b-o', label=f'Train Acc (Best: {best_train_acc:.2f}%)', linewidth=2, markersize=4)
        axes[1].plot(epochs, val_acc, 'r-s', label=f'Val Acc (Best: {best_val_acc:.2f}%)', linewidth=2, markersize=4)
        axes[1].axvline(x=best_epoch, color='green', linestyle='--', linewidth=2, 
                        label=f'Best Epoch ({best_epoch})', alpha=0.7)
        axes[1].set_title(f'Accuracy - Train vs Val ({title_suffix})', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        # Set x-axis to show only integer epochs
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
        
        plt.suptitle(f'{arch.upper()} Training Progress - {title_suffix}', 
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save to aug-specific directory
        save_path = os.path.join(plot_dir, f'{arch}_training_progress.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")


def print_header():
    """Print a nice header"""
    header = f"""
{Colors.BOLD}{Colors.CYAN}{'='*80}
               CIFAKE AI Image Detection Training
{'='*80}{Colors.ENDC}
"""
    print(header)


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()