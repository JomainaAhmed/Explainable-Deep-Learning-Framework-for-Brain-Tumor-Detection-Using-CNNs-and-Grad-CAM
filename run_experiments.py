import os
import argparse
import logging
from typing import Optional, Tuple
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.config import load_config, ConfigNode
from src.utils import set_seed, setup_logging, generate_research_report, dataframe_to_markdown
from src.dataset import BrainMRIDataset, CLASSES
from src.transforms import get_train_transforms, get_val_test_transforms, get_experiment_transforms
from src.model import CerebroNetCNN, get_transfer_model, count_parameters, count_trainable_parameters
from src.train import Trainer
from src.evaluate import evaluate_model
from src.visualization import (
    plot_ablation_comparison, 
    plot_hyperparameter_comparison
)

logger = logging.getLogger(__name__)

def run_tuning_grid(config, args, train_dataset, val_dataset, tuning_config: Optional[ConfigNode] = None) -> list:
    """Runs a grid/subset of hyperparameter training runs."""
    logger.info("=== Starting Hyperparameter Tuning Sweep ===")
    
    # Grid options (loaded from tuning_config.yaml when provided)
    if tuning_config and hasattr(tuning_config, "hyperparameters"):
        hp = tuning_config.hyperparameters
        lrs = list(getattr(hp, "learning_rates", [0.1, 0.01, 0.001, 0.0001]))
        batch_sizes = list(getattr(hp, "batch_sizes", [16, 32, 64]))
        optimizers = list(getattr(hp, "optimizers", ["adam", "adamw", "sgd"]))
    else:
        lrs = [0.1, 0.01, 0.001, 0.0001]
        batch_sizes = [16, 32, 64]
        optimizers = ["adam", "adamw", "sgd"]
    
    # If quick run, reduce search space drastically
    if args.quick_run:
        lrs = [0.001]
        batch_sizes = [32]
        optimizers = ["adamw", "sgd"]
        
    results = []
    
    for opt in optimizers:
        for lr in lrs:
            for bs in batch_sizes:
                logger.info(f"Tuning Trial - Opt: {opt} | LR: {lr} | BS: {bs}")
                
                # Clone config to avoid modifying primary settings
                trial_config = ConfigNode(config.to_dict())
                trial_config.train.optimizer = opt
                trial_config.train.lr = lr
                trial_config.train.batch_size = bs
                trial_config.train.epochs = args.epochs
                trial_config.train.early_stopping_patience = 2
                
                # Loaders
                train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=0)
                val_loader = DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=0)
                
                # Initialize model
                model = CerebroNetCNN(
                    num_classes=trial_config.model.num_classes,
                    channels=trial_config.model.channels,
                    dropout_rate=trial_config.model.dropout,
                    use_batch_norm=trial_config.model.use_batch_norm
                )
                
                # Train
                tag = f"tune_{opt}_lr{lr}_bs{bs}"
                trainer = Trainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    config=trial_config,
                    checkpoint_dir=args.temp_checkpoints,
                    log_dir="runs/tuning",
                    model_tag=tag
                )
                history = trainer.fit()
                
                # Record metrics
                best_epoch = np.argmin(history["val_loss"])
                results.append({
                    "optimizer": opt,
                    "lr": lr,
                    "batch_size": bs,
                    "val_loss": float(history["val_loss"][best_epoch]),
                    "val_accuracy": float(history["val_acc"][best_epoch]),
                    "val_f1": float(history["val_f1"][best_epoch])
                })
                
    return results


def run_ablation_study(config, args, processed_dir, tuning_config: Optional[ConfigNode] = None) -> dict:
    """Trains and compares Model Variants A, B, C, and D."""
    logger.info("=== Starting Ablation Study Experiments ===")
    
    if tuning_config and hasattr(tuning_config, "ablation"):
        ablations = tuning_config.ablation.to_dict()
    else:
        ablations = {
            "model_a": {"name": "No BatchNorm", "use_batch_norm": False, "dropout": 0.4, "use_aug": True},
            "model_b": {"name": "No Dropout", "use_batch_norm": True, "dropout": 0.0, "use_aug": True},
            "model_c": {"name": "No Data Aug", "use_batch_norm": True, "dropout": 0.4, "use_aug": False},
            "model_d": {"name": "Full Architecture", "use_batch_norm": True, "dropout": 0.4, "use_aug": True}
        }
    
    if args.quick_run:
        # Just run No BatchNorm and Full Architecture
        ablations = {
            k: v for k, v in ablations.items() if k in ("model_a", "model_d")
        } or {
            "model_a": {"name": "No BatchNorm", "use_batch_norm": False, "dropout": 0.4, "use_aug": True},
            "model_d": {"name": "Full Architecture", "use_batch_norm": True, "dropout": 0.4, "use_aug": True}
        }
        
    results = {}
    
    for key, settings in ablations.items():
        logger.info(f"Running Ablation: {settings['name']}")
        
        # Transform setup
        train_trans = get_train_transforms(img_size=config.data.img_size, use_aug=settings["use_aug"])
        val_trans = get_val_test_transforms(img_size=config.data.img_size)
        
        train_ds = BrainMRIDataset(os.path.join(processed_dir, "train"), transform=train_trans)
        val_ds = BrainMRIDataset(os.path.join(processed_dir, "val"), transform=val_trans)
        
        train_loader = DataLoader(train_ds, batch_size=config.train.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=config.train.batch_size, shuffle=False, num_workers=0)
        
        # Config clone
        ab_config = ConfigNode(config.to_dict())
        ab_config.train.epochs = args.epochs
        
        # Initialize model
        model = CerebroNetCNN(
            num_classes=config.model.num_classes,
            channels=config.model.channels,
            dropout_rate=settings["dropout"],
            use_batch_norm=settings["use_batch_norm"]
        )
        
        # Train
        tag = f"ablation_{key}"
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=ab_config,
            checkpoint_dir=args.temp_checkpoints,
            log_dir="runs/ablation",
            model_tag=tag
        )
        history = trainer.fit()
        
        best_epoch = np.argmin(history["val_loss"])
        results[key] = {
            "name": settings["name"],
            "val_loss": float(history["val_loss"][best_epoch]),
            "val_accuracy": float(history["val_acc"][best_epoch]),
            "val_f1": float(history["val_f1"][best_epoch])
        }
        
    return results


def run_data_augmentation_experiment(config, args, processed_dir) -> list:
    """Evaluates the isolated effect of each specific type of augmentation."""
    logger.info("=== Starting Data Augmentation Impact Experiments ===")
    
    aug_types = ["rotation", "horizontal_flip", "vertical_flip", "contrast", "brightness", "noise"]
    if args.quick_run:
        aug_types = ["rotation", "noise"]
        
    results = []
    
    # Add a baseline of no augmentations
    aug_types.append("none")
    
    for aug in aug_types:
        logger.info(f"Augmentation Trial - Type: {aug.upper()}")
        
        # Setup transforms
        if aug == "none":
            train_trans = get_train_transforms(img_size=config.data.img_size, use_aug=False)
        else:
            train_trans = get_experiment_transforms(aug, img_size=config.data.img_size)
            
        val_trans = get_val_test_transforms(img_size=config.data.img_size)
        
        train_ds = BrainMRIDataset(os.path.join(processed_dir, "train"), transform=train_trans)
        val_ds = BrainMRIDataset(os.path.join(processed_dir, "val"), transform=val_trans)
        
        train_loader = DataLoader(train_ds, batch_size=config.train.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=config.train.batch_size, shuffle=False, num_workers=0)
        
        trial_config = ConfigNode(config.to_dict())
        trial_config.train.epochs = args.epochs
        
        model = CerebroNetCNN(
            num_classes=config.model.num_classes,
            channels=config.model.channels,
            dropout_rate=config.model.dropout,
            use_batch_norm=config.model.use_batch_norm
        )
        
        tag = f"aug_{aug}"
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=trial_config,
            checkpoint_dir=args.temp_checkpoints,
            log_dir="runs/aug",
            model_tag=tag
        )
        history = trainer.fit()
        
        best_epoch = np.argmin(history["val_loss"])
        results.append({
            "augmentation": aug,
            "val_loss": float(history["val_loss"][best_epoch]),
            "val_accuracy": float(history["val_acc"][best_epoch]),
            "val_f1": float(history["val_f1"][best_epoch])
        })
        
    return results


def _resolve_checkpoint(checkpoint_dir: str, model_tag: str) -> Optional[str]:
    """Returns the best or latest checkpoint path for a model tag, or None."""
    for suffix in ("best", "latest"):
        path = os.path.join(checkpoint_dir, f"{model_tag}_{suffix}.pth")
        if os.path.exists(path):
            return path
    return None


def run_transfer_learning_comparison(config, args, processed_dir, device) -> Tuple[dict, Optional[dict]]:
    """Trains ResNet50, EfficientNet-B0, DenseNet121, and compares parameters/accuracies."""
    logger.info("=== Starting Transfer Learning Comparison ===")
    
    models_to_train = ["resnet50", "efficientnet_b0", "densenet121"]
    if args.quick_run:
        models_to_train = ["efficientnet_b0"]
        
    # Standard transform
    train_trans = get_train_transforms(img_size=config.data.img_size, use_aug=True)
    val_trans = get_val_test_transforms(img_size=config.data.img_size)
    
    train_ds = BrainMRIDataset(os.path.join(processed_dir, "train"), transform=train_trans)
    val_ds = BrainMRIDataset(os.path.join(processed_dir, "val"), transform=val_trans)
    test_ds = BrainMRIDataset(os.path.join(processed_dir, "test"), transform=val_trans)
    
    train_loader = DataLoader(train_ds, batch_size=config.train.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=config.train.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=config.train.batch_size, shuffle=False, num_workers=0)
    
    results = {}
    custom_metrics = None
    
    # 1. Custom model baseline evaluation first
    logger.info("Loading baseline custom CerebroNetCNN for comparison...")
    custom_model = CerebroNetCNN(
        num_classes=config.model.num_classes,
        channels=config.model.channels,
        dropout_rate=config.model.dropout,
        use_batch_norm=config.model.use_batch_norm
    )
    
    custom_ckpt = _resolve_checkpoint(config.logging.checkpoint_dir, "custom")
    if custom_ckpt:
        chk = torch.load(custom_ckpt, map_location=device, weights_only=True)
        custom_model.load_state_dict(chk["model_state_dict"])
        custom_model.to(device)
        custom_metrics, _ = evaluate_model(custom_model, test_loader, device, output_dir=None)
        results["CerebroNetCNN (Custom)"] = {
            "test_accuracy": custom_metrics["accuracy"],
            "test_f1": custom_metrics["f1"],
            "total_params": count_parameters(custom_model),
            "trainable_params": count_trainable_parameters(custom_model)
        }
    else:
        logger.warning(
            "No trained CerebroNetCNN checkpoint found under %s; omitting custom baseline from transfer comparison.",
            config.logging.checkpoint_dir
        )

    # 2. Train and evaluate pretrained models
    for m_name in models_to_train:
        logger.info(f"Training Transfer Learning model: {m_name}")
        model = get_transfer_model(m_name, num_classes=config.model.num_classes, pretrained=True, fine_tune=False)
        
        # Config clone
        tf_config = ConfigNode(config.to_dict())
        tf_config.train.epochs = args.epochs
        tf_config.train.lr = 0.005 # higher lr for classifier layers
        
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=tf_config,
            checkpoint_dir=args.temp_checkpoints,
            log_dir="runs/transfer",
            model_tag=m_name
        )
        trainer.fit()
        
        best_ckpt = _resolve_checkpoint(args.temp_checkpoints, m_name)
        if best_ckpt:
            chk = torch.load(best_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(chk["model_state_dict"])
        model.to(device)
        tf_metrics, _ = evaluate_model(model, test_loader, device, output_dir=None)
        results[m_name] = {
            "test_accuracy": tf_metrics["accuracy"],
            "test_f1": tf_metrics["f1"],
            "total_params": count_parameters(model),
            "trainable_params": count_trainable_parameters(model)
        }
        
    return results, custom_metrics


def main():
    parser = argparse.ArgumentParser(description="CEREBRONET Automated Experiments Pipeline")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml", help="Path to base config YAML")
    parser.add_argument("--tuning_config", type=str, default="configs/tuning_config.yaml", help="Path to tuning/ablation config YAML")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs per trial")
    parser.add_argument("--quick_run", action="store_true", help="Minimize trials to complete execution rapidly")
    parser.add_argument("--temp_checkpoints", type=str, default="checkpoints/experiments", help="Folder to save experiment checkpoints")
    
    args = parser.parse_args()
    
    setup_logging(log_dir="logs", log_name="experiments.log")
    logger.info("Initializing CEREBRONET Experiments Runner...")
    
    config = load_config(args.config)
    tuning_config = load_config(args.tuning_config) if os.path.exists(args.tuning_config) else None
    set_seed(config.train.seed)
    
    processed_dir = config.data.processed_dir
    if not os.path.exists(processed_dir):
        raise FileNotFoundError(f"Processed dataset directory not found at {processed_dir}. Run 'python main.py --prepare' first.")
        
    # Setup standard transforms for HP tuning
    train_trans = get_train_transforms(img_size=config.data.img_size, use_aug=True)
    val_trans = get_val_test_transforms(img_size=config.data.img_size)
    
    train_ds = BrainMRIDataset(os.path.join(processed_dir, "train"), transform=train_trans)
    val_ds = BrainMRIDataset(os.path.join(processed_dir, "val"), transform=val_trans)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Hyperparameter Tuning
    hp_results = run_tuning_grid(config, args, train_ds, val_ds, tuning_config=tuning_config)
    plot_hyperparameter_comparison(hp_results, os.path.join(config.logging.output_dir, "plots", "hyperparameter_comparison.png"))
    
    # 2. Ablation Study
    ablation_results = run_ablation_study(config, args, processed_dir, tuning_config=tuning_config)
    plot_ablation_comparison(ablation_results, os.path.join(config.logging.output_dir, "plots", "ablation_comparison.png"))
    
    # 3. Data Augmentation Trials
    aug_results = run_data_augmentation_experiment(config, args, processed_dir)
    
    # 4. Transfer Learning Comparison
    transfer_results, eval_metrics = run_transfer_learning_comparison(config, args, processed_dir, device)
    
    # Write Augmentation experiment report to output
    aug_df = pd.DataFrame(aug_results).sort_values(by="val_f1", ascending=False)
    aug_report_path = os.path.join(config.logging.report_dir, "augmentation_experiment_report.md")
    os.makedirs(os.path.dirname(aug_report_path), exist_ok=True)
    with open(aug_report_path, "w", encoding="utf-8") as f:
        f.write("# CEREBRONET Data Augmentation Impact Analysis\n\n")
        f.write("This study evaluates the direct contribution of individual image augmentation transforms ")
        f.write("on validation performance of the custom CerebroNetCNN architecture.\n\n")
        f.write(f"- **Run Configuration**: `epochs={args.epochs}`, `quick_run={args.quick_run}`, `device={device.type}`\n\n")
        f.write("### Experiment Results Table:\n\n")
        f.write(dataframe_to_markdown(aug_df, index=False))
        f.write("\n\n")
        f.write("### Measured Summary:\n")
        best_row = aug_df.iloc[0]
        f.write(
            f"- **Top measured variant**: `{best_row['augmentation']}` "
            f"(val_accuracy={best_row['val_accuracy'] * 100:.2f}%, "
            f"val_f1={best_row['val_f1'] * 100:.2f}%, "
            f"val_loss={best_row['val_loss']:.4f}).\n"
        )
        baseline_rows = aug_df[aug_df["augmentation"] == "none"]
        if not baseline_rows.empty:
            base_row = baseline_rows.iloc[0]
            f.write(
                f"- **No-augmentation baseline (`none`)**: "
                f"val_accuracy={base_row['val_accuracy'] * 100:.2f}%, "
                f"val_f1={base_row['val_f1'] * 100:.2f}%, "
                f"val_loss={base_row['val_loss']:.4f}.\n"
            )
        if args.quick_run or args.epochs <= 2:
            f.write(
                "- **Caveat**: This run used a short smoke-test configuration "
                "(`--quick_run` and/or <=2 epochs); skipped transforms were not measured and "
                "validation metrics do not reflect converged training.\n"
            )
        
    logger.info(f"Data augmentation study report saved to {aug_report_path}")
    
    # Compile final research report
    report_path = os.path.join(config.logging.report_dir, "research_report.md")
    if eval_metrics is None:
        logger.warning("No evaluated custom checkpoint metrics available; passing empty eval_metrics to research report.")
        eval_metrics = {}
    
    generate_research_report(
        output_path=report_path,
        dataset_stats={},
        eval_metrics=eval_metrics,
        hp_tuning_results=hp_results,
        ablation_results=ablation_results,
        transfer_results=transfer_results
    )
    logger.info(f"=== Comprehensive Experiments Complete. Report compiled under: {report_path} ===")

if __name__ == "__main__":
    main()
