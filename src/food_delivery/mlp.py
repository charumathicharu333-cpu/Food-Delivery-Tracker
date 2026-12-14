
"""
Day 20 - PyTorch Multilayer Perceptron
Food Delivery Tracker - MNIST Digit Classification

Dataset:
- 40,000 training records
- 8,000 validation records
- 10,000 official test records

Architecture:
784 -> 128 -> 64 -> 10
"""

import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "config"
    / "food_delivery"
    / "mlp_settings.json"
)


# --------------------------------------------------
# 2. LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. MLP MODEL
# --------------------------------------------------

class MLP(nn.Module):
    """Multilayer Perceptron for MNIST classification."""

    def __init__(
        self,
        input_features=784,
        hidden_layers=(128, 64),
        output_classes=10,
    ):
        super().__init__()

        if input_features != 784:
            raise ValueError(
                "MNIST requires exactly 784 input features."
            )

        if output_classes != 10:
            raise ValueError(
                "MNIST requires exactly 10 output classes."
            )

        if not isinstance(hidden_layers, (tuple, list)):
            raise ValueError(
                "Hidden layers must be a tuple or list."
            )

        if len(hidden_layers) != 2:
            raise ValueError(
                "Exactly two hidden layers are required."
            )

        if any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in hidden_layers
        ):
            raise ValueError(
                "Hidden layer sizes must be positive integers."
            )

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(input_features, hidden_layers[0]),
            nn.ReLU(),

            nn.Linear(hidden_layers[0], hidden_layers[1]),
            nn.ReLU(),

            nn.Linear(hidden_layers[1], output_classes),
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------------------------
# 4. LOAD AND VALIDATE SETTINGS
# --------------------------------------------------

def load_settings():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Settings file not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        settings = json.load(file)

    dataset_config = settings["dataset"]
    model_config = settings["model"]
    training_config = settings["training"]

    train_count = dataset_config["training_records"]
    validation_count = dataset_config["validation_records"]
    test_count = dataset_config["test_records"]

    if train_count <= 0 or validation_count <= 0:
        raise ValueError("Dataset sizes must be positive.")

    if train_count + validation_count > 60000:
        raise ValueError(
            "Training and validation exceed MNIST training size."
        )

    if test_count != 10000:
        raise ValueError(
            "MNIST test dataset must contain 10000 records."
        )

    if model_config["input_features"] != 784:
        raise ValueError(
            "MNIST requires 784 input features."
        )

    if model_config["output_classes"] != 10:
        raise ValueError(
            "MNIST requires 10 output classes."
        )

    hidden_layers = model_config["hidden_layers"]

    if len(hidden_layers) != 2:
        raise ValueError(
            "Exactly two hidden layers are required."
        )

    if any(
        not isinstance(size, int) or size <= 0
        for size in hidden_layers
    ):
        raise ValueError(
            "Hidden layer sizes must be positive integers."
        )

    if training_config["epochs"] <= 0:
        raise ValueError("Epochs must be positive.")

    if training_config["batch_size"] <= 0:
        raise ValueError("Batch size must be positive.")

    if training_config["learning_rate"] <= 0:
        raise ValueError("Learning rate must be positive.")

    if training_config["weight_decay"] < 0:
        raise ValueError("Weight decay cannot be negative.")

    if training_config["num_workers"] < 0:
        raise ValueError(
            "Number of workers cannot be negative."
        )

    if settings["evaluation"]["device"] not in (
        "auto", "cpu", "cuda"
    ):
        raise ValueError(
            "Device must be auto, cpu, or cuda."
        )

    logger.info(
        "Settings loaded and validated successfully."
    )

    return settings


# --------------------------------------------------
# 5. REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    logger.info("Random seed configured: %s", seed)


# --------------------------------------------------
# 6. PREPARE MNIST DATASET
# --------------------------------------------------

def prepare_datasets(settings):

    dataset_config = settings["dataset"]

    root = PROJECT_ROOT / dataset_config["root"]

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    logger.info("Loading MNIST dataset...")

    training_dataset = datasets.MNIST(
        root=str(root),
        train=True,
        download=dataset_config["download"],
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=str(root),
        train=False,
        download=dataset_config["download"],
        transform=transform,
    )

    if len(training_dataset) != 60000:
        raise RuntimeError(
            "Unexpected MNIST training dataset size."
        )

    if len(test_dataset) != 10000:
        raise RuntimeError(
            "Unexpected MNIST test dataset size."
        )

    train_count = dataset_config["training_records"]
    validation_count = dataset_config["validation_records"]

    generator = torch.Generator()
    generator.manual_seed(settings["training"]["seed"])

    indices = torch.randperm(
        len(training_dataset),
        generator=generator,
    ).tolist()

    train_indices = indices[:train_count]

    validation_indices = indices[
        train_count:train_count + validation_count
    ]

    if set(train_indices).intersection(validation_indices):
        raise RuntimeError(
            "Training and validation data overlap."
        )

    train_subset = Subset(
        training_dataset,
        train_indices,
    )

    validation_subset = Subset(
        training_dataset,
        validation_indices,
    )

    logger.info(
        "Dataset prepared: train=%s, validation=%s, test=%s",
        len(train_subset),
        len(validation_subset),
        len(test_dataset),
    )

    return train_subset, validation_subset, test_dataset


# --------------------------------------------------
# 7. CREATE DATA LOADERS
# --------------------------------------------------

def create_loaders(
    settings,
    train_data,
    validation_data,
    test_data,
):

    training = settings["training"]

    batch_size = training["batch_size"]
    workers = training["num_workers"]

    if workers < 0:
        raise ValueError(
            "num_workers cannot be negative."
        )

    generator = torch.Generator()
    generator.manual_seed(training["seed"])

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
    )


# --------------------------------------------------
# 8. TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    total_loss = 0.0
    predictions = []
    actual_labels = []
    total_records = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_records += batch_size
        total_loss += loss.item() * batch_size

        predicted = outputs.argmax(dim=1)

        predictions.extend(
            predicted.detach().cpu().tolist()
        )

        actual_labels.extend(
            labels.detach().cpu().tolist()
        )

    if total_records == 0:
        raise RuntimeError(
            "Training loader is empty."
        )

    average_loss = total_loss / total_records

    accuracy = accuracy_score(
        actual_labels,
        predictions,
    )

    return {
        "records": total_records,
        "loss": float(average_loss),
        "accuracy": float(accuracy),
    }


# --------------------------------------------------
# 9. EVALUATE MODEL
# --------------------------------------------------

@torch.inference_mode()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0
    predictions = []
    actual_labels = []
    total_records = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_records += batch_size
        total_loss += loss.item() * batch_size

        predicted = outputs.argmax(dim=1)

        predictions.extend(
            predicted.cpu().tolist()
        )

        actual_labels.extend(
            labels.cpu().tolist()
        )

    if total_records == 0:
        raise RuntimeError(
            "Evaluation loader is empty."
        )

    return {
        "records": total_records,
        "loss": float(
            total_loss / total_records
        ),
        "accuracy": float(
            accuracy_score(
                actual_labels,
                predictions,
            )
        ),
        "classification_report": classification_report(
            actual_labels,
            predictions,
            labels=list(range(10)),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual_labels,
            predictions,
            labels=list(range(10)),
        ).tolist(),
    }


# --------------------------------------------------
# 10. SAVE JSON REPORT
# --------------------------------------------------

def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


# --------------------------------------------------
# 11. MAIN TRAINING PIPELINE
# --------------------------------------------------

def run_training():

    settings = load_settings()

    training_config = settings["training"]
    model_config = settings["model"]
    output_config = settings["outputs"]

    set_seed(training_config["seed"])

    device_setting = settings["evaluation"]["device"]

    if device_setting == "auto":

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    else:

        if (
            device_setting == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        device = torch.device(device_setting)

    logger.info(
        "Selected device: %s",
        device,
    )

    start_time = time.perf_counter()

    (
        train_data,
        validation_data,
        test_data,
    ) = prepare_datasets(settings)

    (
        train_loader,
        validation_loader,
        test_loader,
    ) = create_loaders(
        settings,
        train_data,
        validation_data,
        test_data,
    )

    model = MLP(
        input_features=model_config["input_features"],
        hidden_layers=tuple(
            model_config["hidden_layers"]
        ),
        output_classes=model_config["output_classes"],
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    logger.info(
        "Model parameters: %s",
        parameter_count,
    )

    history = []

    training_start = time.perf_counter()

    for epoch in range(
        1,
        training_config["epochs"] + 1,
    ):

        epoch_start = time.perf_counter()

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        validation_metrics = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        epoch_result = {
            "epoch": epoch,
            "training": train_metrics,
            "validation": {
                "records": validation_metrics["records"],
                "loss": validation_metrics["loss"],
                "accuracy": validation_metrics["accuracy"],
            },
            "epoch_seconds": epoch_seconds,
        }

        history.append(epoch_result)

        logger.info(
            "Epoch %s/%s | Train loss %.4f | "
            "Train accuracy %.2f%% | "
            "Validation accuracy %.2f%% | Time %.2fs",
            epoch,
            training_config["epochs"],
            train_metrics["loss"],
            train_metrics["accuracy"] * 100,
            validation_metrics["accuracy"] * 100,
            epoch_seconds,
        )

    training_seconds = (
        time.perf_counter() - training_start
    )

    logger.info(
        "Evaluating final model on official test data..."
    )

    test_start = time.perf_counter()

    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    test_seconds = time.perf_counter() - test_start

    total_seconds = (
        time.perf_counter() - start_time
    )

    records_processed = (
        len(train_data)
        * training_config["epochs"]
    )

    report = {
        "project": settings["project"],
        "dataset": {
            "name": "MNIST",
            "training_records": len(train_data),
            "validation_records": len(validation_data),
            "test_records": len(test_data),
        },
        "model": {
            "architecture": "784-128-64-10",
            "parameters": parameter_count,
            "activation": model_config["activation"],
        },
        "training": {
            "epochs": training_config["epochs"],
            "batch_size": training_config["batch_size"],
            "learning_rate": training_config["learning_rate"],
            "device": str(device),
            "history": history,
            "training_seconds": training_seconds,
            "records_processed": records_processed,
            "records_per_second": (
                records_processed / training_seconds
                if training_seconds > 0 else 0
            ),
        },
        "test_metrics": test_metrics,
        "runtime": {
            "total_seconds": total_seconds,
            "test_seconds": test_seconds,
            "test_records_per_second": (
                len(test_data) / test_seconds
                if test_seconds > 0 else 0
            ),
        },
    }

    model_path = (
        PROJECT_ROOT / output_config["model_path"]
    )

    report_path = (
        PROJECT_ROOT / output_config["report_path"]
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_model_path = model_path.with_suffix(
        model_path.suffix + ".tmp"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "seed": training_config["seed"],
        },
        temporary_model_path,
    )

    temporary_model_path.replace(model_path)

    save_json(
        report,
        report_path,
    )

    logger.info(
        "Model saved: %s",
        model_path,
    )

    logger.info(
        "Report saved: %s",
        report_path,
    )

    logger.info(
        "FINAL TEST ACCURACY: %.2f%%",
        test_metrics["accuracy"] * 100,
    )

    logger.info(
        "TOTAL RUNTIME: %.2f seconds",
        total_seconds,
    )

    return report


# --------------------------------------------------
# 12. PROGRAM ENTRY POINT
# --------------------------------------------------

def main():

    try:
        run_training()

    except Exception:
        logger.exception(
            "Day 20 MLP pipeline failed."
        )
        raise


if __name__ == "__main__":
    main()
