
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.food_delivery.mlp import (
    MLP,
    load_settings,
    train_one_epoch,
    evaluate,
)


# 1. Model architecture
def test_model_architecture():
    model = MLP(784, (128, 64), 10)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert parameter_count == 109386


# 2. Model output shape
def test_model_output_shape():
    model = MLP(784, (128, 64), 10)

    output = model(torch.randn(16, 1, 28, 28))

    assert output.shape == (16, 10)


# 3. Flattened input shape
def test_flattened_input_shape():
    model = MLP(784, (128, 64), 10)

    output = model(torch.randn(8, 784))

    assert output.shape == (8, 10)


# 4. Invalid input features
def test_invalid_input_features():
    with pytest.raises(ValueError):
        MLP(100, (128, 64), 10)


# 5. Invalid output classes
def test_invalid_output_classes():
    with pytest.raises(ValueError):
        MLP(784, (128, 64), 1)


# 6. Invalid hidden layer count
def test_invalid_hidden_layer_count():
    with pytest.raises(ValueError):
        MLP(784, (128,), 10)


# 7. Invalid hidden layer size
def test_invalid_hidden_layer_size():
    with pytest.raises(ValueError):
        MLP(784, (128, 0), 10)


# 8. Model parameters require gradients
def test_model_parameters_require_grad():
    model = MLP(784, (128, 64), 10)

    assert all(
        parameter.requires_grad
        for parameter in model.parameters()
    )


# 9. Train one epoch
def test_training_one_epoch():
    model = MLP(784, (128, 64), 10)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    criterion = torch.nn.CrossEntropyLoss()

    images = torch.randn(32, 1, 28, 28)
    labels = torch.randint(0, 10, (32,))

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=8,
    )

    metrics = train_one_epoch(
        model,
        loader,
        criterion,
        optimizer,
        torch.device("cpu"),
    )

    assert isinstance(metrics, dict)
    assert metrics["loss"] >= 0
    assert 0 <= metrics["accuracy"] <= 1
    assert metrics["records"] == 32


# 10. Evaluate model
def test_evaluation_metrics():
    model = MLP(784, (128, 64), 10)

    criterion = torch.nn.CrossEntropyLoss()

    images = torch.randn(20, 1, 28, 28)
    labels = torch.randint(0, 10, (20,))

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=5,
    )

    metrics = evaluate(
        model,
        loader,
        criterion,
        torch.device("cpu"),
    )

    assert "accuracy" in metrics
    assert "loss" in metrics
    assert "records" in metrics
    assert "confusion_matrix" in metrics

    assert metrics["records"] == 20
    assert len(metrics["confusion_matrix"]) == 10


# 11. Empty training loader
def test_empty_training_loader():
    model = MLP(784, (128, 64), 10)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    criterion = torch.nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(
            torch.empty(0, 1, 28, 28),
            torch.empty(0, dtype=torch.long),
        )
    )

    with pytest.raises(RuntimeError):
        train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            torch.device("cpu"),
        )


# 12. Empty evaluation loader
def test_empty_evaluation_loader():
    model = MLP(784, (128, 64), 10)

    criterion = torch.nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(
            torch.empty(0, 1, 28, 28),
            torch.empty(0, dtype=torch.long),
        )
    )

    with pytest.raises(RuntimeError):
        evaluate(
            model,
            loader,
            criterion,
            torch.device("cpu"),
        )


# 13. Settings validation
def test_settings_values():
    settings = load_settings()

    assert settings["dataset"]["training_records"] == 40000
    assert settings["dataset"]["validation_records"] == 8000
    assert settings["dataset"]["test_records"] == 10000

    assert settings["model"]["input_features"] == 784
    assert settings["model"]["output_classes"] == 10

    assert settings["training"]["epochs"] == 5
