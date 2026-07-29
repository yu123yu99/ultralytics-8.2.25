import pytest
import torch

from yolov8.core.experimental.federated.federated_client import FederatedClient


def _training_components():
    model = torch.nn.Linear(2, 2)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return model, criterion, optimizer


def test_local_epoch_rejects_empty_loader(tmp_path):
    client = FederatedClient(str(tmp_path / "model.pt"))
    model, criterion, optimizer = _training_components()

    with pytest.raises(ValueError, match="at least one batch"):
        client.train_local_epoch([], model, criterion, optimizer)


def test_local_epoch_rejects_empty_target_batch(tmp_path):
    client = FederatedClient(str(tmp_path / "model.pt"))
    model, criterion, optimizer = _training_components()
    loader = [(torch.empty((0, 2)), torch.empty((0,), dtype=torch.long))]

    with pytest.raises(ValueError, match="at least one target"):
        client.train_local_epoch(loader, model, criterion, optimizer)
