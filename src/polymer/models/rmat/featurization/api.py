from typing import Generic, TypeVar

import torch
from torch.utils.data import DataLoader

from polymer.models.rmat.configuration_api import PretrainedConfigMixin


class BatchEncodingProtocol:
    @property
    def y(self):
        raise NotImplementedError

    def __len__(self):
        """Return the number of items in the batch encoding."""
        raise NotImplementedError


T_MoleculeEncoding = TypeVar("T_MoleculeEncoding")
T_BatchEncoding = TypeVar("T_BatchEncoding", bound=BatchEncodingProtocol)
T_Config = TypeVar("T_Config", bound=PretrainedConfigMixin)


class PretrainedFeaturizerMixin(Generic[T_MoleculeEncoding, T_BatchEncoding, T_Config]):
    def __init__(self, config: T_Config):
        self.config = config

    def __call__(self, smiles_list: list[str], y_list: list[float] | None = None) -> T_BatchEncoding:
        encodings = self.encode_smiles_list(smiles_list, y_list)
        return self._collate_encodings(encodings)

    def encode_smiles_list(self, smiles_list: list[str], y_list: list[float] | None = None) -> list[T_MoleculeEncoding]:
        encodings = []
        if y_list is not None:
            assert len(smiles_list) == len(y_list)
        y_list = y_list if y_list is not None else (None for _ in smiles_list)
        for smiles, y in zip(smiles_list, y_list, strict=False):
            encodings.append(self._encode_smiles(smiles, y))
        return encodings

    def get_data_loader(
        self, dataset: list[T_MoleculeEncoding], *, batch_size: int, shuffle: bool = False, num_workers: int = 0
    ) -> DataLoader:
        return DataLoader(
            dataset, batch_size, collate_fn=self._collate_encodings, num_workers=num_workers, shuffle=shuffle
        )

    def _encode_smiles(self, smiles: str, y: float | None) -> T_MoleculeEncoding:
        raise NotImplementedError

    def _collate_encodings(self, encodings: list[T_MoleculeEncoding]) -> T_BatchEncoding:
        raise NotImplementedError

    @classmethod
    def _get_config_cls(cls) -> type[T_Config]:
        raise NotImplementedError

    @classmethod
    def from_pretrained(
        cls, pretrained_name: str
    ) -> "PretrainedFeaturizerMixin(Generic[T_MoleculeEncoding, T_BatchEncoding, T_Config])":
        config_cls = cls._get_config_cls()
        config = config_cls.from_pretrained(pretrained_name)
        return cls(config)


class RecursiveToDeviceMixin:
    def _apply_to(self, value, device):
        if value is None:
            return value
        if isinstance(value, RecursiveToDeviceMixin) or torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, (tuple | list)):
            return [self._apply_to(item, device) for item in value]
        if isinstance(value, dict):
            return {k: self._apply_to(v, device) for k, v in value.items()}
        return value

    def to(self, device):
        for key, value in self.__dict__.items():
            self.__dict__[key] = self._apply_to(value, device)
        return self
