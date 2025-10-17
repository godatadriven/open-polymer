import logging
import pathlib
from typing import Any, Generic

import torch
from torch import nn

from polymer.models.rmat.config import from_cache
from polymer.models.rmat.featurization.api import PretrainedFeaturizerMixin, T_BatchEncoding, T_Config

logger = logging.getLogger(__name__)  # TODO(jetze): set up logging configuration


class PretrainedModelBase(nn.Module, Generic[T_BatchEncoding, T_Config]):
    def __init__(self, config: T_Config):
        super().__init__()
        self.config = config

    def forward(self, batch: T_BatchEncoding):
        raise NotImplementedError

    @classmethod
    def _get_archive_dict(cls) -> dict:
        raise NotImplementedError

    @classmethod
    def get_config_cls(cls) -> type[T_Config]:
        raise NotImplementedError

    @classmethod
    def get_featurizer_cls(cls) -> type[PretrainedFeaturizerMixin[Any, T_BatchEncoding, T_Config]]:
        raise NotImplementedError

    @classmethod
    def from_pretrained(
        cls, pretrained_name: str, *, excluded: list[str] | None = None, config: T_Config = None
    ) -> "PretrainedModelBase[T_BatchEncoding, T_Config]":
        archive_dict = cls._get_archive_dict()
        file_path = from_cache(pretrained_name, archive_dict, "pt")
        if not file_path:
            file_path = pathlib.Path(pretrained_name).expanduser()
            if not pathlib.Path(file_path).exists():
                raise FileNotFoundError(file_path)
            if not config:
                msg = "Set 'config' attribute when using local path to weights."
                raise AttributeError(msg)
        if not config:
            config_cls = cls.get_config_cls()
            config = config_cls.from_pretrained(pretrained_name)
        model = cls(config)
        model.load_weights(file_path, excluded=excluded)
        return model

    def init_weights(self, init_type: str):
        for p in self.parameters():
            if p.dim() > 1:
                if init_type == "uniform":
                    nn.init.xavier_uniform_(p)
                elif init_type == "normal":
                    nn.init.xavier_normal_(p)
                else:
                    raise NotImplementedError

    def _remove_excluded(self, dictionary: dict, *, excluded: list[str] | None = None):  # noqa: PLR6301
        excluded = excluded or []
        return {k: v for k, v in dictionary.items() if all(k.split(".")[0] != p for p in excluded)}

    def load_weights(self, file_path: str, *, excluded: list[str] | None = None):
        state_dict = torch.load(file_path, map_location="cpu")
        state_dict = self._remove_excluded(state_dict, excluded=excluded)
        result = self.load_state_dict(state_dict, strict=False)
        if len(result.missing_keys) > 0:
            logger.info(f"Missing keys when loading: {result.missing_keys}")
        if len(result.unexpected_keys) > 0:
            logger.warning(f"Unexpected keys when loading: {result.unexpected_keys}")

    def save_weights(self, file_path: str, *, excluded: list[str] | None = None):
        state_dict = self.state_dict()
        state_dict = self._remove_excluded(state_dict, excluded=excluded)
        torch.save(state_dict, file_path)
