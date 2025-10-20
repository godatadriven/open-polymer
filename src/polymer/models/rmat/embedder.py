import logging
import subprocess  # noqa: S404
import sys
from abc import ABC, abstractmethod
from io import StringIO

import pandas as pd
import torch
from tqdm.auto import trange

from polymer.models.rmat.featurization.rmat import RMatFeaturizer
from polymer.models.rmat.rmat import RMatModel

logger = logging.getLogger(__name__)


def batch(data, n=128):
    data_len = len(data)
    for ndx in trange(0, data_len, n):
        batch = data[ndx : min(ndx + n, data_len)]
        if type(batch) is not list:
            batch = batch.tolist()
        logger.debug(f"Type: {type(batch)} Batch: {batch}")
        yield batch


def cuda_available() -> bool:
    return torch.cuda.is_available()


def get_least_utilized_gpu() -> int:
    gpu_stats = subprocess.check_output(["nvidia-smi", "--format=csv", "--query-gpu=memory.used,memory.free"]).decode(  # noqa: S607, S603
        sys.stdout.encoding
    )
    gpu_df = pd.read_csv(StringIO(gpu_stats), names=["memory.used", "memory.free"], skiprows=1)
    logger.debug(f"GPU usage:\n{gpu_df}")
    gpu_df["memory.free"] = gpu_df["memory.free"].map(lambda x: x.rstrip(" [MiB]"))
    idx = gpu_df["memory.free"].astype(float).idxmax()
    logger.info("Returning GPU%s with %s free MiB", idx, gpu_df.iloc[idx]["memory.free"])
    return idx


def get_device(device: str | None = None, *, optimize_gpu_distribution: bool = True) -> torch.device:
    if device is None:
        if torch.cuda.is_available():
            device = f"cuda:{get_least_utilized_gpu()}" if optimize_gpu_distribution else "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        logger.warning(f"Using device: {device}")
    return torch.device(device)


class Embedder(ABC):
    @abstractmethod
    def embed(self, data):
        pass

    @property
    def name(self):
        return type(self).__name__

    @property
    def device_used(self):
        msg = "This method should be implemented in subclasses."
        raise NotImplementedError(msg)


class SmilesEmbedder(Embedder):
    @abstractmethod
    def forward(self, smiles):
        pass

    def embed(self, data):
        nulls = data["smiles"].isna().sum()
        if nulls > 0:
            msg = f"Input data contains {nulls} null SMILES strings, which cannot be processed."
            raise ValueError(msg)
        illegal_smiles = data["smiles"].str.contains("*", regex=False).sum()
        if illegal_smiles > 0:
            logger.warning(
                f"Input data contains {illegal_smiles} SMILES strings with illegal characters ('*'). "
                "Replacing wildcards with 'C'."
            )
            data["smiles"] = data["smiles"].str.replace("*", "C", regex=False)

        return self.forward(data["smiles"])


class HuggingMoleculesEmbedder(SmilesEmbedder):
    FEAT_CLS = None
    MODEL_CLS = None
    OUTPUT_DIM = None

    def __init__(self, model_path: str):
        self._model_name = model_path
        self._device = get_device()
        self._featurizer = self.FEAT_CLS.from_pretrained(model_path)
        self._model = self.MODEL_CLS.from_pretrained(model_path).to(self._device)
        self._batch_size = 128

    def process_step(self, single_smile):
        batch = self._featurizer([single_smile]).to(self._device)
        with torch.no_grad():
            return self._model(batch)

    def process_batch(self, smiles):
        batch = self._featurizer(smiles).to(self._device)
        with torch.no_grad():
            return self._model(batch)  # Returns Torch Tensor of shape [n_samples, dims]

    def safe_batch(self, smiles):
        try:
            return self.process_batch(smiles)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Batch failed, processing each smile individually: {e}")
            batch_values = []
            for smile in smiles:
                try:
                    batch_values.append(self.process_step(smile))
                except Exception as e:
                    logger.exception(f"Failed to process smile '{smile}'")
                    err_array = torch.tensor([float("nan")] * self.OUTPUT_DIM, device=self._device).reshape(1, -1)

                    batch_values.append(err_array)
            return torch.cat(batch_values, dim=0)

    def forward(self, smiles):
        return torch.cat([self.safe_batch(b).detach().cpu() for b in batch(smiles, self._batch_size)], dim=0).numpy()

    @property
    def name(self):
        return self._model_name

    # @property
    # def device_used(self):
    #     return "cuda"


class RMatEmbedder(HuggingMoleculesEmbedder):
    FEAT_CLS = RMatFeaturizer
    MODEL_CLS = RMatModel
    OUTPUT_DIM = 3072

    def __init__(self, model_path: str, batch_size: int = 2):
        super().__init__(model_path)
        self.batch_size = batch_size
        self.__strip_model()

    def __strip_model(self):
        self._model.generator.proj = torch.nn.Identity()
