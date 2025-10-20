from typing import Union

import numpy as np
import torch
from rdkit import Chem

from polymer.models.rmat.featurization.api import T_BatchEncoding
from polymer.models.rmat.featurization.generators import get_features_generator


def one_hot_vector(
    value: float, choices: list[Union[float, int]], *, extra_category: bool = False
) -> list[Union[float, int]]:
    encoding = [0] * len(choices)
    if extra_category:
        encoding.append(0)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding


def stack_y(encodings: list[T_BatchEncoding]) -> torch.FloatTensor | None:
    return stack_y_list([e.y for e in encodings])


def stack_generated_features(encodings: list[T_BatchEncoding]) -> torch.FloatTensor | None:
    if encodings[0].generated_features is not None:
        return torch.stack([torch.tensor(mol.generated_features) for mol in encodings]).float()
    return None


def stack_y_list(y_list: list[float]) -> torch.FloatTensor | None:
    if any(y is None for y in y_list):
        return None
    return torch.stack([torch.tensor(y).float() for y in y_list]).unsqueeze(1)


def generate_additional_features(mol: Chem.Mol, features_generators: list[str]) -> list[float]:
    if features_generators is None:
        return None
    generated_features = []
    dummy = Chem.MolFromSmiles("C")
    for generator_name in features_generators:
        generator = get_features_generator(generator_name)
        if mol.GetNumHeavyAtoms() > 0:
            generated_features.extend(generator(mol))
        else:
            generated_features.extend(np.zeros(len(generator(dummy))))
    return generated_features
