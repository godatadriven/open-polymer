import json
import pathlib

from polymer.models.rmat.downloading_utils import from_cache


class PretrainedConfigMixin:
    def __init__(self, **kwargs):
        pass

    @classmethod
    def _get_archive_dict(cls) -> dict:
        raise NotImplementedError

    @classmethod
    def _load_dict_from_pretrained(cls, pretrained_name: str):
        archive_dict = cls._get_archive_dict()
        file_path = from_cache(pretrained_name, archive_dict, "json")
        if not file_path:
            file_path = pathlib.Path(pretrained_name).expanduser()
            if not pathlib.Path(file_path).exists():
                raise FileNotFoundError(file_path)

        with pathlib.Path(file_path).open(encoding="utf-8") as fp:
            param_dict: dict = json.load(fp)

        return param_dict

    @classmethod
    def from_pretrained(cls, pretrained_name: str, **kwargs):
        param_dict = cls._load_dict_from_pretrained(pretrained_name)

        for k, v in kwargs.items():
            param_dict[k] = v

        return cls(**param_dict)

    def to_dict(self):
        return self.__dict__

    def save(self, file_path: str):
        with pathlib.Path(file_path).open("w", encoding="utf-8") as fp:
            json.dump(self.to_dict(), fp, indent=2)
