import os
import pathlib

import filelock
import gdown

default_cache_dir = "~/.cache/torch/huggingmolecules/"
HUGGINGMOLECULES_CACHE = os.getenv("HUGGINGMOLECULES_CACHE", default_cache_dir)


def get_cache_filepath(pretrained_name: str, archive_dict: dict, extension: str) -> str:  # noqa: ARG001
    file_name = f"{pretrained_name}.{extension}"
    file_path = pathlib.Path(HUGGINGMOLECULES_CACHE) / file_name
    return file_path.expanduser()


def download_file(src: str, target: str) -> None:
    dirname = pathlib.Path(target).parent
    pathlib.Path(dirname).mkdir(exist_ok=True, parents=True)
    lock_path = target + ".lock"
    with filelock.FileLock(lock_path):
        if not pathlib.Path(target).exists():
            gdown.download(src, target)


def from_cache(pretrained_name: str, archive_dict: dict, extension: str) -> str:
    if pretrained_name not in archive_dict:
        return None
    file_path = get_cache_filepath(pretrained_name, archive_dict, extension)
    if not pathlib.Path(file_path).exists():
        src = archive_dict[pretrained_name]
        download_file(src, file_path)
    return file_path
