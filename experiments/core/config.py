from dataclasses import dataclass

from core import ROOT


@dataclass
class Settings:
    cache_model_path: str = str(ROOT / 'cache/model')
    cache_data_path: str = str(ROOT / 'cache/dataset')
