"""Scene names, training schedules and the shared on-disk layout.

Every stage resolves its paths here. The launcher passes absolute roots to
child processes so training and evaluation can run on separate storage.
"""

from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / 'seaga' / 'native'
DEFAULT_OUTPUT = ROOT / 'outputs'
SEATHRU_SCENES = ('Curasao', 'IUI3-RedSea', 'JapaneseGradens-RedSea', 'Panama')
SCENES = (*SEATHRU_SCENES, 'saltpond')
PHASES = ('dev', 'final')
TAG = 'SeaGA'
MODEL = ('model.json', 'response.json', 'cloud.pt', 'field.pt', 'head.pt', 'water.pt')
CLOUD = ('model.json', 'unit.json', 'point_cloud.ply', 'water.pt')
SHARED = Path('shared')
DEV_HEAD = SHARED / 'heads/dev/balanced'
FINAL_HEAD = SHARED / 'heads/final/compact'
RESPONSE = SHARED / 'response'


def steps_for(scene, phase):
    if phase == 'dev':
        return 7_000
    if phase != 'final':
        raise ValueError(f'Unknown phase {phase!r}')
    return 20_000 if scene == 'saltpond' else 30_000


def home(scene):
    key = 'SEAGA_SALT_OUTPUT' if scene == 'saltpond' else 'SEAGA_SEA_OUTPUT'
    return Path(os.environ.get(key, DEFAULT_OUTPUT)).resolve()


@dataclass(frozen=True)
class ScenePaths:
    """A scene may share its output root with the other dataset."""

    root: Path
    scene: str

    @property
    def prepared(self):
        return self.root / 'prepared' / self.scene

    def graph(self, phase):
        return self.root / 'cache/cpcd' / phase / self.scene

    @property
    def depth(self):
        return self.root / 'cache/gcds'

    def stereo(self, phase):
        return self.depth / 'mvs' / phase / self.scene

    def support(self, phase):
        return self.depth / 'support' / phase / (self.scene + '.pt')

    def calibrated(self, phase):
        return self.depth / 'calibrated' / phase / (self.scene + '.pt')

    @property
    def monocular(self):
        return self.depth / 'raw' / self.scene

    def bank(self, phase):
        return self.root / 'cache/wptf/banks' / phase / (self.scene + '.pt')

    def geometry(self, phase):
        return self.root / 'cache/geometry' / phase / self.scene

    def surface(self, phase):
        return self.root / 'cache/wptf/surfaces' / phase / self.scene

    def model(self, phase='final'):
        parent = 'models' if phase == 'final' else 'cache/wptf/auxiliary'
        return self.root / parent / self.scene

    @property
    def diagnostics(self):
        return self.root / SHARED / 'diagnostics' / self.scene

    @property
    def features(self):
        return self.root / SHARED / 'features' / self.scene

    @property
    def metrics(self):
        return self.root / 'metrics' / self.scene

    @property
    def timing(self):
        return self.root / 'timing' / self.scene

    @property
    def verification(self):
        return self.root / 'verification' / self.scene


def paths_for(scene):
    return ScenePaths(home(scene), scene)
