"""models パッケージ"""
# mediapipe>=1.x は import 時に TensorFlow を読み込むため、最初に環境を整える。
from .tf_env import configure_tf_env

configure_tf_env()

from .detector import EmotionDetector

__all__ = ["EmotionDetector"]
