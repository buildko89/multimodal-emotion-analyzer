"""TensorFlow の環境変数を、TensorFlow を import する前に整える。

Windows の Python 3.14（TensorFlow 2.22）では、oneDNN の最適化が有効だと
mini-XCEPTION の 1 枚推論が約 10 倍遅くなる（2026-12-15 の計測: 33 ms → 2.2 ms）。
結果は oneDNN の有無で変わらない（同じ入力で確率の差は 1e-6 以下）。
Python 3.12（Linux/macOS、TensorFlow 2.17）の挙動は変えない。
利用者が TF_ENABLE_ONEDNN_OPTS を設定していれば、その値を優先する。
"""

import os
import sys


def configure_tf_env() -> None:
    if sys.version_info >= (3, 14):
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
