"""启动项目 TensorBoard 监控服务，自动绑定项目结果目录（支持 UTF-8 中文路径）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / "result"


def main() -> int:
    if not LOGDIR.is_dir():
        print(f"[错误] 未找到结果目录: {LOGDIR}")
        return 1

    print(f"[TensorBoard] 监控目录: {LOGDIR}")
    print("[TensorBoard] 浏览器打开: http://localhost:6006 (自动刷新周期: 5秒)")

    from tensorboard import default
    from tensorboard.program import TensorBoard

    tb = TensorBoard(default.get_plugins())
    tb.configure(argv=[
        "tensorboard",
        "--logdir", str(LOGDIR),
        "--port", "6006",
        "--reload_interval", "5",
        "--bind_all",
    ])
    return int(tb.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
