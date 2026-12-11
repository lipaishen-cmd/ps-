"""Process lock and checkpoint/log I/O helpers for multi-scenario training."""

from __future__ import annotations

import atexit
import os
from typing import Any, Dict, Optional

try:
    import msvcrt
except ImportError:
    msvcrt = None

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_TRAIN_PROCESS_LOCK = os.path.join(_ROOT_DIR, ".dynamic_multi_scenario_trainer.lock")
_TRAIN_PROCESS_LOCK_HANDLES: Dict[str, Any] = {}
_LOCK_ATEXIT_REGISTERED = False

def _release_all_training_process_locks() -> None:
    for lock_handle in list(_TRAIN_PROCESS_LOCK_HANDLES.values()):
        try:
            lock_handle.seek(0)
            if msvcrt is not None:
                msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                try:
                    import fcntl
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                except (ImportError, OSError):
                    pass
        except OSError:
            pass
        finally:
            try:
                lock_handle.close()
            except OSError:
                pass
    _TRAIN_PROCESS_LOCK_HANDLES.clear()


def _acquire_single_training_process_lock(lock_dir: Optional[str] = None) -> None:
    """Prevent two PyCharm/shell launches from writing the same live artifacts."""
    global _LOCK_ATEXIT_REGISTERED
    target_lock = os.path.abspath(
        os.path.join(lock_dir, ".process.lock") if lock_dir else _TRAIN_PROCESS_LOCK
    )
    if target_lock in _TRAIN_PROCESS_LOCK_HANDLES:
        return
    os.makedirs(os.path.dirname(target_lock), exist_ok=True)
    lock_handle = open(target_lock, "a+b")
    lock_handle.seek(0, os.SEEK_END)
    if lock_handle.tell() == 0:
        lock_handle.write(b"0")
        lock_handle.flush()
    lock_handle.seek(0)
    if msvcrt is not None:
        try:
            msvcrt.locking(lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            lock_handle.close()
            raise RuntimeError(
                f"检测到另一个训练进程正在锁定目录 {os.path.dirname(target_lock)}。"
                "本次启动已停止，以防两个进程同时写入断点与日志。"
            ) from exc
    else:
        try:
            import fcntl
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (ImportError, OSError) as exc:
            lock_handle.close()
            raise RuntimeError(
                f"检测到另一个训练进程正在锁定目录 {os.path.dirname(target_lock)}。"
                "本次启动已停止，以防两个进程同时写入断点与日志。"
            ) from exc

    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(str(os.getpid()).encode("ascii"))
    lock_handle.flush()
    lock_handle.seek(0)
    _TRAIN_PROCESS_LOCK_HANDLES[target_lock] = lock_handle
    if not _LOCK_ATEXIT_REGISTERED:
        atexit.register(_release_all_training_process_locks)
        _LOCK_ATEXIT_REGISTERED = True

