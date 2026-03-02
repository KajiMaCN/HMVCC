import os
import time

from utils.common import ensure_dir


class Logger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        ensure_dir(os.path.dirname(log_path))
        self.f = open(log_path, "w", encoding="utf-8")

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass

    def _write(self, s: str) -> None:
        self.f.write(s + "\n")
        self.f.flush()

    def info(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._write(line)
