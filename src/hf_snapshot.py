import json
import os
import sys
import threading

from huggingface_hub import constants, snapshot_download
from huggingface_hub.utils import are_progress_bars_disabled
from tqdm import tqdm

repo = sys.argv[1]
revision = sys.argv[2]
expected_bytes = int(sys.argv[3])
record_cache(repo, revision, sys.argv[4])
# The CLI removes this process's hf_xet log once it exits, even after a cancel.
print("PI_LOCAL_XET_LOGS=" + os.path.join(os.path.abspath(constants.HF_XET_CACHE), "logs"), flush=True)
show_terminal = (
    os.environ.get("PI_LOCAL_DESKTOP_PROGRESS") != "1"
    and not are_progress_bars_disabled()
    and (sys.stderr.isatty() or os.environ.get("TQDM_POSITION") == "-1")
)

tqdm.set_lock(threading.RLock())
lock = threading.Lock()
active_bytes = {}
state = {"completed": 0, "last_emitted": -1}


def emit(kind, **values):
    event = {"kind": kind, "repo": repo, **values}
    print("PI_LOCAL_PROGRESS=" + json.dumps(event), flush=True)


def emit_bytes():
    # Called under `lock` so concurrent updates can't publish out of order.
    total_done = state["completed"] + sum(active_bytes.values())
    if total_done > state["last_emitted"]:
        state["last_emitted"] = total_done
        emit("bytes", done=total_done, total=expected_bytes or None)


class DownloadProgress(tqdm):
    def __init__(self, *args, **kwargs):
        desc = (kwargs.get("desc") or "").lower()
        self.transfer = desc == "downloading bytes" or desc.endswith(": downloading bytes")
        self.last_report = None
        self.bar_id = id(self)
        self._counted_close = False
        # Collect progress even for a CLI download with no interactive terminal.
        kwargs["disable"] = False
        if not show_terminal:
            kwargs["leave"] = False
        super().__init__(*args, **kwargs)

    def display(self, msg=None, pos=None):
        # Xet reconstruction bytes and classic HTTP file bytes both count toward
        # the snapshot; do not add Xet's separate network-transfer bar as well.
        report = (int(self.n), int(self.total or 0))
        if not self.transfer and report != self.last_report:
            self.last_report = report
            if self.unit == "B":
                with lock:
                    active_bytes[self.bar_id] = max(0, report[0])
                    emit_bytes()
            elif report[1] > 0:
                emit("files", done=report[0], total=report[1])
        if show_terminal:
            return super().display(msg, pos)
        return False

    def close(self):
        if (
            not getattr(self, "_counted_close", True)
            and getattr(self, "unit", None) == "B"
            and not self.transfer
        ):
            self._counted_close = True
            with lock:
                final_n = max(
                    int(getattr(self, "n", 0) or 0),
                    active_bytes.pop(self.bar_id, 0),
                )
                state["completed"] += final_n
                emit_bytes()
        super().close()


emit("start", total=expected_bytes or None)
path = snapshot_download(repo, revision=revision, max_workers=4, tqdm_class=DownloadProgress)
emit("finished")
print("PI_LOCAL_SNAPSHOT=" + path, flush=True)
