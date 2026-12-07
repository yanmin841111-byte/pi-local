import json
import os
import sys
import threading

from huggingface_hub import snapshot_download

repo = sys.argv[1]
revision = sys.argv[2]
expected_bytes = int(sys.argv[3]) if len(sys.argv) > 3 else 0
kwargs = {}

if os.environ.get("PI_LOCAL_DESKTOP_PROGRESS") == "1":
    from tqdm import tqdm

    lock = threading.Lock()
    active_bytes = {}
    state = {"completed": 0, "last_emitted": -1}

    def emit(kind, **values):
        event = {"kind": kind, "repo": repo, **values}
        print("PI_LOCAL_PROGRESS=" + json.dumps(event), file=sys.stderr, flush=True)

    class DesktopProgress(tqdm):
        def __init__(self, *args, **kwargs):
            self.transfer = kwargs.get("desc") == "Downloading bytes"
            self.last_report = None
            self.bar_id = id(self)
            self._counted_close = False
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)

        def display(self, msg=None, pos=None):
            # Newer Hub versions emit reconstruction bytes; classic HTTP downloads
            # spawn one byte bar per file. Sum across active/completed byte bars.
            report = (int(self.n), int(self.total or 0))
            if not self.transfer and report != self.last_report:
                self.last_report = report
                if self.unit == "B":
                    with lock:
                        active_bytes[self.bar_id] = max(0, report[0])
                        total_done = state["completed"] + sum(active_bytes.values())
                        should_emit = total_done > state["last_emitted"]
                        if should_emit:
                            state["last_emitted"] = total_done
                    if should_emit:
                        emit("bytes", done=total_done, total=expected_bytes or None)
                elif report[1] > 0:
                    emit("files", done=report[0], total=report[1])
            return False

        def close(self):
            if (
                not getattr(self, "_counted_close", True)
                and getattr(self, "unit", None) == "B"
                and not getattr(self, "transfer", False)
            ):
                self._counted_close = True
                with lock:
                    final_n = max(
                        int(getattr(self, "n", 0) or 0),
                        active_bytes.pop(self.bar_id, 0),
                    )
                    state["completed"] += final_n
                    total_done = state["completed"] + sum(active_bytes.values())
                    should_emit = total_done > state["last_emitted"]
                    if should_emit:
                        state["last_emitted"] = total_done
                if should_emit:
                    emit("bytes", done=total_done, total=expected_bytes or None)
            super().close()

    emit("start", total=expected_bytes or None)
    kwargs["tqdm_class"] = DesktopProgress

path = snapshot_download(repo, revision=revision, max_workers=4, **kwargs)
if kwargs:
    emit("finished")
print("PI_LOCAL_SNAPSHOT=" + path, flush=True)
