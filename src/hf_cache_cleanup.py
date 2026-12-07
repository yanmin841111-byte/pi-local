# Shared by the snapshot worker and the cache cleanup subprocesses.
import json
import os
import re
import shutil
from pathlib import Path

BLOB_KEY = re.compile(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}")


def repo_dir_name(repo):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", repo) or ".." in repo or "--" in repo:
        raise ValueError("Invalid cache repository")
    return "models--" + repo.replace("/", "--")


def cache_paths(repo, revision):
    from huggingface_hub.constants import HF_HUB_CACHE

    if not re.fullmatch(r"[a-fA-F0-9]{7,64}", revision):
        raise ValueError("Invalid cache revision")
    root = Path(os.path.abspath(HF_HUB_CACHE))
    key = repo_dir_name(repo)
    return root / key, root / ".locks" / key


def record_cache(repo, revision, manifest):
    root, locks = cache_paths(repo, revision)
    blobs = root / "blobs"
    seen = {}
    if blobs.is_dir() and not blobs.is_symlink():
        for file in blobs.iterdir():
            meta = file.lstat()
            seen[file.name] = (meta.st_size, meta.st_mtime_ns)
    entries = []
    if root.is_dir() and not root.is_symlink():
        entries = [str(item.relative_to(root)) for item in root.rglob("*") if item.relative_to(root).parts[0] != "blobs"]
    old_locks = [file.name for file in locks.iterdir()] if locks.is_dir() and not locks.is_symlink() else []
    with open(manifest, "w", encoding="utf-8") as receipt:
        json.dump(
            {"repo_preexisted": root.exists(), "entries": entries, "blobs": seen, "locks": old_locks},
            receipt,
        )


def shared_blob_target(cache, blob):
    """Return the cache-wide blob a repo blob symlink points to (huggingface_hub >= 2.x)."""
    try:
        from huggingface_hub.utils import _shared_blobs
    except ImportError:
        return None
    try:
        return _shared_blobs.shared_blob_target(blob, cache)
    except OSError:
        return None


def unlink_unless_locked(path, lock_file):
    """Delete `path` unless a Hugging Face downloader currently holds `lock_file`."""
    from filelock import FileLock, Timeout

    if not lock_file.parent.is_dir():
        path.unlink(missing_ok=True)
        return True
    if lock_file.is_symlink():
        return False
    try:
        with FileLock(str(lock_file), timeout=0):
            path.unlink(missing_ok=True)
    except Timeout:
        return False
    return True


def sweep_shared_blobs(cache, targets):
    """Collect shared blobs whose reference manifest no longer lists any repo.

    huggingface_hub validates every manifest reference against the filesystem, so a
    blob still used by another model is kept.
    """
    if not targets:
        return
    from huggingface_hub.utils import _shared_blobs

    for store in targets:
        _shared_blobs.sweep_shared_blob(store, cache_dir=cache)
        manifest = store.with_name(store.name + ".refs")
        if store.exists() or store.is_symlink() or manifest.exists():
            continue
        lock = store.with_name(store.name + ".lock")
        # A concurrent download of the same content holds this lock; keep it then.
        if lock.is_file() and not lock.is_symlink() and not unlink_unless_locked(lock, lock):
            continue
        try:
            store.parent.rmdir()
        except OSError:
            pass  # Prefix directory still holds other blobs.


def purge_repo(cache_dir, repo):
    """Delete a repo cache, its lock files and the shared blobs only it referenced."""
    cache = Path(os.path.abspath(cache_dir))
    key = repo_dir_name(repo)
    root, locks = cache / key, cache / ".locks" / key
    if root.is_symlink() or locks.is_symlink() or (root / "blobs").is_symlink():
        raise ValueError("Refusing to clean a symlinked cache directory")
    targets = set()
    if (root / "blobs").is_dir():
        for blob in (root / "blobs").iterdir():
            if blob.is_symlink() and (target := shared_blob_target(cache, blob)):
                targets.add(target)
    if root.is_dir():
        shutil.rmtree(root)
    if locks.is_dir():
        shutil.rmtree(locks)
    try:
        locks.parent.rmdir()
    except OSError:
        pass  # Other repos still have lock directories.
    try:
        from huggingface_hub.utils import _shared_blobs

        # Also collect blobs orphaned by earlier deletions that ignored the shared store.
        targets.update(_shared_blobs.unreferenced_shared_blobs(cache))
    except ImportError:
        pass
    sweep_shared_blobs(cache, targets)


def clean_cache(repo, revision, manifest):
    root, locks = cache_paths(repo, revision)
    cache = root.parent
    blobs = root / "blobs"
    if any(path.is_symlink() for path in (root, blobs, locks)):
        return
    with open(manifest, encoding="utf-8") as receipt:
        before = json.load(receipt)

    if not before["repo_preexisted"]:
        # Everything in this repo cache came from the cancelled download.
        purge_repo(cache, repo)
        return

    # Remove snapshot, refs, trees and .no_exist entries this download created.
    entries = set(before["entries"])
    for item in sorted(root.rglob("*"), key=lambda path: len(path.parts), reverse=True):
        relative = item.relative_to(root)
        if relative.parts[0] == "blobs" or str(relative) in entries:
            continue
        if item.is_symlink() or item.is_file():
            item.unlink(missing_ok=True)
        elif item.is_dir():
            try:
                item.rmdir()
            except OSError:
                pass

    # Repo blobs may themselves be symlinks into the shared store, so resolve one level only.
    referenced = set()
    for file in root.rglob("*"):
        if file.is_symlink() and file.relative_to(root).parts[0] == "snapshots":
            target = Path(os.path.normpath(file.parent / os.readlink(file)))
            if target.parent == blobs:
                referenced.add(target.name)

    shared = set()
    if blobs.is_dir():
        for file in blobs.iterdir():
            name = file.name
            partial = name.endswith(".incomplete")
            key = name.split(".", 1)[0] if partial else name
            if not BLOB_KEY.fullmatch(key) or name in referenced:
                continue
            if not (file.is_symlink() or file.is_file()):
                continue
            old = before["blobs"].get(name)
            if old is not None:
                meta = file.lstat()
                if not partial or old == [meta.st_size, meta.st_mtime_ns]:
                    continue
            target = shared_blob_target(cache, file) if file.is_symlink() else None
            if unlink_unless_locked(file, locks / (key + ".lock")) and target:
                shared.add(target)

    if locks.is_dir():
        old_locks = set(before["locks"])
        for lock in locks.iterdir():
            if lock.name not in old_locks and lock.is_file() and not lock.is_symlink():
                unlink_unless_locked(lock, lock)
    sweep_shared_blobs(cache, shared)
    for directory in (locks, locks.parent, root / "snapshots", blobs, root):
        try:
            directory.rmdir()
        except OSError:
            pass  # Missing or still contains data that must be preserved.
