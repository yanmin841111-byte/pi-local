use crate::config;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const LOCK: &str = "download.lock";
const STATUS: &str = "download.json";

#[derive(Deserialize)]
pub struct Event {
    kind: Kind,
    repo: String,
    done: Option<u64>,
    total: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Start,
    Files,
    Bytes,
    Finished,
}

#[derive(Serialize, Deserialize)]
struct FileCounts {
    done: u64,
    total: u64,
}

#[derive(Serialize, Deserialize)]
pub struct DownloadStatus {
    repo: String,
    files: Option<FileCounts>,
    bytes: u64,
    total_bytes: Option<u64>,
    started: bool,
    finished: bool,
    #[serde(default)]
    allows_server_actions: bool,
    control_socket: Option<PathBuf>,
    #[serde(default)]
    paused: bool,
    #[serde(default)]
    cancelling: bool,
}

impl DownloadStatus {
    pub fn control_socket(&self) -> Option<&Path> {
        self.control_socket.as_deref()
    }
}

/// A separate advisory lock lets status readers distinguish a live transfer
/// from a stale snapshot after termination without touching the CLI's operation lock.
pub struct DownloadTracker {
    _lease: File,
    path: PathBuf,
    status: DownloadStatus,
}

impl DownloadTracker {
    pub fn start(repo: &str) -> Option<Self> {
        // Progress is best effort: losing the status file must not abort a pull.
        Self::start_at(&config::state_dir(), repo).ok()
    }

    fn start_at(root: &Path, repo: &str) -> io::Result<Self> {
        let lease = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join(LOCK))?;
        lease.lock()?;
        let tracker = Self {
            _lease: lease,
            path: root.join(STATUS),
            status: DownloadStatus {
                repo: repo.to_owned(),
                files: None,
                bytes: 0,
                total_bytes: None,
                started: false,
                finished: false,
                allows_server_actions: false,
                control_socket: None,
                paused: false,
                cancelling: false,
            },
        };
        tracker.publish()?;
        Ok(tracker)
    }

    pub fn allow_server_actions(&mut self) {
        self.status.allows_server_actions = true;
        let _ = self.publish();
    }

    pub fn set_control_socket(&mut self, path: &Path) {
        self.status.control_socket = Some(path.to_owned());
        let _ = self.publish();
    }

    pub fn accepts_controls(&self) -> bool {
        self.status.control_socket.is_some() && !self.status.finished && !self.status.cancelling
    }

    pub fn set_transfer_state(&mut self, paused: bool, cancelling: bool) {
        self.status.paused = paused;
        self.status.cancelling = cancelling;
        let _ = self.publish();
    }

    pub fn report(&mut self, event: Event) {
        if event.repo != self.status.repo {
            return;
        }
        let status = &mut self.status;
        match event.kind {
            Kind::Start => {
                status.started = true;
                status.total_bytes = event.total.filter(|total| *total > 0);
            }
            Kind::Files => {
                if let (Some(done), Some(total)) = (event.done, event.total.filter(|n| *n > 0)) {
                    status.files = Some(FileCounts {
                        done: done.min(total),
                        total,
                    });
                }
            }
            Kind::Bytes => {
                status.bytes = status.bytes.max(event.done.unwrap_or(0));
                if let Some(total) = event.total.filter(|total| *total > 0) {
                    status.total_bytes = Some(total);
                }
            }
            Kind::Finished => {
                status.finished = true;
                status.allows_server_actions = false;
                status.control_socket = None;
                status.paused = false;
                if let Some(files) = &mut status.files {
                    files.done = files.total;
                }
                if let Some(total) = status.total_bytes {
                    status.bytes = status.bytes.max(total);
                }
            }
        }
        let _ = self.publish();
    }

    fn publish(&self) -> io::Result<()> {
        let root = self.path.parent().expect("status file has a parent");
        let mut file = tempfile::NamedTempFile::new_in(root)?;
        serde_json::to_writer(&mut file, &self.status)?;
        file.flush()?;
        file.persist(&self.path)?;
        Ok(())
    }
}

impl Drop for DownloadTracker {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn active_download() -> Option<DownloadStatus> {
    active_at(&config::state_dir())
}

fn active_at(root: &Path) -> Option<DownloadStatus> {
    let lease = File::open(root.join(LOCK)).ok()?;
    if !matches!(lease.try_lock_shared(), Err(TryLockError::WouldBlock)) {
        return None;
    }
    serde_json::from_slice(&fs::read(root.join(STATUS)).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_only_live_downloads() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut tracker = DownloadTracker::start_at(dir.path(), "org/model")?;
        let initial = active_at(dir.path()).unwrap();
        assert!(!initial.started);
        assert!(!initial.allows_server_actions);
        tracker.allow_server_actions();
        for event in [
            r#"{"kind":"start","repo":"org/model","total":100}"#,
            r#"{"kind":"files","repo":"org/model","done":1,"total":4}"#,
            r#"{"kind":"bytes","repo":"org/model","done":25,"total":100}"#,
            r#"{"kind":"bytes","repo":"org/model","done":20,"total":100}"#,
            r#"{"kind":"bytes","repo":"other/model","done":90}"#,
        ] {
            tracker.report(serde_json::from_str(event)?);
        }
        let progress = active_at(dir.path()).unwrap();
        assert!(progress.started);
        assert!(progress.allows_server_actions);
        assert_eq!(progress.bytes, 25);
        assert_eq!(progress.total_bytes, Some(100));
        assert_eq!(progress.files.unwrap().done, 1);
        tracker.report(serde_json::from_str(
            r#"{"kind":"finished","repo":"org/model"}"#,
        )?);
        let progress = active_at(dir.path()).unwrap();
        assert!(progress.finished);
        assert!(!progress.allows_server_actions);
        assert_eq!(progress.bytes, 100);
        assert_eq!(progress.files.unwrap().done, 4);

        let stale = fs::read(dir.path().join(STATUS))?;
        drop(tracker);
        assert!(!dir.path().join(STATUS).exists());
        fs::write(dir.path().join(STATUS), stale)?;
        assert!(active_at(dir.path()).is_none());
        Ok(())
    }
}
