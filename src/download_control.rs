use crate::download_progress::{self, DownloadTracker};
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use std::io::{self, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Action {
    Pause,
    Resume,
    Cancel,
}

impl Action {
    fn byte(self) -> u8 {
        match self {
            Self::Pause => b'p',
            Self::Resume => b'r',
            Self::Cancel => b'c',
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            b'p' => Some(Self::Pause),
            b'r' => Some(Self::Resume),
            b'c' => Some(Self::Cancel),
            _ => None,
        }
    }
}

pub fn send(action: Action, socket: &Path) -> Result<()> {
    let status = download_progress::active_download().context("No active download")?;
    ensure!(
        status.control_socket() == Some(socket),
        "This download no longer accepts controls"
    );
    let mut stream = UnixStream::connect(socket).context("Could not reach the download")?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    stream.write_all(&[action.byte()])?;
    let mut reply = [0];
    stream.read_exact(&mut reply)?;
    ensure!(reply == [1], "The download did not accept the request");
    Ok(())
}

pub struct ControlSocket {
    listener: UnixListener,
    pub path: PathBuf,
    _directory: tempfile::TempDir,
}

impl ControlSocket {
    pub fn bind() -> io::Result<Self> {
        // A private directory and short path fit the Unix socket path limit on macOS.
        let directory = tempfile::Builder::new()
            .prefix("pi-local-")
            .tempdir_in("/tmp")?;
        let path = directory.path().join("download.sock");
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            path,
            _directory: directory,
        })
    }

    pub fn take_request(&self) -> Option<(UnixStream, Action)> {
        let (mut connection, _) = self.listener.accept().ok()?;
        // macOS/BSD accepted sockets inherit O_NONBLOCK, which would bypass the timeouts.
        connection.set_nonblocking(false).ok()?;
        let timeout = Some(Duration::from_millis(150));
        connection.set_read_timeout(timeout).ok()?;
        connection.set_write_timeout(timeout).ok()?;
        let mut command = [0];
        connection.read_exact(&mut command).ok()?;
        Some((connection, Action::from_byte(command[0])?))
    }
}

pub struct WorkerControl {
    socket: Option<ControlSocket>,
    paused: bool,
    cancelling_at: Option<Instant>,
    _signals: SignalGuard,
}

impl WorkerControl {
    pub fn new(mut tracker: Option<&mut DownloadTracker>) -> io::Result<Self> {
        let signals = SignalGuard::new()?;
        let socket = tracker.as_ref().and_then(|_| ControlSocket::bind().ok());
        if let (Some(socket), Some(tracker)) = (&socket, tracker.as_mut()) {
            tracker.set_control_socket(&socket.path);
        }
        Ok(Self {
            socket,
            paused: false,
            cancelling_at: None,
            _signals: signals,
        })
    }

    pub fn cancelled(&self) -> bool {
        self.cancelling_at.is_some()
    }

    // Caller has verified the child has not been reaped. Its PID cannot be reused
    // during this call, and no signals ever target a PID read from disk.
    pub fn tick(&mut self, child: &mut Child, mut tracker: Option<&mut DownloadTracker>) {
        if interrupted() {
            let _ = self.apply(Action::Cancel, child, tracker.as_deref_mut());
        }
        if let Some(since) = self.cancelling_at
            && since.elapsed() > Duration::from_secs(3)
        {
            let _ = child.kill();
        }
        let Some((mut conn, action)) = self.socket.as_ref().and_then(ControlSocket::take_request)
        else {
            return;
        };
        let accepted = tracker
            .as_ref()
            .is_some_and(|tracker| tracker.accepts_controls())
            && self.apply(action, child, tracker).is_ok();
        let _ = conn.write_all(&[u8::from(accepted)]);
    }

    /// Call after the child has been reaped. A signal that also reached the child
    /// (e.g. a process-group SIGTERM or terminal Ctrl+C) can make it exit before the
    /// next `tick`; still treat that as a cancel so partial files are cleaned up.
    pub fn finish(&mut self, tracker: Option<&mut DownloadTracker>) {
        if interrupted() && !self.cancelled() {
            self.paused = false;
            self.cancelling_at = Some(Instant::now());
            if let Some(tracker) = tracker {
                tracker.set_transfer_state(false, true);
            }
        }
    }

    fn apply(
        &mut self,
        action: Action,
        child: &Child,
        tracker: Option<&mut DownloadTracker>,
    ) -> io::Result<()> {
        if self.cancelled() {
            return Err(io::Error::other("download is being cancelled"));
        }
        match action {
            Action::Pause => {
                signal(child, libc::SIGSTOP)?;
                self.paused = true;
            }
            Action::Resume => {
                signal(child, libc::SIGCONT)?;
                self.paused = false;
            }
            Action::Cancel => {
                signal(child, libc::SIGTERM)?;
                // TERM is pending while a process is stopped. Resume it so it can exit.
                if self.paused {
                    let _ = signal(child, libc::SIGCONT);
                }
                self.paused = false;
                self.cancelling_at = Some(Instant::now());
            }
        }
        if let Some(tracker) = tracker {
            tracker.set_transfer_state(self.paused, self.cancelled());
        }
        Ok(())
    }
}

fn signal(child: &Child, signum: libc::c_int) -> io::Result<()> {
    // SAFETY: the caller only passes the unreaped child of this CLI process.
    if unsafe { libc::kill(child.id() as libc::pid_t, signum) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

static SIGNALLED: AtomicBool = AtomicBool::new(false);

extern "C" fn mark_signal(_: libc::c_int) {
    SIGNALLED.store(true, Ordering::Relaxed);
}

/// Turn terminal interrupts and app termination into a supervised cancel, even
/// while the downloader is stopped. Restore previous handling before returning.
pub struct SignalGuard(Vec<(libc::c_int, libc::sighandler_t)>);

pub fn interrupted() -> bool {
    SIGNALLED.swap(false, Ordering::Relaxed)
}

impl SignalGuard {
    pub fn new() -> io::Result<Self> {
        SIGNALLED.store(false, Ordering::Relaxed);
        let mut guard = Self(Vec::new());
        for signum in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            // SAFETY: the handler only modifies a lock-free atomic; no allocation or I/O.
            let previous =
                unsafe { libc::signal(signum, mark_signal as *const () as libc::sighandler_t) };
            if previous == libc::SIG_ERR {
                return Err(io::Error::last_os_error());
            }
            guard.0.push((signum, previous));
        }
        Ok(guard)
    }
}

impl Drop for SignalGuard {
    fn drop(&mut self) {
        for (signum, previous) in self.0.drain(..) {
            // SAFETY: `previous` is the valid disposition returned by `signal`.
            unsafe {
                libc::signal(signum, previous);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;
    use std::process::Command;
    use std::sync::Mutex;

    // Both tests install process-wide signal handlers and reset SIGNALLED.
    static SIGNAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn a_paused_worker_can_resume_or_be_cancelled() -> Result<()> {
        let _lock = SIGNAL_TEST_LOCK.lock().unwrap();
        let mut controls = WorkerControl::new(None)?;
        let mut child = Command::new("/bin/sleep").arg("5").spawn()?;
        let result = (|| -> Result<()> {
            controls.apply(Action::Pause, &child, None)?;
            ensure!(controls.paused && child.try_wait()?.is_none());
            controls.apply(Action::Resume, &child, None)?;
            ensure!(!controls.paused && child.try_wait()?.is_none());
            controls.apply(Action::Pause, &child, None)?;
            controls.apply(Action::Cancel, &child, None)?;
            ensure!(controls.cancelled() && !controls.paused);
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                if let Some(status) = child.try_wait()? {
                    ensure!(status.signal() == Some(libc::SIGTERM));
                    break;
                }
                ensure!(Instant::now() < deadline, "paused worker did not exit");
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        result
    }

    #[test]
    fn a_signal_that_outlives_the_worker_still_counts_as_cancel() -> Result<()> {
        let _lock = SIGNAL_TEST_LOCK.lock().unwrap();
        let mut controls = WorkerControl::new(None)?;
        SIGNALLED.store(true, Ordering::Relaxed);
        controls.finish(None);
        ensure!(controls.cancelled() && !interrupted());
        Ok(())
    }

    #[test]
    fn a_request_written_after_accept_is_still_read() -> Result<()> {
        let socket = ControlSocket::bind()?;
        let mut client = UnixStream::connect(&socket.path)?;
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            client.write_all(&[Action::Resume.byte()]).map(|_| client)
        });
        let request = socket.take_request();
        let _client = writer.join().expect("writer thread")?;
        ensure!(matches!(request, Some((_, Action::Resume))));
        Ok(())
    }
}
