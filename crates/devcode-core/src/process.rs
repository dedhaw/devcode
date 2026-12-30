//! Helpers for running child processes so they can never stall the UI-driving task:
//! a non-interactive environment, whole-process-group termination and a bounded
//! synchronous runner.

use std::io::Read;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Environment that stops git / gh / pagers / editors from prompting on the terminal
/// (which would fight the raw-mode TUI for keystrokes until a timeout fires).
pub const NONINTERACTIVE_ENV: &[(&str, &str)] = &[
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_EDITOR", "true"),
    ("GIT_SEQUENCE_EDITOR", "true"),
    ("EDITOR", "true"),
    ("VISUAL", "true"),
    ("GH_PROMPT_DISABLED", "1"),
    ("GH_NO_UPDATE_NOTIFIER", "1"),
    ("GCM_INTERACTIVE", "never"),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("TERM", "dumb"),
];

/// Asks every process in group `pgid` to exit (SIGTERM, so git can release its lock
/// files) and SIGKILLs the survivors two seconds later. Returns immediately.
pub fn terminate_process_group(pgid: u32) {
    #[cfg(unix)]
    {
        if pgid <= 1 {
            return;
        }
        // `-s NAME --` is the form dash accepts for a negative (group) id; `kill -TERM --`
        // fails there with "Illegal number", which left the group running on Debian/Ubuntu.
        let script = r#"(kill -s TERM -- -"$0"; sleep 2; kill -s KILL -- -"$0") >/dev/null 2>&1 &"#;
        let _ = Command::new("/bin/sh")
            .arg("-c")
            .arg(script)
            .arg(pgid.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(unix))]
    {
        let _ = pgid;
    }
}

/// Result of [`run_sync_with_timeout`]; `status` is `None` when the deadline fired.
#[derive(Debug)]
pub struct SyncOutput {
    pub status: Option<ExitStatus>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

struct Drain {
    buf: Arc<Mutex<Vec<u8>>>,
    done: mpsc::Receiver<()>,
}

impl Drain {
    fn start<R: Read + Send + 'static>(reader: Option<R>) -> Self {
        let buf = Arc::new(Mutex::new(Vec::new()));
        let (tx, done) = mpsc::channel();
        if let Some(mut r) = reader {
            let shared = Arc::clone(&buf);
            std::thread::spawn(move || {
                let mut chunk = [0u8; 8192];
                loop {
                    match r.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut guard) = shared.lock() {
                                guard.extend_from_slice(&chunk[..n]);
                            }
                        }
                    }
                }
                let _ = tx.send(());
            });
        }
        Self { buf, done }
    }

    /// Waits up to `grace` for EOF, then returns whatever has been read so far.
    fn finish(self, grace: Duration) -> Vec<u8> {
        let _ = self.done.recv_timeout(grace);
        self.buf
            .lock()
            .map(|mut guard| std::mem::take(&mut *guard))
            .unwrap_or_default()
    }
}

/// Runs `command` to completion in its own process group with stdin closed and the
/// non-interactive environment applied, terminating the whole group at `limit`.
pub fn run_sync_with_timeout(
    command: &mut Command,
    limit: Duration,
) -> std::io::Result<SyncOutput> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .envs(NONINTERACTIVE_ENV.iter().copied());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }

    let mut child = command.spawn()?;
    let out = Drain::start(child.stdout.take());
    let err = Drain::start(child.stderr.take());

    let deadline = Instant::now() + limit;
    let mut nap = Duration::from_millis(1);
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break Some(s);
        }
        if Instant::now() >= deadline {
            break None;
        }
        std::thread::sleep(nap);
        nap = (nap * 2).min(Duration::from_millis(20));
    };

    if status.is_none() {
        terminate_process_group(child.id());
        let reap_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < reap_deadline {
            if child.try_wait()?.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = child.kill();
        let _ = child.wait();
    }

    // A hook's background process may keep the pipes open after git exits; never wait on it.
    let grace = Duration::from_millis(500);
    Ok(SyncOutput {
        status,
        stdout: out.finish(grace),
        stderr: err.finish(grace),
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn sync_runner_captures_output_and_exit_status() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "echo out; echo err >&2; exit 3"]);
        let out = run_sync_with_timeout(&mut cmd, Duration::from_secs(10)).unwrap();
        assert_eq!(out.status.and_then(|s| s.code()), Some(3));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "out");
        assert_eq!(String::from_utf8_lossy(&out.stderr).trim(), "err");
    }

    #[test]
    fn sync_runner_kills_the_whole_group_at_the_deadline() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "echo started; sleep 30 & sleep 30"]);
        let started = Instant::now();
        let out = run_sync_with_timeout(&mut cmd, Duration::from_millis(300)).unwrap();
        assert!(out.status.is_none(), "expected a timeout");
        assert!(started.elapsed() < Duration::from_secs(8));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "started");
    }

    #[test]
    fn sync_runner_does_not_wait_for_background_jobs_holding_the_pipes() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "sleep 5 & echo done"]);
        let started = Instant::now();
        let out = run_sync_with_timeout(&mut cmd, Duration::from_secs(20)).unwrap();
        assert!(out.status.is_some_and(|s| s.success()));
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "done");
    }
}
