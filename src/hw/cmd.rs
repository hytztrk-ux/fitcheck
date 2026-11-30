//! Running helper programs (nvidia-smi, sysctl, reg, ...) with a timeout.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CmdError {
    /// The program is not installed or not on PATH.
    NotFound,
    /// It ran but exited with an error. Holds the first line of stderr.
    Failed(String),
    /// It did not finish in time and was stopped.
    Timeout,
}

impl std::fmt::Display for CmdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CmdError::NotFound => f.write_str("not found"),
            CmdError::Failed(s) if s.is_empty() => f.write_str("failed"),
            CmdError::Failed(s) => write!(f, "failed: {s}"),
            CmdError::Timeout => f.write_str("timed out"),
        }
    }
}

/// Runs `program args...` and returns its standard output.
pub fn run(program: &str, args: &[&str], timeout: Duration) -> Result<String, CmdError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied => {
                CmdError::NotFound
            }
            _ => CmdError::Failed(e.to_string()),
        })?;

    // Read both pipes on threads so a chatty program cannot block on a full pipe.
    let mut out = child.stdout.take().expect("stdout is piped");
    let mut err = child.stderr.take().expect("stderr is piped");
    let out_t = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = out.read_to_end(&mut v);
        v
    });
    let err_t = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = err.read_to_end(&mut v);
        v
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(CmdError::Timeout);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(CmdError::Failed(e.to_string())),
        }
    };
    let stdout = out_t.join().unwrap_or_default();
    let stderr = err_t.join().unwrap_or_default();
    if !status.success() {
        let msg = String::from_utf8_lossy(&stderr);
        let first = msg
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let first = if first.is_empty() {
            String::from_utf8_lossy(&stdout)
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("")
                .to_string()
        } else {
            first.to_string()
        };
        return Err(CmdError::Failed(first.chars().take(200).collect()));
    }
    Ok(String::from_utf8_lossy(&stdout).into_owned())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn captures_output_and_errors() {
        let ok = run("sh", &["-c", "echo hello"], Duration::from_secs(5)).unwrap();
        assert_eq!(ok.trim(), "hello");
        let e = run(
            "sh",
            &["-c", "echo boom >&2; exit 3"],
            Duration::from_secs(5),
        )
        .unwrap_err();
        assert_eq!(e, CmdError::Failed("boom".into()));
        let e = run("sh", &["-c", "sleep 5"], Duration::from_millis(100)).unwrap_err();
        assert_eq!(e, CmdError::Timeout);
        let e = run("fitcheck-no-such-program", &[], Duration::from_secs(1)).unwrap_err();
        assert_eq!(e, CmdError::NotFound);
    }
}
