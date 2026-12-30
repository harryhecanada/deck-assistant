use std::collections::BTreeMap;
use std::process::Stdio;

use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::{AgentHarness, HarnessCapabilities, HarnessError, HarnessEvent};

pub struct StdioCliHarness {
    command: String,
    args: Vec<String>,
    env: BTreeMap<String, String>,
}

impl StdioCliHarness {
    pub fn new(command: String, args: Vec<String>, env: BTreeMap<String, String>) -> Self {
        Self { command, args, env }
    }
}

#[async_trait]
impl AgentHarness for StdioCliHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let mut child = Command::new(&self.command)
            .args(&self.args)
            .envs(&self.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        if let Some(mut stdin) = child.stdin.take() {
            let payload = format!("{prompt}\n");
            stdin.write_all(payload.as_bytes()).await?;
            stdin.shutdown().await?;
        }

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| HarnessError::Config("child stdout unavailable".into()))?;

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx.send(HarnessEvent::Delta(line)).await.is_err() {
                    return;
                }
            }
            match child.wait().await {
                Ok(status) if status.success() => {
                    let _ = tx.send(HarnessEvent::Done).await;
                }
                Ok(status) => {
                    let _ = tx
                        .send(HarnessEvent::Error(format!(
                            "harness process exited with {status}"
                        )))
                        .await;
                }
                Err(err) => {
                    let _ = tx.send(HarnessEvent::Error(err.to_string())).await;
                }
            }
        });

        Ok(rx)
    }

    fn capabilities(&self) -> HarnessCapabilities {
        HarnessCapabilities {
            streaming: true,
            ..HarnessCapabilities::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stdio_cli_harness_streams_stdout_lines() {
        let harness = StdioCliHarness::new("cat".into(), vec![], BTreeMap::new());
        let mut rx = harness.send_turn("hello deck").await.unwrap();
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![
                HarnessEvent::Delta("hello deck".into()),
                HarnessEvent::Done
            ]
        );
    }
}
