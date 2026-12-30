use std::collections::BTreeMap;
use std::process::Stdio;

use async_trait::async_trait;
use deck_core::{HarnessConfig, HarnessKind};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;

#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("process spawn error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessEvent {
    Delta(String),
    ToolCall { name: String, args: Value },
    Done,
    Error(String),
}

#[async_trait]
pub trait AgentHarness: Send + Sync {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError>;
}

pub fn build_harness(cfg: &HarnessConfig) -> Result<Box<dyn AgentHarness>, HarnessError> {
    match cfg.kind {
        HarnessKind::StdioCli => {
            let cmd = cfg
                .command
                .clone()
                .ok_or_else(|| HarnessError::Config("stdio_cli requires `command`".into()))?;
            Ok(Box::new(StdioCliHarness::new(
                cmd,
                cfg.args.clone(),
                cfg.env.clone(),
            )))
        }
        HarnessKind::OpenAiCompat => {
            let base_url = cfg
                .base_url
                .clone()
                .ok_or_else(|| HarnessError::Config("openai_compat requires `base_url`".into()))?;
            let model = cfg.model.clone().unwrap_or_else(|| "default".into());
            let api_key = cfg
                .api_key_env
                .as_deref()
                .and_then(|k| std::env::var(k).ok());
            Ok(Box::new(OpenAiCompatHarness::new(
                base_url,
                model,
                api_key,
                cfg.system_prompt.clone(),
            )))
        }
        HarnessKind::HomeAssistant => {
            let base_url = cfg
                .base_url
                .clone()
                .ok_or_else(|| HarnessError::Config("home_assistant requires `base_url`".into()))?;
            let token = cfg
                .api_key_env
                .as_deref()
                .and_then(|k| std::env::var(k).ok())
                .unwrap_or_default();
            Ok(Box::new(HomeAssistantHarness::new(base_url, token)))
        }
    }
}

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
}

pub struct OpenAiCompatHarness {
    client: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    system_prompt: Option<String>,
}

impl OpenAiCompatHarness {
    pub fn new(
        base_url: String,
        model: String,
        api_key: Option<String>,
        system_prompt: Option<String>,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            api_key,
            system_prompt,
        }
    }

    pub fn endpoint_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    pub fn build_request_body(&self, prompt: &str) -> Value {
        let mut messages = Vec::new();
        if let Some(sys) = &self.system_prompt {
            messages.push(json!({ "role": "system", "content": sys }));
        }
        messages.push(json!({ "role": "user", "content": prompt }));
        json!({
            "model": self.model,
            "stream": true,
            "messages": messages,
        })
    }

    pub fn parse_sse_data_line(line: &str) -> Option<HarnessEvent> {
        let trimmed = line.trim();
        let data = trimmed.strip_prefix("data:")?.trim();
        if data == "[DONE]" {
            return Some(HarnessEvent::Done);
        }
        let val: Value = serde_json::from_str(data).ok()?;
        let delta = val.get("choices")?.get(0)?.get("delta")?;
        if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
            if !content.is_empty() {
                return Some(HarnessEvent::Delta(content.to_string()));
            }
        }
        if let Some(tc) = delta
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
        {
            if let Some(func) = tc.get("function") {
                let name = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                let args_raw = func
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let args = serde_json::from_str(args_raw).unwrap_or_else(|_| json!(args_raw));
                return Some(HarnessEvent::ToolCall { name, args });
            }
        }
        None
    }
}

#[async_trait]
impl AgentHarness for OpenAiCompatHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let mut req = self
            .client
            .post(self.endpoint_url())
            .json(&self.build_request_body(prompt));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await?.error_for_status()?;
        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut stream = resp.bytes_stream();
            let mut pending = String::new();
            let mut sent_done = false;

            while let Some(chunk) = stream.next().await {
                match chunk {
                    Ok(bytes) => {
                        pending.push_str(&String::from_utf8_lossy(&bytes));
                        while let Some(idx) = pending.find('\n') {
                            let line = pending[..idx].to_string();
                            pending.drain(..=idx);
                            if let Some(ev) = OpenAiCompatHarness::parse_sse_data_line(&line) {
                                if matches!(ev, HarnessEvent::Done) {
                                    sent_done = true;
                                }
                                if tx.send(ev).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(HarnessEvent::Error(err.to_string())).await;
                        return;
                    }
                }
            }
            if !sent_done {
                let _ = tx.send(HarnessEvent::Done).await;
            }
        });

        Ok(rx)
    }
}

pub struct HomeAssistantHarness {
    client: reqwest::Client,
    base_url: String,
    token: String,
}

impl HomeAssistantHarness {
    pub fn new(base_url: String, token: String) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
            token,
        }
    }

    pub fn endpoint_url(&self) -> String {
        format!("{}/api/conversation/process", self.base_url)
    }

    pub fn build_request_body(&self, prompt: &str) -> Value {
        json!({
            "text": prompt,
            "language": "en",
        })
    }

    pub fn extract_speech(payload: &Value) -> Option<String> {
        payload
            .get("response")?
            .get("speech")?
            .get("plain")?
            .get("speech")?
            .as_str()
            .map(ToString::to_string)
    }
}

#[async_trait]
impl AgentHarness for HomeAssistantHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let mut req = self
            .client
            .post(self.endpoint_url())
            .json(&self.build_request_body(prompt));
        if !self.token.is_empty() {
            req = req.bearer_auth(&self.token);
        }

        let resp = req.send().await?.error_for_status()?;
        let body: Value = resp.json().await?;
        let (tx, rx) = mpsc::channel(8);
        tokio::spawn(async move {
            if let Some(speech) = HomeAssistantHarness::extract_speech(&body) {
                let _ = tx.send(HarnessEvent::Delta(speech)).await;
            }
            let _ = tx.send(HarnessEvent::Done).await;
        });
        Ok(rx)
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

    #[test]
    fn openai_sse_parser_extracts_deltas_and_done() {
        let line = r#"data: {"choices":[{"delta":{"content":"Lights turned on."}}]}"#;
        assert_eq!(
            OpenAiCompatHarness::parse_sse_data_line(line),
            Some(HarnessEvent::Delta("Lights turned on.".into()))
        );
        assert_eq!(
            OpenAiCompatHarness::parse_sse_data_line("data: [DONE]"),
            Some(HarnessEvent::Done)
        );
    }

    #[test]
    fn home_assistant_extracts_plain_speech() {
        let payload = json!({
            "response": {
                "speech": {
                    "plain": {
                        "speech": "Turned on the living room light."
                    }
                }
            }
        });
        assert_eq!(
            HomeAssistantHarness::extract_speech(&payload).as_deref(),
            Some("Turned on the living room light.")
        );
    }
}
