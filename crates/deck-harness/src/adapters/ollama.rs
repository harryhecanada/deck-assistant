use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use deck_core::HarnessConfig;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::{AgentHarness, HarnessCapabilities, HarnessError, HarnessEvent};

pub const DEFAULT_MAX_HISTORY_TURNS: usize = 8;

pub struct OllamaHarness {
    client: reqwest::Client,
    base_url: String,
    model: String,
    system_prompt: Option<String>,
    think: bool,
    keep_alive: Value,
    max_history_turns: usize,
    history: Arc<Mutex<VecDeque<(String, String)>>>,
}

impl OllamaHarness {
    pub fn new(
        base_url: String,
        model: String,
        system_prompt: Option<String>,
        think: bool,
        keep_alive: Option<&str>,
        max_history_turns: Option<usize>,
    ) -> Self {
        let trimmed = base_url.trim_end_matches('/');
        let normalized = trimmed
            .strip_suffix("/v1")
            .unwrap_or(trimmed)
            .trim_end_matches('/')
            .to_string();
        Self {
            client: reqwest::Client::new(),
            base_url: normalized,
            model,
            system_prompt: system_prompt.filter(|s| !s.trim().is_empty()),
            think,
            keep_alive: parse_keep_alive(keep_alive),
            max_history_turns: max_history_turns.unwrap_or(DEFAULT_MAX_HISTORY_TURNS),
            history: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    pub fn from_config(cfg: &HarnessConfig) -> Result<Self, HarnessError> {
        let base_url = cfg
            .base_url
            .clone()
            .unwrap_or_else(|| "http://127.0.0.1:11434".into());
        let model = cfg
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .ok_or_else(|| HarnessError::Config("ollama requires `model`".into()))?;
        let think = cfg.think.unwrap_or(false);
        Ok(Self::new(
            base_url,
            model,
            cfg.system_prompt.clone(),
            think,
            cfg.keep_alive.as_deref(),
            cfg.max_history_turns,
        ))
    }

    pub fn endpoint_url(&self) -> String {
        format!("{}/api/chat", self.base_url)
    }

    pub fn build_request_body(&self, prompt: &str, history: &[(String, String)]) -> Value {
        let mut messages = Vec::with_capacity(history.len() * 2 + 2);
        if let Some(sys) = &self.system_prompt {
            messages.push(json!({ "role": "system", "content": sys }));
        }
        for (user, assistant) in history {
            messages.push(json!({ "role": "user", "content": user }));
            messages.push(json!({ "role": "assistant", "content": assistant }));
        }
        messages.push(json!({ "role": "user", "content": prompt }));
        json!({
            "model": self.model,
            "stream": true,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "messages": messages,
        })
    }

    pub fn build_warmup_body(&self) -> Value {
        json!({
            "model": self.model,
            "stream": false,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "messages": [],
        })
    }

    pub async fn warmup(&self) -> Result<(), HarnessError> {
        self.client
            .post(self.endpoint_url())
            .json(&self.build_warmup_body())
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }

    pub fn snapshot_history(&self) -> Vec<(String, String)> {
        self.history
            .lock()
            .map(|h| h.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn record_turn(&self, user: String, assistant: String) {
        record_bounded_turn(&self.history, self.max_history_turns, user, assistant);
    }

    pub fn parse_ndjson_line_events(line: &str) -> Vec<HarnessEvent> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            return Vec::new();
        };
        let mut events = Vec::new();

        if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
            if !err.is_empty() {
                events.push(HarnessEvent::Error(err.to_string()));
                return events;
            }
        }

        if let Some(msg) = val.get("message") {
            if let Some(content) = msg.get("content").and_then(|v| v.as_str()) {
                if !content.is_empty() {
                    events.push(HarnessEvent::Delta(content.to_string()));
                }
            }
            if let Some(tool_calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tool_calls {
                    if let Some(func) = tc.get("function") {
                        let name = func
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown")
                            .to_string();
                        let args = match func.get("arguments") {
                            Some(Value::String(raw)) => {
                                serde_json::from_str(raw).unwrap_or_else(|_| json!(raw))
                            }
                            Some(other) => other.clone(),
                            None => json!({}),
                        };
                        events.push(HarnessEvent::ToolCall { name, args });
                    }
                }
            }
        }

        if val.get("done").and_then(|v| v.as_bool()) == Some(true) {
            events.push(HarnessEvent::Done);
        }

        events
    }

    pub fn parse_ndjson_line(line: &str) -> Option<HarnessEvent> {
        Self::parse_ndjson_line_events(line).into_iter().next()
    }
}

pub(crate) fn record_bounded_turn(
    history: &Mutex<VecDeque<(String, String)>>,
    max_turns: usize,
    user: String,
    assistant: String,
) {
    if max_turns == 0 || assistant.trim().is_empty() {
        return;
    }
    if let Ok(mut guard) = history.lock() {
        guard.push_back((user, assistant));
        while guard.len() > max_turns {
            guard.pop_front();
        }
    }
}

fn parse_keep_alive(raw: Option<&str>) -> Value {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return json!(-1);
    };
    if let Ok(n) = s.parse::<i64>() {
        return json!(n);
    }
    json!(s)
}

#[async_trait]
impl AgentHarness for OllamaHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let history_snapshot = self.snapshot_history();
        let body = self.build_request_body(prompt, &history_snapshot);

        let resp = self
            .client
            .post(self.endpoint_url())
            .json(&body)
            .send()
            .await?
            .error_for_status()?;

        let (tx, rx) = mpsc::channel(64);
        let history = Arc::clone(&self.history);
        let max_turns = self.max_history_turns;
        let user_prompt = prompt.to_string();

        tokio::spawn(async move {
            let mut stream = resp.bytes_stream();
            let mut pending = String::new();
            let mut assistant_reply = String::new();
            let mut sent_done = false;
            let mut had_error = false;

            while let Some(chunk) = stream.next().await {
                match chunk {
                    Ok(bytes) => {
                        pending.push_str(&String::from_utf8_lossy(&bytes));
                        while let Some(idx) = pending.find('\n') {
                            let line = pending[..idx].to_string();
                            pending.drain(..=idx);
                            for ev in OllamaHarness::parse_ndjson_line_events(&line) {
                                match &ev {
                                    HarnessEvent::Delta(d) => assistant_reply.push_str(d),
                                    HarnessEvent::Done => sent_done = true,
                                    HarnessEvent::Error(_) => had_error = true,
                                    HarnessEvent::SegmentBoundary
                                    | HarnessEvent::ToolCall { .. }
                                    | HarnessEvent::ApprovalRequest(_)
                                    | HarnessEvent::ApprovalCancelled { .. } => {}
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

            if !pending.trim().is_empty() {
                for ev in OllamaHarness::parse_ndjson_line_events(&pending) {
                    match &ev {
                        HarnessEvent::Delta(d) => assistant_reply.push_str(d),
                        HarnessEvent::Done => sent_done = true,
                        HarnessEvent::Error(_) => had_error = true,
                        HarnessEvent::SegmentBoundary
                        | HarnessEvent::ToolCall { .. }
                        | HarnessEvent::ApprovalRequest(_)
                        | HarnessEvent::ApprovalCancelled { .. } => {}
                    }
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
            }

            if !had_error {
                record_bounded_turn(&history, max_turns, user_prompt, assistant_reply);
            }
            if !sent_done && !had_error {
                let _ = tx.send(HarnessEvent::Done).await;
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

    #[test]
    fn ollama_builds_native_chat_payload_with_bounded_history() {
        let harness = OllamaHarness::new(
            "http://127.0.0.1:11434/v1/".into(),
            "Spark-X2.6-4B-GGUF:Q4_K_M".into(),
            Some("Keep replies short.".into()),
            false,
            None,
            Some(2),
        );
        assert_eq!(harness.endpoint_url(), "http://127.0.0.1:11434/api/chat");

        harness.record_turn("q1".into(), "a1".into());
        harness.record_turn("q2".into(), "a2".into());
        harness.record_turn("q3".into(), "a3".into());
        let hist = harness.snapshot_history();
        assert_eq!(
            hist,
            vec![("q2".into(), "a2".into()), ("q3".into(), "a3".into())]
        );

        let body = harness.build_request_body("q4", &hist);
        assert_eq!(body["model"], "Spark-X2.6-4B-GGUF:Q4_K_M");
        assert_eq!(body["stream"], true);
        assert_eq!(body["think"], false);
        assert_eq!(body["keep_alive"], -1);
        assert_eq!(
            body["messages"],
            json!([
                { "role": "system", "content": "Keep replies short." },
                { "role": "user", "content": "q2" },
                { "role": "assistant", "content": "a2" },
                { "role": "user", "content": "q3" },
                { "role": "assistant", "content": "a3" },
                { "role": "user", "content": "q4" }
            ])
        );

        let warmup = harness.build_warmup_body();
        assert_eq!(warmup["stream"], false);
        assert_eq!(warmup["think"], false);
        assert_eq!(warmup["keep_alive"], -1);
        assert_eq!(warmup["messages"], json!([]));
    }

    #[test]
    fn ollama_keep_alive_accepts_duration_string_and_zero() {
        assert_eq!(parse_keep_alive(None), json!(-1));
        assert_eq!(parse_keep_alive(Some("-1")), json!(-1));
        assert_eq!(parse_keep_alive(Some("0")), json!(0));
        assert_eq!(parse_keep_alive(Some("30m")), json!("30m"));
    }

    #[test]
    fn ollama_ndjson_parser_extracts_deltas_done_and_errors() {
        let delta_line = r#"{"model":"spark","message":{"role":"assistant","content":"你好"},"done":false}"#;
        assert_eq!(
            OllamaHarness::parse_ndjson_line(delta_line),
            Some(HarnessEvent::Delta("你好".into()))
        );

        let combined_line = r#"{"model":"spark","message":{"role":"assistant","content":"！"},"done":true}"#;
        assert_eq!(
            OllamaHarness::parse_ndjson_line_events(combined_line),
            vec![HarnessEvent::Delta("！".into()), HarnessEvent::Done]
        );

        let done_line = r#"{"model":"spark","message":{"role":"assistant","content":""},"done":true}"#;
        assert_eq!(
            OllamaHarness::parse_ndjson_line(done_line),
            Some(HarnessEvent::Done)
        );

        let err_line = r#"{"error":"model not found"}"#;
        assert_eq!(
            OllamaHarness::parse_ndjson_line(err_line),
            Some(HarnessEvent::Error("model not found".into()))
        );
        assert!(OllamaHarness::parse_ndjson_line_events("   ").is_empty());
    }
}
