use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::adapters::ollama::{record_bounded_turn, DEFAULT_MAX_HISTORY_TURNS};
use crate::{AgentHarness, HarnessCapabilities, HarnessError, HarnessEvent};

pub struct OpenAiCompatHarness {
    client: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    system_prompt: Option<String>,
    max_history_turns: usize,
    history: Arc<Mutex<VecDeque<(String, String)>>>,
}

impl OpenAiCompatHarness {
    pub fn new(
        base_url: String,
        model: String,
        api_key: Option<String>,
        system_prompt: Option<String>,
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
            api_key,
            system_prompt: system_prompt.filter(|s| !s.trim().is_empty()),
            max_history_turns: DEFAULT_MAX_HISTORY_TURNS,
            history: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    pub fn with_max_history_turns(mut self, max_turns: usize) -> Self {
        self.max_history_turns = max_turns;
        self
    }

    pub fn endpoint_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    pub fn build_request_body(&self, prompt: &str) -> Value {
        self.build_request_body_with_history(prompt, &[])
    }

    pub fn build_request_body_with_history(
        &self,
        prompt: &str,
        history: &[(String, String)],
    ) -> Value {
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
            "messages": messages,
        })
    }

    pub fn snapshot_history(&self) -> Vec<(String, String)> {
        self.history
            .lock()
            .map(|h| h.iter().cloned().collect())
            .unwrap_or_default()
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
        let history_snapshot = self.snapshot_history();
        let mut req = self
            .client
            .post(self.endpoint_url())
            .json(&self.build_request_body_with_history(prompt, &history_snapshot));
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await?.error_for_status()?;
        let (tx, rx) = mpsc::channel(64);
        let history = Arc::clone(&self.history);
        let max_turns = self.max_history_turns;
        let user_prompt = prompt.to_string();

        tokio::spawn(async move {
            let mut stream = resp.bytes_stream();
            let mut pending = String::new();
            let mut assistant_reply = String::new();
            let mut sent_done = false;

            while let Some(chunk) = stream.next().await {
                match chunk {
                    Ok(bytes) => {
                        pending.push_str(&String::from_utf8_lossy(&bytes));
                        while let Some(idx) = pending.find('\n') {
                            let line = pending[..idx].to_string();
                            pending.drain(..=idx);
                            if let Some(ev) = OpenAiCompatHarness::parse_sse_data_line(&line) {
                                match &ev {
                                    HarnessEvent::Delta(d) => assistant_reply.push_str(d),
                                    HarnessEvent::Done => sent_done = true,
                                    _ => {}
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
            record_bounded_turn(&history, max_turns, user_prompt, assistant_reply);
            if !sent_done {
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
    fn openai_compat_includes_history_and_normalizes_v1_url() {
        let h = OpenAiCompatHarness::new(
            "http://127.0.0.1:11434/v1/".into(),
            "test-model".into(),
            None,
            Some("Be brief.".into()),
        )
        .with_max_history_turns(2);
        assert_eq!(
            h.endpoint_url(),
            "http://127.0.0.1:11434/v1/chat/completions"
        );
        let body = h.build_request_body_with_history(
            "follow up",
            &[("hi".into(), "hello".into())],
        );
        assert_eq!(
            body["messages"],
            json!([
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": "hello" },
                { "role": "user", "content": "follow up" }
            ])
        );
    }
}
