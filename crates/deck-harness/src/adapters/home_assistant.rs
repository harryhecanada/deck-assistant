use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::{AgentHarness, HarnessError, HarnessEvent};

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
