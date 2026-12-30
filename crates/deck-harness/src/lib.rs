pub mod adapters;

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use deck_core::{HarnessConfig, HarnessKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::mpsc;

pub use adapters::{
    build_default_registry, HermesGatewayHarness, HomeAssistantHarness, OpenAiCompatHarness,
    StdioCliHarness,
};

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
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("WebSocket error: {0}")]
    WebSocket(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessEvent {
    Delta(String),
    ToolCall { name: String, args: Value },
    Done,
    Error(String),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessCapabilities {
    pub streaming: bool,
    pub sessions: bool,
    pub steer: bool,
    pub interrupt: bool,
    pub concurrent_sessions: bool,
    pub reasoning_effort: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnIntent {
    #[default]
    Queue,
    Steer,
    Redirect,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionCreateOpts {
    pub title: Option<String>,
    pub source: String,
    pub metadata: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub session_id: String,
    pub state: String,
    pub created_at_ms: Option<u64>,
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnRequest {
    pub session_id: String,
    pub prompt: String,
    pub intent: TurnIntent,
    pub voice_turn: bool,
    pub interrupted: bool,
    pub reasoning_effort: Option<String>,
}

#[async_trait]
pub trait AgentHarness: Send + Sync {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError>;

    fn capabilities(&self) -> HarnessCapabilities {
        HarnessCapabilities::default()
    }

    fn as_session_harness(&self) -> Option<&dyn SessionHarness> {
        None
    }
}

#[async_trait]
pub trait SessionHarness: AgentHarness {
    async fn create_session(&self, opts: SessionCreateOpts) -> Result<SessionInfo, HarnessError>;
    async fn submit_turn(
        &self,
        req: TurnRequest,
    ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError>;
    async fn interrupt(&self, session_id: &str) -> Result<(), HarnessError>;
    async fn list_sessions(&self) -> Result<Vec<SessionInfo>, HarnessError>;
    async fn close_session(&self, session_id: &str) -> Result<(), HarnessError>;
}

pub type HarnessFactory =
    Arc<dyn Fn(&HarnessConfig) -> Result<Box<dyn AgentHarness>, HarnessError> + Send + Sync>;

#[derive(Default)]
pub struct HarnessRegistry {
    factories: BTreeMap<String, HarnessFactory>,
}

impl HarnessRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, kind: impl Into<String>, factory: HarnessFactory) {
        self.factories.insert(kind.into(), factory);
    }

    pub fn build(
        &self,
        kind: &str,
        cfg: &HarnessConfig,
    ) -> Result<Box<dyn AgentHarness>, HarnessError> {
        let factory = self
            .factories
            .get(kind)
            .ok_or_else(|| HarnessError::Config(format!("unknown harness kind: {kind}")))?;
        factory(cfg)
    }

    pub fn registered_kinds(&self) -> Vec<String> {
        self.factories.keys().cloned().collect()
    }
}

pub fn harness_kind_key(kind: HarnessKind) -> &'static str {
    match kind {
        HarnessKind::StdioCli => "stdio_cli",
        HarnessKind::OpenAiCompat => "openai_compat",
        HarnessKind::HomeAssistant => "home_assistant",
        HarnessKind::HermesGateway => "hermes_gateway",
    }
}

pub fn build_harness(cfg: &HarnessConfig) -> Result<Box<dyn AgentHarness>, HarnessError> {
    adapters::build_default_registry().build(harness_kind_key(cfg.kind), cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockHarness;

    #[async_trait]
    impl AgentHarness for MockHarness {
        async fn send_turn(
            &self,
            prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
            let (tx, rx) = mpsc::channel(4);
            let _ = tx.send(HarnessEvent::Delta(format!("mock:{prompt}"))).await;
            let _ = tx.send(HarnessEvent::Done).await;
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn registry_registers_and_builds_custom_adapter() {
        let mut registry = HarnessRegistry::new();
        registry.register("mock_custom", Arc::new(|_cfg| Ok(Box::new(MockHarness))));

        assert_eq!(registry.registered_kinds(), vec!["mock_custom"]);

        let cfg = HarnessConfig::default();
        let harness = registry.build("mock_custom", &cfg).unwrap();
        let mut rx = harness.send_turn("ping").await.unwrap();
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        assert_eq!(
            events,
            vec![HarnessEvent::Delta("mock:ping".into()), HarnessEvent::Done]
        );
        assert!(harness.as_session_harness().is_none());
        assert_eq!(harness.capabilities(), HarnessCapabilities::default());
    }

    #[test]
    fn default_registry_contains_all_builtin_kinds() {
        let registry = build_default_registry();
        assert_eq!(
            registry.registered_kinds(),
            vec![
                "hermes_gateway",
                "home_assistant",
                "openai_compat",
                "stdio_cli"
            ]
        );
    }
}
