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
    build_default_registry, HermesGatewayHarness, HomeAssistantHarness, OllamaHarness,
    OpenAiCompatHarness, StdioCliHarness,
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
pub struct ApprovalRequest {
    pub request_id: String,
    pub session_id: String,
    pub command: String,
    pub description: String,
    pub choices: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk: Option<String>,
    #[serde(default)]
    pub smart_denied: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessEvent {
    Delta(String),
    SegmentBoundary,
    ToolCall { name: String, args: Value },
    ApprovalRequest(ApprovalRequest),
    ApprovalCancelled { request_id: String },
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

    async fn ack_approval(&self, _session_id: &str, _request_id: &str) -> Result<bool, HarnessError> {
        Err(HarnessError::Protocol(
            "approvals not supported by harness".into(),
        ))
    }

    async fn respond_approval(
        &self,
        _session_id: &str,
        _request_id: &str,
        _choice: &str,
        _reason: Option<&str>,
    ) -> Result<usize, HarnessError> {
        Err(HarnessError::Protocol(
            "approvals not supported by harness".into(),
        ))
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

pub struct MultiHarness {
    harnesses: Vec<(String, Box<dyn AgentHarness>)>,
}

impl MultiHarness {
    pub fn new(harnesses: Vec<(String, Box<dyn AgentHarness>)>) -> Self {
        Self { harnesses }
    }

    pub fn by_kind(&self, kind: &str) -> Option<&dyn AgentHarness> {
        self.harnesses
            .iter()
            .find(|(k, _)| k == kind)
            .map(|(_, h)| h.as_ref())
    }

    pub fn kinds(&self) -> Vec<&str> {
        self.harnesses.iter().map(|(k, _)| k.as_str()).collect()
    }
}

#[async_trait]
impl AgentHarness for MultiHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let mut last_err = None;
        for (kind, harness) in &self.harnesses {
            match harness.send_turn(prompt).await {
                Ok(rx) => return Ok(rx),
                Err(err) => {
                    tracing::warn!(
                        kind = %kind,
                        error = %err,
                        "harness send_turn failed; trying fallback"
                    );
                    last_err = Some(err);
                }
            }
        }
        Err(last_err.unwrap_or_else(|| {
            HarnessError::Config("no harnesses configured in MultiHarness".into())
        }))
    }

    fn capabilities(&self) -> HarnessCapabilities {
        let Some((_, primary)) = self.harnesses.first() else {
            return HarnessCapabilities::default();
        };
        let mut caps = primary.capabilities();
        caps.sessions =
            caps.sessions || self.harnesses.iter().any(|(_, h)| h.capabilities().sessions);
        caps
    }

    fn as_session_harness(&self) -> Option<&dyn SessionHarness> {
        self.harnesses
            .iter()
            .find_map(|(_, h)| h.as_session_harness())
    }

    async fn ack_approval(&self, session_id: &str, request_id: &str) -> Result<bool, HarnessError> {
        let target = self
            .by_kind("hermes_gateway")
            .or_else(|| self.harnesses.first().map(|(_, h)| h.as_ref()))
            .ok_or_else(|| {
                HarnessError::Config("no harnesses configured in MultiHarness".into())
            })?;
        target.ack_approval(session_id, request_id).await
    }

    async fn respond_approval(
        &self,
        session_id: &str,
        request_id: &str,
        choice: &str,
        reason: Option<&str>,
    ) -> Result<usize, HarnessError> {
        let target = self
            .by_kind("hermes_gateway")
            .or_else(|| self.harnesses.first().map(|(_, h)| h.as_ref()))
            .ok_or_else(|| {
                HarnessError::Config("no harnesses configured in MultiHarness".into())
            })?;
        target
            .respond_approval(session_id, request_id, choice, reason)
            .await
    }
}

pub fn harness_kind_key(kind: HarnessKind) -> &'static str {
    match kind {
        HarnessKind::StdioCli => "stdio_cli",
        HarnessKind::OpenAiCompat => "openai_compat",
        HarnessKind::Ollama => "ollama",
        HarnessKind::HomeAssistant => "home_assistant",
        HarnessKind::HermesGateway => "hermes_gateway",
    }
}

pub fn build_harness_with_registry(
    cfg: &HarnessConfig,
    registry: &HarnessRegistry,
) -> Result<Box<dyn AgentHarness>, HarnessError> {
    let kinds = cfg.effective_kinds();
    if kinds.len() == 1 {
        return registry.build(harness_kind_key(kinds[0]), cfg);
    }
    let mut harnesses = Vec::with_capacity(kinds.len());
    for kind in kinds {
        let key = harness_kind_key(kind);
        let harness = registry.build(key, cfg)?;
        harnesses.push((key.to_string(), harness));
    }
    Ok(Box::new(MultiHarness::new(harnesses)))
}

pub fn build_harness(cfg: &HarnessConfig) -> Result<Box<dyn AgentHarness>, HarnessError> {
    let registry = adapters::build_default_registry();
    build_harness_with_registry(cfg, &registry)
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
                "ollama",
                "openai_compat",
                "stdio_cli"
            ]
        );
    }

    struct NamedMockHarness {
        label: &'static str,
        fail: bool,
    }

    #[async_trait]
    impl AgentHarness for NamedMockHarness {
        async fn send_turn(
            &self,
            prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
            if self.fail {
                return Err(HarnessError::Protocol(format!("{} failed", self.label)));
            }
            let (tx, rx) = mpsc::channel(4);
            let _ = tx
                .send(HarnessEvent::Delta(format!("{}:{prompt}", self.label)))
                .await;
            let _ = tx.send(HarnessEvent::Done).await;
            Ok(rx)
        }
    }

    struct MockSessionHarness;

    #[async_trait]
    impl AgentHarness for MockSessionHarness {
        async fn send_turn(
            &self,
            prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
            let (tx, rx) = mpsc::channel(4);
            let _ = tx
                .send(HarnessEvent::Delta(format!("session:{prompt}")))
                .await;
            let _ = tx.send(HarnessEvent::Done).await;
            Ok(rx)
        }

        fn capabilities(&self) -> HarnessCapabilities {
            HarnessCapabilities {
                streaming: true,
                sessions: true,
                ..HarnessCapabilities::default()
            }
        }

        fn as_session_harness(&self) -> Option<&dyn SessionHarness> {
            Some(self)
        }
    }

    #[async_trait]
    impl SessionHarness for MockSessionHarness {
        async fn create_session(
            &self,
            opts: SessionCreateOpts,
        ) -> Result<SessionInfo, HarnessError> {
            Ok(SessionInfo {
                session_id: "s1".into(),
                state: "idle".into(),
                created_at_ms: None,
                title: opts.title,
            })
        }

        async fn submit_turn(
            &self,
            req: TurnRequest,
        ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
            self.send_turn(&req.prompt).await
        }

        async fn interrupt(&self, _session_id: &str) -> Result<(), HarnessError> {
            Ok(())
        }

        async fn list_sessions(&self) -> Result<Vec<SessionInfo>, HarnessError> {
            Ok(Vec::new())
        }

        async fn close_session(&self, _session_id: &str) -> Result<(), HarnessError> {
            Ok(())
        }
    }

    async fn collect_events(mut rx: mpsc::Receiver<HarnessEvent>) -> Vec<HarnessEvent> {
        let mut events = Vec::new();
        while let Some(ev) = rx.recv().await {
            events.push(ev);
        }
        events
    }

    #[tokio::test]
    async fn multi_harness_uses_primary_when_it_succeeds() {
        let multi = MultiHarness::new(vec![
            (
                "hermes_gateway".into(),
                Box::new(NamedMockHarness {
                    label: "primary",
                    fail: false,
                }),
            ),
            (
                "stdio_cli".into(),
                Box::new(NamedMockHarness {
                    label: "fallback",
                    fail: false,
                }),
            ),
        ]);

        let events = collect_events(multi.send_turn("hi").await.unwrap()).await;
        assert_eq!(
            events,
            vec![HarnessEvent::Delta("primary:hi".into()), HarnessEvent::Done]
        );
    }

    #[tokio::test]
    async fn multi_harness_falls_back_when_primary_fails() {
        let mut registry = HarnessRegistry::new();
        registry.register(
            "hermes_gateway",
            Arc::new(|_cfg| {
                Ok(Box::new(NamedMockHarness {
                    label: "hermes",
                    fail: true,
                }))
            }),
        );
        registry.register(
            "stdio_cli",
            Arc::new(|_cfg| {
                Ok(Box::new(NamedMockHarness {
                    label: "stdio",
                    fail: false,
                }))
            }),
        );

        let mut cfg = HarnessConfig::default();
        cfg.kind = HarnessKind::HermesGateway;
        cfg.kinds = vec![HarnessKind::HermesGateway, HarnessKind::StdioCli];

        let harness = build_harness_with_registry(&cfg, &registry).unwrap();
        let events = collect_events(harness.send_turn("hi").await.unwrap()).await;
        assert_eq!(
            events,
            vec![HarnessEvent::Delta("stdio:hi".into()), HarnessEvent::Done]
        );
    }

    #[tokio::test]
    async fn multi_harness_finds_session_harness_and_by_kind() {
        let multi = MultiHarness::new(vec![
            ("stdio_cli".into(), Box::new(MockHarness)),
            ("hermes_gateway".into(), Box::new(MockSessionHarness)),
        ]);

        assert_eq!(multi.kinds(), vec!["stdio_cli", "hermes_gateway"]);
        assert!(multi.by_kind("stdio_cli").is_some());
        assert!(multi.by_kind("hermes_gateway").is_some());
        assert!(multi.by_kind("openai_compat").is_none());
        assert!(multi.capabilities().sessions);
        assert!(multi.as_session_harness().is_some());

        let info = multi
            .as_session_harness()
            .unwrap()
            .create_session(SessionCreateOpts {
                title: Some("test".into()),
                ..SessionCreateOpts::default()
            })
            .await
            .unwrap();
        assert_eq!(info.session_id, "s1");
    }

    struct MockApprovalHarness {
        ack_result: bool,
        respond_result: usize,
    }

    #[async_trait]
    impl AgentHarness for MockApprovalHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
            let (_tx, rx) = mpsc::channel(1);
            Ok(rx)
        }

        async fn ack_approval(
            &self,
            _session_id: &str,
            _request_id: &str,
        ) -> Result<bool, HarnessError> {
            Ok(self.ack_result)
        }

        async fn respond_approval(
            &self,
            _session_id: &str,
            _request_id: &str,
            _choice: &str,
            _reason: Option<&str>,
        ) -> Result<usize, HarnessError> {
            Ok(self.respond_result)
        }
    }

    #[tokio::test]
    async fn multi_harness_forwards_approval_methods_to_hermes_gateway() {
        let multi = MultiHarness::new(vec![
            ("stdio_cli".into(), Box::new(MockHarness)),
            (
                "hermes_gateway".into(),
                Box::new(MockApprovalHarness {
                    ack_result: true,
                    respond_result: 2,
                }),
            ),
        ]);

        assert_eq!(multi.ack_approval("s1", "r1").await.unwrap(), true);
        assert_eq!(
            multi
                .respond_approval("s1", "r1", "once", None)
                .await
                .unwrap(),
            2
        );

        // Falls back to first harness when hermes_gateway is absent.
        let without_hermes = MultiHarness::new(vec![(
            "custom".into(),
            Box::new(MockApprovalHarness {
                ack_result: false,
                respond_result: 1,
            }),
        )]);
        assert_eq!(without_hermes.ack_approval("s1", "r1").await.unwrap(), false);
        assert_eq!(
            without_hermes
                .respond_approval("s1", "r1", "deny", Some("no"))
                .await
                .unwrap(),
            1
        );
    }
}
