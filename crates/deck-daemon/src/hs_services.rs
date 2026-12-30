use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use deck_core::{ArbiterDecision, FloorState};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::{RwLock, Semaphore};

const DEFAULT_DECIDE_MODEL: &str = "hs-decide-1-flash";
const DEFAULT_RETAIN_THRESHOLD: f64 = 0.50;
const DEFAULT_EMBED_TIMEOUT_MS: u64 = 200;
const DEFAULT_RERANK_TIMEOUT_MS: u64 = 250;
const DEFAULT_DECIDE_TIMEOUT_MS: u64 = 5000;
const MAX_CONCURRENT_BACKGROUND_TASKS: usize = 4;
const MAX_RETAIN_TEXT_CHARS: usize = 2000;
const MAX_TRIAGE_SUMMARY_CHARS: usize = 2000;
const MAX_TRIAGE_FACTS: usize = 16;
const MAX_TRIAGE_FACT_CHARS: usize = 300;
const MAX_EMBED_RERANK_CHARS: usize = 4000;

const VALID_BANK_SCOPES: &[&str] = &["personal", "home", "project", "skip"];
const VALID_DELIVERIES: &[&str] = &[
    "speak_now",
    "wait_for_active_window",
    "silent_ntfy",
    "drop_stale",
];

fn truncate_utf8(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn env_opt_url(key: &str) -> Option<String> {
    let raw = std::env::var(key).ok()?;
    let trimmed = raw.trim().trim_end_matches('/');
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn env_opt_secret(key: &str) -> Option<String> {
    let raw = std::env::var(key).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn env_u64_or(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn env_threshold_or(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(default)
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone)]
pub struct HsConfig {
    pub embed_url: Option<String>,
    pub rerank_url: Option<String>,
    pub decide_url: Option<String>,
    pub api_key: Option<String>,
    pub decide_model: String,
    pub retain_threshold: f64,
    pub embed_timeout_ms: u64,
    pub rerank_timeout_ms: u64,
    pub decide_timeout_ms: u64,
}

impl std::fmt::Debug for HsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HsConfig")
            .field("embed_url", &self.embed_url)
            .field("rerank_url", &self.rerank_url)
            .field("decide_url", &self.decide_url)
            .field("api_key_configured", &self.api_key.is_some())
            .field("decide_model", &self.decide_model)
            .field("retain_threshold", &self.retain_threshold)
            .field("embed_timeout_ms", &self.embed_timeout_ms)
            .field("rerank_timeout_ms", &self.rerank_timeout_ms)
            .field("decide_timeout_ms", &self.decide_timeout_ms)
            .finish()
    }
}

impl Default for HsConfig {
    #[allow(dead_code)]
    fn default() -> Self {
        Self {
            embed_url: None,
            rerank_url: None,
            decide_url: None,
            api_key: None,
            decide_model: DEFAULT_DECIDE_MODEL.to_string(),
            retain_threshold: DEFAULT_RETAIN_THRESHOLD,
            embed_timeout_ms: DEFAULT_EMBED_TIMEOUT_MS,
            rerank_timeout_ms: DEFAULT_RERANK_TIMEOUT_MS,
            decide_timeout_ms: DEFAULT_DECIDE_TIMEOUT_MS,
        }
    }
}

impl HsConfig {
    pub fn from_env() -> Self {
        let decide_model = std::env::var("DECK_HS_DECIDE_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_DECIDE_MODEL.to_string());

        Self {
            embed_url: env_opt_url("DECK_HS_EMBED_URL"),
            rerank_url: env_opt_url("DECK_HS_RERANK_URL"),
            decide_url: env_opt_url("DECK_HS_DECIDE_URL"),
            api_key: env_opt_secret("DECK_HS_API_KEY"),
            decide_model,
            retain_threshold: env_threshold_or("DECK_HS_RETAIN_THRESHOLD", DEFAULT_RETAIN_THRESHOLD),
            embed_timeout_ms: env_u64_or("DECK_HS_EMBED_TIMEOUT_MS", DEFAULT_EMBED_TIMEOUT_MS),
            rerank_timeout_ms: env_u64_or("DECK_HS_RERANK_TIMEOUT_MS", DEFAULT_RERANK_TIMEOUT_MS),
            decide_timeout_ms: env_u64_or("DECK_HS_DECIDE_TIMEOUT_MS", DEFAULT_DECIDE_TIMEOUT_MS),
        }
    }

    pub fn status_view(&self) -> HsConfigStatus {
        HsConfigStatus {
            embed_url: self.embed_url.clone(),
            rerank_url: self.rerank_url.clone(),
            decide_url: self.decide_url.clone(),
            api_key_configured: self.api_key.is_some(),
            decide_model: self.decide_model.clone(),
            retain_threshold: self.retain_threshold,
            embed_timeout_ms: self.embed_timeout_ms,
            rerank_timeout_ms: self.rerank_timeout_ms,
            decide_timeout_ms: self.decide_timeout_ms,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HsConfigStatus {
    pub embed_url: Option<String>,
    pub rerank_url: Option<String>,
    pub decide_url: Option<String>,
    pub api_key_configured: bool,
    pub decide_model: String,
    pub retain_threshold: f64,
    pub embed_timeout_ms: u64,
    pub rerank_timeout_ms: u64,
    pub decide_timeout_ms: u64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResult {
    pub index: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecideAnswer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        #[serde(default)]
        confidence: Option<f64>,
        #[serde(default)]
        probabilities: Option<BTreeMap<String, f64>>,
    },
    Score {
        score: f64,
        #[serde(default)]
        confidence: Option<f64>,
        #[serde(default)]
        legend: Option<Value>,
        #[serde(default)]
        probabilities: Option<BTreeMap<String, f64>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecideUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecideResponse {
    pub model: String,
    pub answers: BTreeMap<String, DecideAnswer>,
    #[serde(default)]
    pub usage: Option<DecideUsage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RetainHygieneRecord {
    pub ts: f64,
    pub worth_remembering_noul: f64,
    pub should_retain: bool,
    pub bank_scope: String,
    pub bank_confidence: Option<f64>,
    pub user_chars: usize,
    pub assistant_chars: usize,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReasonerTriageRecord {
    pub ts: f64,
    pub job_id: String,
    pub topic_epoch: u64,
    pub sync_decision: ArbiterDecision,
    pub floor_state: FloorState,
    pub delivery: String,
    pub delivery_confidence: Option<f64>,
    pub urgency_score: f64,
    pub urgency_confidence: Option<f64>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HsStatusResponse {
    pub config: HsConfigStatus,
    pub last_retain_hygiene: Option<RetainHygieneRecord>,
    pub last_reasoner_triage: Option<ReasonerTriageRecord>,
}

pub struct HsServicesClient {
    config: HsConfig,
    http: reqwest::Client,
    retain_seq: AtomicU64,
    triage_seq: AtomicU64,
    bg_permits: Arc<Semaphore>,
    last_retain_hygiene: RwLock<(u64, Option<RetainHygieneRecord>)>,
    last_reasoner_triage: RwLock<(u64, Option<ReasonerTriageRecord>)>,
}

impl HsServicesClient {
    pub fn from_env() -> Self {
        Self::new(HsConfig::from_env())
    }

    pub fn new(config: HsConfig) -> Self {
        let mut default_headers = HeaderMap::new();
        if let Some(ref key) = config.api_key {
            let bearer = format!("Bearer {key}");
            if let Ok(mut val) = HeaderValue::from_str(&bearer) {
                val.set_sensitive(true);
                default_headers.insert(AUTHORIZATION, val);
            } else {
                tracing::warn!("DECK_HS_API_KEY contains invalid header characters; ignoring header");
            }
        }

        let http = reqwest::Client::builder()
            .pool_max_idle_per_host(4)
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_keepalive(Duration::from_secs(60))
            .default_headers(default_headers)
            .build()
            .unwrap_or_else(|err| {
                tracing::warn!(error = %err, "failed to build keep-alive reqwest client for hs_services");
                reqwest::Client::new()
            });

        Self {
            config,
            http,
            retain_seq: AtomicU64::new(0),
            triage_seq: AtomicU64::new(0),
            bg_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_BACKGROUND_TASKS)),
            last_retain_hygiene: RwLock::new((0, None)),
            last_reasoner_triage: RwLock::new((0, None)),
        }
    }

    pub fn config(&self) -> &HsConfig {
        &self.config
    }

    pub async fn status(&self) -> HsStatusResponse {
        HsStatusResponse {
            config: self.config.status_view(),
            last_retain_hygiene: self.last_retain_hygiene.read().await.1.clone(),
            last_reasoner_triage: self.last_reasoner_triage.read().await.1.clone(),
        }
    }

    #[allow(dead_code)]
    pub async fn embed(&self, text: &str) -> Option<Vec<f32>> {
        let base_url = self.config.embed_url.as_deref()?;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let bounded = truncate_utf8(trimmed, MAX_EMBED_RERANK_CHARS);
        let url = format!("{base_url}/embed");
        let resp = self
            .http
            .post(&url)
            .timeout(Duration::from_millis(self.config.embed_timeout_ms))
            .json(&json!({ "inputs": bounded }))
            .send()
            .await
            .map_err(|err| {
                tracing::debug!(url = %url, error = %err, "hs-embed request failed");
            })
            .ok()?;

        if !resp.status().is_success() {
            tracing::debug!(url = %url, status = %resp.status(), "hs-embed non-2xx response");
            return None;
        }

        let rows: Vec<Vec<f32>> = resp
            .json()
            .await
            .map_err(|err| {
                tracing::debug!(url = %url, error = %err, "hs-embed decode failed");
            })
            .ok()?;

        rows.into_iter().next().filter(|v| !v.is_empty())
    }

    #[allow(dead_code)]
    pub async fn rerank(&self, query: &str, texts: &[String]) -> Option<Vec<RerankResult>> {
        let base_url = self.config.rerank_url.as_deref()?;
        let trimmed_query = query.trim();
        if trimmed_query.is_empty() || texts.is_empty() {
            return None;
        }
        let bounded_query = truncate_utf8(trimmed_query, MAX_EMBED_RERANK_CHARS);
        let bounded_texts: Vec<&str> = texts
            .iter()
            .map(|t| truncate_utf8(t.trim(), MAX_EMBED_RERANK_CHARS))
            .collect();
        let url = format!("{base_url}/rerank");
        let resp = self
            .http
            .post(&url)
            .timeout(Duration::from_millis(self.config.rerank_timeout_ms))
            .json(&json!({ "query": bounded_query, "texts": bounded_texts }))
            .send()
            .await
            .map_err(|err| {
                tracing::debug!(url = %url, error = %err, "hs-rerank request failed");
            })
            .ok()?;

        if !resp.status().is_success() {
            tracing::debug!(url = %url, status = %resp.status(), "hs-rerank non-2xx response");
            return None;
        }

        let mut results = resp
            .json::<Vec<RerankResult>>()
            .await
            .map_err(|err| {
                tracing::debug!(url = %url, error = %err, "hs-rerank decode failed");
            })
            .ok()?;
        results.retain(|r| r.index < texts.len() && r.score.is_finite());
        Some(results)
    }

    pub async fn decide(
        &self,
        state: &str,
        questions: Map<String, Value>,
    ) -> Option<DecideResponse> {
        let base_url = self.config.decide_url.as_deref()?;
        if state.trim().is_empty() || questions.is_empty() {
            return None;
        }
        let url = format!("{base_url}/v1/systemone");
        let payload = json!({
            "model": self.config.decide_model,
            "state": state,
            "questions": questions,
        });

        let resp = self
            .http
            .post(&url)
            .timeout(Duration::from_millis(self.config.decide_timeout_ms))
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                tracing::debug!(url = %url, error = %err, "hs-decide request failed");
            })
            .ok()?;

        if !resp.status().is_success() {
            tracing::debug!(url = %url, status = %resp.status(), "hs-decide non-2xx response");
            return None;
        }

        resp.json::<DecideResponse>()
            .await
            .map_err(|err| {
                tracing::debug!(url = %url, error = %err, "hs-decide decode failed");
            })
            .ok()
    }

    pub fn spawn_retain_hygiene(
        self: &Arc<Self>,
        user_text: Option<String>,
        assistant_text: String,
    ) {
        if self.config.decide_url.is_none() || assistant_text.trim().is_empty() {
            return;
        }
        let Ok(permit) = Arc::clone(&self.bg_permits).try_acquire_owned() else {
            tracing::debug!("dropping hs-decide retain hygiene task: concurrency limit reached");
            return;
        };
        let seq = self.retain_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = unix_now_f64();
        let client = Arc::clone(self);
        tokio::spawn(async move {
            let _permit = permit;
            let _ = client
                .evaluate_retain_hygiene_with_meta(seq, ts, user_text.as_deref(), &assistant_text)
                .await;
        });
    }

    #[cfg(test)]
    pub async fn evaluate_retain_hygiene(
        &self,
        user_text: Option<&str>,
        assistant_text: &str,
    ) -> Option<RetainHygieneRecord> {
        let seq = self.retain_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = unix_now_f64();
        self.evaluate_retain_hygiene_with_meta(seq, ts, user_text, assistant_text)
            .await
    }

    async fn evaluate_retain_hygiene_with_meta(
        &self,
        seq: u64,
        ts: f64,
        user_text: Option<&str>,
        assistant_text: &str,
    ) -> Option<RetainHygieneRecord> {
        let started = Instant::now();
        let user_trimmed = user_text.map(str::trim).unwrap_or("");
        let assistant_trimmed = assistant_text.trim();
        if assistant_trimmed.is_empty() {
            return None;
        }
        let user_chars = user_trimmed.chars().count();
        let assistant_chars = assistant_trimmed.chars().count();
        let user_bounded = truncate_utf8(user_trimmed, MAX_RETAIN_TEXT_CHARS);
        let assistant_bounded = truncate_utf8(assistant_trimmed, MAX_RETAIN_TEXT_CHARS);

        let state = if user_bounded.is_empty() {
            format!("Assistant reply: {assistant_bounded}")
        } else {
            format!("User: {user_bounded}\nAssistant: {assistant_bounded}")
        };

        let mut questions = Map::new();
        questions.insert(
            "worth_remembering".to_string(),
            json!({
                "type": "noul",
                "instructions": "Does this completed voice turn contain durable facts, preferences, decisions, or tasks worth storing in long-term memory?",
                "criteria": {
                    "true": "Contains durable user preferences, facts, commitments, home state changes, or project decisions worth recalling later.",
                    "false": "Ephemeral chitchat, greetings, simple acknowledgments, or transient status with no lasting value."
                }
            }),
        );
        questions.insert(
            "bank_scope".to_string(),
            json!({
                "type": "choice",
                "instructions": "Which memory bank best matches this turn?",
                "criteria": {
                    "personal": "Personal preferences, habits, reminders, or individual facts.",
                    "home": "Smart home devices, rooms, schedules, or household routines.",
                    "project": "Engineering, software, coding, or work project facts and decisions.",
                    "skip": "Nothing durable worth retaining in any memory bank."
                }
            }),
        );

        let response = self.decide(&state, questions).await?;
        let worth_remembering_noul = match response.answers.get("worth_remembering") {
            Some(DecideAnswer::Noul { noul })
                if noul.is_finite() && (0.0..=1.0).contains(noul) =>
            {
                *noul
            }
            _ => return None,
        };
        let (bank_scope, bank_confidence) = match response.answers.get("bank_scope") {
            Some(DecideAnswer::Choice {
                choice, confidence, ..
            }) if VALID_BANK_SCOPES.contains(&choice.as_str()) => (choice.clone(), *confidence),
            _ => return None,
        };

        let should_retain =
            worth_remembering_noul >= self.config.retain_threshold && bank_scope != "skip";
        let latency_ms = started.elapsed().as_millis() as u64;

        let record = RetainHygieneRecord {
            ts,
            worth_remembering_noul,
            should_retain,
            bank_scope,
            bank_confidence,
            user_chars,
            assistant_chars,
            latency_ms,
        };

        tracing::info!(
            worth_remembering_noul = record.worth_remembering_noul,
            should_retain = record.should_retain,
            bank_scope = %record.bank_scope,
            bank_confidence = ?record.bank_confidence,
            latency_ms = record.latency_ms,
            "hs-decide retain hygiene evaluated"
        );

        let mut guard = self.last_retain_hygiene.write().await;
        if seq > guard.0 {
            *guard = (seq, Some(record.clone()));
        }
        Some(record)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_reasoner_triage(
        self: &Arc<Self>,
        job_id: String,
        topic_epoch: u64,
        sync_decision: ArbiterDecision,
        floor_state: FloorState,
        summary: String,
        facts: Vec<String>,
    ) {
        if self.config.decide_url.is_none() || sync_decision == ArbiterDecision::Discarded {
            return;
        }
        let Ok(permit) = Arc::clone(&self.bg_permits).try_acquire_owned() else {
            tracing::debug!("dropping hs-decide reasoner triage task: concurrency limit reached");
            return;
        };
        let seq = self.triage_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = unix_now_f64();
        let client = Arc::clone(self);
        tokio::spawn(async move {
            let _permit = permit;
            let _ = client
                .evaluate_reasoner_triage_with_meta(
                    seq,
                    ts,
                    job_id,
                    topic_epoch,
                    sync_decision,
                    floor_state,
                    &summary,
                    &facts,
                )
                .await;
        });
    }

    #[cfg(test)]
    pub async fn evaluate_reasoner_triage(
        &self,
        job_id: String,
        topic_epoch: u64,
        sync_decision: ArbiterDecision,
        floor_state: FloorState,
        summary: &str,
        facts: &[String],
    ) -> Option<ReasonerTriageRecord> {
        if sync_decision == ArbiterDecision::Discarded {
            return None;
        }
        let seq = self.triage_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = unix_now_f64();
        self.evaluate_reasoner_triage_with_meta(
            seq,
            ts,
            job_id,
            topic_epoch,
            sync_decision,
            floor_state,
            summary,
            facts,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn evaluate_reasoner_triage_with_meta(
        &self,
        seq: u64,
        ts: f64,
        job_id: String,
        topic_epoch: u64,
        sync_decision: ArbiterDecision,
        floor_state: FloorState,
        summary: &str,
        facts: &[String],
    ) -> Option<ReasonerTriageRecord> {
        if sync_decision == ArbiterDecision::Discarded {
            return None;
        }
        let started = Instant::now();
        let summary_bounded = truncate_utf8(summary.trim(), MAX_TRIAGE_SUMMARY_CHARS);
        let bounded_facts: Vec<&str> = facts
            .iter()
            .take(MAX_TRIAGE_FACTS)
            .map(|f| truncate_utf8(f.trim(), MAX_TRIAGE_FACT_CHARS))
            .filter(|f| !f.is_empty())
            .collect();
        let facts_line = if bounded_facts.is_empty() {
            String::new()
        } else {
            format!("\nFacts: {}", bounded_facts.join("; "))
        };
        let state = format!(
            "Job: {job_id}\nTopic epoch: {topic_epoch}\nFloor state: {floor_state:?}\nSync arbiter decision: {sync_decision:?}\nSummary: {summary_bounded}{facts_line}"
        );

        let mut questions = Map::new();
        questions.insert(
            "delivery".to_string(),
            json!({
                "type": "choice",
                "instructions": "How should this background reasoner update be delivered to the user?",
                "criteria": {
                    "speak_now": "Speak aloud immediately because it directly answers an active or grace-window turn and is timely.",
                    "wait_for_active_window": "Hold until the next active listening window or natural pause before speaking.",
                    "silent_ntfy": "Deliver silently as a notification rather than interrupting via voice.",
                    "drop_stale": "Drop as stale or superseded without surfacing to the user."
                }
            }),
        );
        questions.insert(
            "urgency".to_string(),
            json!({
                "type": "score",
                "instructions": "How urgent is this background reasoner update?",
                "criteria": [
                    "Low urgency background update",
                    "Routine helpful information",
                    "Time-sensitive update worth surfacing soon",
                    "Critical urgent update requiring immediate delivery"
                ]
            }),
        );

        let response = self.decide(&state, questions).await?;
        let (delivery, delivery_confidence) = match response.answers.get("delivery") {
            Some(DecideAnswer::Choice {
                choice, confidence, ..
            }) if VALID_DELIVERIES.contains(&choice.as_str()) => (choice.clone(), *confidence),
            _ => return None,
        };
        let (urgency_score, urgency_confidence) = match response.answers.get("urgency") {
            Some(DecideAnswer::Score {
                score, confidence, ..
            }) if score.is_finite() && (0.0..=3.0).contains(score) => (*score, *confidence),
            _ => return None,
        };
        let latency_ms = started.elapsed().as_millis() as u64;

        let record = ReasonerTriageRecord {
            ts,
            job_id,
            topic_epoch,
            sync_decision,
            floor_state,
            delivery,
            delivery_confidence,
            urgency_score,
            urgency_confidence,
            latency_ms,
        };

        tracing::info!(
            job_id = %record.job_id,
            topic_epoch = record.topic_epoch,
            sync_decision = ?record.sync_decision,
            floor_state = ?record.floor_state,
            delivery = %record.delivery,
            delivery_confidence = ?record.delivery_confidence,
            urgency_score = record.urgency_score,
            urgency_confidence = ?record.urgency_confidence,
            latency_ms = record.latency_ms,
            "hs-decide reasoner triage evaluated"
        );

        let mut guard = self.last_reasoner_triage.write().await;
        if seq > guard.0 {
            *guard = (seq, Some(record.clone()));
        }
        Some(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::State;
    use axum::http::HeaderMap as AxumHeaders;
    use axum::routing::post;
    use axum::{Json, Router};
    use std::sync::Mutex;
    use tokio::net::TcpListener;

    #[derive(Default)]
    struct MockState {
        last_auth: Mutex<Option<String>>,
        last_decide_body: Mutex<Option<Value>>,
        last_embed_body: Mutex<Option<Value>>,
        last_rerank_body: Mutex<Option<Value>>,
    }

    async fn spawn_mock_server() -> (String, Arc<MockState>) {
        let state = Arc::new(MockState::default());
        let app = Router::new()
            .route(
                "/embed",
                post(
                    |State(st): State<Arc<MockState>>,
                     headers: AxumHeaders,
                     Json(body): Json<Value>| async move {
                        *st.last_auth.lock().unwrap() = headers
                            .get(AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(ToOwned::to_owned);
                        *st.last_embed_body.lock().unwrap() = Some(body);
                        Json(json!([[0.1, 0.2, 0.3]]))
                    },
                ),
            )
            .route(
                "/rerank",
                post(
                    |State(st): State<Arc<MockState>>,
                     headers: AxumHeaders,
                     Json(body): Json<Value>| async move {
                        *st.last_auth.lock().unwrap() = headers
                            .get(AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(ToOwned::to_owned);
                        *st.last_rerank_body.lock().unwrap() = Some(body);
                        Json(json!([
                            { "index": 1, "score": 0.91 },
                            { "index": 0, "score": 0.42 }
                        ]))
                    },
                ),
            )
            .route(
                "/v1/systemone",
                post(
                    |State(st): State<Arc<MockState>>,
                     headers: AxumHeaders,
                     Json(body): Json<Value>| async move {
                        *st.last_auth.lock().unwrap() = headers
                            .get(AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(ToOwned::to_owned);
                        *st.last_decide_body.lock().unwrap() = Some(body.clone());
                        let questions = body["questions"].as_object().expect("questions must be object");
                        let mut answers = Map::new();
                        if questions.contains_key("worth_remembering") {
                            answers.insert(
                                "worth_remembering".to_string(),
                                json!({ "type": "noul", "noul": 0.87 }),
                            );
                        }
                        if questions.contains_key("bank_scope") {
                            answers.insert(
                                "bank_scope".to_string(),
                                json!({
                                    "type": "choice",
                                    "choice": "home",
                                    "confidence": 0.92,
                                    "probabilities": { "home": 0.92, "personal": 0.05, "project": 0.02, "skip": 0.01 }
                                }),
                            );
                        }
                        if questions.contains_key("delivery") {
                            answers.insert(
                                "delivery".to_string(),
                                json!({
                                    "type": "choice",
                                    "choice": "wait_for_active_window",
                                    "confidence": 0.78,
                                    "probabilities": {
                                        "speak_now": 0.12,
                                        "wait_for_active_window": 0.78,
                                        "silent_ntfy": 0.08,
                                        "drop_stale": 0.02
                                    }
                                }),
                            );
                        }
                        if questions.contains_key("urgency") {
                            answers.insert(
                                "urgency".to_string(),
                                json!({
                                    "type": "score",
                                    "score": 1.8,
                                    "confidence": 0.74,
                                    "legend": { "0": "low", "1": "routine", "2": "soon", "3": "critical" },
                                    "probabilities": { "0": 0.05, "1": 0.25, "2": 0.65, "3": 0.05 }
                                }),
                            );
                        }
                        Json(json!({
                            "model": "hs-decide-1-flash",
                            "answers": answers,
                            "usage": { "input_tokens": 176, "output_tokens": 0 }
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&state));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), state)
    }

    #[test]
    fn config_debug_redacts_api_key_and_status_omits_it() {
        let cfg = HsConfig {
            embed_url: Some("https://embed.local".into()),
            api_key: Some("super-secret-token".into()),
            ..HsConfig::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-token"));
        assert!(dbg.contains("api_key_configured: true"));

        let status = serde_json::to_value(cfg.status_view()).unwrap();
        assert_eq!(status["api_key_configured"], true);
        assert!(!status.to_string().contains("super-secret-token"));
    }

    #[tokio::test]
    async fn embed_rerank_and_unconfigured_degrade_gracefully() {
        let empty = HsServicesClient::new(HsConfig::default());
        assert!(empty.embed("hello").await.is_none());
        assert!(empty.rerank("q", &["a".into()]).await.is_none());
        assert!(empty
            .evaluate_retain_hygiene(Some("hi"), "hello")
            .await
            .is_none());

        let (base_url, mock) = spawn_mock_server().await;
        let client = HsServicesClient::new(HsConfig {
            embed_url: Some(base_url.clone()),
            rerank_url: Some(base_url),
            api_key: Some("test-key".into()),
            ..HsConfig::default()
        });

        let vec = client.embed("turn on kitchen light").await.unwrap();
        assert_eq!(vec, vec![0.1, 0.2, 0.3]);
        assert_eq!(
            mock.last_auth.lock().unwrap().as_deref(),
            Some("Bearer test-key")
        );
        assert_eq!(
            mock.last_embed_body.lock().unwrap().as_ref().unwrap()["inputs"],
            "turn on kitchen light"
        );

        let ranked = client
            .rerank("kitchen light", &["bedroom".into(), "kitchen".into()])
            .await
            .unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].index, 1);
        assert!((ranked[0].score - 0.91).abs() < 1e-6);
    }

    #[tokio::test]
    async fn retain_hygiene_and_reasoner_triage_use_exact_systemone_schema() {
        let (base_url, mock) = spawn_mock_server().await;
        let client = HsServicesClient::new(HsConfig {
            decide_url: Some(base_url),
            retain_threshold: 0.50,
            ..HsConfig::default()
        });

        let retain = client
            .evaluate_retain_hygiene(
                Some("Always dim the living room lights at 9pm"),
                "Got it, I'll remember that preference.",
            )
            .await
            .unwrap();
        assert!(retain.should_retain);
        assert_eq!(retain.bank_scope, "home");
        assert!((retain.worth_remembering_noul - 0.87).abs() < 1e-6);

        let body = mock.last_decide_body.lock().unwrap().clone().unwrap();
        assert_eq!(body["model"], "hs-decide-1-flash");
        assert!(body["questions"].is_object());
        assert_eq!(body["questions"]["worth_remembering"]["type"], "noul");
        assert!(body["questions"]["worth_remembering"]["criteria"].is_object());
        assert_eq!(body["questions"]["bank_scope"]["type"], "choice");
        assert!(body["questions"]["bank_scope"]["criteria"].is_object());

        // Discarded updates are skipped completely
        assert!(client
            .evaluate_reasoner_triage(
                "job-old".into(),
                1,
                ArbiterDecision::Discarded,
                FloorState::Dormant,
                "stale",
                &[],
            )
            .await
            .is_none());

        let triage = client
            .evaluate_reasoner_triage(
                "job-42".into(),
                3,
                ArbiterDecision::Queued,
                FloorState::Thinking,
                "Laundry finishes in 5 minutes",
                &["washer state: spinning".into()],
            )
            .await
            .unwrap();
        assert_eq!(triage.delivery, "wait_for_active_window");
        assert!((triage.urgency_score - 1.8).abs() < 1e-6);

        let triage_body = mock.last_decide_body.lock().unwrap().clone().unwrap();
        assert!(triage_body["questions"].is_object());
        assert_eq!(triage_body["questions"]["delivery"]["type"], "choice");
        assert_eq!(triage_body["questions"]["urgency"]["type"], "score");
        assert_eq!(
            triage_body["questions"]["urgency"]["criteria"]
                .as_array()
                .unwrap()
                .len(),
            4
        );

        let status = client.status().await;
        assert!(status.last_retain_hygiene.is_some());
        assert!(status.last_reasoner_triage.is_some());
    }

    #[tokio::test]
    async fn timeout_degrades_gracefully_to_none() {
        let app = Router::new().route(
            "/embed",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(250)).await;
                Json(json!([[0.1]]))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = HsServicesClient::new(HsConfig {
            embed_url: Some(format!("http://{addr}")),
            embed_timeout_ms: 40,
            ..HsConfig::default()
        });
        assert!(client.embed("slow query").await.is_none());
    }

    #[tokio::test]
    async fn non_2xx_empty_embed_and_invalid_rerank_entries_handled() {
        let app = Router::new()
            .route(
                "/embed",
                post(|| async { Json(json!([[]])) }),
            )
            .route(
                "/rerank",
                post(|| async {
                    Json(json!([
                        { "index": 0, "score": 0.5 },
                        { "index": 9, "score": 0.99 },
                        { "index": 1, "score": "bad" }
                    ]))
                }),
            )
            .route(
                "/v1/systemone",
                post(|| async { axum::http::StatusCode::BAD_GATEWAY }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = HsServicesClient::new(HsConfig {
            embed_url: Some(format!("http://{addr}")),
            rerank_url: Some(format!("http://{addr}")),
            decide_url: Some(format!("http://{addr}")),
            ..HsConfig::default()
        });

        // Empty embed row `[[]]` returns None
        assert!(client.embed("hello").await.is_none());

        // Non-2xx decide returns None
        assert!(client
            .evaluate_retain_hygiene(Some("u"), "a")
            .await
            .is_none());

        // Separate server with valid rerank JSON including out-of-bounds index
        let rerank_app = Router::new().route(
            "/rerank",
            post(|| async {
                Json(json!([
                    { "index": 0, "score": 0.42 },
                    { "index": 5, "score": 0.99 }
                ]))
            }),
        );
        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener2, rerank_app).await;
        });
        let client2 = HsServicesClient::new(HsConfig {
            rerank_url: Some(format!("http://{addr2}")),
            ..HsConfig::default()
        });
        let ranked = client2.rerank("q", &["only one".into()]).await.unwrap();
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].index, 0);

        // Non-2xx embed/rerank
        let err_app = Router::new()
            .route(
                "/embed",
                post(|| async { axum::http::StatusCode::INTERNAL_SERVER_ERROR }),
            )
            .route(
                "/rerank",
                post(|| async { axum::http::StatusCode::SERVICE_UNAVAILABLE }),
            );
        let listener3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr3 = listener3.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener3, err_app).await;
        });
        let client3 = HsServicesClient::new(HsConfig {
            embed_url: Some(format!("http://{addr3}")),
            rerank_url: Some(format!("http://{addr3}")),
            ..HsConfig::default()
        });
        assert!(client3.embed("x").await.is_none());
        assert!(client3.rerank("q", &["a".into()]).await.is_none());
    }

    #[tokio::test]
    async fn validates_bank_scope_delivery_ranges_and_should_retain_false() {
        let app = Router::new().route(
            "/v1/systemone",
            post(|Json(body): Json<Value>| async move {
                let state_str = body["state"].as_str().unwrap_or("");
                let answers = if state_str.contains("BAD_SCOPE") {
                    json!({
                        "worth_remembering": { "type": "noul", "noul": 0.9 },
                        "bank_scope": { "type": "choice", "choice": "unknown_bank" }
                    })
                } else if state_str.contains("BAD_NOUL") {
                    json!({
                        "worth_remembering": { "type": "noul", "noul": 1.5 },
                        "bank_scope": { "type": "choice", "choice": "home" }
                    })
                } else if state_str.contains("LOW_SCORE") {
                    json!({
                        "worth_remembering": { "type": "noul", "noul": 0.2 },
                        "bank_scope": { "type": "choice", "choice": "home" }
                    })
                } else if state_str.contains("SKIP_SCOPE") {
                    json!({
                        "worth_remembering": { "type": "noul", "noul": 0.95 },
                        "bank_scope": { "type": "choice", "choice": "skip" }
                    })
                } else if state_str.contains("BAD_DELIVERY") {
                    json!({
                        "delivery": { "type": "choice", "choice": "yell_loudly" },
                        "urgency": { "type": "score", "score": 1.0 }
                    })
                } else {
                    json!({
                        "delivery": { "type": "choice", "choice": "speak_now" },
                        "urgency": { "type": "score", "score": 4.2 }
                    })
                };
                Json(json!({ "model": "hs-decide-1-flash", "answers": answers }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = HsServicesClient::new(HsConfig {
            decide_url: Some(format!("http://{addr}")),
            retain_threshold: 0.50,
            ..HsConfig::default()
        });

        assert!(client
            .evaluate_retain_hygiene(None, "BAD_SCOPE")
            .await
            .is_none());
        assert!(client
            .evaluate_retain_hygiene(None, "BAD_NOUL")
            .await
            .is_none());

        let low = client
            .evaluate_retain_hygiene(None, "LOW_SCORE")
            .await
            .unwrap();
        assert!(!low.should_retain);

        let skip = client
            .evaluate_retain_hygiene(None, "SKIP_SCOPE")
            .await
            .unwrap();
        assert!(!skip.should_retain);
        assert_eq!(skip.bank_scope, "skip");

        assert!(client
            .evaluate_reasoner_triage(
                "j1".into(),
                1,
                ArbiterDecision::Queued,
                FloorState::Thinking,
                "BAD_DELIVERY",
                &[],
            )
            .await
            .is_none());
        assert!(client
            .evaluate_reasoner_triage(
                "j2".into(),
                1,
                ArbiterDecision::Queued,
                FloorState::Thinking,
                "BAD_URGENCY",
                &[],
            )
            .await
            .is_none());
    }

    #[test]
    fn truncate_utf8_respects_char_boundaries() {
        let s = "hello 你好🌍world";
        assert_eq!(truncate_utf8(s, 0), "");
        assert_eq!(truncate_utf8(s, 5), "hello");
        assert_eq!(truncate_utf8(s, 8), "hello 你好");
        assert_eq!(truncate_utf8(s, 9), "hello 你好🌍");
        assert_eq!(truncate_utf8(s, 100), s);
    }

    #[tokio::test]
    async fn retain_truncates_payload_but_preserves_original_char_counts() {
        let (base_url, mock) = spawn_mock_server().await;
        let client = HsServicesClient::new(HsConfig {
            decide_url: Some(base_url),
            ..HsConfig::default()
        });
        let long_user = "你".repeat(2500);
        let long_assistant = "a".repeat(2400);
        let rec = client
            .evaluate_retain_hygiene(Some(&long_user), &long_assistant)
            .await
            .unwrap();
        assert_eq!(rec.user_chars, 2500);
        assert_eq!(rec.assistant_chars, 2400);

        let body = mock.last_decide_body.lock().unwrap().clone().unwrap();
        let state_str = body["state"].as_str().unwrap();
        assert!(state_str.chars().count() < 4100);
    }

    #[tokio::test]
    async fn out_of_order_seq_does_not_overwrite_newer_record() {
        let app = Router::new().route(
            "/v1/systemone",
            post(|Json(body): Json<Value>| async move {
                let state_str = body["state"].as_str().unwrap_or("");
                if state_str.contains("SLOW") {
                    tokio::time::sleep(Duration::from_millis(80)).await;
                }
                Json(json!({
                    "model": "hs-decide-1-flash",
                    "answers": {
                        "worth_remembering": { "type": "noul", "noul": 0.8 },
                        "bank_scope": {
                            "type": "choice",
                            "choice": if state_str.contains("SLOW") { "home" } else { "project" }
                        },
                        "delivery": {
                            "type": "choice",
                            "choice": if state_str.contains("SLOW") { "silent_ntfy" } else { "speak_now" }
                        },
                        "urgency": { "type": "score", "score": 1.5 }
                    }
                }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = Arc::new(HsServicesClient::new(HsConfig {
            decide_url: Some(format!("http://{addr}")),
            ..HsConfig::default()
        }));

        // seq=1 (slow) starts before seq=2 (fast); seq=2 finishes first, seq=1 must NOT overwrite
        let c1 = Arc::clone(&client);
        let t1 = tokio::spawn(async move {
            c1.evaluate_retain_hygiene_with_meta(1, 100.0, None, "SLOW")
                .await
        });
        let c2 = Arc::clone(&client);
        let t2 = tokio::spawn(async move {
            c2.evaluate_retain_hygiene_with_meta(2, 200.0, None, "FAST")
                .await
        });
        let _ = tokio::join!(t1, t2);
        let status = client.status().await;
        let retain = status.last_retain_hygiene.unwrap();
        assert_eq!(retain.bank_scope, "project");
        assert!((retain.ts - 200.0).abs() < 1e-6);

        let c3 = Arc::clone(&client);
        let t3 = tokio::spawn(async move {
            c3.evaluate_reasoner_triage_with_meta(
                1,
                100.0,
                "job-slow".into(),
                1,
                ArbiterDecision::Queued,
                FloorState::Thinking,
                "SLOW",
                &[],
            )
            .await
        });
        let c4 = Arc::clone(&client);
        let t4 = tokio::spawn(async move {
            c4.evaluate_reasoner_triage_with_meta(
                2,
                200.0,
                "job-fast".into(),
                2,
                ArbiterDecision::SpeakNow,
                FloorState::ActiveWindow,
                "FAST",
                &[],
            )
            .await
        });
        let _ = tokio::join!(t3, t4);
        let triage = client.status().await.last_reasoner_triage.unwrap();
        assert_eq!(triage.job_id, "job-fast");
        assert_eq!(triage.delivery, "speak_now");
        assert!((triage.ts - 200.0).abs() < 1e-6);
    }
}
