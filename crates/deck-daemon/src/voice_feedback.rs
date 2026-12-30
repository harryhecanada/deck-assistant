use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use reqwest::header::{HeaderValue, AUTHORIZATION};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;

const DEFAULT_ENABLED: bool = true;
const DEFAULT_INITIAL_DELAY_MS: u64 = 2_500;
const MIN_INITIAL_DELAY_MS: u64 = 500;
const MAX_INITIAL_DELAY_MS: u64 = 30_000;
const DEFAULT_BACKOFF_MULTIPLIER: f64 = 2.0;
const MIN_BACKOFF_MULTIPLIER: f64 = 1.0;
const MAX_BACKOFF_MULTIPLIER: f64 = 5.0;
const DEFAULT_MAX_DELAY_MS: u64 = 15_000;
const MAX_MAX_DELAY_MS: u64 = 60_000;
const DEFAULT_MAX_REMINDERS: u32 = 4;
const MAX_MAX_REMINDERS: u32 = 12;
const DEFAULT_CUE_SOUND_ENABLED: bool = true;
const DEFAULT_USE_LOCAL_LLM: bool = false;
const DEFAULT_LOCAL_LLM_MODEL: &str = "hf.co/bartowski/Spark-X2.6-4B-GGUF:Q4_K_M";
const DEFAULT_LOCAL_LLM_TIMEOUT_MS: u64 = 1_500;
const MIN_LOCAL_LLM_TIMEOUT_MS: u64 = 300;
const MAX_LOCAL_LLM_TIMEOUT_MS: u64 = 5_000;
const MAX_PHRASE_CHARS: usize = 60;

const ZH_FALLBACK_PHRASES: &[&str] = &["还在处理中", "马上就好", "快完成了", "还在等结果"];
const EN_FALLBACK_PHRASES: &[&str] = &[
    "Still working on it",
    "Almost there",
    "Wrapping up",
    "Still waiting on that",
];

fn normalize_url(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim().trim_end_matches('/');
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

fn normalize_secret(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

fn env_bool_or(key: &str, default: bool) -> bool {
    match std::env::var(key) {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default,
        },
        Err(_) => default,
    }
}

fn env_u64_or(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

fn env_u32_or(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(default)
}

fn env_f64_or(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn env_opt_str(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

fn contains_cjk(text: &str) -> bool {
    text.chars().any(|ch| {
        matches!(
            ch,
            '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
        )
    })
}

fn sanitize_phrase(raw: &str) -> Option<String> {
    let collapsed = raw
        .replace(['\r', '\n', '\t'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = collapsed
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '“' | '”' | '‘' | '’' | '`'))
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    let capped: String = trimmed.chars().take(MAX_PHRASE_CHARS).collect();
    let final_str = capped.trim().to_string();
    (!final_str.is_empty()).then_some(final_str)
}

pub fn fallback_phrase(user_text: &str, attempt: u32) -> String {
    let phrases = if contains_cjk(user_text) {
        ZH_FALLBACK_PHRASES
    } else {
        EN_FALLBACK_PHRASES
    };
    let idx = (attempt.saturating_sub(1) as usize) % phrases.len();
    phrases[idx].to_string()
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceFeedbackConfig {
    pub enabled: bool,
    pub initial_delay_ms: u64,
    pub backoff_multiplier: f64,
    pub max_delay_ms: u64,
    pub max_reminders: u32,
    pub cue_sound_enabled: bool,
    pub use_local_llm: bool,
    pub local_llm_url: Option<String>,
    pub local_llm_model: String,
    pub local_llm_timeout_ms: u64,
    #[serde(default, skip_serializing)]
    pub local_llm_api_key: Option<String>,
}

impl std::fmt::Debug for VoiceFeedbackConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceFeedbackConfig")
            .field("enabled", &self.enabled)
            .field("initial_delay_ms", &self.initial_delay_ms)
            .field("backoff_multiplier", &self.backoff_multiplier)
            .field("max_delay_ms", &self.max_delay_ms)
            .field("max_reminders", &self.max_reminders)
            .field("cue_sound_enabled", &self.cue_sound_enabled)
            .field("use_local_llm", &self.use_local_llm)
            .field("local_llm_url", &self.local_llm_url)
            .field("local_llm_model", &self.local_llm_model)
            .field("local_llm_timeout_ms", &self.local_llm_timeout_ms)
            .field("local_llm_api_key_configured", &self.local_llm_api_key.is_some())
            .finish()
    }
}

impl Default for VoiceFeedbackConfig {
    fn default() -> Self {
        Self {
            enabled: DEFAULT_ENABLED,
            initial_delay_ms: DEFAULT_INITIAL_DELAY_MS,
            backoff_multiplier: DEFAULT_BACKOFF_MULTIPLIER,
            max_delay_ms: DEFAULT_MAX_DELAY_MS,
            max_reminders: DEFAULT_MAX_REMINDERS,
            cue_sound_enabled: DEFAULT_CUE_SOUND_ENABLED,
            use_local_llm: DEFAULT_USE_LOCAL_LLM,
            local_llm_url: None,
            local_llm_model: DEFAULT_LOCAL_LLM_MODEL.to_string(),
            local_llm_timeout_ms: DEFAULT_LOCAL_LLM_TIMEOUT_MS,
            local_llm_api_key: None,
        }
    }
}

impl VoiceFeedbackConfig {
    pub fn from_env() -> Self {
        let model = env_opt_str("DECK_FEEDBACK_LLM_MODEL")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_LOCAL_LLM_MODEL.to_string());

        Self {
            enabled: env_bool_or("DECK_FEEDBACK_ENABLED", DEFAULT_ENABLED),
            initial_delay_ms: env_u64_or(
                "DECK_FEEDBACK_INITIAL_DELAY_MS",
                DEFAULT_INITIAL_DELAY_MS,
            ),
            backoff_multiplier: env_f64_or(
                "DECK_FEEDBACK_BACKOFF_MULTIPLIER",
                DEFAULT_BACKOFF_MULTIPLIER,
            ),
            max_delay_ms: env_u64_or("DECK_FEEDBACK_MAX_DELAY_MS", DEFAULT_MAX_DELAY_MS),
            max_reminders: env_u32_or("DECK_FEEDBACK_MAX_REMINDERS", DEFAULT_MAX_REMINDERS),
            cue_sound_enabled: env_bool_or(
                "DECK_FEEDBACK_CUE_SOUND_ENABLED",
                DEFAULT_CUE_SOUND_ENABLED,
            ),
            use_local_llm: env_bool_or("DECK_FEEDBACK_USE_LOCAL_LLM", DEFAULT_USE_LOCAL_LLM),
            local_llm_url: env_opt_str("DECK_FEEDBACK_LLM_URL"),
            local_llm_model: model,
            local_llm_timeout_ms: env_u64_or(
                "DECK_FEEDBACK_LLM_TIMEOUT_MS",
                DEFAULT_LOCAL_LLM_TIMEOUT_MS,
            ),
            local_llm_api_key: env_opt_str("DECK_FEEDBACK_LLM_API_KEY"),
        }
        .normalized()
    }

    pub fn normalized(mut self) -> Self {
        self.initial_delay_ms = self
            .initial_delay_ms
            .clamp(MIN_INITIAL_DELAY_MS, MAX_INITIAL_DELAY_MS);
        self.backoff_multiplier = if self.backoff_multiplier.is_finite() {
            self.backoff_multiplier
                .clamp(MIN_BACKOFF_MULTIPLIER, MAX_BACKOFF_MULTIPLIER)
        } else {
            DEFAULT_BACKOFF_MULTIPLIER
        };
        self.max_delay_ms = self
            .max_delay_ms
            .clamp(self.initial_delay_ms, MAX_MAX_DELAY_MS);
        self.max_reminders = self.max_reminders.min(MAX_MAX_REMINDERS);
        self.local_llm_url = normalize_url(self.local_llm_url);
        let trimmed_model = self.local_llm_model.trim();
        self.local_llm_model = if trimmed_model.is_empty() {
            DEFAULT_LOCAL_LLM_MODEL.to_string()
        } else {
            trimmed_model.to_string()
        };
        self.local_llm_timeout_ms = self
            .local_llm_timeout_ms
            .clamp(MIN_LOCAL_LLM_TIMEOUT_MS, MAX_LOCAL_LLM_TIMEOUT_MS);
        self.local_llm_api_key = normalize_secret(self.local_llm_api_key);
        self
    }

    pub fn delay_for_attempt(&self, attempt: u32) -> Duration {
        let initial = self
            .initial_delay_ms
            .clamp(MIN_INITIAL_DELAY_MS, MAX_INITIAL_DELAY_MS);
        let max = self.max_delay_ms.clamp(initial, MAX_MAX_DELAY_MS);
        let mult = if self.backoff_multiplier.is_finite() {
            self.backoff_multiplier
                .clamp(MIN_BACKOFF_MULTIPLIER, MAX_BACKOFF_MULTIPLIER)
        } else {
            DEFAULT_BACKOFF_MULTIPLIER
        };
        let exp = attempt.min(i32::MAX as u32) as i32;
        let scaled = (initial as f64) * mult.powi(exp);
        if !scaled.is_finite() || scaled >= max as f64 {
            Duration::from_millis(max)
        } else {
            let ms = (scaled.round() as u64).clamp(initial, max);
            Duration::from_millis(ms)
        }
    }

    pub fn to_public(&self) -> VoiceFeedbackPublicConfig {
        VoiceFeedbackPublicConfig {
            enabled: self.enabled,
            initial_delay_ms: self.initial_delay_ms,
            backoff_multiplier: self.backoff_multiplier,
            max_delay_ms: self.max_delay_ms,
            max_reminders: self.max_reminders,
            cue_sound_enabled: self.cue_sound_enabled,
            use_local_llm: self.use_local_llm,
            local_llm_url: self.local_llm_url.clone(),
            local_llm_model: self.local_llm_model.clone(),
            local_llm_timeout_ms: self.local_llm_timeout_ms,
            local_llm_api_key_configured: self.local_llm_api_key.is_some(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceFeedbackPublicConfig {
    pub enabled: bool,
    pub initial_delay_ms: u64,
    pub backoff_multiplier: f64,
    pub max_delay_ms: u64,
    pub max_reminders: u32,
    pub cue_sound_enabled: bool,
    pub use_local_llm: bool,
    pub local_llm_url: Option<String>,
    pub local_llm_model: String,
    pub local_llm_timeout_ms: u64,
    pub local_llm_api_key_configured: bool,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct VoiceFeedbackPatch {
    pub enabled: Option<bool>,
    pub initial_delay_ms: Option<u64>,
    pub backoff_multiplier: Option<f64>,
    pub max_delay_ms: Option<u64>,
    pub max_reminders: Option<u32>,
    pub cue_sound_enabled: Option<bool>,
    pub use_local_llm: Option<bool>,
    pub local_llm_url: Option<String>,
    pub local_llm_model: Option<String>,
    pub local_llm_timeout_ms: Option<u64>,
    pub local_llm_api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceFeedbackEvent {
    pub turn_id: u64,
    pub stage: String,
    pub elapsed_ms: u64,
    pub attempt: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cue: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_delay_ms: Option<u64>,
    pub ts: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceFeedbackSettingsResponse {
    pub config: VoiceFeedbackPublicConfig,
    pub last_event: Option<VoiceFeedbackEvent>,
}

pub struct VoiceFeedbackRuntime {
    config: RwLock<VoiceFeedbackConfig>,
    next_gen: AtomicU64,
    active_generation: AtomicU64,
    last_event: RwLock<(u64, Option<VoiceFeedbackEvent>)>,
    http: reqwest::Client,
}

impl VoiceFeedbackRuntime {
    pub fn new(config: VoiceFeedbackConfig) -> Self {
        let http = reqwest::Client::builder()
            .pool_max_idle_per_host(2)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config: RwLock::new(config.normalized()),
            next_gen: AtomicU64::new(0),
            active_generation: AtomicU64::new(0),
            last_event: RwLock::new((0, None)),
            http,
        }
    }

    pub fn from_env() -> Self {
        Self::new(VoiceFeedbackConfig::from_env())
    }

    pub fn next_generation(&self) -> u64 {
        let seq = self.next_gen.fetch_add(1, Ordering::AcqRel) + 1;
        self.active_generation.fetch_max(seq, Ordering::AcqRel);
        seq
    }

    pub fn begin_generation(&self) -> u64 {
        self.next_generation()
    }

    pub async fn config(&self) -> VoiceFeedbackConfig {
        self.config.read().await.clone()
    }

    pub async fn settings_response(&self) -> VoiceFeedbackSettingsResponse {
        let cfg = self.config.read().await;
        let last_event = self.last_event.read().await.1.clone();
        VoiceFeedbackSettingsResponse {
            config: cfg.to_public(),
            last_event,
        }
    }

    pub async fn apply_patch(&self, patch: VoiceFeedbackPatch) -> VoiceFeedbackSettingsResponse {
        let public = {
            let mut cfg = self.config.write().await;
            let mut next = cfg.clone();
            if let Some(v) = patch.enabled {
                next.enabled = v;
            }
            if let Some(v) = patch.initial_delay_ms {
                next.initial_delay_ms = v;
            }
            if let Some(v) = patch.backoff_multiplier {
                next.backoff_multiplier = v;
            }
            if let Some(v) = patch.max_delay_ms {
                next.max_delay_ms = v;
            }
            if let Some(v) = patch.max_reminders {
                next.max_reminders = v;
            }
            if let Some(v) = patch.cue_sound_enabled {
                next.cue_sound_enabled = v;
            }
            if let Some(v) = patch.use_local_llm {
                next.use_local_llm = v;
            }
            if let Some(v) = patch.local_llm_url {
                next.local_llm_url = normalize_url(Some(v));
            }
            if let Some(v) = patch.local_llm_model {
                next.local_llm_model = v;
            }
            if let Some(v) = patch.local_llm_timeout_ms {
                next.local_llm_timeout_ms = v;
            }
            if let Some(v) = patch.local_llm_api_key {
                next.local_llm_api_key = normalize_secret(Some(v));
            }
            let normalized = next.normalized();
            let public = normalized.to_public();
            *cfg = normalized;
            public
        };
        let last_event = self.last_event.read().await.1.clone();
        VoiceFeedbackSettingsResponse {
            config: public,
            last_event,
        }
    }

    pub async fn record_event_if_current(&self, gen: u64, event: VoiceFeedbackEvent) -> bool {
        let mut guard = self.last_event.write().await;
        let active = self.active_generation.load(Ordering::Acquire);
        if gen < active || gen < guard.0 {
            return false;
        }
        self.active_generation.fetch_max(gen, Ordering::AcqRel);
        *guard = (gen, Some(event));
        true
    }

    pub async fn generate_phrase(
        &self,
        user_text: &str,
        stage: &str,
        attempt: u32,
        elapsed_ms: u64,
    ) -> String {
        let cfg = self.config.read().await.clone();
        if cfg.use_local_llm {
            if let Some(ref base_url) = cfg.local_llm_url {
                if let Some(phrase) = self
                    .fetch_llm_phrase(&cfg, base_url, user_text, stage, attempt, elapsed_ms)
                    .await
                {
                    return phrase;
                }
            }
        }
        fallback_phrase(user_text, attempt)
    }

    async fn fetch_llm_phrase(
        &self,
        cfg: &VoiceFeedbackConfig,
        base_url: &str,
        user_text: &str,
        stage: &str,
        attempt: u32,
        elapsed_ms: u64,
    ) -> Option<String> {
        let is_zh = contains_cjk(user_text);
        let snippet: String = user_text.trim().chars().take(120).collect();
        let sys = if is_zh {
            "你是语音助手的进度提示生成器。只输出一句非常简短的中文等待提示（不超过12个字），不要引号，不要回答问题本身。"
        } else {
            "You generate brief voice-assistant waiting cues. Output a single short status phrase (max 6 words), no quotes, do not answer the user's question."
        };
        let user_prompt = if is_zh {
            format!(
                "stage={stage}, attempt={attempt}, elapsed_ms={elapsed_ms}, 用户问题: {snippet}"
            )
        } else {
            format!(
                "stage={stage}, attempt={attempt}, elapsed_ms={elapsed_ms}, user_query: {snippet}"
            )
        };

        let url = format!("{base_url}/v1/chat/completions");
        let payload = json!({
            "model": cfg.local_llm_model,
            "messages": [
                { "role": "system", "content": sys },
                { "role": "user", "content": user_prompt }
            ],
            "reasoning_effort": "none",
            "max_tokens": 24,
            "temperature": 0.4
        });

        let mut req = self
            .http
            .post(&url)
            .timeout(Duration::from_millis(cfg.local_llm_timeout_ms))
            .json(&payload);

        if let Some(ref key) = cfg.local_llm_api_key {
            let mut val = HeaderValue::from_str(&format!("Bearer {key}")).ok()?;
            val.set_sensitive(true);
            req = req.header(AUTHORIZATION, val);
        }

        let resp = req.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        let content = body
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)?;
        sanitize_phrase(content)
    }
}

pub fn new_shared_default() -> Arc<VoiceFeedbackRuntime> {
    Arc::new(VoiceFeedbackRuntime::from_env())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    #[test]
    fn normalized_clamps_all_bounds_and_redacts_debug() {
        let cfg = VoiceFeedbackConfig {
            enabled: true,
            initial_delay_ms: 100,
            backoff_multiplier: f64::NAN,
            max_delay_ms: 200,
            max_reminders: 99,
            cue_sound_enabled: true,
            use_local_llm: true,
            local_llm_url: Some("  http://127.0.0.1:11434/// ".into()),
            local_llm_model: "   ".into(),
            local_llm_timeout_ms: 99_999,
            local_llm_api_key: Some("  super-secret-token  ".into()),
        }
        .normalized();

        assert_eq!(cfg.initial_delay_ms, 500);
        assert_eq!(cfg.backoff_multiplier, DEFAULT_BACKOFF_MULTIPLIER);
        assert_eq!(cfg.max_delay_ms, 500);
        assert_eq!(cfg.max_reminders, 12);
        assert_eq!(cfg.local_llm_url.as_deref(), Some("http://127.0.0.1:11434"));
        assert_eq!(cfg.local_llm_model, DEFAULT_LOCAL_LLM_MODEL);
        assert_eq!(cfg.local_llm_timeout_ms, 5_000);

        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-token"));
        assert!(dbg.contains("local_llm_api_key_configured: true"));

        let json_str = serde_json::to_string(&cfg).unwrap();
        assert!(!json_str.contains("super-secret-token"));
    }

    #[test]
    fn exponential_backoff_clamps_and_avoids_overflow() {
        let cfg = VoiceFeedbackConfig {
            initial_delay_ms: 2_500,
            backoff_multiplier: 2.0,
            max_delay_ms: 15_000,
            ..VoiceFeedbackConfig::default()
        }
        .normalized();

        assert_eq!(cfg.delay_for_attempt(0), Duration::from_millis(2_500));
        assert_eq!(cfg.delay_for_attempt(1), Duration::from_millis(5_000));
        assert_eq!(cfg.delay_for_attempt(2), Duration::from_millis(10_000));
        assert_eq!(cfg.delay_for_attempt(3), Duration::from_millis(15_000));
        assert_eq!(cfg.delay_for_attempt(1_000), Duration::from_millis(15_000));
        assert_eq!(cfg.delay_for_attempt(u32::MAX), Duration::from_millis(15_000));
    }

    #[test]
    fn fallback_phrases_match_language() {
        assert!(contains_cjk("今天天气怎么样"));
        assert!(!contains_cjk("what is the weather today"));
        assert_eq!(fallback_phrase("你好世界", 1), "还在处理中");
        assert_eq!(fallback_phrase("你好世界", 2), "马上就好");
        assert_eq!(fallback_phrase("hello world", 1), "Still working on it");
        assert_eq!(fallback_phrase("hello world", 2), "Almost there");
    }

    #[tokio::test]
    async fn generate_phrase_uses_local_llm_and_falls_back_on_error() {
        use axum::http::{HeaderMap, StatusCode};
        use std::sync::atomic::AtomicBool;

        let fail = Arc::new(AtomicBool::new(false));
        let fail_srv = Arc::clone(&fail);
        let saw_auth = Arc::new(AtomicBool::new(false));
        let saw_auth_srv = Arc::clone(&saw_auth);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let fail = Arc::clone(&fail_srv);
                let saw_auth = Arc::clone(&saw_auth_srv);
                async move {
                    let auth = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok());
                    assert_eq!(auth, Some("Bearer secret-key"));
                    saw_auth.store(true, Ordering::Relaxed);
                    if fail.load(Ordering::Relaxed) {
                        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({})));
                    }
                    assert_eq!(body["reasoning_effort"], "none");
                    assert_eq!(body["max_tokens"], 24);
                    (
                        StatusCode::OK,
                        Json(json!({
                            "choices": [{
                                "message": {
                                    "content": "\"Checking the forecast\nright now\""
                                }
                            }]
                        })),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let runtime = VoiceFeedbackRuntime::new(VoiceFeedbackConfig {
            use_local_llm: true,
            local_llm_url: Some(format!("http://{addr}")),
            local_llm_timeout_ms: 1_000,
            local_llm_api_key: Some("secret-key".into()),
            ..VoiceFeedbackConfig::default()
        });

        let phrase = runtime
            .generate_phrase("What is the weather tomorrow?", "waiting", 1, 2_500)
            .await;
        assert_eq!(phrase, "Checking the forecast right now");
        assert!(saw_auth.load(Ordering::Relaxed));

        let public = runtime.settings_response().await;
        assert!(public.config.local_llm_api_key_configured);
        let serialized = serde_json::to_string(&public).unwrap();
        assert!(!serialized.contains("secret-key"));

        fail.store(true, Ordering::Relaxed);
        let fallback = runtime
            .generate_phrase("What is the weather tomorrow?", "waiting", 1, 2_500)
            .await;
        assert_eq!(fallback, "Still working on it");
        server.abort();
    }

    #[tokio::test]
    async fn generate_phrase_falls_back_on_timeout() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                tokio::time::sleep(Duration::from_millis(800)).await;
                Json(json!({
                    "choices": [{
                        "message": { "content": "Too slow" }
                    }]
                }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let runtime = VoiceFeedbackRuntime::new(VoiceFeedbackConfig {
            use_local_llm: true,
            local_llm_url: Some(format!("http://{addr}")),
            local_llm_timeout_ms: 300,
            ..VoiceFeedbackConfig::default()
        });

        let fallback = runtime
            .generate_phrase("What is the weather tomorrow?", "waiting", 2, 5_000)
            .await;
        assert_eq!(fallback, "Almost there");
        server.abort();
    }

    #[tokio::test]
    async fn record_event_if_current_rejects_stale_generation() {
        let runtime = VoiceFeedbackRuntime::new(VoiceFeedbackConfig::default());
        let g1 = runtime.begin_generation();
        let g2 = runtime.begin_generation();
        assert!(g2 > g1);

        let stale = VoiceFeedbackEvent {
            turn_id: 1,
            stage: "waiting".into(),
            elapsed_ms: 100,
            attempt: 1,
            text: Some("stale".into()),
            cue: None,
            next_delay_ms: None,
            ts: 1.0,
        };
        assert!(!runtime.record_event_if_current(g1, stale).await);
        assert!(runtime.settings_response().await.last_event.is_none());

        let current = VoiceFeedbackEvent {
            turn_id: 2,
            stage: "thinking".into(),
            elapsed_ms: 0,
            attempt: 0,
            text: None,
            cue: Some("thinking".into()),
            next_delay_ms: Some(500),
            ts: 2.0,
        };
        assert!(runtime.record_event_if_current(g2, current).await);
        let saved = runtime.settings_response().await.last_event.unwrap();
        assert_eq!(saved.turn_id, 2);
        assert_eq!(saved.stage, "thinking");

        let late_stale = VoiceFeedbackEvent {
            turn_id: 1,
            stage: "cleared".into(),
            elapsed_ms: 200,
            attempt: 0,
            text: None,
            cue: None,
            next_delay_ms: None,
            ts: 3.0,
        };
        assert!(!runtime.record_event_if_current(g1, late_stale).await);
        let still = runtime.settings_response().await.last_event.unwrap();
        assert_eq!(still.turn_id, 2);
        assert_eq!(still.stage, "thinking");
    }

    #[test]
    fn sanitize_phrase_caps_length() {
        let long = "x".repeat(120);
        let out = sanitize_phrase(&format!("  \"{long}\"  ")).unwrap();
        assert_eq!(out.chars().count(), MAX_PHRASE_CHARS);
        assert!(sanitize_phrase("  \"\"\n\t  ").is_none());
    }
}
