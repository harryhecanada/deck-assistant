use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::state::unix_now_f64;

const MAX_PLANS: usize = 20;
const MAX_STEPS: usize = 64;
const MAX_FEEDBACK_HISTORY: usize = 64;
const MAX_TITLE_CHARS: usize = 200;
const MAX_SUMMARY_CHARS: usize = 400;
const MAX_STEP_TITLE_CHARS: usize = 200;
const MAX_STEP_DETAIL_CHARS: usize = 2000;
const MAX_BODY_MARKDOWN_CHARS: usize = 32768;
const MAX_NOTE_CHARS: usize = 2000;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    AwaitingReview,
    EditRequested,
    Approved,
    Denied,
    Dismissed,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanStepStatus {
    #[default]
    Pending,
    Approved,
    Skipped,
    Done,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanStep {
    pub id: String,
    pub title: String,
    pub detail: String,
    #[serde(default)]
    pub status: PlanStepStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlanFeedback {
    pub ts: f64,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Plan {
    pub id: String,
    pub title: String,
    pub summary: String,
    pub body_markdown: String,
    pub steps: Vec<PlanStep>,
    pub status: PlanStatus,
    pub version: u32,
    pub feedback_history: Vec<PlanFeedback>,
    pub created_at: f64,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlanStepInput {
    #[serde(default)]
    pub id: Option<String>,
    pub title: String,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub status: Option<PlanStepStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreatePlanBody {
    #[serde(default)]
    pub id: Option<String>,
    pub title: String,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub body_markdown: Option<String>,
    #[serde(default)]
    pub steps: Option<Vec<PlanStepInput>>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct RevisePlanBody {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub body_markdown: Option<String>,
    #[serde(default)]
    pub steps: Option<Vec<PlanStepInput>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlanDecisionBody {
    pub action: String,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Default)]
struct PlanStoreInner {
    plans: Vec<Plan>,
    active_plan_id: Option<String>,
}

pub struct PlanStore {
    next_id: AtomicU64,
    inner: RwLock<PlanStoreInner>,
}

impl Default for PlanStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PlanStore {
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            inner: RwLock::new(PlanStoreInner::default()),
        }
    }

    pub async fn create(&self, body: CreatePlanBody) -> Result<Plan, String> {
        let title = truncate_chars(body.title.trim(), MAX_TITLE_CHARS);
        if title.is_empty() {
            return Err("plan title is required".to_string());
        }

        let summary = body
            .summary
            .as_deref()
            .map(|s| truncate_chars(s.trim(), MAX_SUMMARY_CHARS))
            .unwrap_or_default();
        let body_markdown = body
            .body_markdown
            .as_deref()
            .map(|s| truncate_chars(s.trim(), MAX_BODY_MARKDOWN_CHARS))
            .unwrap_or_default();
        let steps = normalize_steps(body.steps.unwrap_or_default());

        if summary.is_empty() && body_markdown.is_empty() && steps.is_empty() {
            return Err(
                "plan must include at least one of summary, body_markdown, or steps".to_string(),
            );
        }

        let id = body
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                let n = self.next_id.fetch_add(1, Ordering::Relaxed);
                format!("plan-{n}")
            });

        let now = unix_now_f64();
        let plan = Plan {
            id: id.clone(),
            title,
            summary,
            body_markdown,
            steps,
            status: PlanStatus::AwaitingReview,
            version: 1,
            feedback_history: Vec::new(),
            created_at: now,
            updated_at: now,
        };

        let mut inner = self.inner.write().await;
        inner.plans.retain(|existing| existing.id != id);
        inner.plans.insert(0, plan.clone());
        if inner.plans.len() > MAX_PLANS {
            inner.plans.truncate(MAX_PLANS);
        }
        inner.active_plan_id = Some(id);
        Ok(plan)
    }

    pub async fn revise(&self, id: &str, body: RevisePlanBody) -> Result<Option<Plan>, String> {
        let mut inner = self.inner.write().await;
        let Some(plan) = inner.plans.iter_mut().find(|p| p.id == id) else {
            return Ok(None);
        };

        let next_title = match body.title {
            Some(raw) => {
                let trimmed = truncate_chars(raw.trim(), MAX_TITLE_CHARS);
                if trimmed.is_empty() {
                    return Err("plan title must not be empty".to_string());
                }
                trimmed
            }
            None => plan.title.clone(),
        };

        let next_summary = match body.summary {
            Some(raw) => truncate_chars(raw.trim(), MAX_SUMMARY_CHARS),
            None => plan.summary.clone(),
        };

        let next_body = match body.body_markdown {
            Some(raw) => truncate_chars(raw.trim(), MAX_BODY_MARKDOWN_CHARS),
            None => plan.body_markdown.clone(),
        };

        let next_steps = match body.steps {
            Some(raw_steps) => normalize_steps(raw_steps),
            None => plan.steps.clone(),
        };

        if next_summary.is_empty() && next_body.is_empty() && next_steps.is_empty() {
            return Err(
                "plan must include at least one of summary, body_markdown, or steps".to_string(),
            );
        }

        plan.title = next_title;
        plan.summary = next_summary;
        plan.body_markdown = next_body;
        plan.steps = next_steps;
        plan.version = plan.version.saturating_add(1);
        plan.status = PlanStatus::AwaitingReview;
        plan.updated_at = unix_now_f64();

        let updated = plan.clone();
        inner.active_plan_id = Some(id.to_string());
        Ok(Some(updated))
    }

    pub async fn decide(&self, id: &str, body: PlanDecisionBody) -> Result<Option<Plan>, String> {
        let action = body.action.trim().to_ascii_lowercase();
        let next_status = match action.as_str() {
            "approve" => PlanStatus::Approved,
            "deny" => PlanStatus::Denied,
            "edit" => PlanStatus::EditRequested,
            "dismiss" => PlanStatus::Dismissed,
            _ => {
                return Err(format!(
                    "invalid plan action '{action}'; expected one of: approve, deny, edit, dismiss"
                ));
            }
        };

        let note = body
            .note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| truncate_chars(s, MAX_NOTE_CHARS));

        let mut inner = self.inner.write().await;
        let Some(plan) = inner.plans.iter_mut().find(|p| p.id == id) else {
            return Ok(None);
        };

        let now = unix_now_f64();
        plan.status = next_status;
        plan.updated_at = now;
        plan.feedback_history.push(PlanFeedback {
            ts: now,
            action: action.clone(),
            note,
        });
        if plan.feedback_history.len() > MAX_FEEDBACK_HISTORY {
            let overflow = plan.feedback_history.len() - MAX_FEEDBACK_HISTORY;
            plan.feedback_history.drain(0..overflow);
        }

        let updated = plan.clone();
        if action == "dismiss" && inner.active_plan_id.as_deref() == Some(id) {
            inner.active_plan_id = None;
        }
        Ok(Some(updated))
    }

    pub async fn get(&self, id: &str) -> Option<Plan> {
        let inner = self.inner.read().await;
        inner.plans.iter().find(|p| p.id == id).cloned()
    }

    pub async fn list(&self) -> (Option<Plan>, Vec<Plan>) {
        let inner = self.inner.read().await;
        let active = inner
            .active_plan_id
            .as_deref()
            .and_then(|id| inner.plans.iter().find(|p| p.id == id).cloned());
        (active, inner.plans.clone())
    }
}

fn normalize_steps(inputs: Vec<PlanStepInput>) -> Vec<PlanStep> {
    inputs
        .into_iter()
        .take(MAX_STEPS)
        .enumerate()
        .map(|(idx, step)| {
            let id = step
                .id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| format!("step-{}", idx + 1));
            PlanStep {
                id,
                title: truncate_chars(step.title.trim(), MAX_STEP_TITLE_CHARS),
                detail: step
                    .detail
                    .as_deref()
                    .map(|s| truncate_chars(s.trim(), MAX_STEP_DETAIL_CHARS))
                    .unwrap_or_default(),
                status: step.status.unwrap_or_default(),
            }
        })
        .collect()
}

pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn create_validation_rejects_empty_title_and_empty_content() {
        let store = PlanStore::new();

        let err = store
            .create(CreatePlanBody {
                id: None,
                title: "   ".into(),
                summary: Some("Valid summary".into()),
                body_markdown: None,
                steps: None,
            })
            .await
            .unwrap_err();
        assert!(err.contains("title"));

        let err = store
            .create(CreatePlanBody {
                id: None,
                title: "Empty plan".into(),
                summary: Some("  ".into()),
                body_markdown: Some("".into()),
                steps: Some(Vec::new()),
            })
            .await
            .unwrap_err();
        assert!(err.contains("summary"));
    }

    #[tokio::test]
    async fn create_auto_ids_and_default_step_ids() {
        let store = PlanStore::new();
        let p1 = store
            .create(CreatePlanBody {
                id: None,
                title: "First plan".into(),
                summary: Some("Do A then B".into()),
                body_markdown: None,
                steps: Some(vec![
                    PlanStepInput {
                        id: None,
                        title: "Step A".into(),
                        detail: Some("Details A".into()),
                        status: None,
                    },
                    PlanStepInput {
                        id: Some("custom-2".into()),
                        title: "Step B".into(),
                        detail: None,
                        status: Some(PlanStepStatus::Approved),
                    },
                ]),
            })
            .await
            .unwrap();
        assert_eq!(p1.id, "plan-1");
        assert_eq!(p1.version, 1);
        assert_eq!(p1.status, PlanStatus::AwaitingReview);
        assert_eq!(p1.steps[0].id, "step-1");
        assert_eq!(p1.steps[0].status, PlanStepStatus::Pending);
        assert_eq!(p1.steps[1].id, "custom-2");
        assert_eq!(p1.steps[1].status, PlanStepStatus::Approved);

        let p2 = store
            .create(CreatePlanBody {
                id: None,
                title: "Second plan".into(),
                summary: None,
                body_markdown: Some("# Plan 2".into()),
                steps: None,
            })
            .await
            .unwrap();
        assert_eq!(p2.id, "plan-2");

        let (active, all) = store.list().await;
        assert_eq!(active.unwrap().id, "plan-2");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, "plan-2");
        assert_eq!(all[1].id, "plan-1");
    }

    #[tokio::test]
    async fn revise_increments_version_and_resets_status() {
        let store = PlanStore::new();
        let created = store
            .create(CreatePlanBody {
                id: Some("rev-1".into()),
                title: "Original".into(),
                summary: Some("Initial summary".into()),
                body_markdown: None,
                steps: None,
            })
            .await
            .unwrap();
        assert_eq!(created.version, 1);

        let edited = store
            .decide(
                "rev-1",
                PlanDecisionBody {
                    action: "edit".into(),
                    note: Some("Add step 2".into()),
                },
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(edited.status, PlanStatus::EditRequested);

        let revised = store
            .revise(
                "rev-1",
                RevisePlanBody {
                    title: Some("Revised title".into()),
                    body_markdown: Some("## Updated".into()),
                    ..RevisePlanBody::default()
                },
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(revised.version, 2);
        assert_eq!(revised.status, PlanStatus::AwaitingReview);
        assert_eq!(revised.title, "Revised title");
        assert_eq!(revised.summary, "Initial summary");
        assert_eq!(revised.body_markdown, "## Updated");
        assert_eq!(revised.feedback_history.len(), 1);
    }

    #[tokio::test]
    async fn decide_records_feedback_and_dismiss_clears_active() {
        let store = PlanStore::new();
        store
            .create(CreatePlanBody {
                id: Some("dec-1".into()),
                title: "Decision plan".into(),
                summary: Some("Summary".into()),
                body_markdown: None,
                steps: None,
            })
            .await
            .unwrap();

        for (action, expected_status, note) in [
            ("edit", PlanStatus::EditRequested, Some("needs detail")),
            ("deny", PlanStatus::Denied, Some("too risky")),
            ("approve", PlanStatus::Approved, None),
            ("dismiss", PlanStatus::Dismissed, Some("done")),
        ] {
            let updated = store
                .decide(
                    "dec-1",
                    PlanDecisionBody {
                        action: action.into(),
                        note: note.map(String::from),
                    },
                )
                .await
                .unwrap()
                .unwrap();
            assert_eq!(updated.status, expected_status);
        }

        let stored = store.get("dec-1").await.unwrap();
        assert_eq!(stored.feedback_history.len(), 4);
        assert_eq!(stored.feedback_history[0].action, "edit");
        assert_eq!(
            stored.feedback_history[0].note.as_deref(),
            Some("needs detail")
        );
        assert_eq!(stored.feedback_history[2].note, None);

        let (active, all) = store.list().await;
        assert!(active.is_none());
        assert_eq!(all.len(), 1);
    }

    #[tokio::test]
    async fn max_20_cap_evicts_oldest_plans() {
        let store = PlanStore::new();
        for i in 1..=25 {
            store
                .create(CreatePlanBody {
                    id: Some(format!("p-{i}")),
                    title: format!("Plan {i}"),
                    summary: Some("Summary".into()),
                    body_markdown: None,
                    steps: None,
                })
                .await
                .unwrap();
        }

        let (active, all) = store.list().await;
        assert_eq!(active.unwrap().id, "p-25");
        assert_eq!(all.len(), MAX_PLANS);
        assert_eq!(all[0].id, "p-25");
        assert_eq!(all[MAX_PLANS - 1].id, "p-6");
        assert!(store.get("p-5").await.is_none());
    }

    #[test]
    fn truncate_chars_is_utf8_safe() {
        let sample = "héllo🚀world";
        assert_eq!(truncate_chars(sample, 6), "héllo🚀");
        assert_eq!(truncate_chars(sample, 5), "héllo");
        assert_eq!(truncate_chars(sample, 100), sample);
    }

    #[tokio::test]
    async fn utf8_truncation_applied_to_fields() {
        let store = PlanStore::new();
        let emoji_body: String = std::iter::repeat('🚀')
            .take(MAX_BODY_MARKDOWN_CHARS + 50)
            .collect();
        let plan = store
            .create(CreatePlanBody {
                id: Some("utf8-1".into()),
                title: "é".repeat(MAX_TITLE_CHARS + 20),
                summary: Some("あ".repeat(MAX_SUMMARY_CHARS + 20)),
                body_markdown: Some(emoji_body),
                steps: Some(vec![PlanStepInput {
                    id: None,
                    title: "λ".repeat(MAX_STEP_TITLE_CHARS + 10),
                    detail: Some("🧠".repeat(MAX_STEP_DETAIL_CHARS + 10)),
                    status: None,
                }]),
            })
            .await
            .unwrap();
        assert_eq!(plan.title.chars().count(), MAX_TITLE_CHARS);
        assert_eq!(plan.summary.chars().count(), MAX_SUMMARY_CHARS);
        assert_eq!(plan.body_markdown.chars().count(), MAX_BODY_MARKDOWN_CHARS);
        assert_eq!(plan.steps[0].title.chars().count(), MAX_STEP_TITLE_CHARS);
        assert_eq!(plan.steps[0].detail.chars().count(), MAX_STEP_DETAIL_CHARS);
    }
}
