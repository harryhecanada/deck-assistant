use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::state::AssistantState;

pub const DEFAULT_ACTIVE_WINDOW_SECS: f64 = 12.0;
pub const DEFAULT_DORMANT_GRACE_SECS: f64 = 60.0;
pub const DEFAULT_SESSION_KEY: &str = "voice_deck_main";
pub const NO_REPLY_TOKEN: &str = "[NO_REPLY]";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloorState {
    Dormant,
    Listening,
    Thinking,
    Speaking,
    ActiveWindow,
}

impl FloorState {
    pub fn to_assistant_state(self) -> AssistantState {
        match self {
            FloorState::Dormant | FloorState::ActiveWindow => AssistantState::Idle,
            FloorState::Listening => AssistantState::Listening,
            FloorState::Thinking => AssistantState::Processing,
            FloorState::Speaking => AssistantState::Speaking,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FloorEvent {
    Wake,
    SpeechOnset,
    EndOfTurn,
    FirstTtsChunk,
    UserSpokeWhileThinking,
    PlaybackFinished,
    BargeInConfirmed,
    ReasonerReady,
    WindowTimeout,
    Dismiss,
    CancelToDormant,
    CancelToActiveWindow,
    EmptyTurn { from_follow_up: bool },
    ResetDormant,
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("invalid floor transition from {from:?} on event {event:?}")]
pub struct FloorTransitionError {
    pub from: FloorState,
    pub event: FloorEvent,
}

fn clamp_non_negative_secs(secs: f64) -> f64 {
    if secs.is_finite() && secs > 0.0 {
        secs
    } else {
        0.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloorControlStateMachine {
    pub state: FloorState,
    pub topic_epoch: u64,
    pub active_turn_id: Option<String>,
    pub active_window_secs: f64,
    pub dormant_grace_secs: f64,
    pub active_window_deadline: Option<f64>,
    pub last_dormant_at: Option<f64>,
    #[serde(default)]
    turn_counter: u64,
}

impl Default for FloorControlStateMachine {
    fn default() -> Self {
        Self::new(DEFAULT_ACTIVE_WINDOW_SECS, DEFAULT_DORMANT_GRACE_SECS)
    }
}

impl FloorControlStateMachine {
    pub fn new(active_window_secs: f64, dormant_grace_secs: f64) -> Self {
        Self {
            state: FloorState::Dormant,
            topic_epoch: 0,
            active_turn_id: None,
            active_window_secs: clamp_non_negative_secs(active_window_secs),
            dormant_grace_secs: clamp_non_negative_secs(dormant_grace_secs),
            active_window_deadline: None,
            last_dormant_at: None,
            turn_counter: 0,
        }
    }

    pub fn bump_topic_epoch(&mut self) -> u64 {
        self.topic_epoch += 1;
        self.topic_epoch
    }

    fn alloc_turn_id(&mut self) -> String {
        self.turn_counter += 1;
        format!("turn_{:03}", self.turn_counter)
    }

    fn enter_dormant(&mut self, now: f64) {
        self.state = FloorState::Dormant;
        self.active_turn_id = None;
        self.active_window_deadline = None;
        self.last_dormant_at = Some(now);
    }

    fn enter_active_window(&mut self, now: f64, preserve_deadline: bool) {
        self.state = FloorState::ActiveWindow;
        self.active_turn_id = None;
        if !preserve_deadline || self.active_window_deadline.is_none() {
            self.active_window_deadline = Some(now + self.active_window_secs);
        }
    }

    pub fn transition(
        &mut self,
        event: &FloorEvent,
        now: f64,
        turn_id: Option<String>,
    ) -> Result<FloorState, FloorTransitionError> {
        use FloorEvent::*;
        use FloorState::*;

        match (self.state, event) {
            (_, ResetDormant) => {
                self.enter_dormant(now);
            }
            (Dormant, Wake) => {
                let tid = turn_id.unwrap_or_else(|| self.alloc_turn_id());
                self.state = Listening;
                self.active_turn_id = Some(tid);
                self.active_window_deadline = None;
                self.last_dormant_at = None;
            }
            (ActiveWindow, SpeechOnset) => {
                let tid = turn_id.unwrap_or_else(|| self.alloc_turn_id());
                self.state = Listening;
                self.active_turn_id = Some(tid);
                self.active_window_deadline = None;
            }
            (Listening, EndOfTurn) => {
                self.state = Thinking;
            }
            (Thinking, FirstTtsChunk) => {
                self.state = Speaking;
            }
            (Thinking, UserSpokeWhileThinking) => {
                self.state = Listening;
                if let Some(tid) = turn_id {
                    self.active_turn_id = Some(tid);
                } else if self.active_turn_id.is_none() {
                    self.active_turn_id = Some(self.alloc_turn_id());
                }
            }
            (Speaking, PlaybackFinished) => {
                self.enter_active_window(now, false);
            }
            (Speaking, BargeInConfirmed) => {
                self.state = Listening;
                self.active_window_deadline = None;
                if let Some(tid) = turn_id {
                    self.active_turn_id = Some(tid);
                }
            }
            (ActiveWindow, ReasonerReady) => {
                let tid = turn_id.unwrap_or_else(|| self.alloc_turn_id());
                self.state = Thinking;
                self.active_turn_id = Some(tid);
                self.active_window_deadline = None;
            }
            (ActiveWindow, WindowTimeout | Dismiss) => {
                self.enter_dormant(now);
            }
            (Listening | Thinking | Speaking | ActiveWindow, CancelToDormant) => {
                self.enter_dormant(now);
            }
            (Listening | Thinking | Speaking, CancelToActiveWindow) => {
                self.enter_active_window(now, false);
            }
            (Listening | Thinking | Speaking, EmptyTurn { from_follow_up }) => {
                if *from_follow_up {
                    self.enter_active_window(now, true);
                } else {
                    self.enter_dormant(now);
                }
            }
            _ => {
                return Err(FloorTransitionError {
                    from: self.state,
                    event: event.clone(),
                });
            }
        }

        Ok(self.state)
    }

    pub fn is_window_expired(&self, now: f64) -> bool {
        if self.state != FloorState::ActiveWindow {
            return false;
        }
        match self.active_window_deadline {
            Some(deadline) => now >= deadline,
            None => false,
        }
    }

    pub fn in_dormant_grace(&self, now: f64) -> bool {
        if self.state != FloorState::Dormant {
            return false;
        }
        match self.last_dormant_at {
            Some(dormant_at) => {
                let elapsed = now - dormant_at;
                elapsed.is_finite() && elapsed >= 0.0 && elapsed < self.dormant_grace_secs
            }
            None => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CursorSnapshot {
    pub timestamp: f64,
    pub turn_id: String,
    pub played_chars: usize,
    pub total_chars: usize,
    pub text_prefix: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasonerUpdateData {
    pub job_id: String,
    pub topic_epoch: u64,
    pub summary: String,
    #[serde(default)]
    pub facts: Vec<String>,
    #[serde(default)]
    pub timestamp: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlFrame {
    BargeInSuspect {
        timestamp: f64,
        rms: f32,
        #[serde(default)]
        turn_id: Option<String>,
    },
    CancelGeneration {
        timestamp: f64,
        reason: String,
        #[serde(default)]
        turn_id: Option<String>,
    },
    PlaybackCursor {
        timestamp: f64,
        turn_id: String,
        played_chars: usize,
        total_chars: usize,
        text_prefix: String,
    },
    ReasonerUpdate {
        job_id: String,
        topic_epoch: u64,
        summary: String,
        #[serde(default)]
        facts: Vec<String>,
        #[serde(default)]
        timestamp: f64,
    },
    WindowTimeout {
        timestamp: f64,
        #[serde(default)]
        turn_id: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CursorSegment {
    text: String,
    total_pcm_bytes: usize,
}

#[derive(Debug, Clone, Default)]
pub struct PlaybackCursorTracker {
    turn_id: String,
    segments: Vec<CursorSegment>,
    bytes_written: usize,
}

impl PlaybackCursorTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn begin(&mut self, turn_id: impl Into<String>) {
        self.turn_id = turn_id.into();
        self.segments.clear();
        self.bytes_written = 0;
    }

    pub fn register_chunk(
        &mut self,
        text: impl Into<String>,
        total_pcm_bytes: usize,
        sample_rate: u32,
    ) {
        let _ = sample_rate;
        self.segments.push(CursorSegment {
            text: text.into(),
            total_pcm_bytes,
        });
    }

    pub fn record_pcm_written(&mut self, nbytes: usize) {
        self.bytes_written = self.bytes_written.saturating_add(nbytes);
    }

    pub fn snapshot(&self, timestamp: f64) -> CursorSnapshot {
        let total_chars: usize = self.segments.iter().map(|s| s.text.chars().count()).sum();
        let mut played_chars = 0usize;
        let mut text_prefix = String::new();
        let mut remaining = self.bytes_written;

        for seg in &self.segments {
            if remaining == 0 {
                break;
            }
            if seg.total_pcm_bytes == 0 {
                continue;
            }
            let char_count = seg.text.chars().count();
            if remaining >= seg.total_pcm_bytes {
                played_chars += char_count;
                text_prefix.push_str(&seg.text);
                remaining -= seg.total_pcm_bytes;
            } else {
                let nchars = ((char_count as u128 * remaining as u128)
                    / seg.total_pcm_bytes as u128) as usize;
                played_chars += nchars;
                for ch in seg.text.chars().take(nchars) {
                    text_prefix.push(ch);
                }
                break;
            }
        }

        CursorSnapshot {
            timestamp,
            turn_id: self.turn_id.clone(),
            played_chars,
            total_chars,
            text_prefix,
        }
    }

    pub fn format_interrupted_text(&self) -> String {
        let snap = self.snapshot(0.0);
        let trimmed = snap.text_prefix.trim();
        if trimmed.is_empty() {
            "[interrupted]".to_string()
        } else {
            format!("{trimmed} [interrupted]")
        }
    }
}

fn strip_prefix_no_reply(s: &str) -> Option<&str> {
    let token_bytes = NO_REPLY_TOKEN.as_bytes();
    let head = s.as_bytes().get(..token_bytes.len())?;
    if head.eq_ignore_ascii_case(token_bytes) {
        // Safe UTF-8 boundary: token ends with ASCII ']'.
        Some(&s[token_bytes.len()..])
    } else {
        None
    }
}

fn strip_suffix_no_reply(s: &str) -> Option<&str> {
    let token_bytes = NO_REPLY_TOKEN.as_bytes();
    let split = s.len().checked_sub(token_bytes.len())?;
    if s.as_bytes()[split..].eq_ignore_ascii_case(token_bytes) {
        // Safe UTF-8 boundary: token begins with ASCII '['.
        Some(&s[..split])
    } else {
        None
    }
}

pub fn is_no_reply(text: &str) -> bool {
    let mut rest = text.trim();
    if rest.is_empty() {
        return false;
    }
    let mut found = false;

    while !rest.is_empty() {
        if let Some(after) = strip_prefix_no_reply(rest) {
            found = true;
            rest = after;
        } else {
            let mut chars = rest.chars();
            let ch = chars.next().expect("rest is non-empty");
            if ch.is_alphanumeric() {
                return false;
            }
            rest = chars.as_str();
        }
    }

    found
}

pub fn strip_no_reply_token(text: &str) -> String {
    let mut s = text.trim();
    loop {
        if let Some(after) = strip_prefix_no_reply(s) {
            s = after.trim_start();
            continue;
        }
        if let Some(before) = strip_suffix_no_reply(s) {
            s = before.trim_end();
            continue;
        }
        break;
    }
    s.to_string()
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("stale topic epoch {got} (expected {expected}) for job {job_id}")]
pub struct StaleEpochError {
    pub job_id: String,
    pub expected: u64,
    pub got: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingJob {
    pub job_id: String,
    pub topic_epoch: u64,
    pub intent: String,
    pub status: String,
    pub started_at: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadyResult {
    pub job_id: String,
    pub topic_epoch: u64,
    pub summary: String,
    #[serde(default)]
    pub facts: Vec<String>,
    pub completed_at: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharedBeliefState {
    pub session_key: String,
    pub topic_epoch: u64,
    pub active_turn_id: Option<String>,
    pub active_goal: String,
    #[serde(default)]
    pub verified_facts: Vec<String>,
    #[serde(default)]
    pub pending_jobs: Vec<PendingJob>,
    #[serde(default)]
    pub ready_results: Vec<ReadyResult>,
}

impl Default for SharedBeliefState {
    fn default() -> Self {
        Self::new(DEFAULT_SESSION_KEY)
    }
}

impl SharedBeliefState {
    pub fn new(session_key: impl Into<String>) -> Self {
        Self {
            session_key: session_key.into(),
            topic_epoch: 0,
            active_turn_id: None,
            active_goal: String::new(),
            verified_facts: Vec::new(),
            pending_jobs: Vec::new(),
            ready_results: Vec::new(),
        }
    }

    pub fn bump_topic_epoch(&mut self, new_goal: Option<String>) -> u64 {
        self.topic_epoch += 1;
        if let Some(goal) = new_goal {
            self.active_goal = goal;
        }
        self.topic_epoch
    }

    pub fn add_pending_job(
        &mut self,
        job_id: impl Into<String>,
        intent: impl Into<String>,
        now: f64,
    ) -> PendingJob {
        let job = PendingJob {
            job_id: job_id.into(),
            topic_epoch: self.topic_epoch,
            intent: intent.into(),
            status: "pending".to_string(),
            started_at: now,
        };
        self.pending_jobs.push(job.clone());
        job
    }

    pub fn complete_job(&mut self, update: &ReasonerUpdateData) -> Result<(), StaleEpochError> {
        if update.topic_epoch != self.topic_epoch {
            return Err(StaleEpochError {
                job_id: update.job_id.clone(),
                expected: self.topic_epoch,
                got: update.topic_epoch,
            });
        }
        self.pending_jobs
            .retain(|job| !(job.job_id == update.job_id && job.topic_epoch == update.topic_epoch));
        for fact in &update.facts {
            if !self.verified_facts.contains(fact) {
                self.verified_facts.push(fact.clone());
            }
        }
        self.ready_results.push(ReadyResult {
            job_id: update.job_id.clone(),
            topic_epoch: update.topic_epoch,
            summary: update.summary.clone(),
            facts: update.facts.clone(),
            completed_at: update.timestamp,
        });
        Ok(())
    }

    pub fn drain_ready_results(&mut self) -> Vec<ReadyResult> {
        std::mem::take(&mut self.ready_results)
    }

    pub fn has_pending_jobs(&self) -> bool {
        !self.pending_jobs.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArbiterDecision {
    SpeakNow,
    Queued,
    Discarded,
    Stored,
}

pub struct FloorArbiter;

impl FloorArbiter {
    pub fn decide_on_reasoner_update(
        fsm: &FloorControlStateMachine,
        belief: &mut SharedBeliefState,
        update: &ReasonerUpdateData,
        now: f64,
    ) -> ArbiterDecision {
        if belief.complete_job(update).is_err() {
            return ArbiterDecision::Discarded;
        }
        if fsm.state == FloorState::ActiveWindow {
            ArbiterDecision::SpeakNow
        } else if fsm.state == FloorState::Dormant && fsm.in_dormant_grace(now) {
            ArbiterDecision::SpeakNow
        } else if matches!(
            fsm.state,
            FloorState::Listening | FloorState::Thinking | FloorState::Speaking
        ) {
            ArbiterDecision::Queued
        } else {
            ArbiterDecision::Stored
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_state_maps_to_assistant_state_and_serde() {
        assert_eq!(FloorState::Dormant.to_assistant_state(), AssistantState::Idle);
        assert_eq!(
            FloorState::ActiveWindow.to_assistant_state(),
            AssistantState::Idle
        );
        assert_eq!(
            FloorState::Listening.to_assistant_state(),
            AssistantState::Listening
        );
        assert_eq!(
            FloorState::Thinking.to_assistant_state(),
            AssistantState::Processing
        );
        assert_eq!(
            FloorState::Speaking.to_assistant_state(),
            AssistantState::Speaking
        );

        let json = serde_json::to_string(&FloorState::ActiveWindow).unwrap();
        assert_eq!(json, "\"active_window\"");
        let decoded: FloorState = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, FloorState::ActiveWindow);
    }

    #[test]
    fn floor_event_serde_roundtrip() {
        let events = vec![
            FloorEvent::Wake,
            FloorEvent::SpeechOnset,
            FloorEvent::EndOfTurn,
            FloorEvent::FirstTtsChunk,
            FloorEvent::UserSpokeWhileThinking,
            FloorEvent::PlaybackFinished,
            FloorEvent::BargeInConfirmed,
            FloorEvent::ReasonerReady,
            FloorEvent::WindowTimeout,
            FloorEvent::Dismiss,
            FloorEvent::CancelToDormant,
            FloorEvent::CancelToActiveWindow,
            FloorEvent::EmptyTurn {
                from_follow_up: true,
            },
            FloorEvent::ResetDormant,
        ];
        for ev in events {
            let json = serde_json::to_string(&ev).unwrap();
            let decoded: FloorEvent = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, ev);
        }
        assert_eq!(
            serde_json::to_string(&FloorEvent::EmptyTurn {
                from_follow_up: false
            })
            .unwrap(),
            r#"{"type":"empty_turn","from_follow_up":false}"#
        );
    }

    #[test]
    fn fsm_defaults_and_clamping() {
        let d = FloorControlStateMachine::default();
        assert_eq!(d.state, FloorState::Dormant);
        assert_eq!(d.topic_epoch, 0);
        assert_eq!(d.active_turn_id, None);
        assert_eq!(d.active_window_secs, 12.0);
        assert_eq!(d.dormant_grace_secs, 60.0);
        assert_eq!(d.active_window_deadline, None);
        assert_eq!(d.last_dormant_at, None);

        for bad in [-5.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let fsm = FloorControlStateMachine::new(bad, bad);
            assert_eq!(fsm.active_window_secs, 0.0);
            assert_eq!(fsm.dormant_grace_secs, 0.0);
        }
    }

    #[test]
    fn fsm_happy_path_and_follow_up_loop() {
        let mut fsm = FloorControlStateMachine::default();
        assert_eq!(fsm.bump_topic_epoch(), 1);
        assert_eq!(fsm.topic_epoch, 1);

        assert_eq!(
            fsm.transition(&FloorEvent::Wake, 10.0, None).unwrap(),
            FloorState::Listening
        );
        assert_eq!(fsm.active_turn_id.as_deref(), Some("turn_001"));
        assert_eq!(fsm.active_window_deadline, None);
        assert_eq!(fsm.last_dormant_at, None);

        assert_eq!(
            fsm.transition(&FloorEvent::EndOfTurn, 12.0, None).unwrap(),
            FloorState::Thinking
        );
        assert_eq!(
            fsm.transition(&FloorEvent::FirstTtsChunk, 13.0, None)
                .unwrap(),
            FloorState::Speaking
        );
        assert_eq!(
            fsm.transition(&FloorEvent::PlaybackFinished, 18.0, None)
                .unwrap(),
            FloorState::ActiveWindow
        );
        assert_eq!(fsm.active_turn_id, None);
        assert_eq!(fsm.active_window_deadline, Some(30.0));
        assert!(!fsm.is_window_expired(29.9));
        assert!(fsm.is_window_expired(30.0));

        assert_eq!(
            fsm.transition(&FloorEvent::SpeechOnset, 20.0, None)
                .unwrap(),
            FloorState::Listening
        );
        assert_eq!(fsm.active_turn_id.as_deref(), Some("turn_002"));
        assert_eq!(fsm.active_window_deadline, None);
        assert!(!fsm.is_window_expired(999.0));

        fsm.transition(&FloorEvent::EndOfTurn, 22.0, None).unwrap();
        fsm.transition(&FloorEvent::FirstTtsChunk, 23.0, None)
            .unwrap();
        fsm.transition(&FloorEvent::PlaybackFinished, 25.0, None)
            .unwrap();
        assert_eq!(
            fsm.transition(&FloorEvent::WindowTimeout, 37.0, None)
                .unwrap(),
            FloorState::Dormant
        );
        assert_eq!(fsm.active_window_deadline, None);
        assert_eq!(fsm.last_dormant_at, Some(37.0));
        assert!(fsm.in_dormant_grace(37.0));
        assert!(fsm.in_dormant_grace(96.9));
        assert!(!fsm.in_dormant_grace(97.0));
        assert!(!fsm.in_dormant_grace(36.9));
    }

    #[test]
    fn fsm_interruption_reasoner_dismiss_and_cancel_paths() {
        let mut fsm = FloorControlStateMachine::default();
        fsm.transition(&FloorEvent::Wake, 1.0, Some("custom_1".into()))
            .unwrap();
        fsm.transition(&FloorEvent::EndOfTurn, 2.0, None).unwrap();

        // UserSpokeWhileThinking keeps turn if None, updates if Some.
        assert_eq!(
            fsm.transition(&FloorEvent::UserSpokeWhileThinking, 2.5, None)
                .unwrap(),
            FloorState::Listening
        );
        assert_eq!(fsm.active_turn_id.as_deref(), Some("custom_1"));
        fsm.transition(&FloorEvent::EndOfTurn, 3.0, None).unwrap();
        assert_eq!(
            fsm.transition(
                &FloorEvent::UserSpokeWhileThinking,
                3.5,
                Some("custom_2".into())
            )
            .unwrap(),
            FloorState::Listening
        );
        assert_eq!(fsm.active_turn_id.as_deref(), Some("custom_2"));

        // UserSpokeWhileThinking allocates when active_turn_id was cleared.
        fsm.transition(&FloorEvent::EndOfTurn, 4.0, None).unwrap();
        fsm.active_turn_id = None;
        fsm.transition(&FloorEvent::UserSpokeWhileThinking, 4.5, None)
            .unwrap();
        assert_eq!(fsm.active_turn_id.as_deref(), Some("turn_001"));

        // BargeInConfirmed keeps or updates active_turn_id and clears deadline.
        fsm.transition(&FloorEvent::EndOfTurn, 5.0, None).unwrap();
        fsm.transition(&FloorEvent::FirstTtsChunk, 5.5, None)
            .unwrap();
        fsm.active_window_deadline = Some(99.0);
        assert_eq!(
            fsm.transition(&FloorEvent::BargeInConfirmed, 6.0, None)
                .unwrap(),
            FloorState::Listening
        );
        assert_eq!(fsm.active_turn_id.as_deref(), Some("turn_001"));
        assert_eq!(fsm.active_window_deadline, None);

        fsm.transition(&FloorEvent::EndOfTurn, 6.5, None).unwrap();
        fsm.transition(&FloorEvent::FirstTtsChunk, 7.0, None)
            .unwrap();
        assert_eq!(
            fsm.transition(&FloorEvent::BargeInConfirmed, 7.5, Some("barge_1".into()))
                .unwrap(),
            FloorState::Listening
        );
        assert_eq!(fsm.active_turn_id.as_deref(), Some("barge_1"));

        // CancelToActiveWindow from Listening / Thinking / Speaking.
        for setup_steps in 0..3 {
            let mut s = FloorControlStateMachine::default();
            s.transition(&FloorEvent::Wake, 0.0, None).unwrap();
            if setup_steps >= 1 {
                s.transition(&FloorEvent::EndOfTurn, 1.0, None).unwrap();
            }
            if setup_steps >= 2 {
                s.transition(&FloorEvent::FirstTtsChunk, 2.0, None).unwrap();
            }
            assert_eq!(
                s.transition(&FloorEvent::CancelToActiveWindow, 5.0, None)
                    .unwrap(),
                FloorState::ActiveWindow
            );
            assert_eq!(s.active_turn_id, None);
            assert_eq!(s.active_window_deadline, Some(17.0));
        }

        // ReasonerReady and Dismiss from ActiveWindow.
        let mut s = FloorControlStateMachine::default();
        s.transition(&FloorEvent::Wake, 0.0, None).unwrap();
        s.transition(&FloorEvent::CancelToActiveWindow, 1.0, None)
            .unwrap();
        assert_eq!(
            s.transition(&FloorEvent::ReasonerReady, 2.0, None).unwrap(),
            FloorState::Thinking
        );
        assert_eq!(s.active_turn_id.as_deref(), Some("turn_002"));
        assert_eq!(s.active_window_deadline, None);

        s.transition(&FloorEvent::CancelToActiveWindow, 3.0, None)
            .unwrap();
        assert_eq!(
            s.transition(&FloorEvent::Dismiss, 4.0, None).unwrap(),
            FloorState::Dormant
        );
        assert_eq!(s.last_dormant_at, Some(4.0));
    }

    #[test]
    fn fsm_empty_turn_cancel_reset_and_invalid_transitions() {
        // EmptyTurn from_follow_up = true preserves existing deadline or sets new one.
        let mut fsm = FloorControlStateMachine::default();
        fsm.transition(&FloorEvent::Wake, 1.0, None).unwrap();
        fsm.active_window_deadline = Some(50.0);
        assert_eq!(
            fsm.transition(
                &FloorEvent::EmptyTurn {
                    from_follow_up: true
                },
                10.0,
                None
            )
            .unwrap(),
            FloorState::ActiveWindow
        );
        assert_eq!(fsm.active_turn_id, None);
        assert_eq!(fsm.active_window_deadline, Some(50.0));

        fsm.transition(&FloorEvent::SpeechOnset, 11.0, None)
            .unwrap();
        fsm.transition(&FloorEvent::EndOfTurn, 12.0, None).unwrap();
        assert_eq!(
            fsm.transition(
                &FloorEvent::EmptyTurn {
                    from_follow_up: true
                },
                13.0,
                None
            )
            .unwrap(),
            FloorState::ActiveWindow
        );
        assert_eq!(fsm.active_window_deadline, Some(25.0));

        // EmptyTurn from_follow_up = false returns to Dormant.
        fsm.transition(&FloorEvent::SpeechOnset, 14.0, None)
            .unwrap();
        fsm.transition(&FloorEvent::EndOfTurn, 15.0, None).unwrap();
        fsm.transition(&FloorEvent::FirstTtsChunk, 16.0, None)
            .unwrap();
        assert_eq!(
            fsm.transition(
                &FloorEvent::EmptyTurn {
                    from_follow_up: false
                },
                17.0,
                None
            )
            .unwrap(),
            FloorState::Dormant
        );
        assert_eq!(fsm.active_window_deadline, None);
        assert_eq!(fsm.last_dormant_at, Some(17.0));

        // CancelToDormant from ActiveWindow and Speaking.
        fsm.transition(&FloorEvent::Wake, 20.0, None).unwrap();
        fsm.transition(&FloorEvent::CancelToActiveWindow, 21.0, None)
            .unwrap();
        assert_eq!(
            fsm.transition(&FloorEvent::CancelToDormant, 22.0, None)
                .unwrap(),
            FloorState::Dormant
        );
        assert_eq!(fsm.last_dormant_at, Some(22.0));

        // CancelToDormant from Dormant is invalid; ResetDormant always succeeds.
        let err = fsm
            .transition(&FloorEvent::CancelToDormant, 23.0, None)
            .unwrap_err();
        assert_eq!(err.from, FloorState::Dormant);
        assert_eq!(err.event, FloorEvent::CancelToDormant);

        let err = fsm
            .transition(&FloorEvent::FirstTtsChunk, 23.0, None)
            .unwrap_err();
        assert_eq!(err.from, FloorState::Dormant);

        let err = fsm
            .transition(&FloorEvent::CancelToActiveWindow, 23.0, None)
            .unwrap_err();
        assert_eq!(err.from, FloorState::Dormant);

        assert_eq!(
            fsm.transition(&FloorEvent::ResetDormant, 30.0, None)
                .unwrap(),
            FloorState::Dormant
        );
        assert_eq!(fsm.last_dormant_at, Some(30.0));

        // Zero grace never reports in_dormant_grace.
        let mut zero_grace = FloorControlStateMachine::new(0.0, 0.0);
        zero_grace
            .transition(&FloorEvent::ResetDormant, 5.0, None)
            .unwrap();
        assert!(!zero_grace.in_dormant_grace(5.0));

        // Serde roundtrip and default turn_counter when omitted.
        let json = serde_json::to_string(&fsm).unwrap();
        let decoded: FloorControlStateMachine = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, fsm);
    }

    #[test]
    fn control_frame_serde_roundtrip() {
        let frames = vec![
            ControlFrame::BargeInSuspect {
                timestamp: 1.5,
                rms: 0.42,
                turn_id: Some("turn_001".into()),
            },
            ControlFrame::CancelGeneration {
                timestamp: 2.0,
                reason: "barge_in".into(),
                turn_id: None,
            },
            ControlFrame::PlaybackCursor {
                timestamp: 2.5,
                turn_id: "turn_001".into(),
                played_chars: 5,
                total_chars: 10,
                text_prefix: "Hello".into(),
            },
            ControlFrame::ReasonerUpdate {
                job_id: "job_1".into(),
                topic_epoch: 3,
                summary: "Done".into(),
                facts: vec!["temp is 20C".into()],
                timestamp: 4.0,
            },
            ControlFrame::WindowTimeout {
                timestamp: 12.0,
                turn_id: None,
            },
        ];

        for frame in frames {
            let json = serde_json::to_string(&frame).unwrap();
            let decoded: ControlFrame = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, frame);
        }

        // Optional fields default cleanly when omitted by Python peers.
        let raw = r#"{"kind":"reasoner_update","job_id":"j2","topic_epoch":1,"summary":"ok"}"#;
        let decoded: ControlFrame = serde_json::from_str(raw).unwrap();
        assert_eq!(
            decoded,
            ControlFrame::ReasonerUpdate {
                job_id: "j2".into(),
                topic_epoch: 1,
                summary: "ok".into(),
                facts: vec![],
                timestamp: 0.0,
            }
        );
    }

    #[test]
    fn playback_cursor_tracker_cjk_zero_bytes_and_overshoot() {
        let mut tracker = PlaybackCursorTracker::new();
        assert_eq!(tracker.format_interrupted_text(), "[interrupted]");

        tracker.begin("turn_007");
        tracker.register_chunk("", 0, 24000);
        tracker.register_chunk("你好世界", 100, 24000);
        tracker.register_chunk("跳过", 0, 24000);
        tracker.register_chunk("!", 50, 24000);

        // Sweep every single byte offset to guarantee UTF-8 safety and monotonic progress.
        let mut prev_chars = 0;
        for b in 0..=200 {
            let mut t = tracker.clone();
            t.record_pcm_written(b);
            let snap = t.snapshot(1.0);
            assert_eq!(snap.turn_id, "turn_007");
            assert_eq!(snap.total_chars, 7);
            assert!(snap.played_chars >= prev_chars);
            assert_eq!(snap.text_prefix.chars().count(), snap.played_chars);
            prev_chars = snap.played_chars;
        }

        tracker.record_pcm_written(50);
        let mid = tracker.snapshot(2.0);
        assert_eq!(mid.played_chars, 2);
        assert_eq!(mid.text_prefix, "你好");
        assert_eq!(tracker.format_interrupted_text(), "你好 [interrupted]");

        // Overshoot clamps cleanly to played chars across non-zero-byte segments.
        tracker.record_pcm_written(500);
        let end = tracker.snapshot(3.0);
        assert_eq!(end.played_chars, 5);
        assert_eq!(end.text_prefix, "你好世界!");

        // begin() resets state for the next turn.
        tracker.begin("turn_008");
        let reset = tracker.snapshot(4.0);
        assert_eq!(reset.turn_id, "turn_008");
        assert_eq!(reset.played_chars, 0);
        assert_eq!(reset.total_chars, 0);
        assert_eq!(reset.text_prefix, "");
        assert_eq!(tracker.format_interrupted_text(), "[interrupted]");
    }

    #[test]
    fn no_reply_gate_handles_case_punctuation_and_unicode() {
        assert!(is_no_reply("[NO_REPLY]"));
        assert!(is_no_reply("  [no_reply]. "));
        assert!(is_no_reply("[No_Reply] ... [no_reply]!"));
        assert!(is_no_reply("。[NO_REPLY]。"));
        assert!(is_no_reply("[[NO_REPLY]]"));

        assert!(!is_no_reply(""));
        assert!(!is_no_reply("   "));
        assert!(!is_no_reply("..."));
        assert!(!is_no_reply("no reply"));
        assert!(!is_no_reply("[NO_REPLY"));
        assert!(!is_no_reply("[NO_REPLY] Sure thing."));
        assert!(!is_no_reply("[NO_REPLY] 42"));
        assert!(!is_no_reply("[NO_REPLY] 你好"));

        assert_eq!(strip_no_reply_token("  [NO_REPLY]  Hello!  "), "Hello!");
        assert_eq!(
            strip_no_reply_token("[no_reply][NO_REPLY] 你好世界 [No_Reply] "),
            "你好世界"
        );
        assert_eq!(strip_no_reply_token("[NO_REPLY]"), "");
        assert_eq!(
            strip_no_reply_token("keep [NO_REPLY] inside"),
            "keep [NO_REPLY] inside"
        );
        assert_eq!(strip_no_reply_token("  plain text  "), "plain text");
    }

    #[test]
    fn belief_state_epoch_filtering_and_arbiter_decisions() {
        let mut belief = SharedBeliefState::default();
        assert_eq!(belief.session_key, "voice_deck_main");
        assert!(!belief.has_pending_jobs());

        let old_job = belief.add_pending_job("job_shared", "old goal", 1.0);
        assert_eq!(old_job.topic_epoch, 0);
        assert!(belief.has_pending_jobs());

        assert_eq!(belief.bump_topic_epoch(Some("new goal".into())), 1);
        assert_eq!(belief.active_goal, "new goal");
        belief.add_pending_job("job_shared", "new goal", 2.0);
        assert_eq!(belief.pending_jobs.len(), 2);

        // Stale update is rejected without mutating state.
        let stale = ReasonerUpdateData {
            job_id: "job_shared".into(),
            topic_epoch: 0,
            summary: "stale".into(),
            facts: vec!["bad fact".into()],
            timestamp: 3.0,
        };
        let err = belief.complete_job(&stale).unwrap_err();
        assert_eq!(err.expected, 1);
        assert_eq!(err.got, 0);
        assert_eq!(belief.pending_jobs.len(), 2);
        assert!(belief.verified_facts.is_empty());
        assert!(belief.ready_results.is_empty());

        // Matching update removes only matching (job_id, topic_epoch) and deduplicates facts.
        let current = ReasonerUpdateData {
            job_id: "job_shared".into(),
            topic_epoch: 1,
            summary: "fresh".into(),
            facts: vec!["fact A".into(), "fact A".into(), "fact B".into()],
            timestamp: 4.0,
        };
        belief.complete_job(&current).unwrap();
        assert_eq!(belief.pending_jobs.len(), 1);
        assert_eq!(belief.pending_jobs[0].topic_epoch, 0);
        assert_eq!(belief.verified_facts, vec!["fact A", "fact B"]);
        assert_eq!(belief.ready_results.len(), 1);

        let drained = belief.drain_ready_results();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].completed_at, 4.0);
        assert!(belief.ready_results.is_empty());

        // Arbiter decisions across states.
        let mut fsm = FloorControlStateMachine::default();
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &stale, 10.0),
            ArbiterDecision::Discarded
        );
        // Dormant without last_dormant_at -> Stored.
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 10.0),
            ArbiterDecision::Stored
        );
        // Dormant within grace -> SpeakNow; outside grace -> Stored.
        fsm.transition(&FloorEvent::ResetDormant, 10.0, None)
            .unwrap();
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 50.0),
            ArbiterDecision::SpeakNow
        );
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 80.0),
            ArbiterDecision::Stored
        );
        // Listening / Thinking / Speaking -> Queued.
        fsm.transition(&FloorEvent::Wake, 81.0, None).unwrap();
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 82.0),
            ArbiterDecision::Queued
        );
        fsm.transition(&FloorEvent::EndOfTurn, 83.0, None).unwrap();
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 84.0),
            ArbiterDecision::Queued
        );
        fsm.transition(&FloorEvent::FirstTtsChunk, 85.0, None)
            .unwrap();
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 86.0),
            ArbiterDecision::Queued
        );
        // ActiveWindow -> SpeakNow.
        fsm.transition(&FloorEvent::PlaybackFinished, 87.0, None)
            .unwrap();
        assert_eq!(
            FloorArbiter::decide_on_reasoner_update(&fsm, &mut belief, &current, 88.0),
            ArbiterDecision::SpeakNow
        );

        // Serde roundtrip of SharedBeliefState and ArbiterDecision.
        let json = serde_json::to_string(&belief).unwrap();
        let decoded: SharedBeliefState = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, belief);
        assert_eq!(
            serde_json::to_string(&ArbiterDecision::SpeakNow).unwrap(),
            "\"speak_now\""
        );
    }
}
