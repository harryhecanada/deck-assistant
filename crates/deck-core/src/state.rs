use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssistantState {
    Idle,
    Listening,
    Processing,
    Speaking,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StateEvent {
    WakeDetected,
    SpeechEnded,
    ResponseReady,
    PlaybackFinished,
    Cancel,
    Fault { reason: String },
    Recover,
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("invalid transition from {from:?} on event {event:?}")]
pub struct StateTransitionError {
    pub from: AssistantState,
    pub event: StateEvent,
}

impl AssistantState {
    pub fn transition(self, event: &StateEvent) -> Result<AssistantState, StateTransitionError> {
        use AssistantState::*;
        use StateEvent::*;

        match (self, event) {
            (_, Fault { .. }) => Ok(Error),
            (Error, Recover) => Ok(Idle),
            (Idle, WakeDetected) => Ok(Listening),
            (Listening, SpeechEnded) => Ok(Processing),
            (Listening, Cancel) => Ok(Idle),
            (Processing, ResponseReady) => Ok(Speaking),
            (Processing, Cancel) => Ok(Idle),
            (Speaking, PlaybackFinished) => Ok(Idle),
            (Speaking, WakeDetected) => Ok(Listening),
            (Speaking, Cancel) => Ok(Idle),
            _ => Err(StateTransitionError {
                from: self,
                event: event.clone(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_happy_path_transitions() {
        let s = AssistantState::Idle;
        let s = s.transition(&StateEvent::WakeDetected).unwrap();
        assert_eq!(s, AssistantState::Listening);
        let s = s.transition(&StateEvent::SpeechEnded).unwrap();
        assert_eq!(s, AssistantState::Processing);
        let s = s.transition(&StateEvent::ResponseReady).unwrap();
        assert_eq!(s, AssistantState::Speaking);
        let s = s.transition(&StateEvent::PlaybackFinished).unwrap();
        assert_eq!(s, AssistantState::Idle);
    }

    #[test]
    fn fault_and_recovery_from_any_state() {
        let s = AssistantState::Processing
            .transition(&StateEvent::Fault {
                reason: "network down".into(),
            })
            .unwrap();
        assert_eq!(s, AssistantState::Error);
        assert!(s.transition(&StateEvent::WakeDetected).is_err());
        let s = s.transition(&StateEvent::Recover).unwrap();
        assert_eq!(s, AssistantState::Idle);
    }

    #[test]
    fn barge_in_from_speaking() {
        let s = AssistantState::Speaking
            .transition(&StateEvent::WakeDetected)
            .unwrap();
        assert_eq!(s, AssistantState::Listening);
    }

    #[test]
    fn invalid_transition_rejected() {
        let err = AssistantState::Idle
            .transition(&StateEvent::ResponseReady)
            .unwrap_err();
        assert_eq!(err.from, AssistantState::Idle);
    }
}
