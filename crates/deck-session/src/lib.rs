use std::fmt;
use std::path::Path;
use std::process::Command;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const STEAM_SET_SESSION_BIN: &str = "/usr/lib/steamos/steam-set-session";

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("unknown session mode: {0}")]
    UnknownMode(String),
    #[error("command `{cmd}` failed: {detail}")]
    CommandFailed { cmd: String, detail: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    Gamescope,
    Plasma,
    HomeAssistant,
}

impl SessionMode {
    pub fn desktop_file(self) -> &'static str {
        match self {
            SessionMode::Gamescope => "gamescope-session.desktop",
            SessionMode::Plasma => "plasma.desktop",
            SessionMode::HomeAssistant => "deck-assistant-session.desktop",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SessionMode::Gamescope => "gamescope",
            SessionMode::Plasma => "plasma",
            SessionMode::HomeAssistant => "assistant",
        }
    }
}

impl fmt::Display for SessionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SessionMode {
    type Err = SessionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gamescope" | "game" | "gamemode" => Ok(SessionMode::Gamescope),
            "plasma" | "desktop" | "kde" => Ok(SessionMode::Plasma),
            "assistant" | "home-assistant" | "home_assistant" | "homeassistant" => {
                Ok(SessionMode::HomeAssistant)
            }
            other => Err(SessionError::UnknownMode(other.to_string())),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayManager {
    PlasmaLogin,
    Sddm,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandSpec {
    pub program: String,
    pub args: Vec<String>,
}

impl CommandSpec {
    pub fn new(program: impl Into<String>, args: &[&str]) -> Self {
        Self {
            program: program.into(),
            args: args.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    pub fn to_shell_string(&self) -> String {
        if self.args.is_empty() {
            self.program.clone()
        } else {
            format!("{} {}", self.program, self.args.join(" "))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchPlan {
    pub from: Option<SessionMode>,
    pub to: SessionMode,
    pub steps: Vec<CommandSpec>,
}

pub fn plan_switch(from: Option<SessionMode>, to: SessionMode) -> SwitchPlan {
    if from == Some(to) {
        return SwitchPlan {
            from,
            to,
            steps: Vec::new(),
        };
    }

    let mut steps = vec![CommandSpec::new(
        "pkexec",
        &[STEAM_SET_SESSION_BIN, to.desktop_file()],
    )];

    match from {
        Some(SessionMode::Plasma) => {
            steps.push(CommandSpec::new(
                "qdbus6",
                &[
                    "org.kde.Shutdown",
                    "/Shutdown",
                    "org.kde.Shutdown.logout",
                ],
            ));
        }
        Some(SessionMode::Gamescope) => {
            steps.push(CommandSpec::new("steam", &["-shutdown"]));
            steps.push(CommandSpec::new(
                "systemctl",
                &["--user", "stop", "gamescope-session.target"],
            ));
        }
        Some(SessionMode::HomeAssistant) => {
            steps.push(CommandSpec::new(
                "systemctl",
                &["--user", "stop", "deck-assistant-session.target"],
            ));
        }
        None => {}
    }

    SwitchPlan { from, to, steps }
}

pub fn detect_display_manager() -> Option<DisplayManager> {
    if Path::new("/etc/plasmalogin.conf.d").exists()
        || Path::new("/usr/lib/systemd/system/plasmalogin.service").exists()
    {
        return Some(DisplayManager::PlasmaLogin);
    }
    if Path::new("/etc/sddm.conf.d").exists()
        || Path::new("/usr/lib/systemd/system/sddm.service").exists()
    {
        return Some(DisplayManager::Sddm);
    }
    None
}

pub fn detect_current_session() -> Option<SessionMode> {
    if std::env::var_os("DECK_ASSISTANT_SESSION").is_some() {
        return Some(SessionMode::HomeAssistant);
    }
    if std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some() {
        return Some(SessionMode::Gamescope);
    }
    if let Ok(desktop) = std::env::var("XDG_CURRENT_DESKTOP") {
        let lower = desktop.to_ascii_lowercase();
        if lower.contains("kde") || lower.contains("plasma") {
            return Some(SessionMode::Plasma);
        }
        if lower.contains("gamescope") {
            return Some(SessionMode::Gamescope);
        }
    }
    if let Ok(session) = std::env::var("DESKTOP_SESSION") {
        let lower = session.to_ascii_lowercase();
        if lower.contains("deck-assistant") {
            return Some(SessionMode::HomeAssistant);
        }
        if lower.contains("gamescope") {
            return Some(SessionMode::Gamescope);
        }
        if lower.contains("plasma") {
            return Some(SessionMode::Plasma);
        }
    }

    for (unit, mode) in [
        ("deck-assistant-session.target", SessionMode::HomeAssistant),
        ("gamescope-session.target", SessionMode::Gamescope),
    ] {
        if let Ok(status) = Command::new("systemctl")
            .args(["--user", "is-active", "--quiet", unit])
            .status()
        {
            if status.success() {
                return Some(mode);
            }
        }
    }

    None
}

pub fn execute_switch_plan(plan: &SwitchPlan, dry_run: bool) -> Result<(), SessionError> {
    for step in &plan.steps {
        if dry_run {
            tracing::info!(cmd = %step.to_shell_string(), "dry-run switch step");
            continue;
        }
        let status = Command::new(&step.program)
            .args(&step.args)
            .status()
            .map_err(|e| SessionError::CommandFailed {
                cmd: step.to_shell_string(),
                detail: e.to_string(),
            })?;
        if !status.success() {
            return Err(SessionError::CommandFailed {
                cmd: step.to_shell_string(),
                detail: format!("exit status {status}"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plasma_to_assistant_plan() {
        let plan = plan_switch(Some(SessionMode::Plasma), SessionMode::HomeAssistant);
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(
            plan.steps[0].to_shell_string(),
            "pkexec /usr/lib/steamos/steam-set-session deck-assistant-session.desktop"
        );
        assert_eq!(
            plan.steps[1].to_shell_string(),
            "qdbus6 org.kde.Shutdown /Shutdown org.kde.Shutdown.logout"
        );
    }

    #[test]
    fn gamescope_to_assistant_plan() {
        let plan = plan_switch(Some(SessionMode::Gamescope), SessionMode::HomeAssistant);
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(plan.steps[1].to_shell_string(), "steam -shutdown");
        assert_eq!(
            plan.steps[2].to_shell_string(),
            "systemctl --user stop gamescope-session.target"
        );
    }

    #[test]
    fn assistant_to_gamescope_plan() {
        let plan = plan_switch(Some(SessionMode::HomeAssistant), SessionMode::Gamescope);
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(
            plan.steps[0].to_shell_string(),
            "pkexec /usr/lib/steamos/steam-set-session gamescope-session.desktop"
        );
        assert_eq!(
            plan.steps[1].to_shell_string(),
            "systemctl --user stop deck-assistant-session.target"
        );
    }

    #[test]
    fn same_mode_is_noop() {
        let plan = plan_switch(Some(SessionMode::HomeAssistant), SessionMode::HomeAssistant);
        assert!(plan.steps.is_empty());
    }
}
