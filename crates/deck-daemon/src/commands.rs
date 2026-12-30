use deck_core::{SmartDomain, TimerStatus};
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use serde_json::json;

use crate::hardware;
use crate::smarthome;
use crate::state::AppState;

pub async fn try_handle_local_command(state: &AppState, raw_text: &str) -> Option<String> {
    let text = raw_text.trim();
    let lower = text.to_ascii_lowercase();

    if lower.contains("cancel timer") || lower.contains("clear timer") {
        let mut hub = state.hub.write().await;
        let count = hub.timers.len();
        hub.timers.clear();
        return Some(if count == 0 {
            "No active timers to cancel.".into()
        } else {
            format!("Cancelled {count} timer(s).")
        });
    }

    if lower.contains("dismiss timer") || lower.contains("stop timer") || lower.contains("stop alarm")
    {
        let mut hub = state.hub.write().await;
        let mut dismissed = 0usize;
        for t in &mut hub.timers {
            if t.status == TimerStatus::Ringing {
                t.status = TimerStatus::Dismissed;
                dismissed += 1;
            }
        }
        return Some(if dismissed > 0 {
            format!("Dismissed {dismissed} ringing timer(s).")
        } else {
            "No ringing timers right now.".into()
        });
    }

    if let Some((duration_secs, label)) = parse_timer_command(&lower) {
        let timer = state.create_timer(label, duration_secs).await;
        return Some(format!(
            "Started {} timer for {}.",
            timer.label,
            format_duration(timer.duration_secs)
        ));
    }

    if lower.contains("brightness") {
        if let Some(pct) = extract_first_number(&lower) {
            let pct = pct.min(100) as u8;
            {
                let mut hub = state.hub.write().await;
                hub.device.brightness_pct = pct;
            }
            if state.hardware_enabled {
                hardware::set_brightness_pct(pct).await;
            }
            return Some(format!("Brightness set to {pct}%."));
        }
    }

    if lower.contains("volume") {
        if let Some(pct) = extract_first_number(&lower) {
            let pct = pct.min(100) as u8;
            let muted = {
                let mut hub = state.hub.write().await;
                hub.device.volume_pct = pct;
                hub.device.speaker_muted
            };
            if state.hardware_enabled {
                hardware::set_volume(pct, muted).await;
            }
            return Some(format!("Volume set to {pct}%."));
        }
    }

    if lower.contains("unmute mic") || lower.contains("unmute microphone") {
        let mut hub = state.hub.write().await;
        hub.device.mic_muted = false;
        return Some("Microphone unmuted.".into());
    }
    if lower.contains("mute mic") || lower.contains("mute microphone") {
        let mut hub = state.hub.write().await;
        hub.device.mic_muted = true;
        return Some("Microphone muted.".into());
    }

    if lower.contains("night mode") {
        let on = !lower.contains("off") && !lower.contains("disable");
        let mut hub = state.hub.write().await;
        hub.device.night_mode = on;
        return Some(format!("Night mode {}.", if on { "enabled" } else { "disabled" }));
    }

    if lower.contains("do not disturb") || lower.contains("dnd") {
        let on = !lower.contains("off") && !lower.contains("disable");
        let mut hub = state.hub.write().await;
        hub.device.dnd = on;
        return Some(format!(
            "Do Not Disturb {}.",
            if on { "enabled" } else { "disabled" }
        ));
    }

    if lower.contains("game mode") || lower.contains("gamescope") {
        let current = detect_current_session();
        let plan = plan_switch(current, SessionMode::Gamescope);
        let dry_run = !state.hardware_enabled;
        return Some(match execute_switch_plan(&plan, dry_run) {
            Ok(()) => "Switching to Steam Game Mode.".into(),
            Err(err) => format!("Could not switch to Game Mode: {err}"),
        });
    }

    if lower.contains("switch to desktop") || lower.contains("switch to plasma") {
        let current = detect_current_session();
        let plan = plan_switch(current, SessionMode::Plasma);
        let dry_run = !state.hardware_enabled;
        return Some(match execute_switch_plan(&plan, dry_run) {
            Ok(()) => "Switching to Plasma Desktop.".into(),
            Err(err) => format!("Could not switch to Desktop: {err}"),
        });
    }

    if (lower.contains("turn off") || lower.contains("lights off")) && lower.contains("light") {
        let _ = smarthome::execute_action(state, "light.all", "turn_off", json!({})).await;
        return Some("Turned off all lights.".into());
    }

    if (lower.contains("turn on") || lower.contains("lights on")) && lower.contains("light") {
        let entity_id = {
            let hub = state.hub.read().await;
            hub.entities
                .iter()
                .find(|e| {
                    e.domain == SmartDomain::Light
                        && lower.contains(&e.name.to_ascii_lowercase())
                })
                .map(|e| e.entity_id.clone())
        };
        let target = entity_id.as_deref().unwrap_or("light.all");
        let _ = smarthome::execute_action(state, target, "turn_on", json!({})).await;
        return Some(if target == "light.all" {
            "Turned on all lights.".into()
        } else {
            format!("Turned on {target}.")
        });
    }

    None
}

fn parse_timer_command(lower: &str) -> Option<(u64, String)> {
    if !lower.contains("timer") {
        return None;
    }
    if !(lower.contains("set") || lower.contains("start") || lower.contains("create")) {
        return None;
    }

    let tokens: Vec<&str> = lower.split_whitespace().collect();
    let mut total_secs: u64 = 0;

    for (idx, tok) in tokens.iter().enumerate() {
        let cleaned = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if let Ok(val) = cleaned.parse::<u64>() {
            let unit = tokens
                .get(idx + 1)
                .map(|u| u.trim_matches(|c: char| !c.is_ascii_alphabetic()))
                .unwrap_or("minutes");
            if unit.starts_with("hour") || unit == "hr" || unit == "hrs" || unit == "h" {
                total_secs += val * 3600;
            } else if unit.starts_with("sec") || unit == "s" {
                total_secs += val;
            } else {
                total_secs += val * 60;
            }
        } else if let Some(num_str) = cleaned.strip_suffix('m') {
            if let Ok(val) = num_str.parse::<u64>() {
                total_secs += val * 60;
            }
        } else if let Some(num_str) = cleaned.strip_suffix('s') {
            if let Ok(val) = num_str.parse::<u64>() {
                total_secs += val;
            }
        } else if let Some(num_str) = cleaned.strip_suffix('h') {
            if let Ok(val) = num_str.parse::<u64>() {
                total_secs += val * 3600;
            }
        }
    }

    if total_secs == 0 {
        return None;
    }

    let label = lower
        .split(" for ")
        .nth(1)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && extract_first_number(s).is_none())
        .unwrap_or_else(|| "Voice Timer".into());

    Some((total_secs, label))
}

fn extract_first_number(text: &str) -> Option<u64> {
    for tok in text.split_whitespace() {
        let digits: String = tok.chars().filter(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            if let Ok(v) = digits.parse::<u64>() {
                return Some(v);
            }
        }
    }
    None
}

fn format_duration(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 && s > 0 {
        format!("{m}m {s}s")
    } else if m > 0 {
        format!("{m} minute(s)")
    } else {
        format!("{s} second(s)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_voice_timer_phrases() {
        assert_eq!(
            parse_timer_command("set a 5 minute timer"),
            Some((300, "Voice Timer".into()))
        );
        assert_eq!(
            parse_timer_command("set a 2 minute timer for tea"),
            Some((120, "tea".into()))
        );
        assert_eq!(
            parse_timer_command("start 30 second timer"),
            Some((30, "Voice Timer".into()))
        );
    }
}
