use std::path::Path;

use tokio::process::Command;
use tracing::warn;

pub async fn set_brightness_pct(pct: u8) {
    let clamped = pct.min(100);
    let Some((dir_name, max_val)) = discover_backlight() else {
        return;
    };
    let raw = if clamped == 0 {
        0
    } else {
        ((clamped as u64 * max_val) / 100).max(1)
    };
    let raw_str = raw.to_string();
    let status = Command::new("gdbus")
        .args([
            "call",
            "--system",
            "--dest",
            "org.freedesktop.login1",
            "--object-path",
            "/org/freedesktop/login1/session/auto",
            "--method",
            "org.freedesktop.login1.Session.SetBrightness",
            "backlight",
            &dir_name,
            &raw_str,
        ])
        .status()
        .await;

    if let Err(err) = status {
        warn!(error = %err, dir = %dir_name, "SetBrightness via logind failed");
    }
}

fn discover_backlight() -> Option<(String, u64)> {
    let base = Path::new("/sys/class/backlight");
    if !base.is_dir() {
        return None;
    }
    let preferred = base.join("amdgpu_bl1");
    if preferred.is_dir() {
        if let Some(max) = read_max_brightness(&preferred) {
            return Some(("amdgpu_bl1".into(), max));
        }
    }
    let entries = std::fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(max) = read_max_brightness(&path) {
                if let Some(name) = entry.file_name().to_str() {
                    return Some((name.to_string(), max));
                }
            }
        }
    }
    None
}

fn read_max_brightness(dir: &Path) -> Option<u64> {
    let raw = std::fs::read_to_string(dir.join("max_brightness")).ok()?;
    raw.trim().parse::<u64>().ok().filter(|&v| v > 0)
}

pub async fn set_volume(pct: u8, muted: bool) {
    let clamped = pct.min(100);
    let vol_arg = format!("{clamped}%");
    if let Err(err) = Command::new("wpctl")
        .args(["set-volume", "@DEFAULT_AUDIO_SINK@", &vol_arg])
        .status()
        .await
    {
        warn!(error = %err, "wpctl set-volume failed");
    }
    let mute_arg = if muted { "1" } else { "0" };
    if let Err(err) = Command::new("wpctl")
        .args(["set-mute", "@DEFAULT_AUDIO_SINK@", mute_arg])
        .status()
        .await
    {
        warn!(error = %err, "wpctl set-mute failed");
    }
}

pub async fn run_media_hook(cmd: Option<&str>) {
    let Some(raw) = cmd else { return };
    if raw.trim().is_empty() {
        return;
    }
    if let Err(err) = Command::new("sh").arg("-c").arg(raw).status().await {
        warn!(cmd = raw, error = %err, "media ducking hook failed");
    }
}
