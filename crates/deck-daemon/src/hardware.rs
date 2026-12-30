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

pub fn read_ambient_lux() -> Option<f32> {
    read_ambient_lux_from(Path::new("/sys/bus/iio/devices"))
}

fn read_ambient_lux_from(base: &Path) -> Option<f32> {
    if !base.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        if !name.starts_with("iio:device") {
            continue;
        }
        let dir = entry.path();
        if let Some(lux) = read_sysfs_f32(&dir.join("in_illuminance_input")) {
            return Some(lux);
        }
        if let Some(raw) = read_sysfs_f32(&dir.join("in_illuminance_raw")) {
            let scale = read_sysfs_f32(&dir.join("in_illuminance_scale")).unwrap_or(1.0);
            let lux = raw * scale;
            if lux.is_finite() && lux >= 0.0 {
                return Some(lux);
            }
        }
    }
    None
}

fn read_sysfs_f32(path: &Path) -> Option<f32> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val = raw.trim().parse::<f32>().ok()?;
    (val.is_finite() && val >= 0.0).then_some(val)
}

pub fn suggested_theme_with_hysteresis(lux: Option<f32>, current: Option<&str>) -> Option<String> {
    lux.map(|v| {
        if v < 25.0 {
            "night".into()
        } else if v > 45.0 {
            "day".into()
        } else if let Some(cur) = current {
            cur.to_string()
        } else if v < 35.0 {
            "night".into()
        } else {
            "day".into()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggested_theme_hysteresis_prevents_flicker() {
        assert_eq!(suggested_theme_with_hysteresis(None, None), None);
        assert_eq!(suggested_theme_with_hysteresis(None, Some("night")), None);

        assert_eq!(
            suggested_theme_with_hysteresis(Some(20.0), Some("day")).as_deref(),
            Some("night")
        );
        assert_eq!(
            suggested_theme_with_hysteresis(Some(50.0), Some("night")).as_deref(),
            Some("day")
        );

        // Inside [25, 45] band: keep current theme
        assert_eq!(
            suggested_theme_with_hysteresis(Some(30.0), Some("day")).as_deref(),
            Some("day")
        );
        assert_eq!(
            suggested_theme_with_hysteresis(Some(40.0), Some("night")).as_deref(),
            Some("night")
        );

        // Inside band with no current theme: split at 35.0
        assert_eq!(
            suggested_theme_with_hysteresis(Some(34.9), None).as_deref(),
            Some("night")
        );
        assert_eq!(
            suggested_theme_with_hysteresis(Some(35.0), None).as_deref(),
            Some("day")
        );
    }
}
