use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use deck_core::DisplayConfig;
use tokio::process::Command;
use tokio::sync::{broadcast, Mutex};
use tracing::{info, warn};

use crate::state::WsMessage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalDateTime {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    pub weekday: u8, // 0 = Sunday .. 6 = Saturday
    pub hour: u8,
    pub minute: u8,
}

pub fn local_date_time() -> LocalDateTime {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    // SAFETY: `localtime_r` writes into our stack-allocated `tm` struct without shared mutable state.
    unsafe {
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now_secs, &mut tm);
        LocalDateTime {
            year: tm.tm_year + 1900,
            month: (tm.tm_mon + 1).clamp(1, 12) as u8,
            day: tm.tm_mday.clamp(1, 31) as u8,
            weekday: tm.tm_wday.clamp(0, 6) as u8,
            hour: tm.tm_hour.clamp(0, 23) as u8,
            minute: tm.tm_min.clamp(0, 59) as u8,
        }
    }
}

pub fn local_hour() -> u8 {
    local_date_time().hour
}

pub fn compute_target_brightness_pct(cfg: &DisplayConfig, hour: u8) -> u8 {
    let is_day = if cfg.day_start_hour < cfg.night_start_hour {
        hour >= cfg.day_start_hour && hour < cfg.night_start_hour
    } else if cfg.day_start_hour > cfg.night_start_hour {
        hour >= cfg.day_start_hour || hour < cfg.night_start_hour
    } else {
        true
    };
    if is_day {
        cfg.day_brightness_pct.clamp(1, 100)
    } else {
        cfg.night_brightness_pct.clamp(1, 100)
    }
}

fn write_backlight_direct(dir: &Path, pct: u8) -> bool {
    let Some(max_val) = read_max_brightness(dir) else {
        return false;
    };
    let clamped = pct.min(100);
    let raw = if clamped == 0 {
        0
    } else {
        ((clamped as u64 * max_val) / 100).max(1)
    };
    std::fs::write(dir.join("brightness"), raw.to_string()).is_ok()
}

pub async fn set_brightness_direct_or_logind(pct: u8) {
    let clamped = pct.min(100);
    if let Some((dir_name, _)) = discover_backlight() {
        let dir = Path::new("/sys/class/backlight").join(&dir_name);
        if write_backlight_direct(&dir, clamped) {
            return;
        }
    }
    set_brightness_pct(clamped).await;
}

struct ScreenPowerInner {
    is_on: bool,
    in_turn: bool,
    last_activity: Instant,
    current_brightness_pct: u8,
    last_touch_mtime: Option<SystemTime>,
    last_brightness_adjust: Option<Instant>,
}

pub struct ScreenPowerManager {
    cfg: DisplayConfig,
    hardware_enabled: bool,
    ws_tx: broadcast::Sender<WsMessage>,
    touch_file: PathBuf,
    inner: Mutex<ScreenPowerInner>,
}

impl ScreenPowerManager {
    pub fn new(
        cfg: DisplayConfig,
        hardware_enabled: bool,
        ws_tx: broadcast::Sender<WsMessage>,
    ) -> Self {
        let touch_file = resolve_touch_file(cfg.touch_file.as_deref());
        let initial_target = compute_target_brightness_pct(&cfg, local_hour());
        let last_touch_mtime = std::fs::metadata(&touch_file)
            .and_then(|m| m.modified())
            .ok();
        Self {
            cfg,
            hardware_enabled,
            ws_tx,
            touch_file,
            inner: Mutex::new(ScreenPowerInner {
                is_on: true,
                in_turn: false,
                last_activity: Instant::now(),
                current_brightness_pct: initial_target,
                last_touch_mtime,
                last_brightness_adjust: None,
            }),
        }
    }

    #[cfg(test)]
    pub async fn is_on(&self) -> bool {
        self.inner.lock().await.is_on
    }

    #[cfg(test)]
    pub async fn current_brightness_pct(&self) -> u8 {
        self.inner.lock().await.current_brightness_pct
    }

    fn emit_screen_event(&self, event: &'static str, brightness_pct: u8) {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let _ = self.ws_tx.send(WsMessage::VoiceEvent {
            event: event.to_string(),
            ts,
            text: None,
            source: Some("display".into()),
            brightness_pct: Some(brightness_pct),
        });
    }

    pub async fn wake(&self) {
        if !self.cfg.enabled {
            return;
        }
        let target = compute_target_brightness_pct(&self.cfg, local_hour());
        let turned_on = {
            let mut inner = self.inner.lock().await;
            inner.in_turn = true;
            inner.last_activity = Instant::now();
            if !inner.is_on {
                inner.is_on = true;
                inner.current_brightness_pct = target;
                inner.last_brightness_adjust = Some(Instant::now());
                true
            } else {
                false
            }
        };
        if turned_on {
            if self.hardware_enabled {
                set_brightness_direct_or_logind(target).await;
            }
            info!(brightness_pct = target, "screen woken");
            self.emit_screen_event("screen_on", target);
        }
    }

    pub async fn wake_at(&self, now: Instant, hour: u8, lock_turn: bool) {
        if !self.cfg.enabled {
            return;
        }
        let target = compute_target_brightness_pct(&self.cfg, hour);
        let turned_on = {
            let mut inner = self.inner.lock().await;
            if lock_turn {
                inner.in_turn = true;
            }
            inner.last_activity = now;
            if !inner.is_on {
                inner.is_on = true;
                inner.current_brightness_pct = target;
                inner.last_brightness_adjust = Some(now);
                true
            } else {
                false
            }
        };
        if turned_on {
            if self.hardware_enabled {
                set_brightness_direct_or_logind(target).await;
            }
            info!(brightness_pct = target, "screen woken");
            self.emit_screen_event("screen_on", target);
        }
    }

    pub async fn end_turn(&self) {
        if !self.cfg.enabled {
            return;
        }
        let mut inner = self.inner.lock().await;
        inner.in_turn = false;
        inner.last_activity = Instant::now();
    }

    #[cfg(test)]
    pub async fn end_turn_at(&self, now: Instant) {
        if !self.cfg.enabled {
            return;
        }
        let mut inner = self.inner.lock().await;
        inner.in_turn = false;
        inner.last_activity = now;
    }

    pub async fn tick_once(&self, now: Instant, hour: u8) {
        if !self.cfg.enabled {
            return;
        }

        // Check touch trigger file mtime.
        let touch_mtime = std::fs::metadata(&self.touch_file)
            .and_then(|m| m.modified())
            .ok();
        let touched = {
            let mut inner = self.inner.lock().await;
            match (touch_mtime, inner.last_touch_mtime) {
                (Some(cur), Some(prev)) if cur != prev => {
                    inner.last_touch_mtime = Some(cur);
                    true
                }
                (Some(cur), None) => {
                    inner.last_touch_mtime = Some(cur);
                    true
                }
                _ => false,
            }
        };
        if touched {
            self.wake_at(now, hour, false).await;
            return;
        }

        // Check idle blackout timeout.
        let idle_fade_from = {
            let inner = self.inner.lock().await;
            if inner.is_on
                && !inner.in_turn
                && now.duration_since(inner.last_activity)
                    >= Duration::from_secs(self.cfg.idle_blackout_secs)
            {
                Some(inner.current_brightness_pct)
            } else {
                None
            }
        };

        if let Some(start_pct) = idle_fade_from {
            if self.hardware_enabled && start_pct > 0 {
                let steps = 5u8;
                for step in (0..steps).rev() {
                    let pct = ((start_pct as u16 * step as u16) / steps as u16) as u8;
                    set_brightness_direct_or_logind(pct).await;
                    if step > 0 {
                        tokio::time::sleep(Duration::from_millis(80)).await;
                    }
                    let cancelled = {
                        let inner = self.inner.lock().await;
                        inner.in_turn || inner.last_activity > now
                    };
                    if cancelled {
                        let restore = compute_target_brightness_pct(&self.cfg, hour);
                        set_brightness_direct_or_logind(restore).await;
                        return;
                    }
                }
            }
            let turned_off = {
                let mut inner = self.inner.lock().await;
                if inner.is_on
                    && !inner.in_turn
                    && now.duration_since(inner.last_activity)
                        >= Duration::from_secs(self.cfg.idle_blackout_secs)
                {
                    inner.is_on = false;
                    inner.current_brightness_pct = 0;
                    true
                } else {
                    false
                }
            };
            if turned_off {
                info!("screen faded to black (idle)");
                self.emit_screen_event("screen_off", 0);
            }
            return;
        }

        // Keep active brightness aligned with day/night schedule.
        let target = compute_target_brightness_pct(&self.cfg, hour);
        let adjust_to = {
            let mut inner = self.inner.lock().await;
            let cooldown_ok = inner
                .last_brightness_adjust
                .map(|t| now.duration_since(t) >= Duration::from_secs(30))
                .unwrap_or(true);
            if inner.is_on && inner.current_brightness_pct != target && cooldown_ok {
                inner.current_brightness_pct = target;
                inner.last_brightness_adjust = Some(now);
                Some(target)
            } else {
                None
            }
        };
        if let Some(pct) = adjust_to {
            if self.hardware_enabled {
                set_brightness_direct_or_logind(pct).await;
            }
        }
    }

    pub fn spawn_loop(self: std::sync::Arc<Self>) {
        if !self.cfg.enabled {
            return;
        }
        info!(
            idle_blackout_secs = self.cfg.idle_blackout_secs,
            day_pct = self.cfg.day_brightness_pct,
            night_pct = self.cfg.night_brightness_pct,
            touch_file = %self.touch_file.display(),
            "screen power manager started"
        );
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(500));
            interval.tick().await;
            loop {
                interval.tick().await;
                self.tick_once(Instant::now(), local_hour()).await;
            }
        });
    }
}

fn resolve_touch_file(configured: Option<&str>) -> PathBuf {
    if let Some(raw) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(raw);
    }
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(runtime_dir).join("huahua-touch")
}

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

    #[test]
    fn screen_power_day_night_schedule_and_direct_write() {
        let cfg = DisplayConfig {
            enabled: true,
            idle_blackout_secs: 60,
            day_brightness_pct: 35,
            night_brightness_pct: 10,
            day_start_hour: 6,
            night_start_hour: 21,
            touch_file: None,
        };
        assert_eq!(compute_target_brightness_pct(&cfg, 6), 35);
        assert_eq!(compute_target_brightness_pct(&cfg, 12), 35);
        assert_eq!(compute_target_brightness_pct(&cfg, 20), 35);
        assert_eq!(compute_target_brightness_pct(&cfg, 21), 10);
        assert_eq!(compute_target_brightness_pct(&cfg, 2), 10);

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-backlight-test-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("max_brightness"), "255\n").unwrap();
        std::fs::write(dir.join("brightness"), "100").unwrap();
        assert!(write_backlight_direct(&dir, 50));
        assert_eq!(
            std::fs::read_to_string(dir.join("brightness")).unwrap(),
            "127"
        );
        assert!(write_backlight_direct(&dir, 0));
        assert_eq!(
            std::fs::read_to_string(dir.join("brightness")).unwrap(),
            "0"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn screen_power_idle_fade_wake_and_touch_trigger() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let touch_path = std::env::temp_dir().join(format!("deck-touch-test-{unique}"));
        let _ = std::fs::remove_file(&touch_path);

        let cfg = DisplayConfig {
            enabled: true,
            idle_blackout_secs: 60,
            day_brightness_pct: 40,
            night_brightness_pct: 12,
            day_start_hour: 6,
            night_start_hour: 21,
            touch_file: Some(touch_path.to_string_lossy().into_owned()),
        };
        let (ws_tx, mut ws_rx) = broadcast::channel(16);
        let mgr = ScreenPowerManager::new(cfg, false, ws_tx);
        let t0 = Instant::now();

        // While inside a turn, idle timeout must NOT black out the screen.
        mgr.wake_at(t0, 12, true).await;
        mgr.tick_once(t0 + Duration::from_secs(120), 12).await;
        assert!(mgr.is_on().await);

        // End turn, then advance past idle_blackout_secs -> fades off and broadcasts screen_off.
        mgr.end_turn_at(t0 + Duration::from_secs(120)).await;
        mgr.tick_once(t0 + Duration::from_secs(181), 12).await;
        assert!(!mgr.is_on().await);
        assert_eq!(mgr.current_brightness_pct().await, 0);
        match ws_rx.try_recv().unwrap() {
            WsMessage::VoiceEvent {
                event,
                brightness_pct,
                ..
            } => {
                assert_eq!(event, "screen_off");
                assert_eq!(brightness_pct, Some(0));
            }
            other => panic!("unexpected ws message: {other:?}"),
        }

        // Touch file creation wakes screen back up at night brightness (hour=23).
        std::fs::write(&touch_path, "1").unwrap();
        mgr.tick_once(t0 + Duration::from_secs(182), 23).await;
        assert!(mgr.is_on().await);
        assert_eq!(mgr.current_brightness_pct().await, 12);
        match ws_rx.try_recv().unwrap() {
            WsMessage::VoiceEvent {
                event,
                brightness_pct,
                ..
            } => {
                assert_eq!(event, "screen_on");
                assert_eq!(brightness_pct, Some(12));
            }
            other => panic!("unexpected ws message: {other:?}"),
        }

        let _ = std::fs::remove_file(&touch_path);
    }
}
