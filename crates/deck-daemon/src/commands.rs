use std::sync::Arc;
use std::time::{Duration, Instant};

use deck_core::{SmartDomain, SmartEntity, TimerStatus};
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use serde_json::json;
use tracing::info;

use crate::hardware::{self, LocalDateTime};
use crate::smarthome;
use crate::state::AppState;

const STEP_PCT: i16 = 15;
const MULTI_ACTION_TIMEOUT: Duration = Duration::from_secs(4);

pub async fn try_handle_local_command(state: &Arc<AppState>, raw_text: &str) -> Option<String> {
    let started = Instant::now();
    let result = try_handle_local_command_inner(state, raw_text).await;
    if let Some((intent, reply)) = result {
        info!(
            intent,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "local command handled"
        );
        return Some(reply);
    }
    None
}

async fn try_handle_local_command_inner(
    state: &Arc<AppState>,
    raw_text: &str,
) -> Option<(&'static str, String)> {
    let text = raw_text.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();

    if lower.contains("cancel timer") || lower.contains("clear timer") {
        let mut hub = state.hub.write().await;
        let count = hub.timers.len();
        hub.timers.clear();
        let reply = if count == 0 {
            "No active timers to cancel.".into()
        } else {
            format!("Cancelled {count} timer(s).")
        };
        return Some(("en_timer_cancel", reply));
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
        let reply = if dismissed > 0 {
            format!("Dismissed {dismissed} ringing timer(s).")
        } else {
            "No ringing timers right now.".into()
        };
        return Some(("en_timer_dismiss", reply));
    }

    if let Some((duration_secs, label)) = parse_timer_command(&lower) {
        let timer = state.create_timer(label, duration_secs).await;
        return Some((
            "en_timer_start",
            format!(
                "Started {} timer for {}.",
                timer.label,
                format_duration(timer.duration_secs)
            ),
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
            return Some(("en_brightness", format!("Brightness set to {pct}%.")));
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
            return Some(("en_volume", format!("Volume set to {pct}%.")));
        }
    }

    if lower.contains("unmute mic") || lower.contains("unmute microphone") {
        let mut hub = state.hub.write().await;
        hub.device.mic_muted = false;
        return Some(("en_mic_unmute", "Microphone unmuted.".into()));
    }
    if lower.contains("mute mic") || lower.contains("mute microphone") {
        let mut hub = state.hub.write().await;
        hub.device.mic_muted = true;
        return Some(("en_mic_mute", "Microphone muted.".into()));
    }

    if lower.contains("night mode") {
        let on = !lower.contains("off") && !lower.contains("disable");
        let mut hub = state.hub.write().await;
        hub.device.night_mode = on;
        return Some((
            "en_night_mode",
            format!("Night mode {}.", if on { "enabled" } else { "disabled" }),
        ));
    }

    if lower.contains("do not disturb") || lower.contains("dnd") {
        let on = !lower.contains("off") && !lower.contains("disable");
        let mut hub = state.hub.write().await;
        hub.device.dnd = on;
        return Some((
            "en_dnd",
            format!(
                "Do Not Disturb {}.",
                if on { "enabled" } else { "disabled" }
            ),
        ));
    }

    if lower.contains("game mode") || lower.contains("gamescope") {
        let current = detect_current_session();
        let plan = plan_switch(current, SessionMode::Gamescope);
        let dry_run = !state.hardware_enabled;
        let reply = match execute_switch_plan(&plan, dry_run) {
            Ok(()) => "Switching to Steam Game Mode.".into(),
            Err(err) => format!("Could not switch to Game Mode: {err}"),
        };
        return Some(("en_session_gamescope", reply));
    }

    if lower.contains("switch to desktop") || lower.contains("switch to plasma") {
        let current = detect_current_session();
        let plan = plan_switch(current, SessionMode::Plasma);
        let dry_run = !state.hardware_enabled;
        let reply = match execute_switch_plan(&plan, dry_run) {
            Ok(()) => "Switching to Plasma Desktop.".into(),
            Err(err) => format!("Could not switch to Desktop: {err}"),
        };
        return Some(("en_session_plasma", reply));
    }

    if (lower.contains("turn off") || lower.contains("lights off")) && lower.contains("light") {
        let _ = smarthome::execute_action(state, "light.all", "turn_off", json!({})).await;
        return Some(("en_lights_off", "Turned off all lights.".into()));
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
        let reply = if target == "light.all" {
            "Turned on all lights.".into()
        } else {
            format!("Turned on {target}.")
        };
        return Some(("en_lights_on", reply));
    }

    // --- Chinese fast-path commands ---

    if let Some(reply) = try_handle_zh_time_date(text, hardware::local_date_time()) {
        return Some(("zh_time_date", reply));
    }

    if is_zh_weather_query(text) {
        let weather_ent = {
            let hub = state.hub.read().await;
            hub.entities
                .iter()
                .find(|e| e.domain == SmartDomain::Weather)
                .cloned()
        };
        return weather_ent.map(|ent| ("zh_weather", format_zh_weather_reply(&ent)));
    }

    if let Some(reply) = try_handle_zh_volume(state, text).await {
        return Some(("zh_volume", reply));
    }

    if let Some(reply) = try_handle_zh_brightness(state, text).await {
        return Some(("zh_brightness", reply));
    }

    if let Some(reply) = try_handle_zh_lights_switches(state, text).await {
        return Some(("zh_smarthome", reply));
    }

    None
}

fn try_handle_zh_time_date(text: &str, dt: LocalDateTime) -> Option<String> {
    let asks_time = text.contains("现在几点")
        || text.contains("几点了")
        || text.contains("几时了")
        || text.contains("现在时间");
    let asks_weekday = text.contains("今天星期几") || text.contains("今天周几");
    let asks_date =
        text.contains("今天几号") || text.contains("几月几号") || text.contains("今天日期");

    if !asks_time && !asks_weekday && !asks_date {
        return None;
    }

    let weekdays = ["日", "一", "二", "三", "四", "五", "六"];
    let wday = weekdays.get(dt.weekday as usize).copied().unwrap_or("日");

    let mut parts = Vec::new();
    if asks_date && asks_weekday {
        parts.push(format!("今天是{}年{}月{}日，星期{}", dt.year, dt.month, dt.day, wday));
    } else if asks_date {
        parts.push(format!("今天是{}年{}月{}日", dt.year, dt.month, dt.day));
    } else if asks_weekday {
        parts.push(format!("今天是星期{wday}"));
    }
    if asks_time {
        parts.push(format!("现在是{}点{:02}分", dt.hour, dt.minute));
    }
    Some(format!("{}。", parts.join("，")))
}

fn is_zh_weather_query(text: &str) -> bool {
    if text.contains("空调") {
        return false;
    }
    text.contains("天气")
        || text.contains("冷不冷")
        || text.contains("冷吗")
        || text.contains("热吗")
        || text.contains("热不热")
        || text.contains("下雨")
        || text.contains("气温")
        || text.contains("多少度")
}

fn weather_condition_zh(state: &str) -> &'static str {
    match state.to_ascii_lowercase().as_str() {
        "sunny" | "clear" => "晴",
        "clear-night" => "晴朗",
        "partlycloudy" | "partly cloudy" => "多云",
        "cloudy" => "阴",
        "rainy" => "有雨",
        "pouring" => "大雨",
        "snowy" => "下雪",
        "snowy-rainy" => "雨夹雪",
        "fog" | "mist" => "有雾",
        "windy" | "windy-variant" => "大风",
        "lightning" | "lightning-rainy" => "雷雨",
        "hail" => "冰雹",
        _ => "未知天气",
    }
}

fn format_weather_number(v: f64) -> String {
    if (v - v.round()).abs() < 0.05 {
        format!("{:.0}", v.round())
    } else {
        format!("{v:.1}")
    }
}

fn format_zh_weather_reply(ent: &SmartEntity) -> String {
    let cond = weather_condition_zh(&ent.state);
    let temp = ent.attributes.get("temperature").and_then(|v| v.as_f64());
    let unit_zh = match ent
        .attributes
        .get("unit")
        .or_else(|| ent.attributes.get("temperature_unit"))
        .and_then(|v| v.as_str())
        .map(str::trim)
    {
        Some("°F" | "℉" | "F") => "华氏度",
        _ => "度",
    };

    let mut reply = if let Some(t) = temp {
        let t_str = format_weather_number(t);
        format!("现在外面{cond}，气温{t_str}{unit_zh}")
    } else {
        format!("现在外面{cond}")
    };

    if let (Some(high), Some(low)) = (
        ent.attributes.get("high").and_then(|v| v.as_f64()),
        ent.attributes.get("low").and_then(|v| v.as_f64()),
    ) {
        reply.push_str(&format!(
            "，今天{}到{}{unit_zh}",
            format_weather_number(low.round()),
            format_weather_number(high.round()),
        ));
    } else if let Some(hum) = ent.attributes.get("humidity").and_then(|v| v.as_f64()) {
        reply.push_str(&format!("，湿度百分之{}", format_weather_number(hum)));
    }

    reply.push('。');
    reply
}

async fn try_handle_zh_volume(state: &Arc<AppState>, text: &str) -> Option<String> {
    if text.contains("取消静音") || text.contains("恢复声音") || text.contains("打开声音") {
        let pct = {
            let mut hub = state.hub.write().await;
            hub.device.speaker_muted = false;
            hub.device.volume_pct
        };
        if state.hardware_enabled {
            hardware::set_volume(pct, false).await;
        }
        return Some(format!("已取消静音，当前音量{pct}%。"));
    }

    if text.contains("静音") || text.contains("关掉声音") || text.contains("关闭声音") {
        let pct = {
            let mut hub = state.hub.write().await;
            hub.device.speaker_muted = true;
            hub.device.volume_pct
        };
        if state.hardware_enabled {
            hardware::set_volume(pct, true).await;
        }
        return Some("已静音。".into());
    }

    let mentions_volume = text.contains("音量")
        || text.contains("声音")
        || text.contains("大声")
        || text.contains("小声");
    if !mentions_volume {
        return None;
    }

    let is_up = text.contains("大声")
        || text.contains("调大")
        || text.contains("调高")
        || text.contains("高一点")
        || text.contains("大一点")
        || text.contains("响一点");
    let is_down = text.contains("小声")
        || text.contains("调小")
        || text.contains("调低")
        || text.contains("低一点")
        || text.contains("小一点")
        || text.contains("轻一点");

    let next_pct = if let Some(num) = extract_zh_or_arabic_number(text) {
        num.min(100) as u8
    } else if is_up {
        let cur = state.hub.read().await.device.volume_pct as i16;
        (cur + STEP_PCT).clamp(0, 100) as u8
    } else if is_down {
        let cur = state.hub.read().await.device.volume_pct as i16;
        (cur - STEP_PCT).clamp(0, 100) as u8
    } else {
        return None;
    };

    let muted = {
        let mut hub = state.hub.write().await;
        hub.device.volume_pct = next_pct;
        hub.device.speaker_muted
    };
    if state.hardware_enabled {
        hardware::set_volume(next_pct, muted).await;
    }
    Some(format!("音量已调到{next_pct}%。"))
}

async fn try_handle_zh_brightness(state: &Arc<AppState>, text: &str) -> Option<String> {
    let mentions_brightness = text.contains("亮度")
        || text.contains("亮一点")
        || text.contains("暗一点")
        || text.contains("调亮")
        || text.contains("调暗");
    if !mentions_brightness {
        return None;
    }

    let is_up = text.contains("亮一点")
        || text.contains("调亮")
        || text.contains("调高")
        || text.contains("高一点")
        || text.contains("亮些");
    let is_down = text.contains("暗一点")
        || text.contains("调暗")
        || text.contains("调低")
        || text.contains("低一点")
        || text.contains("暗些");

    let next_pct = if let Some(num) = extract_zh_or_arabic_number(text) {
        num.min(100) as u8
    } else if is_up {
        let cur = state.hub.read().await.device.brightness_pct as i16;
        (cur + STEP_PCT).clamp(0, 100) as u8
    } else if is_down {
        let cur = state.hub.read().await.device.brightness_pct as i16;
        (cur - STEP_PCT).clamp(0, 100) as u8
    } else {
        return None;
    };

    {
        let mut hub = state.hub.write().await;
        hub.device.brightness_pct = next_pct;
    }
    if state.hardware_enabled {
        hardware::set_brightness_pct(next_pct).await;
    }
    Some(format!("亮度已调到{next_pct}%。"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LightSwitchAction {
    entity_id: String,
    label: String,
    service: &'static str,
}

fn split_zh_clauses(text: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    let delimiters = ["并且", "而且", "然后", "以及", "，", ",", "；", ";", "和"];
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        if let Some(delim) = delimiters.iter().find(|d| rest.starts_with(**d)) {
            let part = text[start..i].trim();
            if !part.is_empty() {
                clauses.push(part);
            }
            i += delim.len();
            start = i;
        } else {
            let ch = rest.chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        clauses.push(tail);
    }
    clauses
}

fn entity_matches_zh_clause(ent: &SmartEntity, clause_lower: &str) -> bool {
    let name_lower = ent.name.to_ascii_lowercase();
    let room_lower = ent.room.to_ascii_lowercase();
    let id_lower = ent.entity_id.to_ascii_lowercase();

    if !name_lower.is_empty() && clause_lower.contains(&name_lower) {
        return true;
    }

    const ALIASES: &[(&str, &[&str])] = &[
        ("客厅", &["living room", "living_room", "客厅"]),
        ("卧室", &["bedroom", "卧室", "房间"]),
        ("厨房", &["kitchen", "厨房"]),
        ("办公室", &["office", "办公室"]),
        ("书房", &["office", "study", "desk", "书房"]),
        ("台灯", &["desk lamp", "desk", "台灯"]),
        ("走廊", &["hallway", "走廊"]),
        ("浴室", &["bathroom", "浴室"]),
        ("卫生间", &["bathroom", "restroom", "卫生间"]),
        ("玄关", &["entry", "foyer", "玄关"]),
        ("餐厅", &["dining", "餐厅"]),
        ("咖啡", &["coffee", "咖啡"]),
        ("净化器", &["purifier", "净化器"]),
        ("风扇", &["fan", "风扇"]),
    ];

    for (zh_kw, targets) in ALIASES {
        if clause_lower.contains(zh_kw)
            && targets.iter().any(|t| {
                name_lower.contains(t) || room_lower.contains(t) || id_lower.contains(t)
            })
        {
            return true;
        }
    }

    false
}

fn parse_zh_light_switch_clause(
    clause: &str,
    entities: &[SmartEntity],
) -> Option<LightSwitchAction> {
    let c = clause.trim().trim_matches(|ch: char| {
        matches!(ch, '。' | '！' | '？' | '!' | '?' | '.' | ' ')
    });
    if c.is_empty()
        || c.contains("空调")
        || c.contains("音量")
        || c.contains("声音")
        || c.contains("静音")
        || c.contains("亮度")
    {
        return None;
    }

    let service = if c.contains("关掉")
        || c.contains("关闭")
        || c.contains("关上")
        || c.contains("关灯")
        || c.contains("熄灭")
        || c.contains("关了")
        || c.contains("全关")
    {
        "turn_off"
    } else if c.contains("打开")
        || c.contains("开启")
        || c.contains("开灯")
        || c.contains("开了")
        || c.contains("全开")
    {
        "turn_on"
    } else {
        return None;
    };

    let c_lower = c.to_ascii_lowercase();
    let mentions_light = c.contains('灯');
    let wants_all = (c.contains("所有") || c.contains("全部")) && mentions_light
        || c.contains("全开")
        || c.contains("全关");

    if wants_all && mentions_light {
        return Some(LightSwitchAction {
            entity_id: "light.all".into(),
            label: "所有灯".into(),
            service,
        });
    }

    // Prefer exact domain match when user says 灯.
    let matched = entities.iter().find(|e| {
        matches!(e.domain, SmartDomain::Light | SmartDomain::Switch)
            && (!mentions_light || e.domain == SmartDomain::Light)
            && entity_matches_zh_clause(e, &c_lower)
    });

    if let Some(ent) = matched {
        return Some(LightSwitchAction {
            entity_id: ent.entity_id.clone(),
            label: ent.name.clone(),
            service,
        });
    }

    if mentions_light {
        return Some(LightSwitchAction {
            entity_id: "light.all".into(),
            label: "灯".into(),
            service,
        });
    }

    None
}

async fn try_handle_zh_lights_switches(state: &Arc<AppState>, text: &str) -> Option<String> {
    let entities = {
        let hub = state.hub.read().await;
        hub.entities.clone()
    };

    let clauses = split_zh_clauses(text);
    let actions: Vec<LightSwitchAction> = if clauses.len() > 1 {
        let mut parsed = Vec::with_capacity(clauses.len());
        for cl in clauses {
            let trimmed = cl.trim().trim_matches(|ch: char| {
                matches!(ch, '。' | '！' | '？' | '!' | '?' | '.' | ' ')
            });
            if matches!(
                trimmed,
                "" | "对"
                    | "嗯"
                    | "哦"
                    | "哎"
                    | "好"
                    | "好的"
                    | "行"
                    | "可以"
                    | "那"
                    | "那你"
                    | "请"
                    | "请你"
                    | "帮我"
                    | "麻烦"
            ) {
                continue;
            }
            parsed.push(parse_zh_light_switch_clause(cl, &entities)?);
        }
        if parsed.is_empty() {
            return None;
        }
        parsed
    } else {
        vec![parse_zh_light_switch_clause(text, &entities)?]
    };

    if actions.len() == 1 {
        let action = &actions[0];
        return match smarthome::execute_action(state, &action.entity_id, action.service, json!({}))
            .await
        {
            Ok(_) => {
                let verb = if action.service == "turn_off" {
                    "已关闭"
                } else {
                    "已打开"
                };
                Some(format!("{verb}{}。", action.label))
            }
            Err(err) => Some(format!("操作{}失败：{err}。", action.label)),
        };
    }

    let handles: Vec<_> = actions
        .into_iter()
        .map(|action| {
            let st = Arc::clone(state);
            tokio::spawn(async move {
                let res = tokio::time::timeout(
                    MULTI_ACTION_TIMEOUT,
                    smarthome::execute_action(&st, &action.entity_id, action.service, json!({})),
                )
                .await;
                match res {
                    Ok(Ok(_)) => {
                        let verb = if action.service == "turn_off" {
                            "已关闭"
                        } else {
                            "已打开"
                        };
                        format!("{verb}{}", action.label)
                    }
                    Ok(Err(_)) | Err(_) => format!("{}操作失败", action.label),
                }
            })
        })
        .collect();

    let mut confirmations = Vec::with_capacity(handles.len());
    for handle in handles {
        match handle.await {
            Ok(msg) => confirmations.push(msg),
            Err(_) => confirmations.push("部分操作失败".into()),
        }
    }
    Some(format!("{}。", confirmations.join("，")))
}

fn extract_zh_or_arabic_number(text: &str) -> Option<u64> {
    let mut digits = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            break;
        }
    }
    if !digits.is_empty() {
        if let Ok(v) = digits.parse::<u64>() {
            return Some(v);
        }
    }

    // Remove common idiomatic phrases containing `一` (e.g. "一点", "一些", "一下")
    // so relative commands like "大声一点" do not parse as 1%.
    let cleaned = text
        .replace("一点儿", "")
        .replace("一点", "")
        .replace("一些", "")
        .replace("一下", "")
        .replace("一会", "");
    parse_zh_number(&cleaned)
}

fn parse_zh_number(text: &str) -> Option<u64> {
    let digit_val = |c: char| -> Option<u64> {
        match c {
            '零' | '〇' => Some(0),
            '一' => Some(1),
            '二' | '两' => Some(2),
            '三' => Some(3),
            '四' => Some(4),
            '五' => Some(5),
            '六' => Some(6),
            '七' => Some(7),
            '八' => Some(8),
            '九' => Some(9),
            _ => None,
        }
    };

    let mut found = false;
    let mut total = 0u64;
    let mut current = 0u64;

    for ch in text.chars() {
        if let Some(d) = digit_val(ch) {
            found = true;
            current = d;
        } else if ch == '十' {
            found = true;
            let mult = if current == 0 { 1 } else { current };
            total += mult * 10;
            current = 0;
        } else if ch == '百' {
            found = true;
            let mult = if current == 0 { 1 } else { current };
            total += mult * 100;
            current = 0;
        } else if found {
            break;
        }
    }

    found.then_some(total + current)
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

    #[test]
    fn zh_time_date_formats_cleanly() {
        let dt = LocalDateTime {
            year: 2026,
            month: 12,
            day: 30,
            weekday: 3, // Wednesday
            hour: 15,
            minute: 5,
        };
        assert_eq!(
            try_handle_zh_time_date("现在几点了", dt).as_deref(),
            Some("现在是15点05分。")
        );
        assert_eq!(
            try_handle_zh_time_date("今天星期几", dt).as_deref(),
            Some("今天是星期三。")
        );
        assert_eq!(
            try_handle_zh_time_date("今天几号", dt).as_deref(),
            Some("今天是2026年12月30日。")
        );
        assert!(try_handle_zh_time_date("你好呀", dt).is_none());
    }

    #[test]
    fn zh_number_parser_handles_chinese_and_arabic() {
        assert_eq!(extract_zh_or_arabic_number("音量调到50%"), Some(50));
        assert_eq!(extract_zh_or_arabic_number("音量调到五十"), Some(50));
        assert_eq!(extract_zh_or_arabic_number("调到三十五"), Some(35));
        assert_eq!(extract_zh_or_arabic_number("调到十"), Some(10));
        assert_eq!(extract_zh_or_arabic_number("调到一百"), Some(100));
        assert_eq!(extract_zh_or_arabic_number("调到八"), Some(8));
        assert_eq!(extract_zh_or_arabic_number("大声一点"), None);
    }

    #[tokio::test]
    async fn zh_weather_lights_volume_brightness_and_multi_clause() {
        let cfg = deck_core::AppConfig::default();
        let harness = deck_harness::build_harness(&cfg.harness).unwrap();
        let state = AppState::new(&cfg, harness, false);

        // Weather uses cached weather.* entity; ignores AC queries
        let w = try_handle_local_command(&state, "今天天气怎么样").await.unwrap();
        assert!(w.contains("多云") && w.contains("气温19度"), "got {w}");
        assert!(!w.contains("°C") && !w.contains('%'), "got {w}");
        assert!(try_handle_local_command(&state, "空调多少度").await.is_none());

        // Single light on/off + multi-clause parallel execution
        let r = try_handle_local_command(&state, "打开客厅灯，关闭卧室灯")
            .await
            .unwrap();
        assert!(r.contains("已打开") && r.contains("已关闭"), "got {r}");
        {
            let hub = state.hub.read().await;
            let living = hub
                .entities
                .iter()
                .find(|e| e.entity_id == "light.living_room")
                .unwrap();
            let bed = hub
                .entities
                .iter()
                .find(|e| e.entity_id == "light.bedroom")
                .unwrap();
            assert_eq!(living.state, "on");
            assert_eq!(bed.state, "off");
        }

        // Volume absolute (Chinese numeral), relative +/-15%, mute/unmute
        let v1 = try_handle_local_command(&state, "音量调到五十").await.unwrap();
        assert!(v1.contains("50%"), "got {v1}");
        assert_eq!(state.hub.read().await.device.volume_pct, 50);

        let v2 = try_handle_local_command(&state, "大声一点").await.unwrap();
        assert!(v2.contains("65%"), "got {v2}");
        assert_eq!(state.hub.read().await.device.volume_pct, 65);

        let v3 = try_handle_local_command(&state, "小声一点").await.unwrap();
        assert!(v3.contains("50%"), "got {v3}");
        assert_eq!(state.hub.read().await.device.volume_pct, 50);

        let _ = try_handle_local_command(&state, "静音").await.unwrap();
        assert!(state.hub.read().await.device.speaker_muted);
        let _ = try_handle_local_command(&state, "取消静音").await.unwrap();
        assert!(!state.hub.read().await.device.speaker_muted);

        // Brightness absolute + relative
        let b1 = try_handle_local_command(&state, "亮度调到40").await.unwrap();
        assert!(b1.contains("40%"), "got {b1}");
        let b2 = try_handle_local_command(&state, "亮一点").await.unwrap();
        assert!(b2.contains("55%"), "got {b2}");
        let b3 = try_handle_local_command(&state, "暗一点").await.unwrap();
        assert!(b3.contains("40%"), "got {b3}");

        // Weather returns None when no weather entity is cached
        {
            let mut hub = state.hub.write().await;
            hub.entities.retain(|e| e.domain != SmartDomain::Weather);
        }
        assert!(try_handle_local_command(&state, "今天天气冷吗").await.is_none());

        // Existing English command still works
        let en = try_handle_local_command(&state, "set volume to 33")
            .await
            .unwrap();
        assert_eq!(en, "Volume set to 33%.");
    }

    #[test]
    fn zh_weather_reply_uses_spoken_units_and_clean_numbers() {
        let rainy = SmartEntity {
            entity_id: "weather.home".into(),
            domain: SmartDomain::Weather,
            name: "Home".into(),
            room: "Outside".into(),
            state: "rainy".into(),
            attributes: json!({
                "temperature": 2.7,
                "unit": "°C",
                "humidity": 96.0,
            }),
        };
        let reply = format_zh_weather_reply(&rainy);
        assert_eq!(reply, "现在外面有雨，气温2.7度，湿度百分之96。");
        assert!(!reply.contains("°C") && !reply.contains('%'));

        let float_hum = SmartEntity {
            entity_id: "weather.home".into(),
            domain: SmartDomain::Weather,
            name: "Home".into(),
            room: "Outside".into(),
            state: "cloudy".into(),
            attributes: json!({
                "temperature": 2.0,
                "temperature_unit": "°C",
                "humidity": 58.3,
            }),
        };
        assert_eq!(
            format_zh_weather_reply(&float_hum),
            "现在外面阴，气温2度，湿度百分之58.3。"
        );
    }

    #[tokio::test]
    async fn zh_lights_off_handles_filler_prefix_and_all_lights() {
        let cfg = deck_core::AppConfig::default();
        let harness = deck_harness::build_harness(&cfg.harness).unwrap();
        let state = AppState::new(&cfg, harness, false);
        let reply = try_handle_local_command(&state, "对，把所有的关灯全部关掉。")
            .await
            .expect("should match filler + all lights off");
        assert_eq!(reply, "已关闭所有灯。");
    }
}
