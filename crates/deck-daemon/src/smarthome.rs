use deck_core::{SmartDomain, SmartEntity};
use serde_json::{json, Map, Value};
use tracing::warn;

use crate::state::AppState;

pub async fn execute_action(
    state: &AppState,
    entity_id: &str,
    service: &str,
    data: Value,
) -> Result<String, String> {
    let (ha_url, ha_token) = {
        let hub = state.hub.read().await;
        (hub.ha_url.clone(), hub.ha_token.clone())
    };

    if let (Some(url), Some(token)) = (ha_url, ha_token) {
        if !url.is_empty() && !token.is_empty() {
            return call_home_assistant(state, &url, &token, entity_id, service, data).await;
        }
    }

    apply_demo_action(state, entity_id, service, data).await
}

async fn call_home_assistant(
    state: &AppState,
    base_url: &str,
    token: &str,
    entity_id: &str,
    service: &str,
    data: Value,
) -> Result<String, String> {
    let domain = entity_id
        .split('.')
        .next()
        .filter(|d| !d.is_empty())
        .unwrap_or("homeassistant");
    let endpoint = format!(
        "{}/api/services/{}/{}",
        base_url.trim_end_matches('/'),
        domain,
        service
    );
    let mut payload = match data {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    if entity_id == "light.all" || entity_id == "all" {
        payload.insert("entity_id".into(), Value::String("all".into()));
    } else if !entity_id.is_empty() {
        payload.insert("entity_id".into(), Value::String(entity_id.to_string()));
    }

    let resp = state
        .http
        .post(&endpoint)
        .bearer_auth(token)
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("Home Assistant request failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("Home Assistant returned HTTP {}", resp.status()));
    }

    let _ = apply_demo_action(state, entity_id, service, Value::Object(payload)).await;
    Ok(format!("Called {domain}.{service} on {entity_id}"))
}

pub async fn sync_home_assistant_states(state: &AppState) {
    let (ha_url, ha_token) = {
        let hub = state.hub.read().await;
        (hub.ha_url.clone(), hub.ha_token.clone())
    };
    let (Some(url), Some(token)) = (ha_url, ha_token) else {
        return;
    };
    if url.is_empty() || token.is_empty() {
        return;
    }

    let endpoint = format!("{}/api/states", url.trim_end_matches('/'));
    let resp = match state.http.get(&endpoint).bearer_auth(&token).send().await {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            warn!(status = %r.status(), "Home Assistant state sync returned error");
            return;
        }
        Err(err) => {
            warn!(error = %err, "Home Assistant state sync failed");
            return;
        }
    };

    let Ok(items) = resp.json::<Vec<Value>>().await else {
        return;
    };
    let mut parsed = Vec::new();
    for item in items {
        let Some(entity_id) = item.get("entity_id").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(domain) = parse_domain(entity_id) else {
            continue;
        };
        let state_str = item
            .get("state")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let attrs = item.get("attributes").cloned().unwrap_or_else(|| json!({}));
        let name = attrs
            .get("friendly_name")
            .and_then(|v| v.as_str())
            .unwrap_or(entity_id)
            .to_string();
        parsed.push(SmartEntity {
            entity_id: entity_id.to_string(),
            domain,
            name,
            room: "Home".into(),
            state: state_str,
            attributes: attrs,
        });
    }
    if !parsed.is_empty() {
        let mut hub = state.hub.write().await;
        hub.entities = parsed;
    }
}

fn parse_domain(entity_id: &str) -> Option<SmartDomain> {
    match entity_id.split('.').next()? {
        "light" => Some(SmartDomain::Light),
        "climate" => Some(SmartDomain::Climate),
        "switch" => Some(SmartDomain::Switch),
        "media_player" => Some(SmartDomain::MediaPlayer),
        "vacuum" => Some(SmartDomain::Vacuum),
        "weather" => Some(SmartDomain::Weather),
        "calendar" => Some(SmartDomain::Calendar),
        "script" => Some(SmartDomain::Script),
        _ => None,
    }
}

async fn apply_demo_action(
    state: &AppState,
    entity_id: &str,
    service: &str,
    data: Value,
) -> Result<String, String> {
    let mut hub = state.hub.write().await;

    if entity_id == "light.all" || (entity_id == "all" && service.starts_with("turn_")) {
        let target_state = if service == "turn_off" { "off" } else { "on" };
        for ent in &mut hub.entities {
            if ent.domain == SmartDomain::Light {
                ent.state = target_state.into();
            }
        }
        return Ok(format!("All lights turned {target_state}"));
    }

    if entity_id.starts_with("script.") {
        match entity_id {
            "script.good_morning" => {
                for ent in &mut hub.entities {
                    if ent.domain == SmartDomain::Light {
                        ent.state = "on".into();
                        if let Some(obj) = ent.attributes.as_object_mut() {
                            obj.insert("brightness_pct".into(), json!(80));
                        }
                    } else if ent.entity_id == "switch.coffee_maker" {
                        ent.state = "on".into();
                    }
                }
                return Ok("Ran Good Morning routine".into());
            }
            "script.movie_night" => {
                for ent in &mut hub.entities {
                    if ent.entity_id == "light.living_room" {
                        ent.state = "on".into();
                        if let Some(obj) = ent.attributes.as_object_mut() {
                            obj.insert("brightness_pct".into(), json!(20));
                        }
                    } else if ent.domain == SmartDomain::Light {
                        ent.state = "off".into();
                    }
                }
                return Ok("Ran Movie Night routine".into());
            }
            "script.goodnight" => {
                for ent in &mut hub.entities {
                    if ent.domain == SmartDomain::Light {
                        ent.state = "off".into();
                    } else if ent.domain == SmartDomain::Climate {
                        if let Some(obj) = ent.attributes.as_object_mut() {
                            obj.insert("temperature".into(), json!(19.0));
                        }
                    }
                }
                hub.device.dnd = true;
                hub.device.night_mode = true;
                return Ok("Ran Goodnight routine".into());
            }
            _ => {}
        }
    }

    let Some(ent) = hub.entities.iter_mut().find(|e| e.entity_id == entity_id) else {
        return Err(format!("entity not found: {entity_id}"));
    };

    match ent.domain {
        SmartDomain::Light => {
            match service {
                "turn_on" => ent.state = "on".into(),
                "turn_off" => ent.state = "off".into(),
                "toggle" => ent.state = if ent.state == "on" { "off" } else { "on" }.into(),
                _ => {}
            }
            if let Some(pct) = data.get("brightness_pct").and_then(|v| v.as_u64()) {
                let pct = pct.min(100);
                if let Some(obj) = ent.attributes.as_object_mut() {
                    obj.insert("brightness_pct".into(), json!(pct));
                }
                if pct > 0 {
                    ent.state = "on".into();
                } else {
                    ent.state = "off".into();
                }
            }
            Ok(format!("{} is now {}", ent.name, ent.state))
        }
        SmartDomain::Switch => {
            match service {
                "turn_on" => ent.state = "on".into(),
                "turn_off" => ent.state = "off".into(),
                "toggle" => ent.state = if ent.state == "on" { "off" } else { "on" }.into(),
                _ => {}
            }
            Ok(format!("{} is now {}", ent.name, ent.state))
        }
        SmartDomain::Climate => {
            if service == "set_temperature" {
                if let Some(temp) = data.get("temperature").and_then(|v| v.as_f64()) {
                    let clamped = (temp * 2.0).round() / 2.0;
                    if let Some(obj) = ent.attributes.as_object_mut() {
                        obj.insert("temperature".into(), json!(clamped.clamp(10.0, 32.0)));
                    }
                }
            } else if service == "set_hvac_mode" {
                if let Some(mode) = data.get("hvac_mode").and_then(|v| v.as_str()) {
                    ent.state = mode.to_string();
                }
            }
            Ok(format!("Updated {}", ent.name))
        }
        SmartDomain::MediaPlayer => {
            match service {
                "media_play" => ent.state = "playing".into(),
                "media_pause" => ent.state = "paused".into(),
                "media_play_pause" => {
                    ent.state = if ent.state == "playing" {
                        "paused"
                    } else {
                        "playing"
                    }
                    .into();
                }
                "media_next_track" | "media_previous_track" => {
                    if let Some(obj) = ent.attributes.as_object_mut() {
                        let len = obj
                            .get("playlist")
                            .and_then(|v| v.as_array())
                            .map(|a| a.len())
                            .unwrap_or(0);
                        if len > 0 {
                            let cur = obj
                                .get("track_index")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as usize;
                            let next = if service == "media_next_track" {
                                (cur + 1) % len
                            } else {
                                (cur + len - 1) % len
                            };
                            obj.insert("track_index".into(), json!(next));
                            if let Some(track) = obj
                                .get("playlist")
                                .and_then(|v| v.as_array())
                                .and_then(|a| a.get(next))
                                .cloned()
                            {
                                if let Some(t) = track.get("title") {
                                    obj.insert("media_title".into(), t.clone());
                                }
                                if let Some(a) = track.get("artist") {
                                    obj.insert("media_artist".into(), a.clone());
                                }
                            }
                        }
                    }
                }
                "volume_set" => {
                    if let Some(lvl) = data.get("volume_level").and_then(|v| v.as_f64()) {
                        if let Some(obj) = ent.attributes.as_object_mut() {
                            obj.insert("volume_level".into(), json!(lvl.clamp(0.0, 1.0)));
                        }
                    }
                }
                _ => {}
            }
            Ok(format!("{} -> {}", ent.name, ent.state))
        }
        SmartDomain::Vacuum => {
            match service {
                "start" => ent.state = "cleaning".into(),
                "pause" => ent.state = "paused".into(),
                "return_to_base" => ent.state = "returning".into(),
                _ => {}
            }
            Ok(format!("{} is {}", ent.name, ent.state))
        }
        SmartDomain::Script => {
            ent.state = "on".into();
            Ok(format!("Triggered {}", ent.name))
        }
        SmartDomain::Weather | SmartDomain::Calendar => Ok(format!("{} refreshed", ent.name)),
    }
}
