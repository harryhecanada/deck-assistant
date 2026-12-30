pub mod hermes_gateway;
pub mod home_assistant;
pub mod ollama;
pub mod openai_compat;
pub mod stdio_cli;

use std::sync::Arc;

use crate::{HarnessError, HarnessRegistry};

pub use hermes_gateway::HermesGatewayHarness;
pub use home_assistant::HomeAssistantHarness;
pub use ollama::OllamaHarness;
pub use openai_compat::OpenAiCompatHarness;
pub use stdio_cli::StdioCliHarness;

pub fn build_default_registry() -> HarnessRegistry {
    let mut registry = HarnessRegistry::new();

    registry.register(
        "stdio_cli",
        Arc::new(|cfg| {
            let cmd = cfg
                .command
                .clone()
                .ok_or_else(|| HarnessError::Config("stdio_cli requires `command`".into()))?;
            Ok(Box::new(StdioCliHarness::new(
                cmd,
                cfg.args.clone(),
                cfg.env.clone(),
            )))
        }),
    );

    registry.register(
        "openai_compat",
        Arc::new(|cfg| {
            let base_url = cfg
                .base_url
                .clone()
                .ok_or_else(|| HarnessError::Config("openai_compat requires `base_url`".into()))?;
            let model = cfg.model.clone().unwrap_or_else(|| "default".into());
            let api_key = cfg
                .api_key_env
                .as_deref()
                .and_then(|k| std::env::var(k).ok());
            let mut adapter = OpenAiCompatHarness::new(
                base_url,
                model,
                api_key,
                cfg.system_prompt.clone(),
            );
            if let Some(max_turns) = cfg.max_history_turns {
                adapter = adapter.with_max_history_turns(max_turns);
            }
            Ok(Box::new(adapter))
        }),
    );

    registry.register(
        "ollama",
        Arc::new(|cfg| Ok(Box::new(OllamaHarness::from_config(cfg)?))),
    );

    registry.register(
        "home_assistant",
        Arc::new(|cfg| {
            let base_url = cfg.base_url.clone().ok_or_else(|| {
                HarnessError::Config("home_assistant requires `base_url`".into())
            })?;
            let token = cfg
                .api_key_env
                .as_deref()
                .and_then(|k| std::env::var(k).ok())
                .unwrap_or_default();
            Ok(Box::new(HomeAssistantHarness::new(base_url, token)))
        }),
    );

    registry.register(
        "hermes_gateway",
        Arc::new(|cfg| Ok(Box::new(HermesGatewayHarness::from_config(cfg)?))),
    );

    registry
}
