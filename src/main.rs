use clap::Parser;
use tokio::net::TcpListener;
use tracing_subscriber::{EnvFilter, fmt};

use pro_api::{AppState, ServerConfig, build_router};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = ServerConfig::parse();
    if let Err(err) = config.validate_bind_security() {
        tracing::error!("{err}");
        return Err(err.into());
    }
    let bind_addr = config.bind.clone();
    let state = AppState::from_config(config);
    let app = build_router(state);

    let listener = TcpListener::bind(&bind_addr).await?;
    tracing::info!("pro-api listening on http://{bind_addr}");
    tracing::info!("  OpenAI endpoint:    http://{bind_addr}/v1/chat/completions");
    tracing::info!("  Anthropic endpoint: http://{bind_addr}/v1/messages");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("Shutting down pro-api...");
}
