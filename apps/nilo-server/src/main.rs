//! Thin binary launcher for the NILO workspace.
//! Runtime logic lives in the `nilo-runtime` crate.

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    nilo_runtime::run().await
}
