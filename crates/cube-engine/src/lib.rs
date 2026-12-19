//! The CPU inference engine: runs a cube vault (dense, Qwen3-MoE, gpt-oss) streaming its weights from disk.

pub mod abuf;
pub mod backend;
pub mod keel;
pub mod kernels;
pub mod model;
pub mod graph;
pub mod hot;
pub mod patch;
pub mod qwen4;
pub mod sample;
pub mod serve;
pub mod simd;
pub mod spec;
pub mod store;

pub use backend::{Backend, LayerPrefix};
pub use model::{End, Engine, GenStats, Options, Timing};
pub use graph::GraphEngine;
pub use qwen4::Qwen4Engine;

/// The CPU engine for a vault: the Qwen4 engine for Qwen4-MoE vaults, `Engine` for everything else.
pub fn open_cpu(vault: cube_vault::Vault, opt: Options) -> anyhow::Result<Box<dyn Backend>> {
    if vault.meta().arch == cube_vault::meta::Arch::Qwen4Moe {
        Ok(Box::new(Qwen4Engine::open(vault, opt)?))
    } else if vault.meta().arch == cube_vault::meta::Arch::Graph {
        Ok(Box::new(GraphEngine::open(vault, opt)?))
    } else {
        Ok(Box::new(Engine::open(vault, opt)?))
    }
}
