//! `ModelMeta`: the typed model description in the `META` section (replaces the key/value lines of `vault.idx`).

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arch {
    /// q/k/v/o + gate/up/down per layer (Qwen2/3, Llama, Mistral without sliding window)
    Dense,
    /// Qwen3-MoE: q/k/v/o + router per layer, experts gate/up/down (bf16), softmax-then-top-k routing
    QwenMoe,
    /// gpt-oss: q/k/v/o + router (+ biases, attention sinks), MXFP4 experts, top-k-then-softmax, clamped SwiGLU, sliding layers
    Gptoss,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    Huff4,
    Rans4,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Rope {
    /// inv_freq = theta^(-2i/d), cos/sin computed in f64
    Default { theta: f64 },
    /// Llama 3 frequency scaling
    Llama3 { theta: f64, factor: f64, low: f64, high: f64, orig: f64 },
    /// inverse frequencies given (the `ROPE` section, f32), cos/sin in f32 times `scale` (gpt-oss YaRN)
    Table { scale: f64 },
}

/// Offsets of the per-layer resident vectors inside one layer's slice of `RESI` (in f32 elements).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerResident {
    pub len: usize,
    pub ln_in: usize,
    pub ln_post: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_norm: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_norm: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bq: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bk: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bv: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bo: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bu: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bd: Option<usize>,
    /// gpt-oss attention sinks (one per head)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sinks: Option<usize>,
    /// gpt-oss router bias (one per expert)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router_bias: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    /// expert hidden size
    pub inter: usize,
    /// renormalise the top-k weights (Qwen3-MoE `norm_topk_prob`)
    pub norm_topk: bool,
    /// index of the first expert stream; expert (l, e) is stream `expert_stream0 + slot(l) * experts + e`
    pub expert_stream0: usize,
    /// layers with a dense MLP instead of experts (Qwen3-MoE `decoder_sparse_step` > 1 / `mlp_only_layers`); empty = all
    /// layers are MoE. A dense layer's stream holds gate/up/down (size `ModelMeta::inter`) where a MoE layer has the router.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dense_layers: Vec<usize>,
}

impl Moe {
    /// layer `l` has experts
    pub fn sparse(&self, l: usize) -> bool {
        !self.dense_layers.contains(&l)
    }
    /// index of layer `l` among the MoE layers (None for a dense layer)
    pub fn slot(&self, l: usize) -> Option<usize> {
        self.sparse(l).then(|| l - self.dense_layers.iter().filter(|&&d| d < l).count())
    }
    /// number of expert streams = MoE layers x experts
    pub fn n_experts_total(&self, layers: usize) -> usize {
        (layers - self.dense_layers.iter().filter(|&&d| d < layers).count()) * self.experts
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gptoss {
    pub sliding_window: usize,
    /// 1 = sliding-window attention layer
    pub layer_sliding: Vec<u8>,
    pub swiglu_limit: f64,
    pub swiglu_alpha: f64,
    /// experts stored as bf16 matrices (huff4/rans4, `codec`) instead of MXFP4: checkpoints released or converted with
    /// dequantized `gate_up_proj` / `down_proj`. Each expert's matrices are kept transposed to output-major
    /// ([2*inter, hidden] and [hidden, inter]), the layout of the MXFP4 blocks, so the engine computes both the same way.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bf16_experts: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Source {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    pub packer: String,
    /// the v3-v7 format this vault was converted from
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converted_from: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelMeta {
    pub format: u32,
    pub arch: Arch,
    pub codec: Codec,
    pub hidden: usize,
    /// dense MLP size (the expert size is in `moe.inter`)
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub tie_embeddings: bool,
    /// end-of-sequence token ids (the engine stops on any of them)
    pub eos: Vec<i64>,
    pub rms_eps: f64,
    pub rope: Rope,
    pub layer_resident: LayerResident,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<Moe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gptoss: Option<Gptoss>,
    /// stream index of the embedding and of the lm_head (equal when tied)
    pub embed_stream: usize,
    pub lm_head_stream: usize,
    pub lossy: bool,
    /// lossy size level the matrices were packed at ("q8", "q6", "q5", "q4"; see `quant`); None = lossless
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// precision certificate of a size level (`cube gate`): its output measured against the lossless model
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<Precision>,
    pub source: Source,
    /// where every source tensor went (absent in vaults converted from v3-v7 gpt-oss packs)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensors: Vec<TensorRef>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorRef {
    pub name: String,
    pub shape: Vec<usize>,
    pub src_dtype: String,
    /// "huff4" | "rans4" | "mxf2" | "mxf4" | "f32" (sub-blob in a stream) | "resident" | "alias"
    pub store: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sub: Option<usize>,
    /// offset and count in `RESI`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident: Option<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias_of: Option<String>,
    /// for a quantized matrix (store "q8" .. "q4"): its measured error against the source
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<QuantRef>,
}

/// What a size level does to the model's output, measured against the lossless vault on fixed text (teacher-forced:
/// at every position both models see the same tokens). `passed` = within the level's limits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Precision {
    /// the lossless vault it was measured against (folder name)
    pub reference: String,
    /// the text: "built-in v1" or a file name, with its token count
    pub text: String,
    pub tokens: usize,
    /// KL(lossless || level) per position, in nats: mean, 99th percentile, max
    pub mean_kl: f64,
    pub p99_kl: f64,
    pub max_kl: f64,
    /// fraction of positions where both models put the same token first
    pub top1: f64,
    /// perplexity of the text under the lossless model and under this level
    pub ppl_ref: f64,
    pub ppl: f64,
    pub limit_kl: f64,
    pub limit_top1: f64,
    pub passed: bool,
}

/// Measured error of one quantized matrix (written by the packer, after checking the bound on every weight).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantRef {
    pub bits: u32,
    pub group: usize,
    /// largest |w - value|
    pub max_abs_err: f64,
    /// largest |w - value| / (scale / 2): the guarantee is <= 1
    pub max_err_over_bound: f64,
    /// ||W - W_q|| / ||W||
    pub rel_rmse: f64,
}

impl ModelMeta {
    pub fn expert_stream(&self, layer: usize, expert: usize) -> Option<usize> {
        self.moe.as_ref().and_then(|m| m.slot(layer).map(|s| m.expert_stream0 + s * m.experts + expert))
    }
    /// f32 count of `RESI`: per-layer vectors then the final norm
    pub fn resident_len(&self) -> usize {
        self.layers * self.layer_resident.len + self.hidden
    }
}
