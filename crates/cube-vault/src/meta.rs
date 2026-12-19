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
    /// Qwen4-MoE (text): hyper-connections, Gated DeltaNet + QSA indexed attention, n-gram embedding (PLE), experts with
    /// a shared expert. Tensors are found by name through `tensors`; see `Qwen4` and docs/QWEN4_MOE.md.
    Qwen4Moe,
    /// Described by an architecture file (`ModelMeta::graph`), run by the graph engine: a model type added without code.
    Graph,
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

/// A model packed from an architecture file (cube_vault::arch): the file itself travels with the vault.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphMeta {
    /// the architecture file's name and its full text
    pub name: String,
    pub arch: String,
    /// f32 count of `RESI`
    pub resident_len: usize,
    /// per attention op of the layers, in order: (K/V values per token, sliding window or 0). Not stored: worked out
    /// from the architecture file and config.json when the vault opens (`Vault::open`), for KV sizing.
    #[serde(skip, default)]
    pub attn: Vec<(usize, usize)>,
}

/// Qwen4-MoE description (config numbers the engine needs beyond `ModelMeta`). Every tensor is located by its source
/// name in `ModelMeta::tensors`: matrices are sub-blobs of the layer streams, vectors and conv kernels are in `RESI`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Qwen4 {
    /// source tensor name prefix of the text model, e.g. "model.language_model."
    pub prefix: String,
    /// per layer: 0 = Gated DeltaNet (linear attention), 1 = QSA indexed attention
    pub layer_kinds: Vec<u8>,
    /// hyper-connection streams and the low-rank size of their mixers
    pub hc: usize,
    pub hc_rank: usize,
    pub lin_key_heads: usize,
    pub lin_value_heads: usize,
    pub lin_key_dim: usize,
    pub lin_value_dim: usize,
    pub lin_conv: usize,
    /// rotary dims (head_dim x partial_rotary_factor); text positions are equal on all M-RoPE axes
    pub rot_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: usize,
    pub shared_inter: usize,
    /// stream of the final hyper-connection mixer matrices (input_mix_weight_down, input_mix_weight_up)
    pub mixer_stream: usize,
    pub ple: Vec<Ple>,
    /// f32 count of `RESI`
    pub resident_len: usize,
    /// activation of the DeltaNet output gate (RMSNormGated): config `output_gate_type` or `hidden_act` - "sigmoid" in
    /// the released model, "silu" by default. None in vaults packed before it was recorded: read the vault's config.json
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_act: Option<String>,
    /// the EOS id the n-gram hashes use: the text config's `eos_token_id` (its first), not generation_config's list.
    /// None in vaults packed before it was recorded: read the vault's config.json
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_eos: Option<i64>,
    /// the `(1 + w)` RMSNorm weights (hc_norm, q/k_norm, indexer q/k_layernorm, PLE norm_key/norm_query/norm_conv) are
    /// stored folded as `1 + w`, as mlx-lm saves its own Qwen4 port: the engine scales by the stored value. false (and
    /// absent in older vaults): stored as `w`, like the bf16 release
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub norm_folded: bool,
}

/// One n-gram embedding (PLE) layer. Its table (`rows` x `dim`, bf16) is split over `table_streams` streams from
/// `table_stream0`, `shard_rows` rows each (the last may be shorter); a stream's sub-blob k holds rows
/// [k*block_rows, (k+1)*block_rows) of its shard as one huffman4 matrix, so a row costs one block read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ple {
    /// 0-based layer index
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub embed_dim: usize,
    /// int64 hash multipliers, head vocab sizes and offsets (exact; f32 cannot hold them)
    pub multipliers: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub rows: usize,
    pub dim: usize,
    pub table_stream0: usize,
    pub table_streams: usize,
    pub shard_rows: usize,
    pub block_rows: usize,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen4: Option<Qwen4>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<GraphMeta>,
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
    /// this sub-blob holds only `[e][r0..r1]` of the source tensor (fused experts: gate_up_proj [E, 2I, H] is split
    /// into gate rows 0..I and up rows I..2I of expert e)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<[usize; 3]>,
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
        if let Some(q) = &self.qwen4 {
            return q.resident_len;
        }
        if let Some(g) = &self.graph {
            return g.resident_len;
        }
        self.layers * self.layer_resident.len + self.hidden
    }
}
