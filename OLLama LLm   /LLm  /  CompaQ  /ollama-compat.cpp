#include "llama-ollama-compat.h"
#include "llama-ollama-compat-util.h"

#include "llama-impl.h"

// Temporary compatibility layer for existing published GGUFs whose metadata
// or tensor layout does not match llama.cpp's current loaders. The goal is to
// minimize user disruption during a transition phase to llama.cpp-compatible
// GGUFs with manifest-list support. Ultimately this patch should be removed.

#include <cmath>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llama_ollama_compat {

using namespace llama_ollama_compat::detail; // pull detail:: helpers into scope

namespace {

#define OLLAMA_COMPAT_LOG_INFO(...)  do { LLAMA_LOG_INFO(__VA_ARGS__); } while (0)
#define OLLAMA_COMPAT_LOG_ERROR(...) LLAMA_LOG_ERROR(__VA_ARGS__)

// Every handler's detection log line starts with "detected Ollama-format".
// That prefix is load-bearing: integration/migration_test.go
// (hasCompatPatchEvidence) greps server logs for it to prove whether a load
// went through this compatibility layer. Keep it when adding handlers.
//
// The detect_ollama_* checks also mirror the Go-side NeedsMigration methods
// in compatmigrate/ (one migrator per family); keep the two in sync so lazy
// migration converts exactly the files this layer would patch.

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

struct TransformTiming {
    uint64_t count;
    size_t bytes;
    double ms;
};

std::mutex g_transform_timing_mutex;
TransformTiming g_transform_timing = {};

TransformTiming record_transform_timing(size_t bytes, double ms) {
    std::lock_guard<std::mutex> lk(g_transform_timing_mutex);
    g_transform_timing.count++;
    g_transform_timing.bytes += bytes;
    g_transform_timing.ms += ms;
    return g_transform_timing;
}

bool compat_disabled() {
    const char * value = std::getenv("OLLAMA_LLAMA_CPP_COMPAT");
    return value && std::strcmp(value, "0") == 0;
}

bool clip_mmproj_embd_uses_projection_dim(const char * projector_type) {
    static constexpr const char * kProjectorTypes[] = {
        "gemma4a",
    };

    if (!projector_type) return false;
    for (const char * compat_type : kProjectorTypes) {
        if (std::strcmp(projector_type, compat_type) == 0) return true;
    }
    return false;
}

// Per-loader file path registry — set by translate_metadata, read by
// maybe_load_text_tensor so it can pass the path to load ops without a
// separate patch insertion in the model loader's load_all_data path.
std::mutex g_loader_path_mutex;
std::unordered_map<const llama_model_loader *, std::string> g_loader_paths;

void fix_glm4moelite_eog_token_ids(gguf_context * meta) {
    const bool need_eot = !has_key(meta, "tokenizer.ggml.eot_token_id");
    const bool need_eom = !has_key(meta, "tokenizer.ggml.eom_token_id");
    if (!need_eot && !need_eom) return;

    const int64_t kid = gguf_find_key(meta, "tokenizer.ggml.eos_token_ids");
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) return;

    std::vector<uint32_t> ids;
    const size_t n = gguf_get_arr_n(meta, kid);
    ids.reserve(n);

    if (gguf_get_arr_type(meta, kid) == GGUF_TYPE_INT32) {
        const auto * src = static_cast<const int32_t *>(gguf_get_arr_data(meta, kid));
        for (size_t i = 0; i < n; ++i) {
            if (src[i] >= 0) ids.push_back((uint32_t) src[i]);
        }
    } else if (gguf_get_arr_type(meta, kid) == GGUF_TYPE_UINT32) {
        const auto * src = static_cast<const uint32_t *>(gguf_get_arr_data(meta, kid));
        ids.assign(src, src + n);
    }

    if (need_eot && ids.size() >= 2) {
        gguf_set_val_u32(meta, "tokenizer.ggml.eot_token_id", ids[1]);
    }
    if (need_eom && ids.size() >= 3) {
        gguf_set_val_u32(meta, "tokenizer.ggml.eom_token_id", ids[2]);
    }
}

// =========================================================================
// laguna (text side)
// =========================================================================

bool detect_ollama_laguna(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0 || std::strcmp(gguf_get_val_str(meta, arch_kid), "laguna") != 0) return false;

    return has_key(meta, "laguna.rope.swa.dimension_count")
        || has_key(meta, "laguna.rope.swa.freq_base")
        || ggml_get_tensor(const_cast<ggml_context *>(ctx), "blk.0.attn_g.weight") != nullptr;
}

void handle_laguna(gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_laguna(meta, ctx)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format laguna GGUF; applying compatibility fixes\n", __func__);

    copy_u32_kv(meta, "laguna.rope.swa.dimension_count", "laguna.rope.dimension_count_swa");
    copy_f32_kv(meta, "laguna.rope.swa.freq_base",       "laguna.rope.freq_base_swa");

    std::vector<std::pair<std::string, std::string>> renames;
    const int64_t n = gguf_get_n_tensors(meta);
    constexpr const char * old_suffix = ".attn_g.weight";
    constexpr const char * new_suffix = ".attn_gate.weight";
    for (int64_t i = 0; i < n; ++i) {
        const std::string name(gguf_get_tensor_name(meta, i));
        const size_t pos = name.rfind(old_suffix);
        if (pos != std::string::npos && pos + std::strlen(old_suffix) == name.size()) {
            renames.emplace_back(name, name.substr(0, pos) + new_suffix);
        }
    }
    for (const auto & [from, to] : renames) {
        rename_tensor(meta, ctx, from.c_str(), to.c_str());
    }
}

bool get_u32_kv(const gguf_context * meta, const char * key, uint32_t & out) {
    const int64_t kid = gguf_find_key(meta, key);
    if (kid < 0) return false;

    switch (gguf_get_kv_type(meta, kid)) {
        case GGUF_TYPE_UINT32:
            out = gguf_get_val_u32(meta, kid);
            return true;
        case GGUF_TYPE_INT32: {
            const int32_t v = gguf_get_val_i32(meta, kid);
            if (v < 0) return false;
            out = (uint32_t) v;
            return true;
        }
        default:
            return false;
    }
}

bool token_at_equals(const gguf_context * meta, size_t idx, const char * want) {
    const int64_t kid = gguf_find_key(meta, "tokenizer.ggml.tokens");
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) return false;
    if (gguf_get_arr_type(meta, kid) != GGUF_TYPE_STRING) return false;
    if (idx >= gguf_get_arr_n(meta, kid)) return false;

    const char * tok = gguf_get_arr_str(meta, kid, idx);
    return tok && std::strcmp(tok, want) == 0;
}

bool string_kv_equals(const gguf_context * meta, const char * key, const char * want) {
    const int64_t kid = gguf_find_key(meta, key);
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_STRING) return false;

    const char * value = gguf_get_val_str(meta, kid);
    return value && std::strcmp(value, want) == 0;
}

bool string_kv_contains(const gguf_context * meta, const char * key, const char * needle) {
    const int64_t kid = gguf_find_key(meta, key);
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_STRING) return false;

    const char * value = gguf_get_val_str(meta, kid);
    return value && std::strstr(value, needle) != nullptr;
}

bool string_kv_missing_or_default(const gguf_context * meta, const char * key) {
    const int64_t kid = gguf_find_key(meta, key);
    if (kid < 0) return true;
    if (gguf_get_kv_type(meta, kid) != GGUF_TYPE_STRING) return false;

    const char * value = gguf_get_val_str(meta, kid);
    return value && (std::strcmp(value, "") == 0 || std::strcmp(value, "default") == 0);
}

// =========================================================================
// gemma3 (text side)
// =========================================================================

constexpr const char * kGemma3ChatTemplate = R"jinja({{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %})jinja";

// An Ollama-format gemma3 file declares arch="gemma3" AND exhibits at
// least one converter quirk. Different converter versions produced
// different quirks (4B/12B/27B have embedded vision tensors; 1B uses
// non-standard rope key names; all of them omit layer_norm_rms_epsilon).
bool detect_ollama_gemma3(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "gemma3") != 0) return false;

    return any_tensor_with_prefix(ctx, "v.")
        || any_tensor_with_prefix(ctx, "mm.")
        || has_key(meta, "gemma3.rope.global.freq_base")
        || has_key(meta, "gemma3.rope.local.freq_base")
        || !has_key(meta, "gemma3.attention.layer_norm_rms_epsilon");
}

void handle_gemma3(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_gemma3(meta, ctx)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format gemma3 GGUF; applying compatibility fixes\n", __func__);

    // Some published files use nested rope key names. Copy them to the flat
    // names llama.cpp expects before injecting defaults.
    copy_f32_kv(meta, "gemma3.rope.global.freq_base", "gemma3.rope.freq_base");
    copy_f32_kv(meta, "gemma3.rope.local.freq_base",  "gemma3.rope.freq_base_swa");

    // Inject required KVs with their standard gemma3 defaults.
    inject_f32_if_missing(meta, "gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
    inject_f32_if_missing(meta, "gemma3.rope.freq_base",                   1000000.0f);
    inject_f32_if_missing(meta, "gemma3.rope.freq_base_swa",               10000.0f);
    inject_str_if_missing(meta, "tokenizer.chat_template",                 kGemma3ChatTemplate);

    // Gemma3 4B/12B/27B ship with {type: "linear", factor: 8.0} rope scaling
    // in their HF config to extend the 16k trained context to 131072. Some
    // published files do not have these KVs. The 1B has no scaling; detect it
    // by context length.
    const int64_t ctx_key = gguf_find_key(meta, "gemma3.context_length");
    if (ctx_key >= 0 && gguf_get_val_u32(meta, ctx_key) >= 131072) {
        inject_str_if_missing(meta, "gemma3.rope.scaling.type",   "linear");
        inject_f32_if_missing(meta, "gemma3.rope.scaling.factor", 8.0f);
    }

    // Tokenizer vocab size vs embedding rows mismatch: Ollama leaves extra
    // multimodal tokens (e.g. <image_soft_token>) in the tokenizer arrays.
    // Truncate to match token_embd rows so llama.cpp's dim check passes.
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (std::strcmp(ggml_get_name(t), "token_embd.weight") == 0) {
            const size_t rows = t->ne[1]; // shape is [n_embd, n_vocab]
            truncate_str_arr (meta, "tokenizer.ggml.tokens",     rows);
            truncate_data_arr(meta, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, sizeof(float),   rows);
            truncate_data_arr(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   sizeof(int32_t), rows);
            break;
        }
    }

    // Hide embedded vision tensors from the text loader. Ollama's Go side
    // re-passes the same blob as --mmproj so the clip loader picks them up.
    add_skip_prefix(ml, "v.");
    add_skip_prefix(ml, "mm.");

    // Note: no RMSNorm weight shift needed. Published Gemma 3 blobs already
    // have the +1 shift baked in, matching llama.cpp's converter.
}

// =========================================================================
// gemma3n (text side — vocab mismatch between token_embd and per_layer_token_embd)
// =========================================================================
//
// Existing Gemma 3n files can store the multimodal vocab (262400 tokens) for
// the main token_embd and tokenizer arrays, while per-layer token embeddings
// only have the text vocab (262144 tokens). The loader expects both embedding
// tensors to have the same n_vocab, and reads n_vocab from the tokenizer.tokens
// array length, so the larger value wins and per_layer fails the dim check:
//
//   tensor 'per_layer_token_embd.weight' has wrong shape;
//     expected 8960, 262400, got 8960, 262144
//
// Fix (mirroring handle_gemma3): truncate the tokenizer arrays AND the
// token_embd tensor's vocab dim down to the per_layer count. The dropped
// 256 entries are multimodal special tokens (image/audio markers); the
// llama.cpp Gemma 3n text path does not use them.
//
// Note: tensor data isn't read at this point — the loader reads ggml_nbytes
// from the (newly-shrunk) tensor shape, so it just reads fewer rows from
// the same file offset. No load_op needed.

bool detect_ollama_gemma3n(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "gemma3n") != 0) return false;
    ggml_tensor * te = ggml_get_tensor(const_cast<ggml_context *>(ctx), "token_embd.weight");
    ggml_tensor * pe = ggml_get_tensor(const_cast<ggml_context *>(ctx), "per_layer_token_embd.weight");
    return te && pe && te->ne[1] != pe->ne[1];
}

void handle_gemma3n(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    (void) ml;
    if (!detect_ollama_gemma3n(meta, ctx)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format gemma3n GGUF; normalizing tokenizer and truncating vocab to per_layer_token_embd size\n", __func__);

    ggml_tensor * pe = ggml_get_tensor(ctx, "per_layer_token_embd.weight");
    if (!pe) return;
    const uint32_t target_vocab = (uint32_t) pe->ne[1];

    gguf_set_val_str(meta, "tokenizer.ggml.model", "llama");

    if (ggml_tensor * t = ggml_get_tensor(ctx, "token_embd.weight")) {
        set_tensor_shape(t, {t->ne[0], target_vocab});
    }
    truncate_str_arr (meta, "tokenizer.ggml.tokens",     target_vocab);
    truncate_data_arr(meta, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, sizeof(float),   target_vocab);
    truncate_data_arr(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   sizeof(int32_t), target_vocab);

    const int64_t tok_kid = gguf_find_key(meta, "tokenizer.ggml.tokens");
    const int64_t typ_kid = gguf_find_key(meta, "tokenizer.ggml.token_type");
    if (tok_kid >= 0 && typ_kid >= 0 &&
        gguf_get_kv_type(meta, typ_kid) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(meta, typ_kid) == GGUF_TYPE_INT32) {
        const size_t n = std::min<size_t>(gguf_get_arr_n(meta, typ_kid), target_vocab);
        std::vector<int32_t> types(static_cast<const int32_t *>(gguf_get_arr_data(meta, typ_kid)),
                                   static_cast<const int32_t *>(gguf_get_arr_data(meta, typ_kid)) + n);
        for (size_t i = 0; i < n; ++i) {
            const char * tok = gguf_get_arr_str(meta, tok_kid, i);
            if (tok && std::strlen(tok) == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
                types[i] = 6; // LLAMA_TOKEN_TYPE_BYTE
            } else if (tok && std::strncmp(tok, "<unused", 7) == 0) {
                types[i] = 1; // LLAMA_TOKEN_TYPE_NORMAL
            }
        }
        gguf_set_arr_data(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    }

    const int64_t eos_kid = gguf_find_key(meta, "tokenizer.ggml.eos_token_ids");
    if (eos_kid >= 0 && gguf_get_kv_type(meta, eos_kid) == GGUF_TYPE_ARRAY) {
        if (gguf_get_arr_type(meta, eos_kid) == GGUF_TYPE_INT32) {
            std::vector<int32_t> ids;
            const auto * src = static_cast<const int32_t *>(gguf_get_arr_data(meta, eos_kid));
            ids.assign(src, src + gguf_get_arr_n(meta, eos_kid));
            if (std::find(ids.begin(), ids.end(), 106) == ids.end()) ids.push_back(106);
            gguf_set_arr_data(meta, "tokenizer.ggml.eos_token_ids", GGUF_TYPE_INT32, ids.data(), ids.size());
        } else if (gguf_get_arr_type(meta, eos_kid) == GGUF_TYPE_UINT32) {
            std::vector<uint32_t> ids;
            const auto * src = static_cast<const uint32_t *>(gguf_get_arr_data(meta, eos_kid));
            ids.assign(src, src + gguf_get_arr_n(meta, eos_kid));
            if (std::find(ids.begin(), ids.end(), 106u) == ids.end()) ids.push_back(106u);
            gguf_set_arr_data(meta, "tokenizer.ggml.eos_token_ids", GGUF_TYPE_UINT32, ids.data(), ids.size());
        }
    } else {
        const int32_t ids[2] = { 1, 106 };
        gguf_set_arr_data(meta, "tokenizer.ggml.eos_token_ids", GGUF_TYPE_INT32, ids, 2);
    }
}

// =========================================================================
// embeddinggemma (text side — sentence-transformer dense projection)
// =========================================================================
//
// Existing embeddinggemma:300m files use general.architecture=gemma3 and
// two extra dense layers stored as `dense.0.weight` / `dense.1.weight`
// (the sentence-transformers post-pooling projection that maps the 768-dim
// pooled embedding through 768→3072→768 for the matryoshka head).
//
// llama.cpp loads this model under arch=gemma-embedding, which:
//   * disables causal attention (embeddings are bidirectional)
//   * loads `dense_2.weight` and `dense_3.weight` by name (with shapes
//     derived from gemma-embedding.dense_2_feat_in/out etc.)
//
// Without that arch, the gemma3 loader leaves dense.0/dense.1 unrequested
// and `done_getting_tensors` raises "wrong number of tensors" (2 unused).
//
// Detection: arch=gemma3 AND has dense.0.weight tensor (only embeddinggemma
// ships these — regular gemma3 chat models do not).
// Translation: switch arch_name to gemma-embedding, copy the gemma3.* KV
// prefix to gemma-embedding.*, derive dense_*_feat_* from the actual tensor
// shapes, and rename dense.0/dense.1 → dense_2/dense_3.

bool detect_ollama_embeddinggemma(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "gemma3") != 0) return false;
    return ggml_get_tensor(const_cast<ggml_context *>(ctx), "dense.0.weight") != nullptr;
}

void handle_embeddinggemma(const llama_model_loader * ml, gguf_context * meta,
                           ggml_context * ctx, std::string & arch_name) {
    (void) ml;
    if (!detect_ollama_embeddinggemma(meta, ctx)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format embeddinggemma; translating to gemma-embedding\n", __func__);

    // Switch architecture so llama.cpp loads the embedding-specific code path
    // (no causal attention, dense_2/dense_3 loaded by name).
    arch_name = "gemma-embedding";
    gguf_set_val_str(meta, "general.architecture", "gemma-embedding");

    // Mirror gemma3.* hparams under the new arch prefix. rename_kv_prefix
    // copies (does not remove); the leftover gemma3.* keys are unused.
    rename_kv_prefix(meta, "gemma3.", "gemma-embedding.");
    gguf_remove_key(meta, "gemma-embedding.attention.causal");
    gguf_remove_key(meta, "gemma-embedding.attention.sliding_window_pattern");
    inject_f32_if_missing(meta, "gemma-embedding.rope.freq_base_swa", 10000.0f);

    // Derive dense feat dims from the actual tensor shapes.
    //   dense.0.weight: [n_embd, dense_2_feat_out]
    //   dense.1.weight: [dense_3_feat_in, n_embd]
    ggml_tensor * d0 = ggml_get_tensor(ctx, "dense.0.weight");
    ggml_tensor * d1 = ggml_get_tensor(ctx, "dense.1.weight");
    if (d0 && d1) {
        gguf_set_val_u32(meta, "gemma-embedding.dense_2_feat_in",  (uint32_t) d0->ne[0]);
        gguf_set_val_u32(meta, "gemma-embedding.dense_2_feat_out", (uint32_t) d0->ne[1]);
        gguf_set_val_u32(meta, "gemma-embedding.dense_3_feat_in",  (uint32_t) d1->ne[0]);
        gguf_set_val_u32(meta, "gemma-embedding.dense_3_feat_out", (uint32_t) d1->ne[1]);
    }

    rename_tensor(meta, ctx, "dense.0.weight", "dense_2.weight");
    rename_tensor(meta, ctx, "dense.1.weight", "dense_3.weight");
    rename_tensor(meta, ctx, "norm.weight", "output_norm.weight");
}

// =========================================================================
// snowflake-arctic-embed2 (text side)
// =========================================================================
//
// Some published GGUFs store tokenizer.ggml.precompiled_charsmap as an
// array of single-character base64 strings. llama.cpp now expects this KV as a
// raw int8/uint8 byte array and aborts while loading the vocab otherwise.

int base64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool decode_base64(const std::string & encoded, std::vector<uint8_t> & decoded) {
    int value = 0;
    int bits  = -8;
    decoded.clear();
    decoded.reserve(encoded.size() * 3 / 4);

    for (const char c : encoded) {
        if (c == '=') break;
        const int d = base64_value(c);
        if (d < 0) return false;

        value = (value << 6) | d;
        bits += 6;
        if (bits >= 0) {
            decoded.push_back((uint8_t) ((value >> bits) & 0xff));
            bits -= 8;
        }
    }

    return true;
}

void handle_snowflake_arctic_embed2(gguf_context * meta) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0 || std::strcmp(gguf_get_val_str(meta, arch_kid), "bert") != 0) return;

    const int64_t tok_kid = gguf_find_key(meta, "tokenizer.ggml.model");
    if (tok_kid < 0 || std::strcmp(gguf_get_val_str(meta, tok_kid), "t5") != 0) return;

    const char * key = "tokenizer.ggml.precompiled_charsmap";
    const int64_t kid = gguf_find_key(meta, key);
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) return;
    if (gguf_get_arr_type(meta, kid) != GGUF_TYPE_STRING) return;

    const size_t n = gguf_get_arr_n(meta, kid);
    std::string encoded;
    encoded.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char * s = gguf_get_arr_str(meta, kid, i);
        if (!s || std::strlen(s) != 1) {
            OLLAMA_COMPAT_LOG_ERROR("%s: unexpected precompiled charsmap entry length at index %zu\n",
                                    __func__, i);
            return;
        }
        encoded.push_back(s[0]);
    }

    std::vector<uint8_t> decoded;
    if (!decode_base64(encoded, decoded) || decoded.empty()) {
        OLLAMA_COMPAT_LOG_ERROR("%s: failed to decode precompiled charsmap\n", __func__);
        return;
    }

    gguf_set_arr_data(meta, key, GGUF_TYPE_UINT8, decoded.data(), decoded.size());
    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format snowflake-arctic-embed2 GGUF; converted tokenizer precompiled charsmap to byte array\n", __func__);
}

// =========================================================================
// qwen35moe (text side)
// =========================================================================

std::vector<std::string> qwen_ssm_dt_tensors(const gguf_context * meta) {
    std::vector<std::string> targets;
    const int64_t n = gguf_get_n_tensors(meta);
    static const char suffix[] = ".ssm_dt";
    const size_t slen = sizeof(suffix) - 1;
    for (int64_t i = 0; i < n; ++i) {
        std::string name(gguf_get_tensor_name(meta, i));
        if (name.size() >= slen
                && name.compare(name.size() - slen, slen, suffix) == 0) {
            targets.push_back(std::move(name));
        }
    }
    return targets;
}

void rename_qwen_ssm_dt_bias_tensors(gguf_context * meta, ggml_context * ctx) {
    for (const auto & from : qwen_ssm_dt_tensors(meta)) {
        rename_tensor(meta, ctx, from.c_str(), (from + ".bias").c_str());
    }
}

void collapse_u32_array_to_max(gguf_context * meta, const std::string & key, uint32_t fallback) {
    const int64_t kid = gguf_find_key(meta, key.c_str());
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY) return;

    const size_t n = gguf_get_arr_n(meta, kid);
    const auto * arr = static_cast<const uint32_t *>(gguf_get_arr_data(meta, kid));
    uint32_t max_value = 0;
    for (size_t i = 0; i < n; ++i) if (arr[i] > max_value) max_value = arr[i];
    if (max_value == 0) max_value = fallback;
    if (max_value == 0) return;

    gguf_remove_key (meta, key.c_str());
    gguf_set_val_u32(meta, key.c_str(), max_value);
}

void set_u32_kv(gguf_context * meta, const std::string & key, uint32_t value) {
    gguf_remove_key(meta, key.c_str());
    gguf_set_val_u32(meta, key.c_str(), value);
}

bool parse_tensor_index(const std::string & name, const char * prefix, uint32_t & index, std::string * suffix) {
    const size_t prefix_len = std::strlen(prefix);
    if (name.compare(0, prefix_len, prefix) != 0) return false;

    const char * start = name.c_str() + prefix_len;
    char * end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(start, &end, 10);
    if (errno != 0 || end == start || *end != '.' || value > UINT32_MAX) return false;

    index = static_cast<uint32_t>(value);
    if (suffix) *suffix = end + 1;
    return true;
}

uint32_t qwen35_text_block_count(const gguf_context * meta, const char * arch_prefix) {
    uint32_t max_block = 0;
    bool found = false;
    const int64_t n = gguf_get_n_tensors(meta);
    for (int64_t i = 0; i < n; ++i) {
        const std::string name(gguf_get_tensor_name(meta, i));
        uint32_t index = 0;
        if (!parse_tensor_index(name, "blk.", index, nullptr)) continue;
        if (!found || index > max_block) max_block = index;
        found = true;
    }
    if (found) return max_block + 1;

    const std::string key = std::string(arch_prefix) + ".block_count";
    const int64_t kid = gguf_find_key(meta, key.c_str());
    if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_UINT32) {
        return gguf_get_val_u32(meta, kid);
    }
    return 0;
}

uint32_t qwen35_mtp_layer_count(const gguf_context * meta) {
    uint32_t max_mtp_layer = 0;
    bool found_layer = false;
    bool found_mtp = false;

    const int64_t n = gguf_get_n_tensors(meta);
    for (int64_t i = 0; i < n; ++i) {
        const std::string name(gguf_get_tensor_name(meta, i));
        if (name.compare(0, 4, "mtp.") != 0) continue;
        found_mtp = true;

        uint32_t index = 0;
        std::string suffix;
        if (!parse_tensor_index(name, "mtp.layers.", index, &suffix) || suffix.empty()) continue;
        if (!found_layer || index > max_mtp_layer) max_mtp_layer = index;
        found_layer = true;
    }

    if (found_layer) return max_mtp_layer + 1;
    return found_mtp ? 1 : 0;
}

bool qwen35_has_native_mtp_tensors(const gguf_context * meta) {
    const int64_t n = gguf_get_n_tensors(meta);
    for (int64_t i = 0; i < n; ++i) {
        const std::string name(gguf_get_tensor_name(meta, i));
        if (name.compare(0, 4, "blk.") == 0 && name.find(".nextn.") != std::string::npos) return true;
    }
    return false;
}

bool string_ends_with(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool qwen35_should_shift_norm_after_rename(const std::string & name) {
    if (string_ends_with(name, ".ssm_norm.weight")) return false;
    return string_ends_with(name, "_norm.weight") ||
        string_ends_with(name, ".nextn.enorm.weight") ||
        string_ends_with(name, ".nextn.hnorm.weight");
}

bool register_qwen35_norm_shift_load(gguf_context * meta, ggml_context * ctx,
                                     const char * from, const std::string & to) {
    const int64_t tid = gguf_find_tensor(meta, from);
    if (tid < 0) return false;

    ggml_tensor * src = ggml_get_tensor(ctx, from);
    if (!src) return false;

    const size_t src_offset = tensor_file_offset(meta, from);
    const size_t src_size   = gguf_get_tensor_size(meta, tid);
    const ggml_type src_type = src->type;
    const size_t n_elem = (size_t) ggml_nelements(src);

    rename_tensor(meta, ctx, from, to.c_str());
    ggml_tensor * dst = ggml_get_tensor(ctx, to.c_str());
    if (!dst) return false;

    set_tensor_type(dst, GGML_TYPE_F32);
    register_load_op(to, LoadOp{
        [src_offset, src_size, src_type, n_elem](const char * path, void * out, size_t out_size) {
            if (out_size != n_elem * sizeof(float)) return false;

            float * dst = static_cast<float *>(out);
            if (src_type == GGML_TYPE_F32) {
                if (src_size != n_elem * sizeof(float)) return false;
                std::vector<uint8_t> src(src_size);
                if (!read_at(path, src_offset, src.data(), src.size())) return false;
                const float * fp = reinterpret_cast<const float *>(src.data());
                for (size_t i = 0; i < n_elem; ++i) dst[i] = fp[i] + 1.0f;
                return true;
            }

            std::vector<uint8_t> src(src_size);
            if (!read_at(path, src_offset, src.data(), src.size())) return false;
            const auto * traits = ggml_get_type_traits(src_type);
            if (!traits || !traits->to_float) return false;
            traits->to_float(src.data(), dst, (int64_t) n_elem);
            for (size_t i = 0; i < n_elem; ++i) dst[i] += 1.0f;
            return true;
        },
        "F32 add-one norm shift",
    });
    return true;
}

bool rename_qwen35_mtp_tensor(gguf_context * meta, ggml_context * ctx, const char * from, const std::string & to) {
    if (gguf_find_tensor(meta, from) < 0 || gguf_find_tensor(meta, to.c_str()) >= 0) return false;
    if (qwen35_should_shift_norm_after_rename(to)) {
        return register_qwen35_norm_shift_load(meta, ctx, from, to);
    }
    rename_tensor(meta, ctx, from, to.c_str());
    return false;
}

bool qwen35moe_mtp_expert_source(const std::string & name, uint32_t mtp_index,
                                 const char * suffix, uint32_t & expert) {
    char prefix[128];
    std::snprintf(prefix, sizeof(prefix), "mtp.layers.%u.mlp.experts.", mtp_index);
    const size_t prefix_len = std::strlen(prefix);
    if (name.compare(0, prefix_len, prefix) != 0) return false;

    const char * start = name.c_str() + prefix_len;
    char * end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(start, &end, 10);
    if (errno != 0 || end == start || *end != '.' || value > UINT32_MAX) return false;
    if (std::strcmp(end + 1, suffix) != 0) return false;

    expert = static_cast<uint32_t>(value);
    return true;
}

std::vector<std::pair<uint32_t, std::string>> qwen35moe_mtp_expert_sources(
        const gguf_context * meta, uint32_t mtp_index, const char * suffix) {
    std::vector<std::pair<uint32_t, std::string>> sources;
    const int64_t n = gguf_get_n_tensors(meta);
    for (int64_t i = 0; i < n; ++i) {
        const std::string name(gguf_get_tensor_name(meta, i));
        uint32_t expert = 0;
        if (!qwen35moe_mtp_expert_source(name, mtp_index, suffix, expert)) continue;
        sources.emplace_back(expert, name);
    }

    std::sort(sources.begin(), sources.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });
    return sources;
}

bool register_qwen35moe_mtp_expert_merge(gguf_context * meta, ggml_context * ctx,
                                         uint32_t mtp_index, uint32_t block,
                                         const char * src_suffix,
                                         const char * dst_suffix) {
    const auto sources = qwen35moe_mtp_expert_sources(meta, mtp_index, src_suffix);
    if (sources.empty()) return false;

    std::vector<std::string> names;
    names.reserve(sources.size());
    for (size_t i = 0; i < sources.size(); ++i) {
        if (sources[i].first != static_cast<uint32_t>(i)) {
            OLLAMA_COMPAT_LOG_ERROR("%s: non-contiguous qwen35moe MTP experts for layer %u suffix %s\n",
                                    __func__, mtp_index, src_suffix);
            return false;
        }
        names.push_back(sources[i].second);
    }

    ggml_tensor * first = ggml_get_tensor(ctx, names[0].c_str());
    if (!first || first->ne[2] != 1 || first->ne[3] != 1) return false;
    const int64_t ne0 = first->ne[0];
    const int64_t ne1 = first->ne[1];
    const ggml_type type = first->type;

    for (const auto & name : names) {
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        if (!t || t->type != type || t->ne[0] != ne0 || t->ne[1] != ne1 ||
                t->ne[2] != 1 || t->ne[3] != 1) {
            OLLAMA_COMPAT_LOG_ERROR("%s: inconsistent qwen35moe MTP expert tensor shape/type for %s\n",
                                    __func__, name.c_str());
            return false;
        }
    }

    char dest[GGML_MAX_NAME];
    std::snprintf(dest, sizeof(dest), "blk.%u.%s", block, dst_suffix);

    register_concat_load(meta, dest, names);
    rename_tensor(meta, ctx, names[0].c_str(), dest);
    if (ggml_tensor * t = ggml_get_tensor(ctx, dest)) {
        set_tensor_shape(t, {ne0, ne1, (int64_t) names.size()});
    }
    return true;
}

bool merge_qwen35moe_mtp_expert_tensors(gguf_context * meta, ggml_context * ctx,
                                        uint32_t base_block, uint32_t nextn) {
    bool merged_any = false;
    for (uint32_t i = 0; i < nextn; ++i) {
        const uint32_t block = base_block + i;
        const bool gate = register_qwen35moe_mtp_expert_merge(meta, ctx, i, block,
                                                              "gate_proj.weight", "ffn_gate_exps.weight");
        const bool up = register_qwen35moe_mtp_expert_merge(meta, ctx, i, block,
                                                            "up_proj.weight", "ffn_up_exps.weight");
        const bool down = register_qwen35moe_mtp_expert_merge(meta, ctx, i, block,
                                                              "down_proj.weight", "ffn_down_exps.weight");
        if (gate || up || down) {
            merged_any = true;
            if (!gate || !up || !down) {
                OLLAMA_COMPAT_LOG_ERROR("%s: incomplete qwen35moe MTP expert merge for layer %u\n", __func__, i);
            }
        }
    }
    return merged_any;
}

bool rename_qwen35_mtp_tensors(gguf_context * meta, ggml_context * ctx,
                               const char * arch_prefix,
                               uint32_t base_block, uint32_t nextn) {
    const bool is_moe = std::strcmp(arch_prefix, "qwen35moe") == 0;
    bool registered_load_transform = false;
    if (is_moe) {
        registered_load_transform = merge_qwen35moe_mtp_expert_tensors(meta, ctx, base_block, nextn);
    }

    std::vector<std::pair<std::string, std::string>> layer_renames;
    const int64_t n = gguf_get_n_tensors(meta);
    for (int64_t i = 0; i < n; ++i) {
        const std::string name(gguf_get_tensor_name(meta, i));
        uint32_t mtp_index = 0;
        std::string suffix;
        if (!parse_tensor_index(name, "mtp.layers.", mtp_index, &suffix) || suffix.empty()) continue;
        if (mtp_index >= nextn) continue;
        if (is_moe && suffix.compare(0, std::strlen("mlp.experts."), "mlp.experts.") == 0) continue;

        char dest[GGML_MAX_NAME];
        std::snprintf(dest, sizeof(dest), "blk.%u.%s", base_block + mtp_index, suffix.c_str());
        layer_renames.emplace_back(name, dest);
    }
    for (const auto & [from, to] : layer_renames) {
        registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, from.c_str(), to);
    }

    if (nextn != 1) {
        if (gguf_find_tensor(meta, "mtp.fc.weight") >= 0 ||
            gguf_find_tensor(meta, "mtp.pre_fc_norm_embedding.weight") >= 0 ||
            gguf_find_tensor(meta, "mtp.pre_fc_norm_hidden.weight") >= 0 ||
            gguf_find_tensor(meta, "mtp.embed_tokens.weight") >= 0 ||
            gguf_find_tensor(meta, "mtp.shared_head.head.weight") >= 0 ||
            gguf_find_tensor(meta, "mtp.shared_head.norm.weight") >= 0 ||
            gguf_find_tensor(meta, "mtp.norm.weight") >= 0) {
            OLLAMA_COMPAT_LOG_ERROR("%s: cannot duplicate shared MTP tensors across %u layers\n", __func__, nextn);
        }
        return registered_load_transform;
    }

    auto nextn_name = [base_block](const char * suffix) {
        char dest[GGML_MAX_NAME];
        std::snprintf(dest, sizeof(dest), "blk.%u.%s", base_block, suffix);
        return std::string(dest);
    };

    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.fc.weight", nextn_name("nextn.eh_proj.weight"));
    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.pre_fc_norm_embedding.weight", nextn_name("nextn.enorm.weight"));
    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.pre_fc_norm_hidden.weight", nextn_name("nextn.hnorm.weight"));
    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.embed_tokens.weight", nextn_name("nextn.embed_tokens.weight"));
    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.shared_head.head.weight", nextn_name("nextn.shared_head_head.weight"));
    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.shared_head.norm.weight", nextn_name("nextn.shared_head_norm.weight"));
    registered_load_transform |= rename_qwen35_mtp_tensor(meta, ctx, "mtp.norm.weight", nextn_name("nextn.shared_head_norm.weight"));
    return registered_load_transform;
}

bool apply_qwen35_mtp_fixes(gguf_context * meta, ggml_context * ctx, const char * arch_prefix) {
    const uint32_t nextn = qwen35_mtp_layer_count(meta);
    if (nextn == 0) return false;
    if (qwen35_has_native_mtp_tensors(meta)) return false;

    const uint32_t base_block = qwen35_text_block_count(meta, arch_prefix);
    if (base_block == 0) {
        OLLAMA_COMPAT_LOG_ERROR("%s: cannot infer qwen3.5 text block count for MTP translation\n", __func__);
        return false;
    }

    set_u32_kv(meta, std::string(arch_prefix) + ".nextn_predict_layers", nextn);
    set_u32_kv(meta, std::string(arch_prefix) + ".block_count", base_block + nextn);
    return rename_qwen35_mtp_tensors(meta, ctx, arch_prefix, base_block, nextn);
}

// Shared text-side fixes for qwen35 / qwen35moe published-model layouts.
// Both arches use the same SSM-hybrid + M-RoPE + MTP+vision-monolithic
// layout differences; only the arch name and KV prefix differ.
void apply_qwen35_text_fixes(const llama_model_loader * ml, gguf_context * meta,
                             ggml_context * ctx, const char * arch_prefix) {
    auto kv = [arch_prefix](const char * suffix) {
        return std::string(arch_prefix) + suffix;
    };

    // 1. attention.head_count_kv — llama.cpp expects UINT32; published files
    //    can store an array (one entry per layer, 0 for SSM layers, 2/4 for attention).
    //    Collapse to the max non-zero value.
    {
        const std::string key = kv(".attention.head_count_kv");
        collapse_u32_array_to_max(meta, key, 2);
    }

    // 2. rope.dimension_sections — llama.cpp expects a 4-element array
    //    (M-RoPE convention); published files can store 3 elements. Pad with a trailing 0.
    {
        const std::string key = kv(".rope.dimension_sections");
        const int64_t kid = gguf_find_key(meta, key.c_str());
        if (kid >= 0 && gguf_get_arr_n(meta, kid) == 3) {
            const auto * src = static_cast<const int32_t *>(gguf_get_arr_data(meta, kid));
            const int32_t padded[4] = { src[0], src[1], src[2], 0 };
            gguf_set_arr_data(meta, key.c_str(), GGUF_TYPE_INT32, padded, 4);
        }
    }

    // 3. Tensor rename: `blk.N.ssm_dt` maps to llama.cpp's
    //    `blk.N.ssm_dt.bias` (same shape).
    rename_qwen_ssm_dt_bias_tensors(meta, ctx);

    // 4. Translate legacy embedded MTP tensors to llama.cpp's qwen3.5 layout.
    if (apply_qwen35_mtp_fixes(meta, ctx, arch_prefix)) {
        disable_mmap_for(ml);
    }

    // 5. Drop embedded vision/projector tensors, plus any untranslated legacy
    //    MTP tensors, from the text loader.
    add_skip_prefix(ml, "v.");
    add_skip_prefix(ml, "mm.");
    add_skip_prefix(ml, "mtp.");
}

bool detect_ollama_qwen35moe(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "qwen35moe") != 0) return false;

    // Published-model markers. llama.cpp-converted qwen35moe files have none
    // of these: vision KVs live in a separate mmproj, MTP tensors are dropped,
    // head_count_kv is a scalar, and the extra rope / ssm KVs are absent.
    return has_key(meta, "qwen35moe.vision.block_count")
        || has_key(meta, "qwen35moe.image_token_id")
        || has_key(meta, "qwen35moe.ssm.v_head_reordered")
        || has_key(meta, "qwen35moe.rope.mrope_interleaved")
        || any_tensor_with_prefix(ctx, "mtp.")
        || any_tensor_with_prefix(ctx, "v.");
}

void handle_qwen35moe(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_qwen35moe(meta, ctx)) return;
    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format qwen35moe GGUF; applying compatibility fixes\n", __func__);
    apply_qwen35_text_fixes(ml, meta, ctx, "qwen35moe");
}

// =========================================================================
// qwen35 (text side — non-MoE, e.g. qwen3.5:9b)
// =========================================================================
//
// Same layout differences as qwen35moe but the arch name has no "moe" suffix.
// All the SSM-hybrid / M-RoPE / MTP / monolithic-vision fix-ups apply.

bool detect_ollama_qwen35(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "qwen35") != 0) return false;
    return has_key(meta, "qwen35.vision.block_count")
        || has_key(meta, "qwen35.image_token_id")
        || has_key(meta, "qwen35.ssm.v_head_reordered")
        || has_key(meta, "qwen35.rope.mrope_interleaved")
        || any_tensor_with_prefix(ctx, "mtp.")
        || any_tensor_with_prefix(ctx, "v.");
}

void handle_qwen35(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_qwen35(meta, ctx)) return;
    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format qwen35 GGUF; applying compatibility fixes\n", __func__);
    apply_qwen35_text_fixes(ml, meta, ctx, "qwen35");
}

// =========================================================================
// qwen3next (text side)
// =========================================================================

bool detect_ollama_qwen3next(const gguf_context * meta) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "qwen3next") != 0) return false;

    return !qwen_ssm_dt_tensors(meta).empty();
}

void handle_qwen3next(gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_qwen3next(meta)) return;
    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format qwen3next GGUF with ssm_dt tensors; applying compatibility fixes\n", __func__);
    collapse_u32_array_to_max(meta, "qwen3next.attention.head_count_kv", 0);
    rename_qwen_ssm_dt_bias_tensors(meta, ctx);
}

// =========================================================================
// gemma4 (text side)
// =========================================================================
//
// Same arch name on both sides. Existing published models can use a monolithic
// GGUF that embeds the vision encoder + audio encoder + projector inline.
// Split expert gate/up tensors are valid in llama.cpp GGUFs, so they are not
// sufficient to identify an existing published Ollama model.

bool detect_ollama_gemma4(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "gemma4") != 0) return false;
    return any_tensor_with_prefix(ctx, "a.")
        || any_tensor_with_prefix(ctx, "v.")
        || any_tensor_with_prefix(ctx, "mm.")
        || any_tensor_with_prefix(ctx, "model.vision_tower.")
        || string_kv_equals(meta, "tokenizer.ggml.model", "llama");
}

bool has_gemma4_split_expert_sidecars(ggml_context * ctx, uint32_t b) {
    char gate_scale[64], gate_input_scale[64], up_scale[64], up_input_scale[64];
    std::snprintf(gate_scale,       sizeof(gate_scale),       "blk.%u.ffn_gate_exps.scale",       b);
    std::snprintf(gate_input_scale, sizeof(gate_input_scale), "blk.%u.ffn_gate_exps.input_scale", b);
    std::snprintf(up_scale,         sizeof(up_scale),         "blk.%u.ffn_up_exps.scale",         b);
    std::snprintf(up_input_scale,   sizeof(up_input_scale),   "blk.%u.ffn_up_exps.input_scale",   b);

    return ggml_get_tensor(ctx, gate_scale)
        || ggml_get_tensor(ctx, gate_input_scale)
        || ggml_get_tensor(ctx, up_scale)
        || ggml_get_tensor(ctx, up_input_scale);
}

bool register_gemma4_moe_gate_up_load(gguf_context * meta,
                                      ggml_context * ctx,
                                      const char * gate_n,
                                      const char * up_n,
                                      const char * gate_up_n) {
    ggml_tensor * gate = ggml_get_tensor(ctx, gate_n);
    ggml_tensor * up   = ggml_get_tensor(ctx, up_n);
    if (!gate || !up) return false;
    if (ggml_get_tensor(ctx, gate_up_n)) return false;
    if (gate->type != up->type) return false;
    if (gate->ne[0] != up->ne[0] || gate->ne[1] != up->ne[1] || gate->ne[2] != up->ne[2]) return false;
    if (gate->ne[2] <= 0) return false;

    const int64_t n_expert = gate->ne[2];
    const int64_t n_embd   = gate->ne[0];
    const int64_t n_ff     = gate->ne[1];

    const int64_t gate_id = gguf_find_tensor(meta, gate_n);
    const int64_t up_id   = gguf_find_tensor(meta, up_n);
    if (gate_id < 0 || up_id < 0) return false;

    const size_t gate_offset = tensor_file_offset(meta, gate_n);
    const size_t up_offset   = tensor_file_offset(meta, up_n);
    const size_t gate_size   = gguf_get_tensor_size(meta, gate_id);
    const size_t up_size     = gguf_get_tensor_size(meta, up_id);
    if (gate_size != up_size || gate_size % (size_t) n_expert != 0) return false;

    const size_t expert_size = gate_size / (size_t) n_expert;
    register_load_op(gate_up_n, LoadOp{
        [gate_offset, up_offset, expert_size, n_expert](const char * path, void * dst, size_t dst_size) {
            if (dst_size != expert_size * (size_t) n_expert * 2) return false;

            uint8_t * p = static_cast<uint8_t *>(dst);
            for (int64_t e = 0; e < n_expert; ++e) {
                const size_t off = (size_t) e * expert_size;
                if (!read_at(path, gate_offset + off, p, expert_size)) return false;
                p += expert_size;
                if (!read_at(path, up_offset + off, p, expert_size)) return false;
                p += expert_size;
            }
            return true;
        },
        "gemma4 MoE gate/up interleave",
    });

    rename_tensor(meta, ctx, gate_n, gate_up_n);
    if (ggml_tensor * t = ggml_get_tensor(ctx, gate_up_n)) {
        set_tensor_shape(t, {n_embd, n_ff * 2, n_expert});
    }
    return true;
}

void handle_gemma4(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_gemma4(meta, ctx)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format gemma4 GGUF; applying compatibility fixes\n", __func__);

    // Tokenizer fix: published Gemma 4 GGUFs can write
    // `tokenizer.ggml.model = 'llama'` (SPM), but Gemma 4 uses BPE. GGUFs
    // produced by the llama.cpp converter
    // use `'gemma4'` which selects LLAMA_VOCAB_TYPE_BPE in src/llama-vocab.cpp.
    // With the wrong tokenizer type, gemma4's special tokens (e.g.
    // `<|thought|>`, `<|turn>`, `<|channel>`) get split into multiple SPM
    // subword pieces, so when the model emits them they come out as raw
    // text instead of being recognized as control tokens.
    //
    // Ollama already supplies `tokenizer.ggml.merges` (needed for BPE) and
    // `tokenizer.ggml.pre = 'gemma4'`, so flipping the model name is enough.
    {
        const int64_t kid = gguf_find_key(meta, "tokenizer.ggml.model");
        if (kid >= 0) {
            const char * cur = gguf_get_val_str(meta, kid);
            if (cur && std::strcmp(cur, "llama") == 0) {
                gguf_set_val_str(meta, "tokenizer.ggml.model", "gemma4");
            }
        }
    }

    // Hide embedded audio + vision + projector tensors from the text loader.
    add_skip_prefix(ml, "a.");
    add_skip_prefix(ml, "v.");
    add_skip_prefix(ml, "mm.");
    add_skip_prefix(ml, "model.vision_tower.");

    const int64_t n_blocks_key = gguf_find_key(meta, "gemma4.block_count");
    const uint32_t n_blocks = n_blocks_key >= 0 ? gguf_get_val_u32(meta, n_blocks_key) : 0;
    bool transformed_moe = false;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        char gate[64], up[64], gate_up[64], scale[64], down_scale[64];
        std::snprintf(gate,    sizeof(gate),    "blk.%u.ffn_gate_exps.weight",    b);
        std::snprintf(up,      sizeof(up),      "blk.%u.ffn_up_exps.weight",      b);
        std::snprintf(gate_up, sizeof(gate_up), "blk.%u.ffn_gate_up_exps.weight", b);
        std::snprintf(scale,      sizeof(scale),      "blk.%u.ffn_gate_inp.per_expert_scale", b);
        std::snprintf(down_scale, sizeof(down_scale), "blk.%u.ffn_down_exps.scale",           b);

        const bool can_fuse_gate_up = !has_gemma4_split_expert_sidecars(ctx, b);
        if (can_fuse_gate_up && register_gemma4_moe_gate_up_load(meta, ctx, gate, up, gate_up)) {
            add_skip_prefix(ml, up);
            transformed_moe = true;
        }
        rename_tensor(meta, ctx, scale, down_scale);
    }
    if (transformed_moe) {
        disable_mmap_for(ml);
    }
}

// =========================================================================
// deepseek-ocr (text side)
// =========================================================================
//
// Existing files use arch name "deepseekocr" / KV prefix "deepseekocr.*".
// llama.cpp uses "deepseek2-ocr" (with hyphen) / "deepseek2-ocr.*".
//
// Aside from the prefix rename:
//   * Inject `expert_feed_forward_length` from the per-expert ffn_down_exps
//     shape (the value is the inner FFN dim of one expert, 896 for the 3B model).
//   * Inject `expert_shared_count` from the ffn_down_shexp shape. The shared
//     experts use the same FFN dim as regular experts, so count =
//     shexp_dim / expert_feed_forward_length.
//   * Skip embedded vision (`v.*`), projector (`mm.*`), and the SAM encoder
//     (`s.*`) tensors from the text loader.

bool detect_ollama_deepseekocr(const gguf_context * meta) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    return std::strcmp(gguf_get_val_str(meta, arch_kid), "deepseekocr") == 0;
}

void handle_deepseekocr(const llama_model_loader * ml, gguf_context * meta,
                        ggml_context * ctx, std::string & arch_name) {
    if (!detect_ollama_deepseekocr(meta)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format deepseekocr GGUF; applying compatibility fixes\n", __func__);

    gguf_set_val_str(meta, "general.architecture", "deepseek2-ocr");
    rename_kv_prefix(meta, "deepseekocr.", "deepseek2-ocr.");
    arch_name = "deepseek2-ocr";

    // Inject defaults needed by the llama.cpp loader.
    inject_f32_if_missing(meta, "deepseek2-ocr.attention.layer_norm_rms_epsilon",
                          1e-6f);

    // Recover expert_feed_forward_length from blk.1 (first MoE block; blk.0
    // is dense). ne[0] of ffn_down_exps is the per-expert inner dim.
    if (!has_key(meta, "deepseek2-ocr.expert_feed_forward_length")) {
        if (ggml_tensor * t = ggml_get_tensor(ctx, "blk.1.ffn_down_exps.weight")) {
            gguf_set_val_u32(meta, "deepseek2-ocr.expert_feed_forward_length",
                             (uint32_t) t->ne[0]);
        }
    }

    // Recover expert_shared_count from blk.1.ffn_down_shexp shape.
    // shape ne[0] = expert_shared_count * expert_feed_forward_length
    if (!has_key(meta, "deepseek2-ocr.expert_shared_count")) {
        ggml_tensor * shexp = ggml_get_tensor(ctx, "blk.1.ffn_down_shexp.weight");
        const int64_t fflen_kid = gguf_find_key(meta, "deepseek2-ocr.expert_feed_forward_length");
        if (shexp && fflen_kid >= 0) {
            const uint32_t fflen = gguf_get_val_u32(meta, fflen_kid);
            if (fflen > 0) {
                gguf_set_val_u32(meta, "deepseek2-ocr.expert_shared_count",
                                 (uint32_t)(shexp->ne[0] / fflen));
            }
        }
    }

    // Hide embedded SAM (`s.*`), vision (`v.*`), and projector (`mm.*`)
    // tensors from the text loader.
    add_skip_prefix(ml, "s.");
    add_skip_prefix(ml, "v.");
    add_skip_prefix(ml, "mm.");
}

// =========================================================================
// nemotron_h_moe (text only)
// =========================================================================
//
// Same arch name on both sides. Most variants (e.g. nemotron-cascade-2)
// load as-is. The latent-FFN variants (e.g. nemotron-3-super 120B-A12B)
// rename `ffn_latent_in` / `ffn_latent_out` to `ffn_latent_down` /
// `ffn_latent_up`, and need `moe_latent_size` injected (derived from
// the latent tensor shape).

bool detect_ollama_nemotron_h_moe(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "nemotron_h_moe") != 0) return false;
    return any_tensor_with_prefix(ctx, "blk.1.ffn_latent_in")
        || any_tensor_with_prefix(ctx, "blk.0.ffn_latent_in")
        || any_tensor_with_prefix(ctx, "mtp.");
}

void handle_nemotron_h_moe(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_nemotron_h_moe(meta, ctx)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format nemotron_h_moe GGUF; applying compatibility fixes\n", __func__);

    // Inject moe_latent_size for latent-FFN variants (e.g. super 120B-A12B).
    // Standard variants (e.g. cascade-2 30B-A3B) have no latent tensors and
    // use n_embd as the MoE inner dim — leave the key absent.
    if (!has_key(meta, "nemotron_h_moe.moe_latent_size")) {
        for (uint32_t b = 0; b < 1024; ++b) {
            char name[64];
            std::snprintf(name, sizeof(name), "blk.%u.ffn_latent_in.weight", b);
            if (ggml_tensor * t = ggml_get_tensor(ctx, name)) {
                gguf_set_val_u32(meta, "nemotron_h_moe.moe_latent_size",
                                 (uint32_t) t->ne[1]);
                break;
            }
        }
    }

    // Rename the latent projection tensors to llama.cpp's naming (no-op when
    // the file has no latent tensors).
    rename_tensors_containing(meta, ctx, ".ffn_latent_in",  ".ffn_latent_down");
    rename_tensors_containing(meta, ctx, ".ffn_latent_out", ".ffn_latent_up");

    // Drop MTP (Multi-Token Prediction) tensors. Existing files can include
    // one tensor per expert (`mtp.layers.X.mixer.experts.Y.{up,down}_proj`);
    // the nemotron_h_moe loader does not claim these tensors.
    add_skip_prefix(ml, "mtp.");
}

// =========================================================================
// nemotron_h_omni (text side)
// =========================================================================
//
// The published nemotron3:33b GGUF is a unified text+vision+audio
// `nemotron_h_omni` blob. llama.cpp currently loads the runnable pieces as
// `nemotron_h_moe` text plus a `clip` / `nemotron_v2_vl` projector. Audio is
// intentionally hidden until llama.cpp can skip or load it safely.

bool detect_ollama_nemotron_h_omni(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "nemotron_h_omni") != 0) return false;
    return any_tensor_with_prefix(ctx, "v.")
        || any_tensor_with_prefix(ctx, "a.")
        || any_tensor_with_prefix(ctx, "mm.");
}

const char * nemotron_h_omni_text_arch(const gguf_context * meta) {
    const int64_t expert_count_kid = gguf_find_key(meta, "nemotron_h_omni.expert_count");
    const int64_t expert_used_kid  = gguf_find_key(meta, "nemotron_h_omni.expert_used_count");
    const bool has_experts =
        (expert_count_kid >= 0 && gguf_get_val_u32(meta, expert_count_kid) > 0) ||
        (expert_used_kid  >= 0 && gguf_get_val_u32(meta, expert_used_kid)  > 0);
    return has_experts ? "nemotron_h_moe" : "nemotron_h";
}

void copy_nemotron_h_omni_text_kvs(gguf_context * meta, const char * text_arch) {
    const char * old_prefix = "nemotron_h_omni.";
    const size_t old_len = std::strlen(old_prefix);

    std::vector<std::string> matches;
    const int64_t n = gguf_get_n_kv(meta);
    for (int64_t i = 0; i < n; ++i) {
        const char * k = gguf_get_key(meta, i);
        if (std::strncmp(k, old_prefix, old_len) != 0) continue;
        const char * suffix = k + old_len;
        if (std::strncmp(suffix, "vision.", 7) == 0) continue;
        if (std::strncmp(suffix, "audio.", 6) == 0) continue;
        matches.emplace_back(k);
    }

    const std::string new_prefix = std::string(text_arch) + ".";
    for (const auto & old_key : matches) {
        copy_kv(meta, old_key.c_str(),
                (new_prefix + old_key.substr(old_len)).c_str());
    }
}

void handle_nemotron_h_omni(const llama_model_loader * ml,
                            gguf_context * meta,
                            ggml_context * ctx,
                            std::string & arch_name) {
    if (!detect_ollama_nemotron_h_omni(meta, ctx)) return;

    const char * text_arch = nemotron_h_omni_text_arch(meta);
    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format nemotron_h_omni GGUF; translating text side to %s\n",
                           __func__, text_arch);

    gguf_set_val_str(meta, "general.architecture", text_arch);
    arch_name = text_arch;
    copy_nemotron_h_omni_text_kvs(meta, text_arch);

    // Hide embedded audio + vision + projector tensors from the text loader.
    add_skip_prefix(ml, "a.");
    add_skip_prefix(ml, "v.");
    add_skip_prefix(ml, "mm.");

    // Reuse the existing nemotron_h_moe fixes if this unified model also has
    // latent FFN or MTP tensors in future variants.
    if (arch_name == "nemotron_h_moe") handle_nemotron_h_moe(ml, meta, ctx);
}

// =========================================================================
// llama3-family metadata (text side)
// =========================================================================
//
// Some published Llama 3-family GGUFs omit the pre-tokenizer and leave the
// scalar EOS/EOT pointed at <|end_of_text|>. Instruct variants terminate turns
// with <|eot_id|>; with that metadata, llama-server can miss the stop token
// and run until the request timeout.

bool detect_ollama_llama3_metadata_gap(const gguf_context * meta) {
    if (!string_kv_equals(meta, "general.architecture", "llama")) return false;

    if (!token_at_equals(meta, 128009, "<|eot_id|>")) return false;

    const bool has_llama3_chat_markers =
        token_at_equals(meta, 128006, "<|start_header_id|>") ||
        string_kv_contains(meta, "tokenizer.chat_template", "<|start_header_id|>") ||
        string_kv_contains(meta, "tokenizer.chat_template", "<|eot_id|>");

    const bool missing_or_default_pre = string_kv_missing_or_default(meta, "tokenizer.ggml.pre");

    uint32_t eos = 0;
    const bool end_of_text_eos = get_u32_kv(meta, "tokenizer.ggml.eos_token_id", eos) && eos == 128001;

    return has_llama3_chat_markers && (missing_or_default_pre || end_of_text_eos);
}

void handle_llama3_metadata(gguf_context * meta) {
    if (!detect_ollama_llama3_metadata_gap(meta)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format llama GGUF with Llama 3 tokenizer metadata gap; applying compatibility fixes\n", __func__);

    if (string_kv_missing_or_default(meta, "tokenizer.ggml.pre")) {
        gguf_set_val_str(meta, "tokenizer.ggml.pre", "llama-bpe");
    }

    uint32_t eos = 0;
    if (!get_u32_kv(meta, "tokenizer.ggml.eos_token_id", eos) || eos == 128001) {
        gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 128009);
    }

    uint32_t eot = 0;
    if (!get_u32_kv(meta, "tokenizer.ggml.eot_token_id", eot) || eot == 128001) {
        gguf_set_val_u32(meta, "tokenizer.ggml.eot_token_id", 128009);
    }

    const int32_t eos_ids[1] = {128009};
    gguf_set_arr_data(meta, "tokenizer.ggml.eos_token_ids", GGUF_TYPE_INT32, eos_ids, 1);
}

// =========================================================================
// llama4 (text side)
// =========================================================================
//
// Same arch name on both sides. Existing published models use a monolithic GGUF that
// embeds the vision encoder + projector inline. Text-side KVs/tensor
// names already match llama.cpp; only fix is to hide `v.*`/`mm.*` from
// the text loader so n_tensors lines up.

bool detect_ollama_llama4(const gguf_context * meta, const ggml_context * ctx) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    if (std::strcmp(gguf_get_val_str(meta, arch_kid), "llama4") != 0) return false;
    return any_tensor_with_prefix(ctx, "v.")
        || any_tensor_with_prefix(ctx, "mm.");
}

void handle_llama4(const llama_model_loader * ml, gguf_context * meta, ggml_context * ctx) {
    if (!detect_ollama_llama4(meta, ctx)) return;
    (void) meta;
    (void) ctx;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format llama4 GGUF; applying compatibility fixes\n", __func__);

    add_skip_prefix(ml, "v.");
    add_skip_prefix(ml, "mm.");
}

// =========================================================================
// glm-ocr (text side)
// =========================================================================
//
// Existing files use arch name "glmocr" / KV prefix "glmocr.*" with 16
// blocks. llama.cpp uses "glm4" / "glm4.*"; the GLM-OCR variant of
// LLM_ARCH_GLM4 is identified by `n_layer = 17` for models with 16 main
// layers plus one nextn prediction layer. Some existing files omit nextn and
// report 16 layers; newer created files can include it.
//
// Bigger surgery: GLM4 expects fused gate+up MLP weights stored at
// `blk.X.ffn_up.weight` with shape `[n_embd, n_ff*2]`. Existing files store
// the gate and up halves as separate `ffn_gate.weight` / `ffn_up.weight`
// tensors (each `[n_embd, n_ff]`). We register a concat load op that
// reads gate+up bytes and stitches them into the fused llama.cpp slot.

// Per-block: register a concat load that fuses separate ffn_gate + ffn_up
// tensors into llama.cpp's single `blk.X.ffn_up.weight`
// tensor with doubled out dim. Capture source file offsets BEFORE any
// renames invalidate them (same pattern as qwen35moe QKV merge).
void register_glm4_ffn_concat(gguf_context * meta, ggml_context * ctx, int block_idx) {
    char gate_n[64], up_n[64];
    std::snprintf(gate_n, sizeof(gate_n), "blk.%d.ffn_gate.weight", block_idx);
    std::snprintf(up_n,   sizeof(up_n),   "blk.%d.ffn_up.weight",   block_idx);

    if (!ggml_get_tensor(ctx, gate_n) || !ggml_get_tensor(ctx, up_n)) return;

    // GLM4's fused ffn_up has gate as first half, up as second half
    // (so ggml_swiglu's silu(first_half) * second_half gives silu(gate) * up).
    register_concat_load(meta, up_n, {gate_n, up_n});

    if (ggml_tensor * t = ggml_get_tensor(ctx, up_n)) {
        set_tensor_shape(t, {t->ne[0], t->ne[1] * 2});
    }
}

bool detect_ollama_glmocr(const gguf_context * meta) {
    const int64_t arch_kid = gguf_find_key(meta, "general.architecture");
    if (arch_kid < 0) return false;
    return std::strcmp(gguf_get_val_str(meta, arch_kid), "glmocr") == 0;
}

void handle_glmocr(const llama_model_loader * ml, gguf_context * meta,
                   ggml_context * ctx, std::string & arch_name) {
    if (!detect_ollama_glmocr(meta)) return;

    OLLAMA_COMPAT_LOG_INFO("%s: detected Ollama-format glmocr GGUF; applying compatibility fixes\n", __func__);
