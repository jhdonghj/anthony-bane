#include <cstdint>
#include <cstring>
#include "sts2/infer/net_infer.hpp"

#ifdef _WIN32
  #define STS2_API __declspec(dllexport)
#else
  #define STS2_API __attribute__((visibility("default")))
#endif

using namespace sts2;

struct NativeNetHandle {
    E2Ev3Net net;
    E2Ev3NetScratch scratch;
};

extern "C" {

STS2_API NativeNetHandle* sts2_net_load(const char* bin_path, int32_t use_int8) {
    if (!bin_path) return nullptr;
    auto* h = new NativeNetHandle();
    if (!h->net.load_from_file(bin_path, use_int8 != 0)) {
        delete h;
        return nullptr;
    }
    return h;
}

STS2_API void sts2_net_destroy(NativeNetHandle* h) {
    delete h;
}

STS2_API int32_t sts2_net_version(const NativeNetHandle* h) {
    return h ? h->net.cfg.version : 0;
}

STS2_API int32_t sts2_net_get_config(
    const NativeNetHandle* h,
    int32_t* out_ints25,
    float* out_floats4)
{
    if (!h || !h->net.loaded) return 0;
    const auto& c = h->net.cfg;
    if (out_ints25) {
        out_ints25[0]  = c.version;
        out_ints25[1]  = c.d_model;
        out_ints25[2]  = c.n_heads;
        out_ints25[3]  = c.n_layers;
        out_ints25[4]  = c.d_ff;
        out_ints25[5]  = c.d_sem;
        out_ints25[6]  = c.global_f;
        out_ints25[7]  = c.global_tokens;
        out_ints25[8]  = c.pooled_slots;
        out_ints25[9]  = c.max_active;
        out_ints25[10] = c.token_f;
        out_ints25[11] = c.relic_bits;
        out_ints25[12] = c.max_deck_bag;
        out_ints25[13] = c.max_relic_bag;
        out_ints25[14] = c.max_powers;
        out_ints25[15] = c.max_enemies;
        out_ints25[16] = c.power_vocab;
        out_ints25[17] = c.max_cands;
        out_ints25[18] = c.cand_f;
        out_ints25[19] = c.entity_vocab;
        out_ints25[20] = c.token_type_vocab;
        out_ints25[21] = c.cand_sem_vocab;
        out_ints25[22] = c.mile_bins;
        out_ints25[23] = c.combat_bins;
        out_ints25[24] = static_cast<int32_t>(c.flags);
    }
    if (out_floats4) {
        out_floats4[0] = c.mile_min;
        out_floats4[1] = c.mile_max;
        out_floats4[2] = c.combat_min;
        out_floats4[3] = c.combat_max;
    }
    return 1;
}

STS2_API void sts2_net_predict_batch(
    NativeNetHandle* h,
    int32_t B,
    const float* globals,
    const float* relic_bits,
    const int32_t* act_types,
    const int32_t* act_eids,
    const float* act_feats,
    const int32_t* deck_eids,
    const uint8_t* deck_counts,
    const uint8_t* deck_meta,
    const int32_t* relic_eids,
    const int16_t* p_pwr_ids,
    const int16_t* p_pwr_amts,
    const uint8_t* e_pwr_tok,
    const int16_t* e_pwr_ids,
    const int16_t* e_pwr_amts,
    const uint8_t* cand_mask,
    const int16_t* cand_src_tok,
    const int16_t* cand_dst_tok,
    const int16_t* cand_sem_type,
    const float* cand_feats,
    const uint8_t* is_macro,
    float* out_logits,
    float* out_v_win,
    float* out_v_mile,
    float* out_v_combat,
    int32_t use_mt)
{
    if (!h || !h->net.loaded || B <= 0) return;
    h->net.forward_batch(
        B,
        globals, relic_bits,
        act_types, act_eids, act_feats,
        deck_eids, deck_counts, deck_meta,
        relic_eids,
        p_pwr_ids, p_pwr_amts,
        e_pwr_tok, e_pwr_ids, e_pwr_amts,
        cand_mask, cand_src_tok, cand_dst_tok, cand_sem_type, cand_feats,
        is_macro,
        out_logits, out_v_win, out_v_mile, out_v_combat,
        h->scratch,
        use_mt != 0);
}

} // extern "C"
