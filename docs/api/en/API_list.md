# API Index

[中文](../zh/API_list.md) · [Documentation](../../README.md)

Find a public operator by its Python domain. Open its API page for the signature, implementation choices and architecture details.

[activation](#activation) · [attention](#attention) · [batch_invariant](#batch-invariant-operators) · [data_move](#data_move) · [diffusion](#diffusion) · [elementwise](#elementwise)

[embedding](#embedding) · [examples](#examples) · [hyper_conn](#hyper_conn) · [indexer](#indexer) · [lora](#lora) · [mamba](#mamba)

[matmul](#matmul) · [mem_cache](#mem_cache) · [moe](#moe) · [multimodal](#multimodal) · [norm](#norm) · [quant](#quant)

[rope](#rope) · [sample](#sample) · [sampler](#sampler) · [speculative](#speculative)

## activation

| API | Supported backends |
| --- | --- |
| [fast_gelu](operators/activation/fast_gelu.md) | `ops-nn`, `torch_native` |
| [fused_sigmoid_mul](operators/activation/fused_sigmoid_mul.md) | `triton`, `torch_native` |
| [fused_sigmoid_mul_broadcast](operators/activation/fused_sigmoid_mul_broadcast.md) | `triton`, `torch_native` |
| [geglu](operators/activation/geglu.md) | `ops-nn`, `torch_native` |
| [situ](operators/activation/situ.md) | `triton`, `torch_native` |
| [situ_and_mul](operators/activation/situ_and_mul.md) | `triton`, `torch_native` |
| [situ_mxfp8_quant](operators/activation/situ_mxfp8_quant.md) | `ascendc`, `torch_native` |
| [swiglu](operators/activation/swiglu.md) | `ops-nn`, `torch_native` |
| [swiglu_group_quant](operators/activation/swiglu_group_quant.md) | `ascendc` (ARCH35), `torch_native` |
| [swiglu_oai](operators/activation/swiglu_oai.md) | `triton`, `torch_native` |
| [swiglu_oai_quant](operators/activation/swiglu_oai_quant.md) | `triton`, `torch_native` |
| [swiglu_quant](operators/activation/swiglu_quant.md) | `triton`, `torch_native` |

## attention

| API | Supported backends |
| --- | --- |
| [ada_block_sparse_attention](operators/attention/ada_block_sparse_attention.md) | `ascendc` (ARCH22), `torch_native` |
| [attention_sinks](operators/attention/attention_sinks.md) | `triton`, `torch_native` |
| [attention_sinks_prefill](operators/attention/attention_sinks_prefill.md) | `triton`, `torch_native` |
| [attention_update](operators/attention/attention_update.md) | `ops-transformer`, `torch_native` |
| [chunk_delta_h](operators/attention/gdn/chunk_delta_h.md) | `triton`, `torch_native` |
| [chunk_fwd_o](operators/attention/gdn/chunk_o.md) | `triton`, `torch_native` |
| [chunk_gated_delta_rule](operators/attention/gdn/chunk_gated_delta_rule.md) | `ascendc`, `torch_native` |
| [chunk_gated_delta_rule_npu](operators/attention/gdn/chunk_gated_delta_rule_npu.md) | `triton`, `torch_native` |
| [chunk_kda_fwd](operators/attention/kda/chunk_kda_fwd.md) | `ascendc`, `torch_native` |
| [chunk_local_cumsum](operators/attention/gdn/chunk_local_cumsum.md) | `triton`, `torch_native` |
| [chunk_scaled_dot_kkt](operators/attention/gdn/chunk_scaled_dot_kkt.md) | `triton`, `torch_native` |
| [compressor](operators/attention/compressor.md) | `cann_ops_transformers_cann920`, `ascendc`, `torch_native` |
| [compressor_v2](operators/attention/compressor_v2.md) | `cann_ops_transformers_cann920`, `torch_native` |
| [fia_prep](operators/attention/fia_prep.md) | `triton`, `torch_native` |
| [flash_attention_qlens](operators/attention/flash_attention_qlens.md) | `ascend-transformer-boost`, `torch_native` |
| [flash_decode_bnsd_with_gqa_share_sparse](operators/attention/flash_decode_bnsd_with_gqa_share_sparse.md) | `triton`, `ascendc`, `torch_native` |
| [flash_mla](operators/attention/flash_mla.md) | `cann_ops_transformers_cann920`, `torch_native` |
| [flash_mla_metadata](operators/attention/flash_mla_metadata.md) | `cann_ops_transformers_cann920` |
| [flash_prefill_bnsd_blockq_sparse_fia](operators/attention/flash_prefill_bnsd_blockq_sparse_fia.md) | `triton`, `torch_native` |
| [fused_gdn_decode](operators/attention/gdn/fused_gdn_decode.md) | `triton`, `torch_native` |
| [fused_gdn_gating](operators/attention/gdn/fused_gdn_gating.md) | `triton`, `torch_native` |
| [fused_gdn_gating_without_sigmoid](operators/attention/gdn/fused_gdn_gating_without_sigmoid.md) | `triton`, `torch_native` |
| [fused_infer_attention_score](operators/attention/fused_infer_attention_score.md) | `ops-transformer`, `torch_native` |
| [fused_infer_attention_score_get_max_workspace](operators/attention/fused_infer_attention_score.md) | `ops-transformer` |
| [fused_infer_attention_score_out](operators/attention/fused_infer_attention_score.md) | `ops-transformer`, `torch_native` |
| [fused_infer_attention_score_v2](operators/attention/fused_infer_attention_score_v2.md) | `ops-transformer`, `torch_native` |
| [fused_infer_attention_score_v2_get_max_workspace](operators/attention/fused_infer_attention_score_v2.md) | `ops-transformer` |
| [fused_infer_attention_score_v2_out](operators/attention/fused_infer_attention_score_v2.md) | `ops-transformer`, `torch_native` |
| [fused_kda_gate](operators/attention/kda/fused_kda_gate.md) | `triton`, `torch_native` |
| [fused_qkvzba_split_reshape_cat](operators/attention/gdn/fused_qkvzba_split_reshape_cat.md) | `triton`, `torch_native` |
| [fused_qkvzba_split_reshape_cat_contiguous](operators/attention/gdn/fused_qkvzba_split_reshape_cat_contiguous.md) | `triton`, `torch_native` |
| [gqa_share_sparse_decode](operators/attention/gqa_share_sparse_decode.md) | `triton`, `torch_native` |
| [kda_target_verify](operators/attention/kda/kda_target_verify.md) | `triton`, `torch_native` |
| [kv_quant_sparse_attn_sharedkv](operators/attention/kv_quant_sparse_attn_sharedkv.md) | `ascendc`, `torch_native` |
| [kv_quant_sparse_attn_sharedkv_metadata_host](operators/attention/kv_quant_sparse_attn_sharedkv_metadata_host.md) | `host`, `torch_native` |
| [kv_quant_sparse_flash_attention](operators/attention/kv_quant_sparse_flash_attention.md) | `ascendc`, `torch_native` |
| [kv_quant_sparse_flash_attention_torch_npu](operators/attention/kv_quant_sparse_flash_attention_torch_npu.md) | `ops-transformer`, `torch_native` |
| [la](operators/attention/laser_attention.md) | `ascendc` (ARCH22), `torch_native` |
| [mixed_quant_sparse_flash_mla](operators/attention/mixed_quant_sparse_flash_mla.md) | `cann_ops_transformers_cann920`, `ops_transformers_cann910`, `ascendc`, `torch_native` |
| [mixed_quant_sparse_flash_mla_dsl](operators/attention/mixed_quant_sparse_flash_mla_dsl.md) | `cannbot_dsl`, `torch_native` |
| [mixed_quant_sparse_flash_mla_metadata](operators/attention/mixed_quant_sparse_flash_mla_metadata.md) | `cann_ops_transformers_cann920`, `ops_transformers_cann910`, `torch_native` |
| [mixed_quant_sparse_flash_mla_metadata_dsl](operators/attention/mixed_quant_sparse_flash_mla_metadata_dsl.md) | `cannbot_dsl` |
| [mla_preprocess](operators/attention/mla_preprocess.md) | `ascendc`, `torch_native` |
| [mla_prolog_v3](operators/attention/mla_prolog_v3.md) | `ops-transformer`, `torch_native` |
| [mlaprolog_v4](operators/attention/mlaprolog_v4.md) | `cann`, `torch_native` |
| [paged_attention](operators/attention/paged_attention.md) | `ascend-transformer-boost`, `torch_native` |
| [paged_attention_mla](operators/attention/paged_attention_mla.md) | `ascend-transformer-boost`, `torch_native` |
| [paged_attention_sink_decode](operators/attention/paged_attention_sink_decode.md) | `triton`, `torch_native` |
| [paged_attention_sink_prefill](operators/attention/paged_attention_sink_prefill.md) | `triton`, `torch_native` |
| [paged_mtp_attention_decode](operators/attention/paged_mtp_attention_decode.md) | `triton`, `torch_native` |
| [qsa_sparse_attention](operators/attention/qsa_sparse_attention.md) | `triton`, `torch_native` |
| [quant_flash_attn](operators/attention/quant_flash_attn.md) | `cann_ops_transformer`, `torch_native` |
| [quant_flash_attn_metadata](operators/attention/quant_flash_attn_metadata.md) | `cann_ops_transformer` |
| [rain_fusion_attention](operators/attention/rain_fusion_attention.md) | `cann_ops_transformer` (ARCH22), `torch_native` |
| [recompute_w_u_fwd](operators/attention/gdn/recompute_w_u_fwd.md) | `triton`, `torch_native` |
| [recurrent_gated_delta_rule](operators/attention/gdn/recurrent_gated_delta_rule.md) | `ascendc`, `torch_native` |
| [solve_tril](operators/attention/gdn/solve_tril.md) | `triton`, `torch_native` |
| [sparse_attn_sharedkv](operators/attention/sparse_attn_sharedkv.md) | `ascendc`, `torch_native` |
| [sparse_block_estimate](operators/attention/sparse_block_estimate.md) | `ascendc` (ARCH22), `torch_native` |
| [sparse_flash_attention](operators/attention/sparse_flash_attention.md) | `ascendc`, `cce`, `torch_native` |
| [sparse_flash_mla](operators/attention/sparse_flash_mla.md) | `cann_ops_transformers_cann920`, `ops_transformers_cann910`, `ascendc`, `torch_native` |
| [sparse_flash_mla_metadata](operators/attention/sparse_flash_mla_metadata.md) | `cann_ops_transformers_cann920`, `ops_transformers_cann910`, `torch_native` |

## Batch-invariant operators

These operators use the external `batch_invariant_ops` package. [Installation](operators/batch_invariant/installation.md)

| API | Supported backends |
| --- | --- |
| [add_rms_norm_batch_invariant](operators/batch_invariant/add_rms_norm.md) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant](operators/batch_invariant/fused_infer_attention_score.md) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant_get_max_workspace](operators/batch_invariant/fused_infer_attention_score.md#graph-capture-helpers) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant_infer_output](operators/batch_invariant/fused_infer_attention_score.md#graph-capture-helpers) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant_out](operators/batch_invariant/fused_infer_attention_score.md#graph-capture-helpers) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant_v2](operators/batch_invariant/fused_infer_attention_score_v2.md) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant_v2_get_max_workspace](operators/batch_invariant/fused_infer_attention_score_v2.md#related-helpers) | `batch_invariant_ops` |
| [fused_infer_attention_score_batch_invariant_v2_infer_output](operators/batch_invariant/fused_infer_attention_score_v2.md#related-helpers) | `batch_invariant_ops` |
| [fused_linear_online_max_sum_batch_invariant](operators/batch_invariant/fused_linear_online_max_sum.md) | `batch_invariant_ops` |
| [log_softmax_batch_invariant](operators/batch_invariant/log_softmax.md) | `batch_invariant_ops` |
| [matmul_batch_invariant](operators/batch_invariant/matmul.md) | `batch_invariant_ops` |
| [mm_batch_invariant](operators/batch_invariant/mm.md) | `batch_invariant_ops` |
| [reduce_mean_batch_invariant](operators/batch_invariant/reduce_mean.md) | `batch_invariant_ops` |
| [reduce_sum_batch_invariant](operators/batch_invariant/reduce_sum.md) | `batch_invariant_ops` |
| [softmax_batch_invariant](operators/batch_invariant/softmax.md) | `batch_invariant_ops` |

## data_move

| API | Supported backends |
| --- | --- |
| [dtype_cast](operators/data_move/dtype_cast.md) | `ops-math`, `torch_native` |
| [format_cast](operators/data_move/format_cast.md) | `ops-math`, `torch_native` |
| [prefetch](operators/data_move/prefetch.md) | `runtime` |
| [transfer_kv_all_layer_direct_lf_pf](operators/data_move/transfer_kv_all_layer_direct_lf_pf.md) | `aclrt`, `ascendc_aiv`, `torch_native` |
| [transfer_kv_dim_exchange](operators/data_move/transfer_kv_dim_exchange.md) | `aclrt`, `torch_native` |
| [transfer_kv_per_layer_direct_pf_lf](operators/data_move/transfer_kv_per_layer_direct_pf_lf.md) | `aclrt`, `ascendc_aiv`, `torch_native` |
| [transfer_mamba_state](operators/data_move/transfer_mamba_state.md) | `aclrt`, `torch_native` |

## diffusion

| API | Supported backends |
| --- | --- |
| [rmsnorm_cast_before_weight](operators/diffusion/rmsnorm_cast_before_weight.md) | `triton`, `torch_native` |
| [silu_mul](operators/diffusion/silu_mul.md) | `triton`, `torch_native` |

## elementwise

| API | Supported backends |
| --- | --- |
| [fused_scale_shift](operators/elementwise/fused_scale_shift.md) | `triton`, `torch_native` |
| [gate_multiply](operators/elementwise/gate_multiply.md) | `triton`, `torch_native` |

## embedding

| API | Supported backends |
| --- | --- |
| [compute_n_gram_ids](operators/embedding/compute_n_gram_ids.md) | `ascendc`, `torch_native` |
| [update_oe_token_table](operators/embedding/update_oe_token_table.md) | `ascendc`, `torch_native` |

## examples

| API | Supported backends |
| --- | --- |
| [add_example](operators/examples/add_example.md) | `aicpu`, `torch_native` |
| [elu](operators/examples/elu.md) | `ascendc` (ARCH22), `torch_native` |

## hyper_conn

| API | Supported backends |
| --- | --- |
| [attn_res_mix_fused](operators/hyper_conn/attn_res_mix_fused.md) | `triton`, `torch_native` |
| [hc_combine](operators/hyper_conn/hc_combine.md) | `triton`, `torch_native` |
| [hc_mix](operators/hyper_conn/hc_mix.md) | `triton`, `torch_native` |
| [hc_post](operators/hyper_conn/hc_post.md) | `cann_recipes_infer_cann910`, `torch_native` |
| [mhc_post](operators/hyper_conn/mhc_post.md) | `cann_ops_transformer`, `torch_native` |
| [mhc_post_dpskv4](operators/hyper_conn/mhc_post_dpskv4.md) | `cann_ops_transformers_cann920`, `cann_recipes_infer_cann910`, `torch_native` |
| [mhc_pre_dpskv4](operators/hyper_conn/mhc_pre_dpskv4.md) | `cann_ops_transformers_cann920`, `cann_ops_transformers_cann920_v2`, `cann_recipes_infer_cann910`, `cann_recipes_infer_cann920`, `torch_native` |
| [mhc_pre_sinkhorn](operators/hyper_conn/mhc_pre_sinkhorn.md) | `cann_ops_transformer`, `torch_native` |

## indexer

| API | Supported backends |
| --- | --- |
| [append_local_block_to_topk_idx](operators/indexer/append_local_block_to_topk_idx.md) | `triton`, `torch_native` |
| [build_pooled_page_table](operators/indexer/build_pooled_page_table.md) | `torch_native` |
| [expand_causal_seqlens](operators/indexer/expand_causal_seqlens.md) | `triton`, `torch_native` |
| [expand_kpool_group_and_tail_to_topk](operators/indexer/expand_kpool_group_and_tail_to_topk.md) | `triton`, `torch_native` |
| [expand_qsa_blocks](operators/indexer/expand_qsa_blocks.md) | `triton`, `torch_native` |
| [flash_decode_bnsd_with_topk_idx](operators/indexer/flash_decode_bnsd_with_topk_idx.md) | `triton`, `torch_native` |
| [flash_prefill_bnsd_indexer](operators/indexer/flash_prefill_bnsd_indexer.md) | `triton`, `torch_native` |
| [flash_prefill_bnsd_with_topk_idx](operators/indexer/flash_prefill_bnsd_with_topk_idx.md) | `triton`, `torch_native` |
| [indexer_prologue_k_dsl](operators/indexer/indexer_prologue_k_dsl.md) | `cannbot_dsl`, `torch_native` |
| [kpool_indexer_prepare_decode_input](operators/indexer/kpool_indexer_prepare_decode_input.md) | `triton`, `torch_native` |
| [lightning_indexer](operators/indexer/lightning_indexer.md) | `ops-transformer`, `torch_native` |
| [lightning_indexer_v2](operators/indexer/lightning_indexer_v2.md) | `cann_ops_transformers_cann920`, `torch_native` |
| [lightning_indexer_v2_metadata](operators/indexer/lightning_indexer_v2_metadata.md) | `cann_ops_transformers_cann920` |
| [mlp_lightning_indexer](operators/indexer/mlp_lightning_indexer.md) | `ascendc`, `torch_native` |
| [pack_pool_key_indexer_indices](operators/indexer/pack_pool_key_indexer_indices.md) | `triton`, `torch_native` |
| [pool_key_indexer](operators/indexer/pool_key_indexer.md) | `cann_ops_transformer`, `torch_native` |
| [prepare_pool_key_indexer_inputs](operators/indexer/prepare_pool_key_indexer_inputs.md) | `triton`, `torch_native` |
| [qsa_mqa_packed](operators/indexer/qsa_mqa_packed.md) | `triton`, `torch_native` |
| [qsa_mqa_paged](operators/indexer/qsa_mqa_paged.md) | `triton`, `torch_native` |
| [qsa_topk](operators/indexer/qsa_topk.md) | `triton`, `torch_native` |
| [quant_lightning_indexer](operators/indexer/quant_lightning_indexer.md) | `cann_ops_transformers_cann920`, `ops_transformers_cann910`, `torch_native` |
| [quant_lightning_indexer_dsl](operators/indexer/quant_lightning_indexer_dsl.md) | `cannbot_dsl`, `torch_native` |
| [quant_lightning_indexer_metadata](operators/indexer/quant_lightning_indexer_metadata.md) | `cann_ops_transformers_cann920`, `ops_transformers_cann910`, `torch_native` |
| [quant_lightning_indexer_metadata_dsl](operators/indexer/quant_lightning_indexer_metadata_dsl.md) | `cannbot_dsl` |
| [quant_sparse_lightning_indexer_dsl](operators/indexer/quant_sparse_lightning_indexer_dsl.md) | `cannbot_dsl`, `torch_native` |
| [quant_sparse_lightning_indexer_metadata_dsl](operators/indexer/quant_sparse_lightning_indexer_metadata_dsl.md) | `cannbot_dsl` |
| [sparse_lightning_indexer](operators/indexer/sparse_lightning_indexer.md) | `cann_ops_transformers_cann920`, `torch_native` |

## lora

| API | Supported backends |
| --- | --- |
| [sgemmc_expand](operators/lora/sgemmc_expand.md) | `ascendc`, `torch_native` |
| [sgemmc_shrink](operators/lora/sgemmc_shrink.md) | `ascendc`, `torch_native` |
| [sgemmv_expand](operators/lora/sgemmv_expand.md) | `ascendc`, `torch_native` |
| [sgemmv_shrink](operators/lora/sgemmv_shrink.md) | `ascendc`, `torch_native` |

## mamba

| API | Supported backends |
| --- | --- |
| [causal_conv1d](operators/mamba/causal_conv1d.md) | `ascendc`, `cce`, `torch_native` |
| [causal_conv1d_fn](operators/mamba/causal_conv1d_fn.md) | `torch_native` |
| [causal_conv1d_update](operators/mamba/causal_conv1d_update.md) | `triton`, `torch_native` |
| [conv_state_rollback](operators/mamba/conv_state_rollback.md) | `triton`, `torch_native` |
| [move_intermediate_cache](operators/mamba/move_intermediate_cache.md) | `triton`, `torch_native` |
| [move_intermediate_cache_kda](operators/mamba/move_intermediate_cache_kda.md) | `triton`, `torch_native` |
| [short_conv](operators/mamba/short_conv.md) | `triton`, `torch_native` |
| [speculative_state_scatter](operators/mamba/speculative_state_scatter.md) | `triton`, `torch_native` |

## matmul

| API | Supported backends |
| --- | --- |
| [batch_matmul_transpose](operators/matmul/batch_matmul_transpose.md) | `ascendc`, `torch_native` |
| [dual_level_quant_matmul](operators/matmul/dual_level_quant_matmul.md) | `ops-nn`, `torch_native` |
| [quant_matmul](operators/matmul/quant_matmul.md) | `ops-nn`, `torch_native` |
| [transpose_quant_batchmatmul](operators/matmul/transpose_quant_batchmatmul.md) | `ops-nn`, `torch_native` |
| [weight_quant_batchmatmul](operators/matmul/weight_quant_batchmatmul.md) | `ops-nn`, `torch_native` |

## mem_cache

| API | Supported backends |
| --- | --- |
| [adler32_strided_checksum](operators/mem_cache/checksum.md) | `triton`, `torch_native` |
| [alloc_extend](operators/mem_cache/alloc_extend.md) | `ascendc`, `torch_native` |
| [alloc_extend_indices](operators/mem_cache/alloc_extend_indices.md) | `triton`, `torch_native` |
| [assign_cache_op](operators/mem_cache/assign_cache_op.md) | `ascendc`, `torch_native` |
| [cache_loc_assign](operators/mem_cache/cache_locations.md#cache_loc_assign) | `ascendc`, `torch_native` |
| [cache_loc_update](operators/mem_cache/cache_locations.md#cache_loc_update) | `ascendc`, `torch_native` |
| [`create_shm_tensor` / `free_shm`](operators/mem_cache/shm_allocator.md) | HOST C++ (Ascend HAL, ARCH22) |
| [indexer_quant_cache](operators/mem_cache/indexer_quant_cache.md) | `cann_ops_transformers_cann920`, `cann_recipes_infer_cann910`, `torch_native` |
| [kpool_assemble_softmax_rotate_write_cache](operators/mem_cache/kpool_assemble_softmax_rotate_write_cache.md) | `triton`, `torch_native` |
| [kpool_decode_update_and_maybe_write_cache](operators/mem_cache/kpool_decode_update_and_maybe_write_cache.md) | `triton`, `torch_native` |
| [kpool_write_tail_and_maybe_compress](operators/mem_cache/kpool_write_tail_and_maybe_compress.md) | `triton`, `torch_native` |
| [kv_compress_epilog](operators/mem_cache/kv_compress_epilog.md) | `cann_ops_transformers_cann920`, `ascendc`, `torch_native` |
| [kv_compress_epilog_v2](operators/mem_cache/kv_compress_epilog_v2.md) | `cann_recipes_infer`, `torch_native` |
| [kv_rmsnorm_rope_cache](operators/mem_cache/kv_rmsnorm_rope_cache.md) | `ops-transformer`, `torch_native` |
| [reshape_and_cache](operators/mem_cache/reshape_and_cache.md) | `ascend-transformer-boost`, `torch_native` |
| [scatter_kpool_tail_updates](operators/mem_cache/scatter_kpool_tail_updates.md) | `triton`, `torch_native` |
| [scatter_nd_update_](operators/mem_cache/scatter_nd_update_.md) | `ops-nn`, `ascendc`, `torch_native` |
| [scatter_pa_kv_cache](operators/mem_cache/scatter_pa_kv_cache.md) | `ops-transformer`, `torch_native` |
| [slot_map_lookup](operators/mem_cache/slot_map_lookup.md) | `ascendc` (ARCH22), `torch_native` (ARCH22) |
| [store_kv_cache_prefix_valid](operators/mem_cache/store_kv_cache_prefix_valid.md) | `triton`, `torch_native` |
| [transfer_kv_all_layer_kv_split](operators/mem_cache/kv_transfer.md) | `ascendc_aiv`, `memfabric_aicpu`, `torch_native` |
| [transfer_kv_all_layer_kv_split_lf_pf](operators/mem_cache/kv_transfer.md) | `ascendc_aiv`, `memfabric_aicpu`, `torch_native` |
| [transfer_kv_per_layer_kv_split](operators/mem_cache/kv_transfer.md) | `ascendc_aiv`, `memfabric_aicpu`, `torch_native` |
| [transfer_kv_per_layer_kv_split_pf_lf](operators/mem_cache/kv_transfer.md) | `ascendc_aiv`, `memfabric_aicpu`, `torch_native` |
| [unidex_copy_inplace](operators/mem_cache/unidex_copy_inplace.md) | `ascendc` (ARCH22), `torch_native` (ARCH22) |

## moe

| API | Supported backends |
| --- | --- |
| [dispatch_probability](operators/moe/lplb/dispatch_probability.md) | `triton`, `triton_cann920`, `torch_native` |
| [get_symm_buffer_for_mega_moe](operators/moe/get_symm_buffer_for_mega_moe.md) | `cann_ops_transformer` |
| [grouped_matmul_swiglu_quant](operators/moe/grouped_matmul_swiglu_quant.md) | `ascendc`, `torch_native` |
| [lp_post](operators/moe/lplb/lp_post.md) | `triton`, `torch_native` |
| [lp_prep](operators/moe/lplb/lp_prep.md) | `triton`, `torch_native` |
| [mega_moe](operators/moe/mega_moe.md) | `cann_ops_transformer` |
| [moe_gating_top_k](operators/moe/moe_gating_top_k.md) | `cann_ops_transformers_cann920`, `cann_recipes_infer_cann910`, `torch_native` |
| [solve_ipm](operators/moe/lplb/solve_ipm.md) | `triton`, `triton_cann920`, `torch_native` |
| [zero_experts_compute_identity](operators/moe/zero_experts_compute_identity.md) | `triton`, `torch_native` |

## multimodal

| API | Supported backends |
| --- | --- |
| [flatten_patches](operators/multimodal/flatten_patches.md) | `torch_native` |

## norm

| API | Supported backends |
| --- | --- |
| [add_rms_norm](operators/norm/add_rms_norm.md) | `ops-nn`, `torch_native` |
| [add_rmsnorm_bias](operators/norm/add_rmsnorm_bias.md) | `triton`, `torch_native` |
| [fused_rmsnorm_without_weight](operators/norm/fused_rmsnorm_without_weight.md) | `triton`, `torch_native` |
| [fused_rsqrt_mul](operators/norm/fused_rsqrt_mul.md) | `triton`, `torch_native` |
| [fused_split_qk_norm](operators/norm/fused_split_qk_norm.md) | `triton`, `torch_native` |
| [fused_variance](operators/norm/fused_variance.md) | `triton`, `torch_native` |
| [gemma_rmsnorm](operators/norm/gemma_rmsnorm.md) | `torch_npu`, `torch_native` |
| [grouped_gemma_rmsnorm](operators/norm/grouped_gemma_rmsnorm.md) | `triton`, `torch_native` |
| [l1_norm](operators/norm/l1_norm.md) | `triton`, `torch_native` |
| [l2norm_fwd](operators/norm/l2norm_fwd.md) | `triton`, `torch_native` |
| [layer_norm](operators/norm/layer_norm.md) | `cann_ops_nn` (ARCH22), `torch_native` |
| [layer_norm_fwd](operators/norm/layer_norm_fwd.md) | `triton`, `torch_native` |
| [rms_norm](operators/norm/rms_norm.md) | `ops-nn`, `torch_native` |
| [rmsnorm_bias](operators/norm/rmsnorm_bias.md) | `triton`, `torch_native` |
| [split_qkv_rmsnorm_mrope](operators/norm/split_qkv_rmsnorm_mrope.md) | `triton`, `torch_native` |
| [split_qkv_rmsnorm_rope](operators/norm/split_qkv_rmsnorm_rope.md) | `triton`, `torch_native` |
| [split_qkv_rmsnorm_rope_pos_cache_half_npu](operators/norm/split_qkv_rmsnorm_rope_pos_cache_half_npu.md) | `triton`, `torch_native` |
| [split_qkv_tp_rmsnorm_rope](operators/norm/split_qkv_tp_rmsnorm_rope.md) | `triton`, `torch_native` |
| [split_qkvgate_gemma_rmsnorm_rope](operators/norm/split_qkvgate_gemma_rmsnorm_rope.md) | `triton`, `torch_native` |

## quant

| API | Supported backends |
| --- | --- |
| [dynamic_block_quant](operators/quant/dynamic_block_quant.md) | `ops-nn`, `torch_native` |
| [dynamic_dual_level_mx_quant](operators/quant/dynamic_dual_level_mx_quant.md) | `ops-nn`, `torch_native` |
| [dynamic_mx_quant](operators/quant/dynamic_mx_quant.md) | `ops-nn`, `torch_native` |
| [dynamic_quant](operators/quant/dynamic_quant.md) | `ops-nn`, `torch_native` |

## rope

| API | Supported backends |
| --- | --- |
| [fused_rope_qk_mqa](operators/rope/fused_rope_qk_mqa.md) | `triton`, `torch_native` |
| [inplace_partial_rotary_mul](operators/rope/inplace_partial_rotary_mul.md) | `cann_ops_transformers_cann920`, `cann_recipes_infer_cann910`, `torch_native` |
| [interleave_rope](operators/rope/interleave_rope.md) | `ops-transformer`, `torch_native` |
| [mrope](operators/rope/mrope.md) | `ops-transformer`, `torch_native` |
| [rotary_mul](operators/rope/rotary_mul.md) | `ops-transformer`, `torch_native` |

## sample

| API | Supported backends |
| --- | --- |
| [build_out_tokens_triton](operators/sample/build_out_tokens_triton.md) | `triton`, `torch_native` |
| [div_argmax](operators/sample/div_argmax.md) | `triton`, `torch_native` |
| [markov_greedy_step_triton](operators/sample/markov_greedy_step_triton.md) | `triton`, `torch_native` |
| [markov_sample_step_triton](operators/sample/markov_sample_step_triton.md) | `triton`, `torch_native` |
| [row_argmax](operators/sample/row_argmax.md) | `triton`, `torch_native` |
| [schedule_verify_lens_topk_triton](operators/sample/schedule_verify_lens_topk_triton.md) | `triton`, `torch_native` |
| [top_k_renorm_prob](operators/sample/top_k_renorm_prob.md) | `triton`, `torch_native` |
| [top_k_top_p_renorm_prob](operators/sample/top_k_top_p_renorm_prob.md) | `triton`, `torch_native` |
| [top_p_renorm_prob](operators/sample/top_p_renorm_prob.md) | `triton`, `torch_native` |

## sampler

| API | Supported backends |
| --- | --- |
| [apply_token_bitmask](operators/sampler/apply_token_bitmask.md) | `ascendc`, `torch_native` |
| [top_k_top_p](operators/sampler/top_k_top_p.md) | `ops-nn`, `torch_native` |

## speculative

| API | Supported backends |
| --- | --- |
| [build_tree](operators/speculative/build_tree.md) | `ascendc`, `torch_native` |
| [chain_speculative_sampling](operators/speculative/chain_speculative_sampling.md) | `triton`, `torch_native` |
| [tree_speculative_sampling_target_only](operators/speculative/tree_speculative_sampling_target_only.md) | `triton`, `torch_native` |
| [verify_tree_greedy](operators/speculative/verify_tree_greedy.md) | `triton`, `torch_native` |

## QSA, PLE and hyperconnection

Browse [QSA attention](operators/attention/qsa_sparse_attention.md), [QSA indexing](#indexer), [PLE convolution](operators/mamba/short_conv.md) and [hyperconnection operators](#hyper_conn).
