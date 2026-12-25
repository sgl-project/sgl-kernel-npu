// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Provenance: sgl-project/sglang sgl-kernel/csrc/speculative/eagle_utils.cu
// -> sgl-kernel-npu csrc/build_tree/ -> this independent CANN implementation.
// The original import revision is unknown. Computation is preserved; the native
// CANN interface and tiling transport are adapted here.

/* include file of ascendc */
#include "kernel_operator.h"
#include "build_tree_tiling.h"

/* tensor num for each queue */
constexpr int32_t BUFFER_NUM = 1;
constexpr int64_t ALIGN_32B = 32;

class KernalBuildTree
{
public:
    __aicore__ inline KernalBuildTree() {}

    __aicore__ inline void Init(GM_ADDR parent_list,       // [bs, topk * (depth - 1) + 1)]
                                GM_ADDR selected_index,    // [bs, draft_token_num - 1]
                                GM_ADDR verified_seq_len,  // [bs]
                                GM_ADDR tree_mask,
                                GM_ADDR positions,             // [bs * draft_token]
                                GM_ADDR retrive_index,         // [bs, draft_token]
                                GM_ADDR retrive_next_token,    // [bs, draft_token]
                                GM_ADDR retrive_next_sibling,  // [bs, draft_token]
                                GM_ADDR workspace_in, const sglang::npu_kernel::BuildTreeTilingData &tiling_data)
    {
        (void)workspace_in;
        const auto *tiling = &tiling_data;
        this->topk = tiling->topk;
        this->depth = tiling->depth;
        this->draft_token_num = tiling->draft_token_num;
        this->tree_mask_mode = tiling->tree_mask_mode;
        this->parent_stride = this->topk * (this->depth - 1) + 1;

        this->batch_size = tiling->batch_size;
        this->mask_size = tiling->mask_size;

        const int64_t block_idx = static_cast<int64_t>(AscendC::GetBlockIdx());
        if (block_idx < tiling->big_core_num) {
            this->bs_per_core = tiling->big_core_tile_num;
            this->bs_offset = block_idx * static_cast<int64_t>(tiling->big_core_tile_num);
        } else {
            this->bs_per_core = tiling->small_core_tile_num;
            this->bs_offset = static_cast<int64_t>(tiling->big_core_num) * tiling->big_core_tile_num +
                              (block_idx - tiling->big_core_num) * tiling->small_core_tile_num;
        }

        // global addr
        this->verified_seq_len_gm.SetGlobalBuffer((__gm__ int64_t *)verified_seq_len,
                                                  static_cast<uint64_t>(this->batch_size));
        this->tree_mask_gm.SetGlobalBuffer((__gm__ bool *)tree_mask, static_cast<uint64_t>(this->mask_size));

        // tiling offset addr
        int64_t stride_dim1 = this->parent_stride;
        int64_t offset = stride_dim1 * this->bs_offset;
        int64_t buffer_size = static_cast<int64_t>(this->bs_per_core) * stride_dim1;
        if (this->depth > 1) {
            this->parent_list_gm.SetGlobalBuffer((__gm__ int64_t *)parent_list + offset,
                                                 static_cast<uint64_t>(buffer_size));
        }

        stride_dim1 = this->draft_token_num - 1;
        offset = stride_dim1 * this->bs_offset;
        buffer_size = static_cast<int64_t>(this->bs_per_core) * stride_dim1;
        if (stride_dim1 > 0) {
            this->selected_index_gm.SetGlobalBuffer((__gm__ int64_t *)selected_index + offset,
                                                    static_cast<uint64_t>(buffer_size));
        }

        stride_dim1 = this->draft_token_num;
        offset = stride_dim1 * this->bs_offset;
        buffer_size = static_cast<int64_t>(this->bs_per_core) * stride_dim1;
        this->positions_gm.SetGlobalBuffer((__gm__ int64_t *)positions + offset, static_cast<uint64_t>(buffer_size));
        this->retrive_index_gm.SetGlobalBuffer((__gm__ int64_t *)retrive_index + offset,
                                               static_cast<uint64_t>(buffer_size));
        this->retrive_next_token_gm.SetGlobalBuffer((__gm__ int64_t *)retrive_next_token + offset,
                                                    static_cast<uint64_t>(buffer_size));
        this->retrive_next_sibling_gm.SetGlobalBuffer((__gm__ int64_t *)retrive_next_sibling + offset,
                                                      static_cast<uint64_t>(buffer_size));

        // init buffer
        const int64_t mask_buf_len =
            (this->draft_token_num * static_cast<int64_t>(sizeof(bool)) + ALIGN_32B - 1) / ALIGN_32B * ALIGN_32B;
        this->pipe.InitBuffer(this->mask_queue, BUFFER_NUM, static_cast<uint32_t>(mask_buf_len));

        const int64_t i64_buf_len =
            (this->draft_token_num * static_cast<int64_t>(sizeof(int64_t)) + ALIGN_32B - 1) / ALIGN_32B * ALIGN_32B;
        this->pipe.InitBuffer(this->positions_queue, BUFFER_NUM, static_cast<uint32_t>(i64_buf_len));
        this->pipe.InitBuffer(this->retrive_index_queue, BUFFER_NUM, static_cast<uint32_t>(i64_buf_len));
        this->pipe.InitBuffer(this->retrive_next_token_queue, BUFFER_NUM, static_cast<uint32_t>(i64_buf_len));
        this->pipe.InitBuffer(this->retrive_next_sibling_queue, BUFFER_NUM, static_cast<uint32_t>(i64_buf_len));
    }

    __aicore__ inline void Process()
    {
        for (int32_t bid = 0; bid < this->bs_per_core; ++bid) {  // loop for batch dim
            AscendC::LocalTensor<int64_t> positions_ub = this->positions_queue.AllocTensor<int64_t>();
            AscendC::LocalTensor<int64_t> retrive_index_ub = this->retrive_index_queue.AllocTensor<int64_t>();
            AscendC::LocalTensor<int64_t> retrive_next_token_ub = this->retrive_next_token_queue.AllocTensor<int64_t>();
            AscendC::LocalTensor<int64_t> retrive_next_sibling_ub =
                this->retrive_next_sibling_queue.AllocTensor<int64_t>();
            for (int64_t i = 0; i < this->draft_token_num; ++i) {  // initial with -1
                retrive_next_token_ub.SetValue(i, -1);
                retrive_next_sibling_ub.SetValue(i, -1);
            }

            const int64_t bs = this->bs_offset + static_cast<int64_t>(bid);
            const int64_t seq_len = this->verified_seq_len_gm.GetValue(bs);
            bool mask_in_bounds = true;
            int64_t seq_tree_idx = 0;
            if (this->tree_mask_mode == sglang::npu_kernel::TreeMaskMode::FULL_MASK) {
                seq_tree_idx = this->draft_token_num * this->draft_token_num * bs;
                for (int64_t i = 0; i < bs; ++i) {
                    const int64_t prev_len = this->verified_seq_len_gm.GetValue(i);
                    if (prev_len < 0 || prev_len > (this->mask_size - seq_tree_idx) / this->draft_token_num) {
                        mask_in_bounds = false;
                        break;
                    }
                    seq_tree_idx += prev_len * this->draft_token_num;
                }
                if (mask_in_bounds) {
                    const int64_t rem_rows = (this->mask_size - seq_tree_idx) / this->draft_token_num;
                    if (rem_rows < this->draft_token_num || seq_len < 0 || seq_len > rem_rows - this->draft_token_num) {
                        mask_in_bounds = false;
                    }
                }
            }

            for (int64_t tid = 0; tid < this->draft_token_num; ++tid) {  // loop for draft token dim
                Compute(bid, tid, seq_len, seq_tree_idx, mask_in_bounds, positions_ub, retrive_index_ub,
                        retrive_next_token_ub, retrive_next_sibling_ub);
            }

            this->positions_queue.EnQue(positions_ub);
            this->retrive_index_queue.EnQue(retrive_index_ub);
            this->retrive_next_token_queue.EnQue(retrive_next_token_ub);
            this->retrive_next_sibling_queue.EnQue(retrive_next_sibling_ub);

            CopyOut(bid);
        }
    }

private:
    __aicore__ inline void SyncSToMTE3()
    {
        const int32_t event_id = static_cast<int32_t>(this->pipe.FetchEventID(AscendC::HardEvent::S_MTE3));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(event_id);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(event_id);
    }

    __aicore__ inline void SyncMTE3ToS()
    {
        const int32_t event_id = static_cast<int32_t>(this->pipe.FetchEventID(AscendC::HardEvent::MTE3_S));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(event_id);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(event_id);
    }

    __aicore__ inline void Compute(int32_t bid, int64_t tid, int64_t seq_len, int64_t seq_tree_idx, bool mask_in_bounds,
                                   AscendC::LocalTensor<int64_t> &positions_ub,
                                   AscendC::LocalTensor<int64_t> &retrive_index_ub,
                                   AscendC::LocalTensor<int64_t> &retrive_next_token_ub,
                                   AscendC::LocalTensor<int64_t> &retrive_next_sibling_ub)
    {
        const int64_t bs = this->bs_offset + static_cast<int64_t>(bid);
        int64_t token_tree_idx = 0;
        if (this->tree_mask_mode == sglang::npu_kernel::TreeMaskMode::FULL_MASK) {
            if (mask_in_bounds) {
                // [seq_lens_sum * num_verify_tokens + num_verify_tokens * num_verify_tokens * bs, ]
                token_tree_idx = seq_tree_idx + (seq_len + this->draft_token_num) * tid + seq_len;
            }
        } else {
            // [bs, num_verify_tokens, num_verify_tokens] flattened row-major
            token_tree_idx = this->draft_token_num * this->draft_token_num * bs + this->draft_token_num * tid;
        }

        AscendC::LocalTensor<bool> tree_mask_ub = this->mask_queue.AllocTensor<bool>();
        tree_mask_ub.SetValue(0, true);
        for (int64_t i = 1; i < this->draft_token_num; ++i) {
            tree_mask_ub.SetValue(i, false);
        }

        const int64_t selected_stride = this->draft_token_num - 1;
        const int64_t selected_base = static_cast<int64_t>(bid) * selected_stride;
        const int64_t parent_base = static_cast<int64_t>(bid) * this->parent_stride;

        int64_t position = 0;
        if (tid == 0) {
            positions_ub.SetValue(0, seq_len);

            const int64_t retrive_index_offset = bs * this->draft_token_num;
            for (int64_t i = this->draft_token_num - 1; i > 0; --i) {
                const int64_t current_token_idx = retrive_index_offset + i;
                retrive_index_ub.SetValue(i, current_token_idx);
                const int64_t selected_val = this->selected_index_gm.GetValue(selected_base + i - 1);
                if (selected_val < 0) {
                    continue;
                }
                const int64_t parent_tb_idx = selected_val / this->topk;
                int64_t parent_position = 0;
                bool found = (parent_tb_idx == 0);
                if (parent_tb_idx > 0 && parent_tb_idx < this->parent_stride) {
                    const int64_t parent_token_idx = this->parent_list_gm.GetValue(parent_base + parent_tb_idx);
                    for (int64_t k = 0; k < selected_stride; ++k) {
                        if (this->selected_index_gm.GetValue(selected_base + k) == parent_token_idx) {
                            parent_position = k + 1;
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    continue;
                }

                if (retrive_next_token_ub.GetValue(parent_position) == -1) {
                    retrive_next_token_ub.SetValue(parent_position, i);
                } else {
                    const int64_t origin_next_token = retrive_next_token_ub.GetValue(parent_position);
                    retrive_next_token_ub.SetValue(parent_position, i);
                    retrive_next_sibling_ub.SetValue(i, origin_next_token);
                }
            }
            retrive_index_ub.SetValue(0, retrive_index_offset);
        } else {
            int64_t cur_position = tid - 1;
            while (position < selected_stride) {
                position += 1;
                tree_mask_ub.SetValue(1 + cur_position, true);
                const int64_t selected_val = this->selected_index_gm.GetValue(selected_base + cur_position);
                if (selected_val < 0) {
                    break;
                }
                const int64_t parent_tb_idx = selected_val / this->topk;
                if (parent_tb_idx == 0) {
                    break;
                }
                if (parent_tb_idx >= this->parent_stride) {
                    break;
                }

                const int64_t token_idx = this->parent_list_gm.GetValue(parent_base + parent_tb_idx);
                bool found = false;
                for (int64_t k = 0; k < selected_stride; ++k) {
                    if (this->selected_index_gm.GetValue(selected_base + k) == token_idx) {
                        cur_position = k;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    break;
                }
            }
            positions_ub.SetValue(tid, position + seq_len);
        }

        this->mask_queue.EnQue(tree_mask_ub);
        AscendC::LocalTensor<bool> mask_ub = this->mask_queue.DeQue<bool>();
        AscendC::DataCopyExtParams copy_params{
            1, static_cast<uint32_t>(this->draft_token_num * static_cast<int64_t>(sizeof(bool))), 0, 0, 0};
        if (mask_in_bounds && token_tree_idx >= 0 && token_tree_idx <= this->mask_size - this->draft_token_num) {
            SyncSToMTE3();
            AscendC::DataCopyPad<bool>(this->tree_mask_gm[token_tree_idx], mask_ub, copy_params);
            SyncMTE3ToS();
        }
        this->mask_queue.FreeTensor(mask_ub);
    }

    __aicore__ inline void CopyOut(int32_t bid)
    {
        const int64_t offset = static_cast<int64_t>(bid) * this->draft_token_num;

        AscendC::DataCopyExtParams copy_params{
            1, static_cast<uint32_t>(this->draft_token_num * static_cast<int64_t>(sizeof(int64_t))), 0, 0, 0};

        AscendC::LocalTensor<int64_t> positions_ub = this->positions_queue.DeQue<int64_t>();
        AscendC::LocalTensor<int64_t> retrive_index_ub = this->retrive_index_queue.DeQue<int64_t>();
        AscendC::LocalTensor<int64_t> retrive_next_token_ub = this->retrive_next_token_queue.DeQue<int64_t>();
        AscendC::LocalTensor<int64_t> retrive_next_sibling_ub = this->retrive_next_sibling_queue.DeQue<int64_t>();

        SyncSToMTE3();
        AscendC::DataCopyPad<int64_t>(this->positions_gm[offset], positions_ub, copy_params);
        AscendC::DataCopyPad<int64_t>(this->retrive_index_gm[offset], retrive_index_ub, copy_params);
        AscendC::DataCopyPad<int64_t>(this->retrive_next_token_gm[offset], retrive_next_token_ub, copy_params);
        AscendC::DataCopyPad<int64_t>(this->retrive_next_sibling_gm[offset], retrive_next_sibling_ub, copy_params);
        SyncMTE3ToS();

        this->positions_queue.FreeTensor(positions_ub);
        this->retrive_index_queue.FreeTensor(retrive_index_ub);
        this->retrive_next_token_queue.FreeTensor(retrive_next_token_ub);
        this->retrive_next_sibling_queue.FreeTensor(retrive_next_sibling_ub);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> mask_queue;

    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> positions_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> retrive_index_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> retrive_next_token_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> retrive_next_sibling_queue;

    AscendC::GlobalTensor<int64_t> parent_list_gm;
    AscendC::GlobalTensor<int64_t> selected_index_gm;
    AscendC::GlobalTensor<int64_t> verified_seq_len_gm;
    AscendC::GlobalTensor<bool> tree_mask_gm;
    AscendC::GlobalTensor<int64_t> positions_gm;
    AscendC::GlobalTensor<int64_t> retrive_index_gm;
    AscendC::GlobalTensor<int64_t> retrive_next_token_gm;
    AscendC::GlobalTensor<int64_t> retrive_next_sibling_gm;

    int64_t topk;
    int64_t depth;
    int64_t draft_token_num;
    int64_t tree_mask_mode;
    int64_t parent_stride;

    int32_t batch_size;
    int64_t mask_size;
    int32_t bs_per_core;

    int64_t bs_offset = 0;
};

// Same-name CANN input/output pairs generate five Ref ports. ACLNN binds each
// Ref to its corresponding caller buffer; prefix mask values remain untouched.
extern "C" __global__ __aicore__ void sgl_build_tree(GM_ADDR parent_list, GM_ADDR selected_index,
                                                     GM_ADDR verified_seq_len, GM_ADDR tree_mask, GM_ADDR positions,
                                                     GM_ADDR retrive_index, GM_ADDR retrive_next_token,
                                                     GM_ADDR retrive_next_sibling, GM_ADDR tree_mask_ref,
                                                     GM_ADDR positions_ref, GM_ADDR retrive_index_ref,
                                                     GM_ADDR retrive_next_token_ref, GM_ADDR retrive_next_sibling_ref,
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    (void)tree_mask;
    (void)positions;
    (void)retrive_index;
    (void)retrive_next_token;
    (void)retrive_next_sibling;
    REGISTER_TILING_DEFAULT(sglang::npu_kernel::BuildTreeTilingData);
    GET_TILING_DATA(data, tiling);
    KernalBuildTree op;
    op.Init(parent_list, selected_index, verified_seq_len, tree_mask_ref, positions_ref, retrive_index_ref,
            retrive_next_token_ref, retrive_next_sibling_ref, workspace, data);
    op.Process();
}
