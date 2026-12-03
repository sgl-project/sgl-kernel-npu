// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <map>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <ATen/ATen.h>
#include <torch/library.h>

#include "tiling/platform/platform_ascendc.h"
#include "defines.h"
#include "torch_helper.h"
#include "catlass_op_utils.h"
#include "aclrtlaunch_catlass_fp8w8a16_matmul_bfloat16_t.h"

namespace sglang {
namespace npu_kernel {

namespace {
// NOTE: Must stay bit-identical to Gemm::Kernel::SelectFP8SplitK in
// csrc/catlass/utils/gemm/kernel/mm_wfp8a16.hpp; host workspace sizing
// (ping-pong B buffer + splitK * m * n * 4B FP32 partials) depends on both
// copies returning the exact same splitK for every input.
inline int64_t SelectHostFP8SplitK(int64_t m, int64_t n, int64_t k, int64_t tileN, uint32_t aicCoreNum)
{
    uint32_t nTiles = static_cast<uint32_t>((n + tileN - 1) / tileN);
    uint32_t kBlks = static_cast<uint32_t>((k + 127) / 128);
    bool allowM = (m <= 32);
    bool largeWeight = (k * n >= 12LL * 1024LL * 1024LL);
    bool veryNarrowN = (nTiles < aicCoreNum / 2u);
    if (!allowM || (!largeWeight && !veryNarrowN) || nTiles >= aicCoreNum * 2u || kBlks < 8u) {
        return 1;
    }
    uint32_t maxS = (kBlks / 4u < 6u) ? (kBlks / 4u) : 6u;
    if (maxS < 2u) {
        return 1;
    }
    uint32_t bestS = 1u;
    uint64_t bestNum = nTiles;
    uint64_t bestDen = static_cast<uint64_t>((nTiles + aicCoreNum - 1) / aicCoreNum) * aicCoreNum;
    for (uint32_t s = 1u; s <= maxS; ++s) {
        uint64_t tasks = static_cast<uint64_t>(nTiles) * s;
        uint64_t waves = (tasks + aicCoreNum - 1) / aicCoreNum;
        uint64_t slots = waves * aicCoreNum;
        if (tasks * bestDen * 100ULL > bestNum * slots * 102ULL) {
            bestNum = tasks;
            bestDen = slots;
            bestS = s;
            if (tasks == slots) {
                break;
            }
        }
    }
    return static_cast<int64_t>(bestS);
}
}  // namespace

HOST_API at::Tensor softfp8_w8a16_matmul(const at::Tensor &mat1, const at::Tensor &mat2, const at::Tensor &scale,
                                         const std::string &outDType)
{
    constexpr int64_t kBlockSize = 128;
    at::ScalarType scalar_type = mat1.scalar_type();

    TORCH_CHECK(scalar_type == at::kBFloat16, "only support bf16");
    TORCH_CHECK(mat1.dim() == 2, "x should be [M, K]");
    TORCH_CHECK(mat2.scalar_type() == at::kByte, "weight should be uint8 storing fp8 bits");
    TORCH_CHECK(mat2.dim() == 2, "weight should be [K, N]");
    TORCH_CHECK(scale.scalar_type() == at::kFloat, "scale should be float32");
    TORCH_CHECK(scale.dim() == 2, "scale should be [ceil(k/128), ceil(n/128)]");

    int64_t m64 = mat1.size(0);
    int64_t k64 = mat1.size(1);
    int64_t n64 = mat2.size(1);
    int64_t scale_rows = (k64 + kBlockSize - 1) / kBlockSize;
    int64_t scale_cols = (n64 + kBlockSize - 1) / kBlockSize;

    TORCH_CHECK(mat2.size(0) == k64, "weight shape mismatch: expect K dim to equal mat1.size(1)");
    TORCH_CHECK(scale.size(0) == scale_rows && scale.size(1) == scale_cols,
                "scale shape mismatch: expect [ceil(k/128), ceil(n/128)]");

    uint32_t m = static_cast<uint32_t>(m64);
    uint32_t k = static_cast<uint32_t>(k64);
    uint32_t n = static_cast<uint32_t>(n64);

    void *x_ptr = mat1.data_ptr();
    void *w_ptr = mat2.data_ptr();
    void *scale_ptr = scale.data_ptr();

    at::ScalarType out_scalar_type = (outDType == "bf16" || outDType == "bfloat16")
                                         ? at::kBFloat16
                                         : AclDtypeToTorchDtype(TypeStrToAclDtype(outDType));
    at::Tensor output = GetOutputTensor({m, n}, out_scalar_type);
    void *y_ptr = output.data_ptr();

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    static const uint32_t cachedAicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
    uint32_t aicCoreNum = cachedAicCoreNum;
    // Exact L2-friendly workspace matching kernel dispatch:
    // - Small-M (m <= 32) with Split-K (k*n >= 12M or narrow N): ping-pong B + exact splitK * m * n * 4B.
    // - Prefill n < 4096 (e.g., GQA k/v_proj N=512, q/o_proj N=3584) & k <= 8192: 2 strips K x 128 per core.
    // - Prefill m >= 2048, n <= 4096, k <= 8192: 2 strips K x 128 per core (<= 96 MB in L2).
    // - Prefill K <= 4096, N >= 4096 (m >= 256): 2 strips K x 256 per core (<= 96 MB in L2).
    // - Prefill M == 256, 4096 < K <= 8192, N <= aicCoreNum * 256: 1 strip K x 256 per core (<= 96 MB).
    // - Prefill M > 256, 4096 < K <= 8192: 2 strips K x 128 per core (<= 96 MB in L2).
    // - Prefill M > 256, 8192 < K <= 32768 (e.g., down_proj K=18944): K-chunked 1-stage 128x256 B-strip reuse + FP32
    // partials.
    // - Other shapes: STAGES(2) * L1TileK(256) * tileN * sizeof(bf16) * aicCoreNum (3-6 MB).
    int64_t workspace_size = 0;
    if (m64 <= 128) {
        int64_t tileN = (n64 <= 3072) ? 128 : 256;
        int64_t splitK = SelectHostFP8SplitK(m64, n64, k64, tileN, aicCoreNum);
        int64_t nTiles = (n64 + tileN - 1) / tileN;
        if (splitK > 1) {
            int64_t b_work = (2LL * 256 * tileN * 2 * aicCoreNum + 511LL) & ~511LL;
            workspace_size = b_work + splitK * m64 * n64 * 4LL;
        } else if (nTiles >= static_cast<int64_t>(aicCoreNum) * 4 && k64 <= 8192) {
            // Double-buffered async K x 128 B-strip prefetch (<= 96 MB in L2, contiguous FP32 Muls)
            workspace_size = 2LL * k64 * 128 * 2 * aicCoreNum;
        } else {
            workspace_size = 2LL * 256 * tileN * 2 * aicCoreNum;
        }
    } else if (m64 > 256 && n64 < 4096 && k64 <= 8192) {
        workspace_size = 2LL * k64 * 128 * 2 * aicCoreNum;
    } else if (m64 >= 2048 && n64 <= 4096 && k64 <= 8192) {
        workspace_size = 2LL * k64 * 128 * 2 * aicCoreNum;
    } else if (m64 >= 256 && n64 >= 4096 && k64 <= 4096) {
        workspace_size = 2LL * k64 * 256 * 2 * aicCoreNum;
    } else if (m64 == 256 && k64 <= 8192 && n64 <= static_cast<int64_t>(aicCoreNum) * 256) {
        workspace_size = 1LL * k64 * 256 * 2 * aicCoreNum;
    } else if (m64 > 256 && k64 <= 8192) {
        workspace_size = 2LL * k64 * 128 * 2 * aicCoreNum;
    } else if (m64 > 256 && k64 <= 32768) {
        // K-chunked 1-stage 128x256 B-strip reuse: halves A HBM reads and keeps strip <= 79 MB in L2
        int64_t splitK = (k64 + 6399) / 6400;
        if (splitK < 2) {
            splitK = 2;
        }
        int64_t kBlks = (k64 + 127) / 128;
        int64_t maxKSlice = ((kBlks + splitK - 1) / splitK) * 128;
        if (maxKSlice > k64) {
            maxKSlice = k64;
        }
        int64_t b_work = (1LL * maxKSlice * 256 * 2 * aicCoreNum + 511LL) & ~511LL;
        workspace_size = b_work + splitK * m64 * n64 * 4LL;
    } else {
        int64_t tileN = (m64 >= 192 || n64 <= 3072) ? 128 : 256;
        workspace_size = 2LL * 256 * tileN * 2 * aicCoreNum;
    }
    auto workspace_tensor =
        at::empty({workspace_size}, at::TensorOptions().dtype(at::kByte).device(mat1.options().device()));
    void *workspace_ptr = workspace_tensor.data_ptr();

    at_npu::native::OpCommand cmd;
    cmd.Name("catlass_fp8w8a16_matmul_bfloat16_t");
    cmd.SetCustomHandler([aicCoreNum, stream, x_ptr, w_ptr, scale_ptr, y_ptr, workspace_ptr, m, n, k]() -> int {
        ACLRT_LAUNCH_KERNEL(catlass_fp8w8a16_matmul_bfloat16_t)
        (aicCoreNum, stream, x_ptr, w_ptr, scale_ptr, y_ptr, workspace_ptr, m, n, k);
        return 0;
    });
    cmd.Run();

    return output;
}

}  // namespace npu_kernel
}  // namespace sglang
