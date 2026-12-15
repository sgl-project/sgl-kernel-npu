// Torch adapter for the fused LoopLM dual-bank sparse attention operator,
// exposing torch.ops.cce.looplm_dual_bank_sparse_attention. The kernel
// launches through the host guard archived in libsgl_cce_operators.a.
#ifdef SGL_CPP_CCE_LOOPLM_DUAL_BANK_SPARSE_ATTENTION

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <tuple>

extern "C" aclError cce_launch_looplm_sfa(void *q, void *qr, void *kv1, void *kr1, void *kv2, void *kr2, void *ids1,
                                          void *ids2, void *block_table, void *block_table_cur, void *q_ends,
                                          void *kv_lens, void *out, void *max_out, void *sum_out, int heads, int tokens,
                                          int batch, int max_pages, int max_pages_cur, int prefix_pages,
                                          int current_pages, int page_size, int kv_stride1, int kr_stride1,
                                          int kv_stride2, int kr_stride2, float scale, int groups, int kv_fp8,
                                          int splits, int split_tiles, void *final_out, void *final_max,
                                          void *final_sum, aclrtStream stream);

namespace {
// Compiled-variant contract (CMake COMPILE_DEFINITIONS): the kernel implements
// exactly this GLM-5.4 surrogate shape set.
constexpr int64_t kHeads = 64;
constexpr int64_t kLatent = 512;
constexpr int64_t kRope = 64;
constexpr int64_t kTopk = 2048;
constexpr int64_t kWindow = 128;
// Candidate tile width and bank-1 tile count of the compiled kernel. Split-K
// distributes these tiles over `splits` jobs; the constant mirrors
// CCE_BN / (CCE_TOPK / CCE_BN) from the kernel and is checked by the launch
// guard.
constexpr int64_t kCandTile = 128;
constexpr int64_t kBank1Tiles = kTopk / kCandTile;
// fp8 KV: one packed record per token, [latent 512B e4m3 | rope 128B bf16 |
// 4 x fp32 scale]. The scales are per 128 latent elements and are read from
// inside the record, so no extra tensor reaches the operator.
constexpr int64_t kFp8Record = 656;
constexpr int64_t kFp8ScaleBlocks = 4;

// Decode an ACL storage format for the error message. Numeric literals keep the
// message independent of the ACL header revision the wheel was built against.
const char *format_hint(int64_t format)
{
    switch (format) {
        case 0:
            return "NCHW";
        case 1:
            return "NHWC";
        case 2:
            return "ND";
        case 3:
            return "NC1HWC0";
        case 4:
            return "FRACTAL_Z";
        case 29:
            return "FRACTAL_NZ";
        case 30:
            return "NCDHW";
        default:
            return "other";
    }
}

// One-shot layout dump: LOOPLM_DUAL_BANK_DEBUG=1 prints the shape, strides and
// NPU storage format of the first launch's inputs (16 lines, then silent), so a
// single failing run identifies every offending tensor instead of only the first
// one that trips a check.
void debug_dump(const char *name, const at::Tensor &tensor)
{
    static const bool enabled = std::getenv("LOOPLM_DUAL_BANK_DEBUG") != nullptr;
    static int budget = 16;
    if (!enabled || budget-- <= 0) {
        return;
    }
    const auto format = static_cast<int64_t>(at_npu::native::get_npu_format(tensor));
    std::ostringstream line;
    line << "[looplm_dual_bank] " << name << " dtype=" << tensor.scalar_type() << " sizes=" << tensor.sizes()
         << " strides=" << tensor.strides() << " offset=" << tensor.storage_offset() << " format=" << format << "["
         << format_hint(format) << "] contig=" << tensor.is_contiguous()
         << " ptr%32=" << (reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32);
    std::cout << line.str() << std::endl;
}

// Every condition is checked on its own and reports the observed value, so a
// failed launch names the exact cause. The previous catch-all
// "must use contiguous base-format storage" merged the stride check and the NPU
// format check, which made the two indistinguishable from the message alone.
void check_input(const at::Tensor &tensor, c10::Device device, at::ScalarType dtype, const char *name,
                 bool require_contiguous = true)
{
    debug_dump(name, tensor);
    TORCH_CHECK(tensor.device() == device, name, " must be on the query NPU: got device=", tensor.device(),
                " expected=", device);
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unsupported dtype: got ", tensor.scalar_type(),
                " expected=", dtype);
    TORCH_CHECK(!tensor.requires_grad(), name, " must not require grad (this operator is forward-only)");
    // KV pools opt out (check_pool validates their row pitch instead): they are
    // slices of a packed row (SGLang's MLA pool keeps one 576-wide row per
    // token: 512 latent + 64 rope), which the kernel addresses through the
    // tensor's own row pitch.
    if (require_contiguous) {
        TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous: sizes=", tensor.sizes(),
                    " strides=", tensor.strides());
    }
    const auto format = static_cast<int64_t>(at_npu::native::get_npu_format(tensor));
    // The kernel reads the tensor as a flat array of rows: element (row, col)
    // sits at row * width + col. That holds for the base formats whose physical
    // order is row-major over the last dimension:
    //   ND (2)     row-major over all dims
    //   NCHW (0)   row-major over (N, C, H, W)
    //   NCDHW (30) row-major over (N, C, D, H, W); the SGLang MLA pool is one
    //              5-D NCDHW tensor of (layers, pages, page_size, 1, width),
    //              and a per-layer view is row-major within its layer
    // NHWC (1) is deliberately NOT accepted: its physical order interleaves
    // H/W/C, so a flat row index would not select row `row`. The blocked
    // formats (NC1HWC0 / FRACTAL_Z / FRACTAL_NZ / NZ_C0_*) are rejected too:
    // their storage is 16x16-tiled and padded, so the reported strides do not
    // describe the physical layout.
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NCDHW, name,
                " must use base-format (ND/NCHW/NCDHW) storage: get_npu_format=", format, " [", format_hint(format),
                "]; 29/FRACTAL_NZ and 3/NC1HWC0 block the elements and need a base-format view or an NZ-aware gather");
    const auto alignment = dtype == at::kBFloat16 ? 32 : alignof(int32_t);
    const auto address = reinterpret_cast<uintptr_t>(tensor.data_ptr());
    TORCH_CHECK(address % alignment == 0, name, " has an unaligned base address: data_ptr % ", alignment, " = ",
                address % alignment);
}

// A KV/KR pool is [P, Bs, 1, width], either densely packed (row pitch ==
// width) or a strided view: one part of a packed row (512 latent + 64 rope,
// pitch 576), and under a token-major KV pool a view whose adjacent tokens are
// a whole entry apart. Returns the row pitch in elements.
//
// The kernel addresses token (p, s) at data_ptr + (p * Bs + s) * pitch + col,
// i.e. one scalar must describe the whole pool. PyTorch places that element at
// data_ptr + p * stride[0] + s * stride[1] + 0 * stride[2] + col * stride[3]
// (dim 2 is never indexed, so stride[2] is irrelevant). The two agree for
// EVERY (p, s, col) exactly when:
//   stride[3] == 1                  the row's `width` elements are contiguous
//   stride[0] == Bs * stride[1]     a page is `Bs` evenly pitched rows
// and then pitch == stride[1]. These conditions are necessary as well as
// sufficient, so a view that passes reads exactly the element a contiguous
// copy would hold. Pitch % 16 == 0 keeps every row base 32B-aligned for the
// 32B-block gather DMA (the base-address check alone only covers row 0).
int64_t check_pool(const at::Tensor &pool, c10::Device device, int64_t width, const char *name)
{
    TORCH_CHECK(pool.dim() == 4, name, " must be 4-D [P,Bs,1,", width, "]: got dim=", pool.dim(),
                " sizes=", pool.sizes());
    TORCH_CHECK(pool.size(2) == 1, name, " must hold one KV head (size(2)==1): got sizes=", pool.sizes());
    TORCH_CHECK(pool.size(3) == width, name, " last dim must be ", width, ": got sizes=", pool.sizes());
    TORCH_CHECK(pool.size(1) >= 1, name, " page size (size(1)) must be >= 1: got sizes=", pool.sizes());
    check_input(pool, device, at::kBFloat16, name, /*require_contiguous=*/false);
    const auto stride = pool.strides();
    const int64_t page_size = pool.size(1);
    TORCH_CHECK(stride[3] == 1, name, " row must be contiguous (stride[3]==1): sizes=", pool.sizes(),
                " strides=", stride);
    TORCH_CHECK(stride[1] > 0 && stride[0] == page_size * stride[1], name,
                " must be evenly pitched pages (stride[0] == Bs * stride[1]): sizes=", pool.sizes(),
                " strides=", stride);
    TORCH_CHECK(stride[1] % 16 == 0, name,
                " row pitch must be a multiple of 16 elements (32B-aligned rows): stride=", stride[1],
                " sizes=", pool.sizes());
    return stride[1];
}

// fp8 KV pool: ONE packed record per token, exactly the NPU DSA arch35 layout
//   [ latent 512B e4m3 | rope 128B bf16 | 4 x fp32 scale (16B) ]
// so the caller hands the whole record as `kv` and the rope tensor is empty.
// The kernel reads latent/rope/scale from fixed offsets inside the record with
// the byte-granular, 1B-aligned-source copy, and only the 4B scale read
// constrains the row pitch. dtype is uint8 carrying E4M3 codes (the convention
// of the other packed-KV operators) or torch.float8_e4m3fn.
int64_t check_pool_fp8(const at::Tensor &pool, c10::Device device, const char *name)
{
    TORCH_CHECK(pool.dim() == 4, name, " must be 4-D [P,Bs,1,", kFp8Record, "]: got dim=", pool.dim(),
                " sizes=", pool.sizes());
    TORCH_CHECK(pool.size(2) == 1, name, " must hold one KV head (size(2)==1): got sizes=", pool.sizes());
    TORCH_CHECK(pool.size(3) == kFp8Record, name, " last dim must be the ", kFp8Record,
                "-byte packed record: got sizes=", pool.sizes());
    TORCH_CHECK(pool.size(1) >= 1, name, " page size (size(1)) must be >= 1: got sizes=", pool.sizes());
    TORCH_CHECK(pool.scalar_type() == at::kByte || pool.scalar_type() == at::kFloat8_e4m3fn, name,
                " must be uint8 (E4M3 codes) or float8_e4m3fn: got ", pool.scalar_type());
    // Same base-format, forward-only and base-address checks the bf16 pools get
    // through check_input; the fp8 row pitch stays below.
    check_input(pool, device, pool.scalar_type(), name, /*require_contiguous=*/false);
    const auto stride = pool.strides();
    const int64_t page_size = pool.size(1);
    TORCH_CHECK(stride[3] == 1, name, " record must be contiguous (stride[3]==1): sizes=", pool.sizes(),
                " strides=", stride);
    TORCH_CHECK(stride[1] > 0 && stride[0] == page_size * stride[1], name,
                " must be evenly pitched pages (stride[0] == Bs * stride[1]): sizes=", pool.sizes(),
                " strides=", stride);
    // The 4 fp32 scales live at byte 640 of each row; a 4B-aligned row base is
    // all the scalar scale read needs.
    TORCH_CHECK(stride[1] % 4 == 0, name, " row pitch must be a multiple of 4 bytes: stride=", stride[1]);
    return stride[1];
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> run_looplm_dual_bank_sparse_attention(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &prefix_kr,
    const at::Tensor &current_kv, const at::Tensor &current_kr, const at::Tensor &topk_indices,
    const at::Tensor &window_indices, const at::Tensor &block_table, const at::Tensor &current_block_table,
    const at::Tensor &actual_seq_qlen, const at::Tensor &actual_seq_lengths_kv, double scale, bool with_stats,
    bool kv_fp8, bool enable_split_k)
{
    const auto device = query.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "expected NPU tensors");
    TORCH_CHECK(query.dim() == 3 && query.size(0) >= 1, "query must be [T,H,D] with T>=1: got sizes=", query.sizes());
    const int64_t tokens = query.size(0), heads = query.size(1);
    TORCH_CHECK(heads == kHeads, "cce backend requires 64 heads: got sizes=", query.sizes());
    TORCH_CHECK(query.size(2) == kLatent, "cce backend requires D=512: got sizes=", query.sizes());
    TORCH_CHECK(query_rope.dim() == 3 && query_rope.size(0) == tokens && query_rope.size(1) == heads &&
                    query_rope.size(2) == kRope,
                "query_rope must be [T,H,64] matching the query: got sizes=", query_rope.sizes());
    TORCH_CHECK(std::isfinite(scale) && scale > 0, "scale must be a positive finite number: got ", scale);
    check_input(query, device, at::kBFloat16, "query");
    check_input(query_rope, device, at::kBFloat16, "query_rope");
    // Distinct names per pool: the old code reused "kv pool" for both latent
    // pools, so a failure never said which bank it came from. Each pool
    // carries its own row pitch: the banks live in different pools under
    // hybrid SWA, and a token-major pool pitches tokens a whole entry apart.
    int64_t kv_stride_pre = 0, kv_stride_cur = 0, kr_stride_pre = 0, kr_stride_cur = 0;
    if (kv_fp8) {
        // Packed fp8 record: latent, rope and the per-128 scales all live in
        // one 656-byte row, so `kr` is not read and must be empty.
        kv_stride_pre = check_pool_fp8(prefix_kv, device, "prefix_kv");
        kv_stride_cur = check_pool_fp8(current_kv, device, "current_kv");
        TORCH_CHECK(prefix_kr.numel() == 0 && current_kr.numel() == 0,
                    "fp8 KV carries the rope inside the packed record; prefix_kr/current_kr must be empty");
    } else {
        kv_stride_pre = check_pool(prefix_kv, device, kLatent, "prefix_kv");
        kv_stride_cur = check_pool(current_kv, device, kLatent, "current_kv");
        kr_stride_pre = check_pool(prefix_kr, device, kRope, "prefix_kr");
        kr_stride_cur = check_pool(current_kr, device, kRope, "current_kr");
        // The kernel resolves one physical row per candidate and reads both
        // the latent and rope pools at that row, so the pair must describe the
        // same page space.
        TORCH_CHECK(prefix_kr.size(0) == prefix_kv.size(0) && prefix_kr.size(1) == prefix_kv.size(1),
                    "prefix_kv/prefix_kr must share page count and page size: prefix_kv=", prefix_kv.sizes(),
                    " prefix_kr=", prefix_kr.sizes());
        TORCH_CHECK(current_kr.size(0) == current_kv.size(0) && current_kr.size(1) == current_kv.size(1),
                    "current_kv/current_kr must share page count and page size: current_kv=", current_kv.sizes(),
                    " current_kr=", current_kr.sizes());
    }
    const int64_t page_size = prefix_kv.size(1);
    TORCH_CHECK(page_size >= 1 && current_kv.size(1) == page_size,
                "both banks must share one page size: prefix_kv=", prefix_kv.sizes(),
                " current_kv=", current_kv.sizes());
    // Pool page counts: the kernel bounds every resolved page id by its bank's
    // pool size, so a malformed table entry cannot become an out-of-pool GM
    // address (observed as an AI Core MTE fault when the current bank's pool
    // is smaller than the prefix table's page-id space). This clamp is only a
    // memory-safety net; page ids are a caller/framework guarantee and are not
    // masked here.
    const int64_t prefix_pages = prefix_kv.size(0);
    const int64_t current_pages = current_kv.size(0);
    TORCH_CHECK(prefix_pages >= 1 && current_pages >= 1,
                "both KV pools must hold at least one page: prefix_kv=", prefix_kv.sizes(),
                " current_kv=", current_kv.sizes());
    TORCH_CHECK(topk_indices.dim() == 3 && topk_indices.size(0) == tokens && topk_indices.size(1) == 1 &&
                    topk_indices.size(2) == kTopk,
                "topk_indices must be [T,1,2048] with T matching the query token count (", tokens,
                "): got sizes=", topk_indices.sizes());
    check_input(topk_indices, device, at::kInt, "topk_indices");
    TORCH_CHECK(window_indices.dim() == 3 && window_indices.size(0) == tokens && window_indices.size(1) == 1 &&
                    window_indices.size(2) == kWindow,
                "window_indices must be [T,1,128] with T matching the query token count (", tokens,
                "): got sizes=", window_indices.sizes());
    check_input(window_indices, device, at::kInt, "window_indices");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= 1 && block_table.size(1) >= 1,
                "block_table must be [B,max_pages]: got sizes=", block_table.sizes());
    const int64_t batch = block_table.size(0), max_pages = block_table.size(1);
    check_input(block_table, device, at::kInt, "block_table");
    // The two banks have independent page-id spaces: bank 1 (top-k, prefix
    // layer) resolves through block_table into the full-length pool, bank 2
    // (window, current layer) through current_block_table into the current
    // layer's pool (the window sub-pool under hybrid SWA). Sharing one table
    // is only correct when both banks address the same pool, so the caller
    // passes the same tensor in that case. The table width may differ (the
    // SWA table is narrower), hence a separate max_pages.
    TORCH_CHECK(
        current_block_table.dim() == 2 && current_block_table.size(0) == batch && current_block_table.size(1) >= 1,
        "current_block_table must be [B,max_pages_cur] with the same B as block_table (", batch,
        "): got sizes=", current_block_table.sizes());
    const int64_t max_pages_cur = current_block_table.size(1);
    check_input(current_block_table, device, at::kInt, "current_block_table");
    TORCH_CHECK(actual_seq_qlen.dim() == 1 && actual_seq_qlen.numel() == batch,
                "actual_seq_qlen must be [B] with B = block_table.size(0) (", batch,
                "): got sizes=", actual_seq_qlen.sizes());
    check_input(actual_seq_qlen, device, at::kInt, "actual_seq_qlen");
    TORCH_CHECK(actual_seq_lengths_kv.dim() == 1 && actual_seq_lengths_kv.numel() == batch,
                "actual_seq_lengths_kv must be [B] with B = block_table.size(0) (", batch,
                "): got sizes=", actual_seq_lengths_kv.sizes());
    check_input(actual_seq_lengths_kv, device, at::kInt, "actual_seq_lengths_kv");
    // Value-level invariants (cumulative non-decreasing actual_seq_qlen with
    // last entry <= T, per-request kv_len <= max_pages*Bs) and page ids are
    // caller/framework guarantees. The kernel still bounds each resolved id by
    // its bank's pool page count so a malformed entry cannot become an
    // out-of-pool GM address (AI Core MTE fault), but that clamp is only a
    // memory-safety net: it does not mask the candidate.
    const c10::DeviceGuard guard(device);
    int64_t groups = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &groups) == ACL_SUCCESS && groups > 0,
                "could not query Cube core count");
    // The only device work of this adapter is the kernel launch itself: no
    // metadata op runs before it. actual_seq_qlen already holds cumulative
    // query lengths (inclusive row ends), which the kernel reads directly --
    // the former zero/cat/cumsum/int64->int32 chain built the same array on
    // device before every launch.
    auto output = at::empty_like(query);
    // The softmax statistics are optional: a caller that merges nothing
    // downstream passes nullptr for both, and the kernel skips the fold and
    // the two drains. `out` does not depend on them (it is normalized in the
    // reference frame before the fold), so it is bit-identical either way.
    at::Tensor maximum, sum;
    if (with_stats) {
        maximum = at::empty({1, tokens, heads}, query.options().dtype(at::kFloat));
        sum = at::empty({1, tokens, heads}, query.options().dtype(at::kFloat));
    }
    // Split-K: a decode batch launches one job per token, so a handful of
    // requests leave most AI cores idle while each job serialises all 17
    // candidate tiles. Splitting each token's bank-1 tile stream into the
    // largest power-of-two number of ranges the device can host multiplies the
    // job count; every partial is written to its own slot and the dtype-
    // agnostic merge kernel combines them (see the kernel's split-K notes).
    //
    // `enable_split_k` selects this form; with it off (`splits == 1`) the
    // original single-pass path runs unchanged for both KV dtypes. Both forms
    // are compiled into each variant, so the switch only changes the launch.
    int64_t splits = 1;
    if (enable_split_k) {
        const int64_t jobs0 = tokens * (heads / kHeads);
        const int64_t want = groups / jobs0;
        splits = want >= 4 ? 4 : (want >= 2 ? 2 : 1);
    }
    const int64_t split_tiles = kBank1Tiles / splits;
    at::Tensor partial_out, partial_max, partial_sum;
    void *out_ptr = output.data_ptr();
    void *max_ptr = with_stats ? maximum.data_ptr() : nullptr;
    void *sum_ptr = with_stats ? sum.data_ptr() : nullptr;
    if (splits > 1) {
        // f32 partial rows (normalized per split): the merge weights them and
        // rounds once, so no intermediate bf16 rounding can perturb a
        // cancellation-heavy row the way a bf16 partial would.
        partial_out = at::empty({splits, tokens, heads, kLatent}, query.options().dtype(at::kFloat));
        partial_max = at::empty({splits, tokens, heads}, query.options().dtype(at::kFloat));
        partial_sum = at::empty({splits, tokens, heads}, query.options().dtype(at::kFloat));
        out_ptr = partial_out.data_ptr();
        max_ptr = partial_max.data_ptr();
        sum_ptr = partial_sum.data_ptr();
    }
    const auto npuStream = c10_npu::getCurrentNPUStream(device.index());
    const auto stream = npuStream.stream();
    TORCH_CHECK(stream != nullptr, "could not acquire the current NPU stream");
    // The kernel launcher ends with aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL),
    // which only READS the per-thread Runtime error variable and never clears it,
    // so one stale error makes every later launch look broken: observed as
    // "launch failed: 107000" on every rank, while the identical call succeeded
    // from a freshly started thread. aclrtGetLastError reads AND clears, so doing
    // it immediately before the launch leaves the Peek afterwards reporting only
    // this launch's own error. The stale record is a real earlier failure that
    // this pattern would otherwise swallow forever, so report it once.
    const auto stale = aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    if (stale != ACL_SUCCESS) {
        static bool stale_reported = false;
        if (!stale_reported) {
            stale_reported = true;
            const char *detail = aclGetRecentErrMsg();
            std::cout << "[looplm_dual_bank] cleared a stale thread error " << stale
                      << " before launch: " << (detail != nullptr ? detail : "(no description)") << std::endl;
        }
    }
    const auto status = cce_launch_looplm_sfa(
        query.data_ptr(), query_rope.data_ptr(), prefix_kv.data_ptr(), kv_fp8 ? nullptr : prefix_kr.data_ptr(),
        current_kv.data_ptr(), kv_fp8 ? nullptr : current_kr.data_ptr(), topk_indices.data_ptr(),
        window_indices.data_ptr(), block_table.data_ptr(), current_block_table.data_ptr(), actual_seq_qlen.data_ptr(),
        actual_seq_lengths_kv.data_ptr(), out_ptr, max_ptr, sum_ptr, (int)heads, (int)tokens, (int)batch,
        (int)max_pages, (int)max_pages_cur, (int)prefix_pages, (int)current_pages, (int)page_size, (int)kv_stride_pre,
        (int)kr_stride_pre, (int)kv_stride_cur, (int)kr_stride_cur, (float)scale, (int)groups, kv_fp8 ? 1 : 0,
        (int)splits, (int)split_tiles, output.data_ptr(), with_stats ? maximum.data_ptr() : nullptr,
        with_stats ? sum.data_ptr() : nullptr, stream);
    TORCH_CHECK(status == ACL_SUCCESS, "looplm dual bank sparse attention launch failed: ", status);
    return {output, maximum, sum};
}

// The two registered entry points differ only in whether the softmax
// statistics are produced; both go through the same checks and launch.
// `enable_split_k` is threaded through every entry point and applies to both KV
// dtypes (the merge kernel is dtype-agnostic); with `False` (the default) the
// launch is the original single-pass one.
std::tuple<at::Tensor, at::Tensor, at::Tensor> looplm_dual_bank_sparse_attention_npu(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &prefix_kr,
    const at::Tensor &current_kv, const at::Tensor &current_kr, const at::Tensor &topk_indices,
    const at::Tensor &window_indices, const at::Tensor &block_table, const at::Tensor &current_block_table,
    const at::Tensor &actual_seq_qlen, const at::Tensor &actual_seq_lengths_kv, double scale, bool enable_split_k)
{
    return run_looplm_dual_bank_sparse_attention(query, query_rope, prefix_kv, prefix_kr, current_kv, current_kr,
                                                 topk_indices, window_indices, block_table, current_block_table,
                                                 actual_seq_qlen, actual_seq_lengths_kv, scale, /*with_stats=*/true,
                                                 /*kv_fp8=*/false, enable_split_k);
}

at::Tensor looplm_dual_bank_sparse_attention_out_only_npu(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &prefix_kr,
    const at::Tensor &current_kv, const at::Tensor &current_kr, const at::Tensor &topk_indices,
    const at::Tensor &window_indices, const at::Tensor &block_table, const at::Tensor &current_block_table,
    const at::Tensor &actual_seq_qlen, const at::Tensor &actual_seq_lengths_kv, double scale, bool enable_split_k)
{
    return std::get<0>(run_looplm_dual_bank_sparse_attention(
        query, query_rope, prefix_kv, prefix_kr, current_kv, current_kr, topk_indices, window_indices, block_table,
        current_block_table, actual_seq_qlen, actual_seq_lengths_kv, scale, /*with_stats=*/false, /*kv_fp8=*/false,
        enable_split_k));
}

// fp8 entry points: identical argument list; the pools are the packed 656-byte
// records and the rope tensors are empty. The public python layer picks these
// from the pool dtype, so the operator's callable surface does not change.
std::tuple<at::Tensor, at::Tensor, at::Tensor> looplm_dual_bank_sparse_attention_fp8_npu(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &prefix_kr,
    const at::Tensor &current_kv, const at::Tensor &current_kr, const at::Tensor &topk_indices,
    const at::Tensor &window_indices, const at::Tensor &block_table, const at::Tensor &current_block_table,
    const at::Tensor &actual_seq_qlen, const at::Tensor &actual_seq_lengths_kv, double scale, bool enable_split_k)
{
    return run_looplm_dual_bank_sparse_attention(query, query_rope, prefix_kv, prefix_kr, current_kv, current_kr,
                                                 topk_indices, window_indices, block_table, current_block_table,
                                                 actual_seq_qlen, actual_seq_lengths_kv, scale, /*with_stats=*/true,
                                                 /*kv_fp8=*/true, enable_split_k);
}

at::Tensor looplm_dual_bank_sparse_attention_fp8_out_only_npu(
    const at::Tensor &query, const at::Tensor &query_rope, const at::Tensor &prefix_kv, const at::Tensor &prefix_kr,
    const at::Tensor &current_kv, const at::Tensor &current_kr, const at::Tensor &topk_indices,
    const at::Tensor &window_indices, const at::Tensor &block_table, const at::Tensor &current_block_table,
    const at::Tensor &actual_seq_qlen, const at::Tensor &actual_seq_lengths_kv, double scale, bool enable_split_k)
{
    return std::get<0>(run_looplm_dual_bank_sparse_attention(
        query, query_rope, prefix_kv, prefix_kr, current_kv, current_kr, topk_indices, window_indices, block_table,
        current_block_table, actual_seq_qlen, actual_seq_lengths_kv, scale, /*with_stats=*/false, /*kv_fp8=*/true,
        enable_split_k));
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(cce, m)
{
    const std::string args =
        "(Tensor query, Tensor query_rope, Tensor prefix_kv, Tensor prefix_kr, Tensor current_kv, "
        "Tensor current_kr, Tensor topk_indices, Tensor window_indices, Tensor block_table, "
        "Tensor current_block_table, Tensor actual_seq_qlen, Tensor actual_seq_lengths_kv, float scale, "
        "bool enable_split_k";
    const std::string with_stats = "looplm_dual_bank_sparse_attention" + args + ") -> (Tensor, Tensor, Tensor)";
    const std::string out_only = "looplm_dual_bank_sparse_attention.out_only" + args + ") -> Tensor";
    m.def(with_stats.c_str());
    m.def(out_only.c_str());
    // fp8 KV variants: same schema, dispatched by the pool dtype one layer up.
    const std::string fp8_with_stats = "looplm_dual_bank_sparse_attention_fp8" + args + ") -> (Tensor, Tensor, Tensor)";
    const std::string fp8_out_only = "looplm_dual_bank_sparse_attention_fp8.out_only" + args + ") -> Tensor";
    m.def(fp8_with_stats.c_str());
    m.def(fp8_out_only.c_str());
}
TORCH_LIBRARY_IMPL(cce, PrivateUse1, m)
{
    m.impl("looplm_dual_bank_sparse_attention", &looplm_dual_bank_sparse_attention_npu);
    m.impl("looplm_dual_bank_sparse_attention.out_only", &looplm_dual_bank_sparse_attention_out_only_npu);
    m.impl("looplm_dual_bank_sparse_attention_fp8", &looplm_dual_bank_sparse_attention_fp8_npu);
    m.impl("looplm_dual_bank_sparse_attention_fp8.out_only", &looplm_dual_bank_sparse_attention_fp8_out_only_npu);
}

#endif  // SGL_CPP_CCE_LOOPLM_DUAL_BANK_SPARSE_ATTENTION
