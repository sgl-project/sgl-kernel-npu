#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
namespace {
using namespace AscendC;
namespace VR = AscendC::Reg;

constexpr uint32_t kShortlist = 1024;
constexpr uint32_t kCandidates = 2048;
constexpr int32_t kSink = 16;
constexpr int32_t kLocal = 1024;
constexpr int32_t kHistory = kCandidates - kSink - kLocal;

__simd_vf__ inline void MaskHistory(__ubuf__ float *scores, __ubuf__ int32_t *tokens, int32_t end)
{
    VR::MaskReg all = VR::CreateMask<int32_t, VR::MaskPattern::ALL>();
    VR::RegTensor<int32_t> lowerBound, upperBound, missing;
    VR::RegTensor<uint32_t> negInfinity;
    VR::Duplicate(lowerBound, kSink, all);
    VR::Duplicate(upperBound, end, all);
    VR::Duplicate(missing, -1, all);
    VR::Duplicate(negInfinity, uint32_t{0xff800000}, all);
    for (uint16_t c = 0; c < kShortlist; c += 64) {
        VR::RegTensor<int32_t> index;
        VR::RegTensor<uint32_t> value;
        VR::MaskReg below, above;
        VR::LoadAlign(index, tokens + c);
        VR::LoadAlign(value, reinterpret_cast<__ubuf__ uint32_t *>(scores + c));
        VR::Compare<int32_t, CMPMODE::LT>(below, index, lowerBound, all);
        VR::Compare<int32_t, CMPMODE::GE>(above, index, upperBound, all);
        VR::Select(value, negInfinity, value, below);
        VR::Select(value, negInfinity, value, above);
        VR::Select(index, missing, index, below);
        VR::Select(index, missing, index, above);
        VR::StoreAlign(reinterpret_cast<__ubuf__ uint32_t *>(scores + c), value, all);
        VR::StoreAlign(tokens + c, index, all);
    }
}

__simd_vf__ inline void BuildShortRow(__ubuf__ int32_t *output, int32_t visible)
{
    VR::MaskReg all = VR::CreateMask<int32_t, VR::MaskPattern::ALL>();
    VR::RegTensor<int32_t> end, missing;
    VR::Duplicate(end, visible, all);
    VR::Duplicate(missing, -1, all);
    for (uint16_t c = 0; c < kCandidates; c += 64) {
        VR::RegTensor<int32_t> column;
        VR::MaskReg valid;
        VR::Arange(column, static_cast<int32_t>(c));
        VR::Compare<int32_t, CMPMODE::LT>(valid, column, end, all);
        VR::Select(column, column, missing, valid);
        VR::StoreAlign(output + c, column, all);
    }
}

template <int Count, int Width, int Repeats>
__aicore__ inline void Merge(const LocalTensor<float> &dst, const LocalTensor<float> &src)
{
    MrgSort4Info info;
    info.elementLengths[0] = Width;
    info.elementLengths[1] = Width;
    info.elementLengths[2] = Width;
    info.elementLengths[3] = Width;
    info.ifExhaustedSuspension = false;
    info.validBit = Count == 4 ? 0b1111 : 0b0011;
    info.repeatTimes = Repeats;

    MrgSortSrcList<float> queues;
    queues.src1 = src[0];
    queues.src2 = src[2 * Width];
    queues.src3 = src[Count == 4 ? 4 * Width : 0];
    queues.src4 = src[Count == 4 ? 6 * Width : 0];
    MrgSort(dst, queues, info);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Execute(GM_ADDR indices, GM_ADDR scores, GM_ADDR visible, GM_ADDR output, uint32_t rows)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuffer, scratchBuffer, outputBuffer;
    pipe.InitBuffer(inputBuffer, 2 * kShortlist * sizeof(float));
    pipe.InitBuffer(scratchBuffer, 2 * kShortlist * sizeof(float));
    pipe.InitBuffer(outputBuffer, kCandidates * sizeof(int32_t));

    auto input = inputBuffer.Get<float>();
    auto index = input[kShortlist].ReinterpretCast<uint32_t>();
    auto scratch = scratchBuffer.Get<float>();
    auto result = outputBuffer.Get<int32_t>();
    GlobalTensor<uint32_t> sourceIndex;
    GlobalTensor<float> sourceScore;
    GlobalTensor<int32_t> sequenceEnd, outputIndex;
    sourceIndex.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(indices));
    sourceScore.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scores));
    sequenceEnd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(visible));
    outputIndex.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(output));

    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        int32_t end = sequenceEnd.GetValue(row);
        if (end <= kSink + kLocal) {
            BuildShortRow(reinterpret_cast<__ubuf__ int32_t *>(result.GetPhyAddr()), end);
        } else {
            // A core may process several rows. Finish the previous row's
            // vector reads before reusing the input buffer for DMA.
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(input, sourceScore[row * kShortlist], kShortlist);
            DataCopy(index, sourceIndex[row * kShortlist], kShortlist);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            MaskHistory(reinterpret_cast<__ubuf__ float *>(input.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ int32_t *>(index.GetPhyAddr()), end - kLocal);
            PipeBarrier<PIPE_V>();
            Sort32(scratch, input, index, kShortlist / 32);
            PipeBarrier<PIPE_V>();
            Merge<4, 32, 8>(input, scratch);
            Merge<4, 128, 2>(scratch, input);
            Merge<2, 512, 1>(input, scratch);
            Extract(scratch, scratch[kShortlist].ReinterpretCast<uint32_t>(), input, kShortlist / 32);
            PipeBarrier<PIPE_V>();

            CreateVecIndex(result, 0, kSink);
            CreateVecIndex(result[kSink], end - kLocal, kLocal);
            PipeBarrier<PIPE_V>();
            Adds(result[kSink + kLocal], scratch[kShortlist].ReinterpretCast<int32_t>(), 0, kHistory);
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outputIndex[row * kCandidates], result, kCandidates);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
}  // namespace
#endif

extern "C" __global__ __aicore__ void sgl_longcat_restore_windows(GM_ADDR indices, GM_ADDR scores, GM_ADDR visible,
                                                                  GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    GET_TILING_DATA(data, tiling);
    if (TILING_KEY_IS(1)) {
        Execute(indices, scores, visible, output, data.rows);
    }
#endif
}
