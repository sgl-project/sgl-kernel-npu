// Host stub of the AscendC API subset used by the mega_moe_a3 kernel. It only
// exists so that the kernel sources can be syntax-checked without a CANN SDK
// (clang++ -fsyntax-only); signatures mirror the documented AscendC interfaces.
#pragma once
#include "kernel_tiling/kernel_tiling.h"
#include <cstdint>

#define __aicore__
#define __gm__
#define __global__
#define __ubuf__
#define ASCEND_IS_AIC (g_coreType == AIC)
#define ASCEND_IS_AIV (g_coreType == AIV)
#define TEMPLATE_ZEROS __aicore__ inline
#define EVENT_ID0 0

// A macro, not a typedef: `const GM_ADDR` must mean pointer-to-const like CANN.
#define GM_ADDR __gm__ uint8_t *
inline int g_coreType = 0; // stub for ASCEND_IS_AIC / ASCEND_IS_AIV
using event_t = int32_t;
struct half {
  half(float value = 0.0f) {}
};
struct bfloat16_t {
  bfloat16_t(float value = 0.0f) {}
};

namespace AscendC {

enum class TPosition { GM, VECIN, VECOUT, VECCALC, A1, B1, CO1, L0A, L0B, L0C };
enum class CubeFormat { ND, NZ, ZN, ZZ, VECTOR };
enum class CacheMode { CACHE_MODE_DISABLE, CACHE_MODE_NORMAL };
enum class CacheLine { SINGLE_CACHE_LINE, WHOLE_CACHE };
enum class DcciDst { CACHELINE_OUT, CACHELINE_IN };
enum class RoundMode { CAST_NONE, CAST_RINT, CAST_ROUND, CAST_TRUNC, CAST_ODD };
enum class HardEvent {
  MTE2_MTE1,
  MTE1_M,
  M_MTE1,
  MTE1_MTE2,
  MTE2_V,
  V_MTE2,
  V_MTE3,
  MTE3_V,
  MTE3_MTE2,
  MTE2_MTE3,
  V_S,
  S_V,
  MTE2_S,
  S_MTE2,
  MTE3_S,
  S_MTE3,
  FIX_M,
  M_FIX,
  FIX_T,
  T_FIX,
  V_A,
  A_V
};
enum pipe_t {
  PIPE_S,
  PIPE_V,
  PIPE_MTE1,
  PIPE_MTE2,
  PIPE_MTE3,
  PIPE_FIX,
  PIPE_A,
  PIPE_ALL
};
enum CoreType { AIC, AIV };

struct DataCopyExtParams {
  uint16_t blockCount;
  uint32_t blockLen;
  uint32_t srcStride;
  uint32_t dstStride;
  uint32_t rsv;
};
template <typename T> struct DataCopyPadExtParams {
  bool isPad;
  uint8_t leftPadding;
  uint8_t rightPadding;
  T paddingValue;
};

template <typename T> class LocalTensor {
public:
  LocalTensor() = default;
  template <typename U> LocalTensor<U> ReinterpretCast() const {
    return LocalTensor<U>();
  }
  LocalTensor<T> operator[](uint32_t offset) const { return *this; }
  T GetValue(uint32_t index) const { return T{}; }
  void SetValue(uint32_t index, T value) const {}
};

template <typename T> class GlobalTensor {
public:
  // Both overloads take exactly the element type, as the CANN header does: a
  // buffer of another pointee type needs an explicit cast.
  void SetGlobalBuffer(__gm__ T *buffer) {}
  void SetGlobalBuffer(__gm__ T *buffer, uint64_t len) {}
  void SetL2CacheHint(CacheMode) {}
  template <typename U> GlobalTensor<U> ReinterpretCast() const {
    return GlobalTensor<U>();
  }
  GlobalTensor<T> operator[](uint64_t offset) const { return *this; }
  T GetValue(uint64_t index) const { return T{}; }
};

template <TPosition pos> class TBuf {
public:
  template <typename T> LocalTensor<T> Get() { return LocalTensor<T>(); }
};

class TPipe {
public:
  template <TPosition pos> void InitBuffer(TBuf<pos> &buf, uint32_t size) {}
};

inline TPipe *GetTPipePtr() { return nullptr; }
inline uint32_t GetBlockIdx() { return 0; }
inline uint32_t GetBlockNum() { return 0; }
inline uint32_t GetSubBlockIdx() { return 0; }
inline uint32_t GetTaskRation() { return 0; }
inline uint64_t GetSystemCycle() { return 0; }
inline void SetDeqScale(half scale) {}

template <HardEvent event> inline void SetFlag(event_t eventId) {}
template <HardEvent event> inline void WaitFlag(event_t eventId) {}
template <pipe_t pipe> inline void PipeBarrier() {}

template <typename T, CacheLine cacheLine = CacheLine::SINGLE_CACHE_LINE,
          DcciDst dcciDst = DcciDst::CACHELINE_OUT>
inline void DataCacheCleanAndInvalid(const GlobalTensor<T> &src) {}

struct LocalTensorUint8Helper {};
template <typename T>
inline void DataCopyPad(const LocalTensor<T> &dst, const GlobalTensor<T> &src,
                        const DataCopyExtParams &params,
                        const DataCopyPadExtParams<T> &ext) {}
// UB -> GM has no padding parameters: padding only applies while reading GM.
template <typename T>
inline void DataCopyPad(const GlobalTensor<T> &dst, const LocalTensor<T> &src,
                        const DataCopyExtParams &params) {}

template <typename T>
inline void Duplicate(const LocalTensor<T> &dst, T value, int32_t count) {}
template <typename T>
inline void Add(const LocalTensor<T> &dst, const LocalTensor<T> &src0,
                const LocalTensor<T> &src1, int32_t count) {}
template <typename T, typename S>
inline void Adds(const LocalTensor<T> &dst, const LocalTensor<T> &src0, S value,
                 int32_t count) {}
template <typename T, typename U>
inline void Cast(const LocalTensor<T> &dst, const LocalTensor<U> &src,
                 RoundMode mode, int32_t count) {}
template <typename T>
inline void Abs(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                int32_t count) {}
template <typename T>
inline void ReduceMax(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                      const LocalTensor<T> &tmp, int32_t count) {}
template <typename T>
inline void Muls(const LocalTensor<T> &dst, const LocalTensor<T> &src, T value,
                 int32_t count) {}
template <typename T>
inline void Maxs(const LocalTensor<T> &dst, const LocalTensor<T> &src, T value,
                 int32_t count) {}
template <typename T>
inline void Mins(const LocalTensor<T> &dst, const LocalTensor<T> &src, T value,
                 int32_t count) {}
template <typename T>
inline void Mul(const LocalTensor<T> &dst, const LocalTensor<T> &src0,
                const LocalTensor<T> &src1, int32_t count) {}
template <typename T>
inline void Div(const LocalTensor<T> &dst, const LocalTensor<T> &src0,
                const LocalTensor<T> &src1, int32_t count) {}
template <typename T>
inline void Exp(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                int32_t count) {}
template <bool isAIVOnly> inline void SyncAll() {}
template <uint8_t modeId, pipe_t pipe>
inline void CrossCoreSetFlag(uint16_t flagId) {}
template <uint8_t modeId> inline void CrossCoreWaitFlag(uint16_t flagId) {}
inline void InitSocState() {}
namespace AscendCUtils {
inline void SetOverflow(int32_t) {}
} // namespace AscendCUtils
} // namespace AscendC
