// Host stub of the AscendC Matmul template API subset used by mega_moe_a3.
#pragma once
#include "../kernel_operator.h"
namespace AscendC {
template <TPosition pos, CubeFormat format, typename T, bool isTrans = false>
class MatmulType {};
struct MatmulConfig {
  int32_t singleCoreM = 0;
  int32_t singleCoreN = 0;
  int32_t singleCoreK = 0;
  int32_t basicM = 0;
  int32_t basicN = 0;
  int32_t basicK = 0;
};
struct MatmulApiStaticTiling {
  int32_t stepM = 0;
  int32_t stepN = 0;
  int32_t stepKa = 0;
  int32_t stepKb = 0;
  int32_t depthA1 = 0;
  int32_t depthB1 = 0;
  int32_t isBias = 0;
};
constexpr inline MatmulConfig GetMDLConfig(bool a, bool b, int c, bool d,
                                           bool e, bool f, bool g) {
  return MatmulConfig{};
}
template <typename AT, typename BT, typename CT, typename BiasT>
constexpr inline MatmulApiStaticTiling
GetMatmulApiTiling(const MatmulConfig &cfg) {
  return MatmulApiStaticTiling{};
}
namespace matmul {
template <typename AT, typename BT, typename CT, typename BiasT,
          MatmulApiStaticTiling t>
class MatmulImpl {
public:
  void SetSubBlockIdx(int32_t) {}
  void Init(tiling::TCubeTiling *tiling, TPipe *pipe) {}
  void SetOrgShape(int32_t m, int32_t n, int32_t k) {}
  void SetSingleShape(int32_t m, int32_t n, int32_t k) {}
  template <typename T> void SetTensorA(const GlobalTensor<T> &a, bool trans) {}
  template <typename T> void SetTensorB(const GlobalTensor<T> &b, bool trans) {}
  template <bool sync>
  void IterateAll(const GlobalTensor<int32_t> &c, uint8_t enAtomic) {}
};
} // namespace matmul
} // namespace AscendC
