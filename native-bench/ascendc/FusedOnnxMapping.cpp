// Import mapping experiment against the matching official DDK headers.
// Registers names only. It does not provide an Ascend C kernel or guarantee
// platform support, FP32 accumulation, or successful device execution.
#include "register/register.h"
#include "graph/operator_reg.h"

namespace ge {
REG_OP(RmsNorm)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(gamma, TensorType({DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16}))
    .ATTR(epsilon, Float, 0.000001f)
    .OP_END_FACTORY_REG(RmsNorm)

REG_OP(Rope)
    .INPUT(x1, TensorType({DT_FLOAT16}))
    .INPUT(x2_sin, TensorType({DT_FLOAT16}))
    .INPUT(x3_cos, TensorType({DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(Rope)
}

namespace domi {
REGISTER_CUSTOM_OP("RmsNorm")
    .FrameworkType(ONNX)
    .OriginOpType({"RmsNorm", "ai.onnx::11::RmsNorm"})
    .ParseParamsByOperatorFn(AutoMappingByOpFn);

REGISTER_CUSTOM_OP("Rope")
    .FrameworkType(ONNX)
    .OriginOpType({"Rope", "ai.onnx::11::Rope"})
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}
