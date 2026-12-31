# ReLU-squared bridge to the CANN built-in ops-nn SquaredRelu operator.
sgl_register_operator(
    ID relu2
    EXECUTION_UNIT HOST
    SUPPORTED_ARCHS 2201 3510
    CPP_SOURCES relu2.cpp
    TORCH_ADAPTER torch_adapter.cpp
)
