sgl_register_operator(
    ID longcat_restore_windows
    EXECUTION_UNIT AICORE
    CANN_OP_TYPE SglLongcatRestoreWindows
    TORCH_ADAPTER torch_adapter.cpp
    SUPPORTED_ARCHS 3510
    OPDEF_SOURCES op_host/longcat_restore_windows.cpp
    INFER_SOURCES op_host/longcat_restore_windows.cpp
    TILING_SOURCES op_host/longcat_restore_windows.cpp
    KERNEL_SOURCES op_kernel/longcat_restore_windows.cpp
)
