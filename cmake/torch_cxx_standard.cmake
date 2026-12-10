# PyTorch 2.14 raised the minimum C++ standard for its headers.
function(sgl_target_torch_standard target torch_version)
    if(torch_version VERSION_GREATER_EQUAL "2.14")
        target_compile_features(${target} PRIVATE cxx_std_20)
    else()
        target_compile_features(${target} PRIVATE cxx_std_17)
    endif()
endfunction()
