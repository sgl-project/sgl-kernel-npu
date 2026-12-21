# Only consume labeled records. Python startup and imports may also write to stdout.
function(sgl_probe_torch python script)
    execute_process(
        COMMAND "${python}" -c "${script}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error)

    if(NOT result STREQUAL "0")
        set(reason "Torch build environment probe failed (${result})")
    else()
        set(missing_fields)
        foreach(field IN LISTS ARGN)
            string(REGEX MATCH "(^|\n)__SGL_ENV_FIELD__:${field}=([^\r\n]+)" record "${output}")
            if(record)
                set(${field} "${CMAKE_MATCH_2}" PARENT_SCOPE)
            else()
                list(APPEND missing_fields "${field}")
            endif()
        endforeach()
        if(NOT missing_fields)
            return()
        endif()
        list(JOIN missing_fields ", " missing_fields)
        set(reason "Torch build environment probe did not report ${missing_fields}")
    endif()

    message(FATAL_ERROR "${reason}\nPython stderr:\n${error}\nPython stdout:\n${output}")
endfunction()
