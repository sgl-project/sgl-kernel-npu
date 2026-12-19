#!/bin/bash
set -e

readonly PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly OUTPUT_DIR="${PROJECT_ROOT}/output"
readonly BUILD_DIR="${PROJECT_ROOT}/build"
readonly DEFAULT_ASCEND_ROOT="/usr/local/Ascend/ascend-toolkit"

export VERSION="${VERSION:-1.0.0}"

BUILD_TARGET="all"
REQUESTED_SOC_VERSION=""
SOC_VERSION=""
CMAKE_SOC_VERSION="Ascend910_9382"
SGL_KERNEL_NPU_BUILD_TARGET="Ascend910"
DEEPEP_VARIANT="deepep"
DEEPEP_IS_A5_BUILD="OFF"
DEEPEP_OP_SOC_VERSION=""

BUILD_ATTENTIONS_MODULE="OFF"
BUILD_DEEPEP_MODULE="OFF"
BUILD_KERNELS_MODULE="OFF"
BUILD_MEMORY_SAVER_MODULE="OFF"
BUILD_CATLASS_MODULE="${BUILD_CATLASS_MODULE:-OFF}"

DEBUG_MODE="OFF"
ASC_CMAKE_DIR=""
ASCEND_INCLUDE_DIR=""

function die()
{
    echo "Error: $*" 1>&2
    exit 1
}

function print_help()
{
    cat <<'EOF'
Usage:
    ./build.sh [SOC_VERSION]                    Build all modules, including the deprecated kernel wheel.
    ./build.sh -a deepep [SOC_VERSION]          Build deep_ep; auto-detect A2, A3, A5, or A6.
    ./build.sh -a deepep2 [SOC_VERSION]         Build deep_ep for A2 (compatible alias).
    ./build.sh -a kernels [SOC_VERSION]         Build the deprecated sgl-kernel-npu wheel.
    ./build.sh -a deepgemm                      Build the optional arch35 DeepGEMM wheel.
    ./build.sh -a memory-saver                  Build torch_memory_saver.
    ./build.sh -a attentions                    Build the plugin for torch.ops.attentions.* callers.

Omitting SOC_VERSION auto-detects it with npu-smi; hosts without a device fall
back to Ascend910_9382, the value every target used to default to.

Deprecated kernel packaging:
    With no arguments, bash build.sh selects all. On arch 2201 this includes
    the old sgl-kernel-npu wheel. Arch 3510 does not support all.
    Installing that wheel replaces the current sgl-kernel-npu installation.
    The old build includes catlass_matmul_basic when BUILD_CATLASS_MODULE=ON.
    For new operators and the release wheel, use the repository-root setup.py
    with the architecture of the target NPU, for example:
        python3 setup.py --arch-version 2201
    The default arch 2201 wheel includes the five operators from attentions.
    See docs/build.md or docs/build_zh.md for build options and the public APIs.

TARGET:
    all            (default) Build all modules, including the deprecated kernel wheel.
    deepep         Build deep_ep and auto-select ops (A3/A5/A6) or ops2 (A2).
    deepep2        Build deep_ep with ops2 for A2 (compatible alias).
    kernels        Build the legacy sgl-kernel-npu wheel (deprecated).
    deepgemm       Build DeepGEMM for Ascend 950 only.
    memory-saver   Build torch_memory_saver only.
    attentions     Build the separate wheel for the original torch.ops.attentions.* API.

SOC_VERSION:
    Ascend910B1         A2 chip. Valid for deepep/deepep2/kernels.
    Ascend910_9382      A3 chip. Valid for all/deepep/kernels.
    Ascend950           Ascend 950 family alias. Valid for deepep/kernels.
    Ascend950PR_9599    Concrete Ascend 950 compiler target. Valid for kernels.
    Ascend960           Ascend 960 family alias. Valid for deepep.
    (omitted)           all/deepep/kernels: auto-detect via npu-smi,
                        fallback to Ascend910_9382.
                        deepep2: defaults to Ascend910B1.

SOC_VERSION aliases:
    910B | Ascend910B1                       A2, native Gemma provider
    910  | 910C | Ascend910_9382             A3, native Gemma provider
    950  | Ascend950 | Ascend950{PR,DT}_*    Ascend 950, ACLNN Gemma provider

For the deprecated kernels target, generic and detected Ascend 950 names compile with Ascend950PR_9599, the
target of the 950 release package. Pass a concrete Ascend950PR_* or
Ascend950DT_* target to override it; every Ascend 950 form selects the Ascend950 wheel
provider. The full build does not support Ascend 950: build deepep and kernels
separately.

Options:
    -d             Enable debug logging.
    -h             Show this help.

Examples:
    ./build.sh                                  # all modules, including the deprecated kernel wheel
    ./build.sh -a deepep                        # auto-detect chip
    ./build.sh -a deepep Ascend950              # explicit A5 DeepEP
    ./build.sh -a deepep Ascend960
    ./build.sh -a deepep2                       # A2 DeepEP
    ./build.sh -a kernels                       # deprecated kernel wheel
    ./build.sh -a kernels Ascend950PR_9599      # deprecated kernel wheel for arch 3510
    ./build.sh -a memory-saver                  # torch_memory_saver
EOF
}

function parse_arguments()
{
    local opt
    OPTIND=1

    while getopts ":a:hd" opt; do
        case "$opt" in
            a )
                BUILD_TARGET="$OPTARG"
                ;;
            d )
                DEBUG_MODE="ON"
                ;;
            h )
                print_help
                exit 0
                ;;
            \? )
                die "Unknown flag: -$OPTARG. Run './build.sh -h' for more information."
                ;;
            : )
                die "-$OPTARG requires a value. Run './build.sh -h' for more information."
                ;;
        esac
    done

    shift $((OPTIND - 1))
    if [[ "$#" -gt 1 ]]; then
        die "Expected at most one SOC_VERSION argument."
    fi
    REQUESTED_SOC_VERSION="${1:-}"
}

function configure_build_target()
{
    case "$BUILD_TARGET" in
        all )
            BUILD_ATTENTIONS_MODULE="ON"
            BUILD_DEEPEP_MODULE="ON"
            BUILD_KERNELS_MODULE="ON"
            BUILD_MEMORY_SAVER_MODULE="ON"
            DEEPEP_VARIANT="deepep"
            ;;
        deepep )
            BUILD_DEEPEP_MODULE="ON"
            DEEPEP_VARIANT="deepep"
            ;;
        deepep2 )
            BUILD_DEEPEP_MODULE="ON"
            DEEPEP_VARIANT="deepep2"
            ;;
        kernels )
            BUILD_KERNELS_MODULE="ON"
            ;;
        deepgemm )
            # Standalone JIT provider. The default build has no DeepJIT dependency.
            ;;
        memory-saver )
            BUILD_MEMORY_SAVER_MODULE="ON"
            ;;
        attentions )
            BUILD_ATTENTIONS_MODULE="ON"
            ;;
        * )
            die "Invalid target '$BUILD_TARGET'. Allowed values: all|deepep|deepep2|deepgemm|kernels|memory-saver|attentions"
            ;;
    esac
}

function get_ascend960_soc_version()
{
    local chip_name npu_name
    chip_name="$(printf '%s\n' "$1" | sed -nE 's/^[[:space:]]*Chip Name[[:space:]]*:[[:space:]]*([[:alnum:]_]+).*/\1/Ip')"
    [[ "${chip_name,,}" == ascend960* ]] || return 1

    if [[ "$chip_name" != *_* ]]; then
        npu_name="$(printf '%s\n' "$1" | sed -nE 's/^[[:space:]]*NPU Name[[:space:]]*:[[:space:]]*([[:alnum:]_]+).*/\1/Ip')"
        if [[ "${npu_name,,}" == ascend960* ]]; then
            chip_name="$npu_name"
        elif [[ "$npu_name" =~ ^[0-9][[:alnum:]]*$ ]]; then
            chip_name="${chip_name}_${npu_name}"
        fi
    fi
    printf '%s\n' "$chip_name"
}

# $1: pass "strict" to abort when npu-smi reports a chip this script does not
# recognize. deepep picks its ops variant from the SoC, so guessing wrong there
# is worse than stopping; every other target falls back to the A3 target that
# used to be their unconditional default.
function detect_soc_version()
{
    local strict="${1:-}"
    local board_info=""

    # Build containers may not expose an NPU. Preserve the existing A3 default
    # in that case; callers can still provide Ascend950 explicitly.
    if ! command -v npu-smi >/dev/null 2>&1; then
        SOC_VERSION="Ascend910_9382"
        echo "Cannot find npu-smi; defaulting SOC_VERSION to $SOC_VERSION"
        return
    fi

    # A5 supports the device-level query and reports Chip Name as Ascend950*.
    board_info="$(npu-smi info -t board -i 0 2>/dev/null || true)"
    if [[ "$BUILD_TARGET" == "deepep" ]] && DEEPEP_OP_SOC_VERSION="$(get_ascend960_soc_version "$board_info")"; then
        SOC_VERSION="Ascend960"
        echo "Detected A6: SOC_VERSION=$SOC_VERSION"
        return
    fi
    if printf '%s\n' "$board_info" |
        grep -Eiq '^[[:space:]]*Chip Name[[:space:]]*:[[:space:]]*Ascend950'; then
        SOC_VERSION="Ascend950"
        echo "Detected A5: SOC_VERSION=$SOC_VERSION"
        return
    fi

    # A2 and A3 require a chip ID. Check A2 first because it reports 910B*,
    # while A3 reports Ascend910.
    board_info="$(npu-smi info -t board -i 0 -c 0 2>/dev/null || true)"
    if printf '%s\n' "$board_info" |
        grep -Eiq '^[[:space:]]*Chip Name[[:space:]]*:[[:space:]]*910B'; then
        SOC_VERSION="Ascend910B1"
        echo "Detected A2: SOC_VERSION=$SOC_VERSION"
        return
    fi

    if printf '%s\n' "$board_info" |
        grep -Eiq '^[[:space:]]*Chip Name[[:space:]]*:[[:space:]]*Ascend910'; then
        SOC_VERSION="Ascend910_9382"
        echo "Detected A3: SOC_VERSION=$SOC_VERSION"
        return
    fi

    if [[ "$strict" == "strict" ]]; then
        die "Cannot determine the device type (A2/A3/A5/A6) from npu-smi output."
    fi

    SOC_VERSION="Ascend910_9382"
    echo "Cannot recognize the NPU from npu-smi output; falling back to SOC_VERSION=$SOC_VERSION"
}

# Fold friendly product names onto canonical SoC names. Kernel-only builds keep
# an explicit concrete Ascend 950 compiler target; all/deepep still consume the generic
# Ascend950 family name.
function normalize_soc_version()
{
    if [[ "$BUILD_TARGET" == "deepep" ]]; then
        case "${SOC_VERSION,,}" in
            960 | ascend960 )
                if [[ -n "$REQUESTED_SOC_VERSION" ]]; then
                    local board_info
                    board_info="$(npu-smi info -t board -i 0 2>/dev/null || true)"
                    DEEPEP_OP_SOC_VERSION="$(get_ascend960_soc_version "$board_info")" || true
                fi
                SOC_VERSION="Ascend960"
                ;;
            ascend960* )
                [[ "$SOC_VERSION" =~ ^[[:alnum:]_]+$ ]] || die "Invalid Ascend960 target '$SOC_VERSION'."
                DEEPEP_OP_SOC_VERSION="$SOC_VERSION"
                SOC_VERSION="Ascend960"
                ;;
        esac
    fi

    case "$SOC_VERSION" in
        910 | Ascend910 | 910C )
            SOC_VERSION="Ascend910_9382"
            ;;
        910B )
            SOC_VERSION="Ascend910B1"
            ;;
        950 | [Aa]scend950 )
            SOC_VERSION="Ascend950"
            ;;
        [Aa]scend950[Pp][Rr]_* )
            if [[ "$BUILD_TARGET" == "kernels" ]]; then
                SOC_VERSION="Ascend950PR_${SOC_VERSION#*_}"
            else
                SOC_VERSION="Ascend950"
            fi
            ;;
        [Aa]scend950[Dd][Tt]_* )
            if [[ "$BUILD_TARGET" == "kernels" ]]; then
                SOC_VERSION="Ascend950DT_${SOC_VERSION#*_}"
            else
                SOC_VERSION="Ascend950"
            fi
            ;;
        * )
            # Anything else is a concrete AscendC compiler target (Ascend910B2,
            # Ascend910_9391, ...). Pass it through to CMake untouched, as the
            # 'kernels' target always has; per-target validation below decides
            # whether it is actually usable.
            ;;
    esac
}

function configure_soc_version()
{
    case "$BUILD_TARGET" in
        all | deepep | kernels )
            # No SOC_VERSION given: ask the local NPU. detect_soc_version falls
            # back to the A3 target when npu-smi is absent, so build containers
            # without a device keep producing the same artifacts as before.
            if [[ -n "$REQUESTED_SOC_VERSION" ]]; then
                SOC_VERSION="$REQUESTED_SOC_VERSION"
            elif [[ "$BUILD_TARGET" == "deepep" ]]; then
                detect_soc_version strict
            else
                detect_soc_version
            fi
            ;;
        deepep2 )
            # A2-only by definition, so there is nothing to detect.
            SOC_VERSION="${REQUESTED_SOC_VERSION:-Ascend910B1}"
            ;;
        deepgemm | memory-saver )
            if [[ -n "$REQUESTED_SOC_VERSION" ]]; then
                die "Target '$BUILD_TARGET' does not accept SOC_VERSION."
            fi
            SOC_VERSION=""
            ;;
    esac

    if [[ -n "$SOC_VERSION" ]]; then
        normalize_soc_version
    fi

    case "$BUILD_TARGET" in
        all | deepep )
            case "$SOC_VERSION" in
                Ascend910B1 )
                    DEEPEP_VARIANT="deepep2"
                    ;;
                Ascend910_9382 | Ascend950 )
                    DEEPEP_VARIANT="deepep"
                    ;;
                Ascend960 )
                    [[ "$BUILD_TARGET" == "deepep" ]] || die "Ascend960 targets require -a deepep."
                    DEEPEP_VARIANT="deepep"
                    ;;
                * )
                    die "Unsupported DeepEP SoC '$SOC_VERSION'. Use -h to list available targets."
                    ;;
            esac
            ;;
        deepep2 )
            if [[ "$SOC_VERSION" != "Ascend910B1" ]]; then
                die "Target 'deepep2' supports only Ascend910B1 (A2)."
            fi
            ;;
    esac

    case "$BUILD_TARGET" in
        deepep | deepep2 )
            CMAKE_SOC_VERSION="Ascend910_9382"
            ;;
        all )
            if [[ "$SOC_VERSION" == "Ascend950" ]]; then
                # One CMake configure serves both modules, but deep_ep builds
                # with the A3 SoC (see build_cmake_modules) while Ascend 950 kernels
                # need a concrete Ascend 950 SoC, so no single configure fits Ascend 950.
                die "The full build does not support Ascend 950." \
                    "Run './build.sh -a deepep 950' and './build.sh -a kernels 950' separately."
            fi
            CMAKE_SOC_VERSION="$SOC_VERSION"
            ;;
        kernels )
            CMAKE_SOC_VERSION="$SOC_VERSION"
            if [[ "$SOC_VERSION" == "Ascend950" ]]; then
                # AscendC needs a concrete SoC, and csrc/CMakeLists.txt derives
                # arch35 and the Ascend 950-only ops from it. Match the 950 release
                # package (build_and_release.yml); explicit Ascend950PR_* and
                # Ascend950DT_* values pass through unchanged.
                CMAKE_SOC_VERSION="Ascend950PR_9599"
            fi
            ;;
    esac

    case "$SOC_VERSION" in
        Ascend950 | Ascend950PR_* | Ascend950DT_* )
            SGL_KERNEL_NPU_BUILD_TARGET="Ascend950"
            ;;
        * )
            SGL_KERNEL_NPU_BUILD_TARGET="Ascend910"
            ;;
    esac
    export SGL_KERNEL_NPU_BUILD_TARGET

    unset ASCEND_COMPUTE_UNIT
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" ]]; then
        case "$SOC_VERSION" in
            Ascend950 )
                DEEPEP_IS_A5_BUILD="ON"
                export ASCEND_COMPUTE_UNIT="ascend950"
                ;;
            Ascend960 )
                export ASCEND_COMPUTE_UNIT="ascend960"
                ;;
        esac
    fi

    echo "Build target: $BUILD_TARGET"
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" ]]; then
        echo "DeepEP variant: $DEEPEP_VARIANT"
        echo "DeepEP SOC_VERSION: $SOC_VERSION"
        echo "DeepEP ASCEND_COMPUTE_UNIT: ${ASCEND_COMPUTE_UNIT:-<unset>}"
    fi
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" || "$BUILD_KERNELS_MODULE" == "ON" ]]; then
        echo "CMake SOC_VERSION: $CMAKE_SOC_VERSION"
    fi
    if [[ "$BUILD_KERNELS_MODULE" == "ON" ]]; then
        echo "Wheel SOC_VERSION: $SGL_KERNEL_NPU_BUILD_TARGET"
    fi
}

function resolve_ascend_home()
{
    local configured_path="${ASCEND_HOME_PATH:-}"
    local candidate=""
    local path=""

    if [[ -f "$configured_path" && "$(basename "$configured_path")" == "set_env.sh" ]]; then
        configured_path="$(dirname "$configured_path")"
    fi

    if [[ -n "$configured_path" && "$(basename "$configured_path")" == "latest" ]]; then
        candidate="$(readlink -f "$configured_path" 2>/dev/null || true)"
        if [[ -n "$candidate" ]]; then
            configured_path="$candidate"
        fi
    fi

    if [[ -n "$configured_path" && -d "$configured_path" && -f "$configured_path/set_env.sh" ]]; then
        candidate="$configured_path"
    else
        if [[ -n "$configured_path" ]]; then
            echo "Warning: Ignoring invalid ASCEND_HOME_PATH: $configured_path"
        fi

        candidate=""
        while IFS= read -r path; do
            if [[ -f "$path/set_env.sh" ]]; then
                candidate="$path"
            fi
        done < <(find "$DEFAULT_ASCEND_ROOT" \
            -mindepth 1 \
            -maxdepth 1 \
            -type d \
            ! -name latest \
            -print 2>/dev/null | sort -V)

        if [[ -z "$candidate" && -d "$DEFAULT_ASCEND_ROOT/latest" ]]; then
            path="$(readlink -f "$DEFAULT_ASCEND_ROOT/latest" 2>/dev/null || true)"
            if [[ -n "$path" && -f "$path/set_env.sh" ]]; then
                candidate="$path"
            fi
        fi

        if [[ -z "$candidate" && -f "$DEFAULT_ASCEND_ROOT/set_env.sh" ]]; then
            candidate="$DEFAULT_ASCEND_ROOT"
        fi
    fi

    if [[ -z "$candidate" ]]; then
        die "Cannot find an Ascend toolkit directory containing set_env.sh"
    fi

    export ASCEND_HOME_PATH="$candidate"
}

function setup_ascend_environment()
{
    local resolved_ascend_home=""
    local asc_config_cmake=""

    resolve_ascend_home
    resolved_ascend_home="$ASCEND_HOME_PATH"

    # CANN's environment script may rewrite ASCEND_HOME_PATH to "latest".
    # Keep the resolved installation directory as the source of truth.
    source "$resolved_ascend_home/set_env.sh"
    export ASCEND_HOME_PATH="$resolved_ascend_home"
    export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-$resolved_ascend_home}"

    asc_config_cmake="$(find "$ASCEND_HOME_PATH" \
        -name "ASCConfig.cmake" \
        -type f \
        -print \
        -quit 2>/dev/null)"
    if [[ -n "$asc_config_cmake" ]]; then
        ASC_CMAKE_DIR="$(dirname "$asc_config_cmake")"
        export CMAKE_PREFIX_PATH="$ASC_CMAKE_DIR${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
        export ASC_DIR="$ASC_CMAKE_DIR"
        echo "Found ASCConfig.cmake at: $asc_config_cmake"
    else
        echo "Warning: Cannot find ASCConfig.cmake under $ASCEND_HOME_PATH"
    fi

    ASCEND_INCLUDE_DIR="${ASCEND_TOOLKIT_HOME}/$(arch)-linux/include"

    echo "ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
    echo "ASCEND_TOOLKIT_HOME: $ASCEND_TOOLKIT_HOME"
    echo "ASCEND_INCLUDE_DIR: $ASCEND_INCLUDE_DIR"
}

function ensure_wheel_package()
{
    if pip3 show wheel >/dev/null 2>&1; then
        echo "wheel has been installed"
    else
        pip3 install wheel==0.45.1
    fi
}

function prepare_deepep_build()
{
    local ops_soc_version="${DEEPEP_OP_SOC_VERSION:-$SOC_VERSION}"
    (
        cd "$PROJECT_ROOT/csrc"
        chmod +x deepep_cmake_build.sh
        chmod +x deepep/build.sh
        chmod +x deepep/compile_ascend_proj.sh

        echo "./deepep_cmake_build.sh all $SOC_VERSION"
        ./deepep_cmake_build.sh all "$SOC_VERSION"

        echo "./deepep/compile_ascend_proj.sh ./deepep $ops_soc_version $DEEPEP_VARIANT"
        bash ./deepep/compile_ascend_proj.sh \
            ./deepep \
            "$ops_soc_version" \
            "$DEEPEP_VARIANT"
    )
}

# The top-level CMake project builds two independently controlled components:
# - BUILD_DEEPEP_MODULE=ON: the DeepEP host/pybind adapter (deep_ep_cpp)
# - BUILD_KERNELS_MODULE=ON: the sgl_kernel_npu host library and AscendC kernels
#
# Ascend950 is a DeepEP build alias, but it is not accepted by AscendC's
# host_config.cmake. Keep the top-level CMake SOC on the supported A3 value;
# A5 host differences are enabled separately through DEEPEP_IS_A5_BUILD.
function build_cmake_modules()
{
    local cmake_args=(
        "-DCMAKE_INSTALL_PREFIX=$OUTPUT_DIR"
        "-DASCEND_HOME_PATH=$ASCEND_HOME_PATH"
        "-DASCEND_INCLUDE_DIR=$ASCEND_INCLUDE_DIR"
        "-DSOC_VERSION=$CMAKE_SOC_VERSION"
        "-DDEEPEP_IS_A5_BUILD=$DEEPEP_IS_A5_BUILD"
        "-DBUILD_DEEPEP_MODULE=$BUILD_DEEPEP_MODULE"
        "-DBUILD_KERNELS_MODULE=$BUILD_KERNELS_MODULE"
        "-DBUILD_CATLASS_MODULE=${BUILD_CATLASS_MODULE:-OFF}"
    )

    if [[ -n "$ASC_CMAKE_DIR" ]]; then
        cmake_args+=(
            "-DCMAKE_PREFIX_PATH=$ASC_CMAKE_DIR"
            "-DASC_DIR=$ASC_CMAKE_DIR"
        )
    fi

    rm -rf "$BUILD_DIR"
    mkdir -p "$BUILD_DIR"

    cmake "${cmake_args[@]}" \
        -B "$BUILD_DIR" \
        -S "$PROJECT_ROOT"
    cmake --build "$BUILD_DIR" --target install -j 16
}

function build_deepep_kernels()
{
    local kernel_dir=""
    local custom_opp_dir="${PROJECT_ROOT}/python/deep_ep/deep_ep"
    local custom_opp_file=""

    if [[ "$DEEPEP_VARIANT" == "deepep2" ]]; then
        kernel_dir="${PROJECT_ROOT}/csrc/deepep/ops2"
    else
        kernel_dir="${PROJECT_ROOT}/csrc/deepep/ops"
    fi

    (
        cd "$kernel_dir"
        chmod +x build.sh
        ./build.sh

        custom_opp_file="$(find ./build_out \
            -maxdepth 1 \
            -type f \
            -name "custom_opp*.run" \
            -print \
            -quit)"
        if [[ -z "$custom_opp_file" ]]; then
            die "Cannot find custom_opp*.run under $kernel_dir/build_out"
        fi

        echo "Found run package: $custom_opp_file"
        chmod +x "$custom_opp_file"
        rm -rf "$custom_opp_dir/vendors"
        "$custom_opp_file" --install-path="$custom_opp_dir"
    )
}

function build_attentions_kernels()
{
    (
        cd "$PROJECT_ROOT/csrc/attentions/build"
        echo "Building attentions kernels"
        chmod +x build.sh
        ./build.sh
    )
}

function make_deepep_package()
{
    (
        cd "$PROJECT_ROOT/python/deep_ep"
        cp -v "$OUTPUT_DIR"/lib/* "$PROJECT_ROOT/python/deep_ep/deep_ep/"
        rm -rf build dist
        python3 setup.py clean --all
        python3 setup.py bdist_wheel
        mv -v dist/deep_ep*.whl "$OUTPUT_DIR/"
        rm -rf dist
    )
}

function make_sgl_kernel_npu_package()
{
    (
        cd "$PROJECT_ROOT/python/sgl_kernel_npu"
        rm -rf dist
        cp -v "$PROJECT_ROOT/config.ini" sgl_kernel_npu/
        python3 setup.py clean --all
        python3 setup.py bdist_wheel
        mv -v dist/sgl_kernel_npu*.whl "$OUTPUT_DIR/"
        rm -rf dist
    )
}

function make_attentions_package()
{
    (
        cd "$PROJECT_ROOT/python/attentions"
        rm -rf dist
        python3 setup.py clean --all
        python3 setup.py bdist_wheel
        mv -v dist/attentions*.whl "$OUTPUT_DIR/"
        rm -rf dist
    )
}

function build_memory_saver_package()
{
    (
        cd "$PROJECT_ROOT/contrib/torch_memory_saver/python"
        echo "Building torch_memory_saver"
        rm -rf build dist
        python3 setup.py clean --all
        python3 setup.py bdist_wheel
        mv -v dist/torch_memory_saver*.whl "$OUTPUT_DIR/"
        rm -rf dist
    )
}

function main()
{
    parse_arguments "$@"
    configure_build_target
    configure_soc_version
    export DEBUG_MODE

    setup_ascend_environment
    mkdir -p "$OUTPUT_DIR"
    echo "Output directory: $OUTPUT_DIR"
    echo "CANN path: $ASCEND_HOME_PATH"

    # Build native components first. All module selection is controlled here.
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" ]]; then
        prepare_deepep_build
    fi
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" || "$BUILD_KERNELS_MODULE" == "ON" ]]; then
        build_cmake_modules
    fi
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" ]]; then
        build_deepep_kernels
    fi
    if [[ "$BUILD_ATTENTIONS_MODULE" == "ON" ]]; then
        build_attentions_kernels
    fi

    ensure_wheel_package

    # Package only the modules selected above.
    if [[ "$BUILD_TARGET" == "deepgemm" ]]; then
        bash "$PROJECT_ROOT/python/deep_gemm/build.sh"
    fi
    if [[ "$BUILD_DEEPEP_MODULE" == "ON" ]]; then
        make_deepep_package
    fi
    if [[ "$BUILD_KERNELS_MODULE" == "ON" ]]; then
        make_sgl_kernel_npu_package
    fi
    if [[ "$BUILD_ATTENTIONS_MODULE" == "ON" ]]; then
        make_attentions_package
    fi
    if [[ "$BUILD_MEMORY_SAVER_MODULE" == "ON" ]]; then
        build_memory_saver_package
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
