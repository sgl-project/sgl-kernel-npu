# Run both the portable cache CLI and setup.py in the Release login environment.
set -e
libs="$ASCEND_HOME_PATH/runtime/lib64/stub:$LD_LIBRARY_PATH:$ASCEND_HOME_PATH/$(arch)-linux/devlib"
# Login scripts can print a banner. Keep stdout reserved for CLI JSON.
exec env -i PATH="$PATH" bash --login -c 'export LD_LIBRARY_PATH="$1"; shift; exec "$@" >&3 3>&-' \
    bash "$libs" "$@" 3>&1 1>&2
