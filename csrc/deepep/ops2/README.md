# DeepEP custom operators

The [DeepEP component build](../../../python/deep_ep/README.md#compile-and-build) prepares the CMake preset for the target device, runs this directory’s build script and bundles the resulting `custom_opp*.run` contents into the DeepEP wheel.

For a separate installation of the generated operator package, run from this directory on a matching Linux CANN system. Set `ASCEND_HOME_PATH` to the active toolkit installation.

```bash
bash build_out/custom_opp*.run --install-path="$ASCEND_HOME_PATH/opp/"
source "$ASCEND_HOME_PATH/opp/vendors/hwcomputing/bin/set_env.bash"
```
