# Four-peer DCP output ablation

This benchmark separates output transport replacement and two fusion stages.
It is an operator benchmark; its microsecond deltas are not model-step savings.
The whole-serving protocol is documented in SGLang PR #49503.

| Variant | Output path |
| --- | --- |
| A_original | Existing SGLang Triton pack + HCCL AllToAll + Triton merge |
| B_ascend_hccl | AscendC pack + HCCL AllToAll + shared AscendC merge |
| C_ascend_shmem | Same pack + independent SHMEM exchange + same merge kernel |
| E_split_boundary | Direct send/sync kernel + separate merge kernel |
| D_fused | Production fused send/sync/merge kernel |

B/C launch the same merge kernel entry, including identical device-epoch
bookkeeping. B passes a Torch receive allocation with slot stride zero; C passes
the symmetric double-buffer allocation and its runtime slot stride. Pack,
payload bytes, dtypes and arithmetic are identical. B→C measures the transport
path change. C→E removes the intermediate send-buffer round trip and a device
boundary; physical receive layout/strides also change as part of that fusion
path. E→D keeps the same symmetric layout, capacity and arithmetic and removes
the send/merge boundary plus repeated kernel setup. It is not exclusively a
CPU launch saving. Send, synchronization and merge remain sequential phases.

The builder appends the fixture to a copy of the production translation unit.
Production Q and fused-output kernels are reused without copying their bodies.
Only the test copy's symmetric heap minimum changes from 32 to 256 MiB to fit
the independent ablation buffers. The normal wheel build is unchanged. This
test library includes compatibility exports for an isolated serving harness;
it is not a replacement production wheel or a public operator API.

Source CANN and installed SHMEM environments. Install a SGLang checkout
including PR #49503 for the original Triton/HCCL baseline. Build and run on
four NPUs with peer access:

```bash
python3 benchmark/dcp_shmem_ablation/build.py \
  --shmem-root "$SHMEM_HOME_PATH/shmem" --output-dir /tmp/dcp-ablation-build
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 OMP_NUM_THREADS=1 \
  torchrun --standalone --nproc-per-node=4 benchmark/dcp_shmem_ablation/run.py \
  --library /tmp/dcp-ablation-build/package/lib/libsgl_dcp_shmem.so \
  --output-dir /tmp/dcp-ablation-results
```

Use a free `--bootstrap-address tcp://127.0.0.1:PORT` for simultaneous runs.
`--profile` collects all four rank traces separately after N=16 timing.
The runner tests 20 positive query sizes, single/all-empty inputs, mutated
graphs, and odd three-call C graphs with 41 replays and peer jitter. Q counts
and scratch capacity are distinct; N=129 exercises production chunking.
Comparison uses the established BF16 tolerances `rtol=1e-2, atol=2e-3`, exact
B/C and D/E equality, and an independent distributed PyTorch reference.

Timing uses five eager warmups, 24 calls per graph, three graph warmups,
eight timed replays and 21 trials with rotated/reversed variant order. Report
the median of per-trial rank maxima, retain all rank samples, and distinguish
unprofiled Event timings from instrumented traces. The historical ablation
used a separate binary; rerun this source before attributing its performance.
