# DeepSeek V4.1 Flash W4A8 on gfx936

This opt-in HIP library targets the 1214 channel-INT4 checkpoint, wave64, eight local devices and EP8 / TP8 / attention DP8. It runs Target and DSPARK Draft decode. Build from the LightOP root inside the DTK environment.

```bash
bash scripts/build_gfx936_mono.sh
```

The build writes two libraries under `build/gfx936-mono`. Set `MONO_BUILD_DIR` for another location or `HIPCC` for a different HIP compiler. The normal extension build is unchanged. Use the [matching DAS branch](https://github.com/luosyx/sgl-amd-mono-das/tree/perf/gfx936-v41-flash-w4a8-ep8) for the adapter, physical expert maps, launchers and benchmark.

| Library | Extra experts per rank per layer | Behavior |
| --- | ---: | --- |
| `libdsv41_m21.so` | 3 | Reference with per-tile readiness and a single return exchange |
| `libdsv41_c7.so` | 7 | Performance candidate with an early route handoff and two return bands |

## Kernel path

- K1 prepares the residual stream, quantizes the input and computes the Q and KV projections. The adapter prepares the W8 panels before capture.
- K2i evaluates sparse index scores against the paged cache. The adapter leaves selection and cache management to the runtime.
- K2 combines sparse attention, output projections, residual and router work, shared and routed experts, EP8 transfers and the final weighted sum. Each routed tile holds up to 16 rows. Its Down waves may prefetch weights while Up and quantization finish.
- In c7, a wave reads the seven pair decisions across eight ranks. Each pair uses the same histogram and XOR mask on both peers. The receiver uses the original expert's weights. A two-band receipt table separates the return of the first and last 2,560 channels. Each receiver waits for all eight writers of its band and its local shared branch before combining.

The entry points are `dsv41_mono_launch`, `dsv41_mono_bytes`, the W8 and front panel version functions and `dsv41_replica_count`. Launch IDs 0, 1, 2 and 3 select the expert diagnostic, K1, K2i and K2. Size the stream-private buffers with the loaded library. The replica plan and four packed tensors occupy slots 55 through 59 for K2. Mixing a library and a plan with different counts is unsupported.

## Checks

With the matching DAS adapter installed and an idle eight-device node, run both variants separately.

```bash
for v in m21 c7; do
    export LIGHTOP_DSV41_MONO_LIB="$PWD/build/gfx936-mono/libdsv41_$v.so"
    python3 -m pytest -q test/ci_tests/test_dsv41_mono_ep8.py
    torchrun --standalone --nproc-per-node=8 ../sgl-amd-mono-das/test/hcu/test_gfx936_exchange.py
done
```

On the original gfx936 DTK build, both files were byte-identical to the binaries used for measurement. Other toolchains can emit different file hashes.

| Variant | SHA-256 |
| --- | --- |
| m21 | `8c4cb1bb9015bf0222e72690f12a33f4db48590323bc405f3c438ea71f0187d6` |
| c7 | `81d1a2b2cc520a39a3dac47c0074278c5b806fd0b2da198b914b5825c7592850` |

In two sets of six interleaved BS 1 replays, c7 reduced estimated K2 time by 2.38% and 2.52% against m21. Each trial used the slowest rank per iteration, 10 warmups and 48 measurements. The estimator weights the mean of eight Target layer medians by 40 and two Draft layer medians by 3. These are isolated K2 estimates. See the DAS branch for service measurements and accuracy status.
