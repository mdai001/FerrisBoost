# Vulkan compute shaders

The Rust extension embeds the adjacent SPIR-V files at build time. The WGSL
in this directory is the source for those files. The Python experiments
predate this backend and are excluded from wheels.

Rebuild from this directory with Naga CLI 31.0.1 and SPIR-V 1.3. Run the
compiler on a changed source and compare the output before replacing its
checked-in binary.

```sh
out=$(mktemp -d)
naga --spirv-version 1.3 quantize.wgsl "$out/quantize.spv"
cmp quantize.spv "$out/quantize.spv"
naga --spirv-version 1.3 root_rows.wgsl "$out/root_rows.spv"
cmp root_rows.spv "$out/root_rows.spv"
```

The training histogram sources share the atomic operations in this directory.
The generator also builds the dense streaming scorer and the row-sampling
pipelines. Assemble the variants together from the repository root. Python is only used to
regenerate the embedded SPIR-V when changing a shader.

```sh
out=$(mktemp -d)
python3 scripts/build_vulkan_histograms.py naga "$out"
for f in "$out"/*.spv; do
    cmp "$f" "src/backend/vulkan/shaders/$(basename "$f")" || exit 1
done
naga --spirv-version 1.3 src/backend/vulkan/shaders/frontier.wgsl "$out/frontier.spv"
cmp "$out/frontier.spv" src/backend/vulkan/shaders/frontier.spv
```

Use the Python tests in `python/tests/test_vulkan_native.py` for exact model
and prediction comparisons. Generate any new SPIR-V before rebuilding the
extension for a test run.

