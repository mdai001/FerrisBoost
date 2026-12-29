"""Assemble the Vulkan histogram variants and compile them with Naga 31."""
import argparse
from pathlib import Path
from string import Template
import subprocess

SHADERS = Path(__file__).resolve().parents[1] / "src/backend/vulkan/shaders"


def source(name):
    return (SHADERS / (name + ".wgsl")).read_text(encoding="utf-8")


def inject(text, marker, replacement):
    token = "// @" + marker
    if text.count(token) != 1:
        raise ValueError(f"expected one {token}")
    return text.replace(token, replacement)


def variants():
    special = source("special")
    yield "special", special
    yield "special_short", special.replace("const ITEMS = 4u;", "const ITEMS = 1u;")
    # Share the reduction and bitmap code with ordinary quantization.
    quantize = source("quantize")
    arrays = quantize.split("// @quantize_arrays")[1].split("// @quantize_convert")[0]
    entry = quantize.split("// @quantize_entry")[1].split("// @quantize_input")[0]
    store = quantize.split("// @quantize_store")[1]
    masked = inject(source("masked"), "quantize_entry", arrays + entry)
    yield "masked", inject(masked, "quantize_store", store)
    for name in ("sample", "bounds"):
        yield name, source(name)

    # Binary logistic and ordinary pairs share the mask, reduction and stores.
    sample = source("sample")
    binding = "@group(0) @binding(0) var<storage, read> pairs: array<vec2<u32>>;"
    load = "bits = pairs[row]"
    if sample.count(binding) != 1 or sample.count(load) != 1:
        raise ValueError("unexpected sample input")
    packed = sample.replace(binding, source("sample_logistic"))
    yield "sample_logistic", packed.replace(load, "bits = logistic_pair(pairs[row])")

    yield "sample_resident", source("sigmoid") + packed.replace(
        load, "bits = resident_pair(row)")

    subgroup = source("sample_subgroup").replace(binding, source("sample_logistic"))
    yield "sample_resident_subgroup", source("sigmoid") + subgroup.replace(
        load, "bits = resident_pair(row)")
    # Numeric fits visit every row after each tree. Keep their original
    # route, including the resident update, free of category mask lookups.
    before, routes = source("traverse").split("// @category_route")
    _, after = routes.split("// @route_end")
    traverse = before + (
        "let left = select(bin < metadata[base + 2u], metadata[base + 3u] != 0u, bin == missing);"
    ) + after
    yield "traverse_numeric", traverse
    write = "delta[row] = slot;"
    if traverse.count(write) != 1:
        raise ValueError("unexpected traversal output")
    yield "traverse_resident", source("addition") + "\n" + traverse.replace(
        write, "delta[row] = add_margin(delta[row], slot);")

    # Reuse the exact fixed-point operations, gain and tie reduction.
    score = source("tiled256")
    common, entries = score.split("// @score_entries")
    reduction = entries.split("// @score_reduce")[1].split("// @score_end")[0].strip()
    yield "paired128", common + inject(source("paired128"), "score_reduce", reduction)

    # Keep the resident bindings and row mapping identical across variants.
    header = source("resident").split("// @partial")[0]
    for mode, sums in (("planar", "planar32"), ("shared", "shared64")):
        text = inject(header, "global", source("atomic64"))
        yield "narrow_" + mode, text + source(sums) + source("merge64") + source("narrow")
    # Share row lookup, fixed-pair loads and native global merges. The
    # column batch clears all four local planes explicitly between tiles.
    sample = source("narrow").split("struct Sample")[1].split("fn accumulate")[0]
    batch = source("batch")
    planes = source("planar32")
    if planes.count("1020>") != 1 or planes.count("255u") != 3:
        raise ValueError("unexpected Planar32 extent or stride")
    planes = planes.replace("1020>", "4 * PLANE_BINS>").replace("255u", "PLANE_BINS")
    text = inject(header, "global", source("atomic64"))
    text += "struct Sample" + sample + source("merge64")
    batch = inject(batch, "planes", planes)

    before_clear, rest = batch.split("        // @clear_begin\n")
    full_clear, rest = rest.split("        // @clear_end\n")
    between, rest = rest.split("        // @flush_begin\n")
    serial_flush, after_flush = rest.split("\n        // @flush_end")
    active_clear = source("batch2_active_clear")
    parallel_flush = source("batch2_large_flush").rstrip("\n")
    for name, columns, lanes in (("batch", 4, 256), ("batch2", 2, 256), ("batch2_root", 2, 512)):
        # Emit literal dimensions so the original 256-lane programs stay byte-identical.
        clear = active_clear if name == "batch2" else full_clear
        flush = parallel_flush if name == "batch2_root" else serial_flush
        shader = inject(before_clear + clear + between + flush + after_flush,
                        "columns", f"const COLUMNS = {columns}u;")
        # Larger tiles have more inactive lanes on uneven child frontiers.
        guard = "if all(pair == vec4<u32>(0u)) { return; }" if lanes == 512 else ""
        shader = inject(shader, "skip_zero", guard)
        yield name, text + Template(shader).substitute(
            lanes=lanes, two=2 * lanes, three=3 * lanes, tile=4 * lanes)
    wide = inject(source("wide_batch"), "planes", planes)
    for lanes, samples in ((256, 4), (512, 8), (1024, 8)):
        # Keep the fixed pairs live across the stripe. No dynamic array of
        # samples or per-column row-list lookup is required.
        shader = inject(wide, "lanes", f"const LANES = {lanes}u;\nconst TILE_ROWS = {samples}u * LANES;")
        loads = [f"let s{i} = load_sample(row_start, lane + {i}u * LANES, length);" for i in range(samples)]
        updates = [f"if lane + {i}u * LANES < length {{ update(s{i}, base, width); }}" for i in range(samples)]
        shader = inject(shader, "loads", "\n    ".join(loads))
        yield f"wide_batch{lanes}", text + inject(shader, "updates", "\n        ".join(updates))
    for shader in ("resident", "train_hist", "reuse"):
        template = source(shader)
        for mode in ("split", "buffer", "shared"):
            if shader == "reuse" and mode == "shared":
                continue
            native = mode != "split"
            text = template
            if shader == "resident" and native:
                # Scoring has a separate four-word view and runs after a barrier.
                text = text.split("// @scoring")[0]
            text = inject(text, "global", source("atomic64" if native else "atomic32"))
            if shader != "reuse":
                text = inject(text, "partial", source("shared64" if mode == "shared" else "shared32"))
                merge = source("merge64" if native else "merge32")
                if mode == "buffer":
                    merge = source("merge_buffer") + merge
                text = inject(text, "merge", merge)
            name = shader if not native else f"{shader}_{mode}"
            yield name, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("naga")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    if args.destination.resolve() == SHADERS:
        parser.error("use a separate build directory")
    for name, text in variants():
        wgsl = args.destination / (name + ".wgsl")
        wgsl.write_text(text, encoding="utf-8")
        if name in ("batch", "batch2", "batch2_root", "wide_batch256", "wide_batch512", "wide_batch1024"):
            manifest = Path(__file__).with_name("vulkan_batch") / "Cargo.toml"
            subprocess.run(["cargo", "run", "--locked", "--manifest-path", str(manifest),
                            "--target-dir", str(args.destination / "compiler"),
                            "--", str(wgsl)], check=True)
            continue
        subprocess.run([args.naga, "--spirv-version", "1.3", str(wgsl),
                        str(wgsl.with_suffix(".spv"))], check=True)


if __name__ == "__main__":
    main()
