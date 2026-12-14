use super::*;
use vk::{MemoryPropertyFlags as Flags, PhysicalDeviceType as Kind};

const MIB: u64 = 1 << 20;
const LOCAL: Flags = Flags::DEVICE_LOCAL;
const VISIBLE: Flags = Flags::HOST_VISIBLE;
const COHERENT: Flags = Flags::HOST_COHERENT;
const CACHED: Flags = Flags::HOST_CACHED;

fn memory_type(heap_index: u32, property_flags: Flags) -> vk::MemoryType {
    vk::MemoryType {
        property_flags,
        heap_index,
    }
}

#[test]
fn mapped_columns_require_one_coherent_local_mapping_on_an_integrated_gpu() {
    let bar = memory_type(0, LOCAL | VISIBLE | COHERENT);
    for kind in [
        Kind::DISCRETE_GPU,
        Kind::VIRTUAL_GPU,
        Kind::CPU,
        Kind::OTHER,
    ] {
        assert!(!prefer_mapped_columns(kind, &[bar]));
    }

    let integrated = Kind::INTEGRATED_GPU;
    assert!(!prefer_mapped_columns(integrated, &[]));
    let split = [
        memory_type(0, LOCAL),
        memory_type(0, LOCAL | VISIBLE | CACHED),
        memory_type(1, VISIBLE | COHERENT),
    ];
    assert!(!prefer_mapped_columns(integrated, &split));
    assert!(prefer_mapped_columns(integrated, &[bar, split[2]]));
    let cached = memory_type(0, bar.property_flags | CACHED);
    assert!(prefer_mapped_columns(integrated, &[split[2], cached]));
}

#[test]
fn planning_preserves_small_budgets_and_caps_non_discrete_devices() {
    let size = 256 * MIB;
    for kind in [
        Kind::INTEGRATED_GPU,
        Kind::VIRTUAL_GPU,
        Kind::CPU,
        Kind::OTHER,
    ] {
        assert_eq!(plan_bytes(kind, size, None), 64 << 20);
        assert_eq!(plan_bytes(kind, size, Some((size, 0))), 64 << 20);
        assert_eq!(plan_bytes(kind, size, Some((12, 5))), 5);
    }
    let discrete = Kind::DISCRETE_GPU;
    assert_eq!(plan_bytes(discrete, size, None), 64 << 20);
    assert_eq!(plan_bytes(discrete, size, Some((size, 0))), 192 << 20);
    assert_eq!(plan_bytes(discrete, 7, None), 1);
    assert_eq!(plan_bytes(discrete, 7, Some((7, 0))), 5);
    assert_eq!(plan_bytes(discrete, 7, Some((2, 0))), 1);
}

#[test]
fn planning_clamps_before_subtracting_and_respects_reported_exhaustion() {
    let discrete = Kind::DISCRETE_GPU;
    assert_eq!(plan_bytes(discrete, 100, Some((200, 20))), 60);
    assert_eq!(plan_bytes(discrete, 100, Some((80, 20))), 45);
    for kind in [discrete, Kind::INTEGRATED_GPU] {
        for reported in [(0, 0), (80, 80), (80, 81), (200, 101)] {
            assert_eq!(plan_bytes(kind, 100, Some(reported)), 0);
        }
        assert_eq!(plan_bytes(kind, 0, None), 0);
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn planning_scales_large_heaps_without_intermediate_overflow() {
    let size = 64_u64 << 30;
    let report = Some((48_u64 << 30, 8_u64 << 30));
    assert_eq!(plan_bytes(Kind::DISCRETE_GPU, size, report), 30 << 30);
    assert_eq!(plan_bytes(Kind::INTEGRATED_GPU, size, report), 16 << 30);
    let full = Some((u64::MAX, 0));
    assert_eq!(
        plan_bytes(Kind::DISCRETE_GPU, u64::MAX, full),
        ((u64::MAX as u128 * 3) / 4) as usize
    );
}

fn properties(types: &[vk::MemoryType]) -> vk::PhysicalDeviceMemoryProperties {
    // Dedicated VRAM, a smaller BAR aperture, and system memory.
    let mut mem = vk::PhysicalDeviceMemoryProperties {
        memory_heap_count: 3,
        memory_type_count: types.len() as u32,
        ..Default::default()
    };
    for (index, size) in [4096, 256, 8192].into_iter().enumerate() {
        mem.memory_heaps[index].size = size * MIB;
        if index < 2 {
            mem.memory_heaps[index].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        }
    }
    mem.memory_types[..types.len()].copy_from_slice(types);
    mem
}

fn requirements(size: u64, memory_type_bits: u32) -> vk::MemoryRequirements {
    vk::MemoryRequirements {
        size,
        alignment: 1,
        memory_type_bits,
    }
}

#[test]
fn placement_ranks_follow_properties_when_type_indices_change() {
    let vram = memory_type(0, LOCAL);
    let bar = memory_type(1, LOCAL | VISIBLE | COHERENT);
    let host = memory_type(2, VISIBLE | COHERENT);
    let req = requirements(64 * MIB, u32::MAX);
    for (types, device_order, host_order) in [
        ([bar, host, vram], vec![2, 0], vec![1, 0]),
        ([vram, bar, host], vec![0, 1], vec![2, 1]),
        ([host, vram, bar], vec![1, 2], vec![0, 2]),
    ] {
        let mem = properties(&types);
        assert_eq!(memory_candidates(&mem, &req, true, false), device_order);
        assert_eq!(memory_candidates(&mem, &req, false, false), host_order);
    }
}

#[test]
fn candidate_filter_checks_type_bits_and_per_heap_capacity() {
    let mem = properties(&[
        memory_type(2, VISIBLE | COHERENT),
        memory_type(0, LOCAL),
        memory_type(1, LOCAL | VISIBLE | COHERENT),
    ]);
    let exact = requirements(256 * MIB, 0b100);
    let larger = requirements(256 * MIB + 1, 0b111);
    let barred = requirements(256 * MIB + 1, 0b100);
    let empty = requirements(1, 0);
    for device in [true, false] {
        assert_eq!(memory_candidates(&mem, &exact, device, false), vec![2]);
        assert!(memory_candidates(&mem, &barred, device, false).is_empty());
        assert!(memory_candidates(&mem, &empty, device, false).is_empty());
    }
    assert_eq!(memory_candidates(&mem, &larger, true, false), vec![1]);
    assert_eq!(memory_candidates(&mem, &larger, false, false), vec![0]);
}

#[test]
fn host_ranking_prioritizes_coherence_then_requested_cache_then_nonlocal() {
    let mem = properties(&[
        memory_type(1, LOCAL | VISIBLE | COHERENT | CACHED),
        memory_type(2, VISIBLE | CACHED),
        memory_type(2, VISIBLE | COHERENT),
        memory_type(2, VISIBLE | COHERENT | CACHED),
        memory_type(1, LOCAL | VISIBLE | COHERENT),
    ]);
    let req = requirements(MIB, u32::MAX);
    assert_eq!(
        memory_candidates(&mem, &req, false, true),
        vec![3, 0, 2, 4, 1]
    );
    assert_eq!(
        memory_candidates(&mem, &req, false, false),
        vec![2, 3, 0, 4, 1]
    );
}

#[test]
fn equal_ranks_keep_index_order_on_a_shared_resizable_bar_heap() {
    let device = memory_type(0, LOCAL);
    let mapped = memory_type(0, LOCAL | VISIBLE | COHERENT);
    let mem = properties(&[mapped, device, mapped, device]);
    let req = requirements(512 * MIB, u32::MAX);
    assert_eq!(memory_candidates(&mem, &req, true, false), vec![1, 3, 0, 2]);
    assert_eq!(memory_candidates(&mem, &req, false, false), vec![0, 2]);
}
