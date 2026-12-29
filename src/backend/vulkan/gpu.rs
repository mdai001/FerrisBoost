//! Vulkan device, memory, pipeline, and command ownership shared by train and predict.
#[cfg(test)]
use anyhow::bail;
use anyhow::{ensure, Context, Result};
use ash::{vk, Entry};
use std::{
    ffi::{CStr, CString},
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

const COMMAND_SETS: u32 = 32;
const STORAGE_DESCRIPTORS: u32 = COMMAND_SETS * 8;
// Diagnostic-only fixed capacity keeps query-pool handles stable when a cached
// command buffer is resubmitted. Overflow disables timing for later ops only.
const TIMESTAMP_OPS: usize = COMMAND_SETS as usize;

#[derive(Clone, Copy)]
struct TimestampSupport {
    valid_bits: u32,
    period_ns: f32,
}

struct TimestampOp {
    first: u32,
    last: u32,
    kind: &'static str,
    entry: String,
}

// Keep the selected physical device tied to its instance. A second
// enumeration can see a different set or order of adapters.
#[derive(Clone)]
pub(crate) struct Info {
    owner: Arc<InstanceOwner>,
    physical: vk::PhysicalDevice,
    pub(crate) index: usize,
    pub(crate) name: String,
    pub(crate) vendor_id: u32,
    pub(crate) kind: u32,
    pub(crate) budget: usize,
    pub(crate) max_range: usize,
}

#[cfg(feature = "python")]
impl Info {
    pub(crate) fn device_ids(&self) -> ([u8; 16], [u8; 16]) {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // Enumeration checked Vulkan 1.1 and the owner keeps this handle alive.
        unsafe {
            self.owner
                .instance
                .get_physical_device_properties2(self.physical, &mut props)
        };
        (id.device_uuid, id.driver_uuid)
    }
}

struct InstanceOwner {
    _entry: Entry,
    instance: ash::Instance,
}
impl Drop for InstanceOwner {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) }
    }
}
fn make_instance() -> Result<InstanceOwner> {
    let entry = unsafe { Entry::load() }.context("load Vulkan loader")?;
    let loader = unsafe { entry.try_enumerate_instance_version() }
        .context("query Vulkan loader version")?
        .unwrap_or(vk::API_VERSION_1_0);
    ensure!(
        loader >= vk::API_VERSION_1_1,
        "Vulkan 1.1 or newer is required"
    );
    let app_name = c"FerrisBoost";
    let app = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(1)
        .engine_name(app_name)
        .engine_version(1)
        .api_version(loader.min(vk::API_VERSION_1_2));
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )
    }
    .context("create Vulkan instance")?;
    Ok(InstanceOwner {
        _entry: entry,
        instance,
    })
}
fn compute_family(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<u32> {
    unsafe { instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .and_then(|i| u32::try_from(i).ok())
}
fn has_ext(instance: &ash::Instance, physical: vk::PhysicalDevice, name: &CStr) -> bool {
    unsafe { instance.enumerate_device_extension_properties(physical) }
        .ok()
        .is_some_and(|xs| {
            xs.iter()
                .any(|x| unsafe { CStr::from_ptr(x.extension_name.as_ptr()) } == name)
        })
}
// A host-visible aperture on a discrete GPU is not evidence that mapped
// allocations use local memory. Keep reused columns in device-local storage
// and stage aligned uploads. A unified, coherent mapping can avoid that copy.
fn prefer_mapped_columns(kind: vk::PhysicalDeviceType, types: &[vk::MemoryType]) -> bool {
    use vk::MemoryPropertyFlags as F;
    kind == vk::PhysicalDeviceType::INTEGRATED_GPU
        && types.iter().any(|t| {
            t.property_flags
                .contains(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT)
        })
}

fn plan_bytes(kind: vk::PhysicalDeviceType, size: u64, reported: Option<(u64, u64)>) -> usize {
    // Keep even small positive budgets. Zero disables the column cache and
    // is not equivalent to a small but usable cache on integrated devices.
    let available = reported.map_or(size / 4, |(budget, used)| {
        let free = budget.min(size).saturating_sub(used);
        ((u128::from(free) * 3) / 4) as u64
    });
    let bytes = if kind == vk::PhysicalDeviceType::DISCRETE_GPU {
        available
    } else {
        available.min(size / 4)
    };
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

fn planning_budget(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
) -> usize {
    let mem = unsafe { instance.get_physical_device_memory_properties(physical) };
    let heaps = &mem.memory_heaps[..mem.memory_heap_count as usize];
    let Some((index, heap)) = heaps
        .iter()
        .enumerate()
        .filter(|(_, h)| h.size > 0 && h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, h)| h.size)
    else {
        return 0;
    };
    let size = heap.size;
    let mut reported = None;
    let ext = CStr::from_bytes_with_nul(b"VK_EXT_memory_budget\0").unwrap();
    if props.api_version >= vk::API_VERSION_1_1 && has_ext(instance, physical, ext) {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { instance.get_physical_device_memory_properties2(physical, &mut p2) };
        reported = Some((budget.heap_budget[index], budget.heap_usage[index]));
    }
    plan_bytes(props.device_type, size, reported)
}

// A Vulkan 1.1 loader can also enumerate 1.0 devices. Check the physical
// version with the core 1.0 query before requesting extended properties.
fn supported_properties(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Option<vk::PhysicalDeviceProperties> {
    let props = unsafe { instance.get_physical_device_properties(physical) };
    (props.api_version >= vk::API_VERSION_1_1).then_some(props)
}

pub(crate) fn discover() -> Result<Vec<(usize, String, [u8; 16])>> {
    let owner = make_instance()?;
    let instance = &owner.instance;
    let physicals =
        unsafe { instance.enumerate_physical_devices() }.context("enumerate Vulkan devices")?;
    let mut devices = Vec::new();
    for (index, physical) in physicals.into_iter().enumerate() {
        let Some(p) = supported_properties(instance, physical) else {
            continue;
        };
        if p.device_type == vk::PhysicalDeviceType::CPU
            || compute_family(instance, physical).is_none()
        {
            continue;
        }
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let name = unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        devices.push((index, name, id.device_uuid));
    }
    Ok(devices)
}

pub(crate) fn enumerate() -> Result<Vec<Info>> {
    let owner = Arc::new(make_instance()?);
    let physicals = unsafe { owner.instance.enumerate_physical_devices() }
        .context("enumerate Vulkan devices")?;
    let mut out = Vec::new();
    for (index, &physical) in physicals.iter().enumerate() {
        if compute_family(&owner.instance, physical).is_none() {
            continue;
        }
        let Some(p) = supported_properties(&owner.instance, physical) else {
            continue;
        };
        out.push(Info {
            owner: owner.clone(),
            physical,
            index,
            name: unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            vendor_id: p.vendor_id,
            kind: p.device_type.as_raw() as u32,
            max_range: p.limits.max_storage_buffer_range as usize,
            budget: planning_budget(&owner.instance, physical, &p),
        });
    }
    Ok(out)
}
pub(crate) fn select(selector: &str) -> Result<Vec<Info>> {
    let devices = enumerate()?;
    if let Some(name) = std::env::var("FB_VULKAN_TRAIN_DEVICE")
        .ok()
        .filter(|_| selector == "vulkan")
    {
        let found: Vec<_> = devices.iter().filter(|d| d.name == name).cloned().collect();
        ensure!(
            !found.is_empty(),
            "No compute-capable Vulkan device named {name:?}"
        );
        ensure!(
            found.len() == 1,
            "FB_VULKAN_TRAIN_DEVICE={name:?} matches multiple devices; select vulkan:<index>"
        );
        return Ok(found);
    }
    if selector == "vulkan" {
        if let Some(d) = devices
            .iter()
            .find(|d| d.kind == vk::PhysicalDeviceType::DISCRETE_GPU.as_raw() as u32)
        {
            return Ok(vec![d.clone()]);
        }
        return devices
            .first()
            .cloned()
            .map(|d| vec![d])
            .context("No compute-capable Vulkan device");
    }
    let list = selector
        .strip_prefix("vulkan:")
        .context("Expected vulkan or vulkan:<index>[,<index>...]")?;
    ensure!(
        !list.is_empty() && list.bytes().all(|b| b.is_ascii_digit() || b == b','),
        "Expected vulkan or vulkan:<index>[,<index>...]"
    );
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for item in list.split(',') {
        ensure!(
            !item.is_empty(),
            "Expected vulkan or vulkan:<index>[,<index>...]"
        );
        let i: usize = item.parse().context("invalid Vulkan device index")?;
        ensure!(!seen.contains(&i), "Duplicate Vulkan device index");
        seen.push(i);
        out.push(
            devices
                .iter()
                .find(|d| d.index == i)
                .cloned()
                .with_context(|| format!("No compute-capable Vulkan device at index {i}"))?,
        );
    }
    Ok(out)
}

#[derive(Default)]
struct QueueState {
    fence: Option<vk::Fence>,
    failed: bool,
}

struct GpuInner {
    _owner: Arc<InstanceOwner>,
    device: ash::Device,
    queue: vk::Queue,
    secondary_queues: Vec<vk::Queue>,
    family: u32,
    queue_sync: Vec<(vk::Semaphore, vk::Semaphore)>,
    queue_count: usize,
    memory: vk::PhysicalDeviceMemoryProperties,
    budget: Arc<AllocationBudget>,
    storage_bindings: u32,
    access: Mutex<QueueState>,
    timestamps: Option<TimestampSupport>,
    idle_at_close: bool,
}

impl Drop for GpuInner {
    fn drop(&mut self) {
        unsafe {
            if !self.idle_at_close {
                let _ = self.device.device_wait_idle();
            }
            if let Some(fence) = self
                .access
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .fence
                .take()
            {
                self.device.destroy_fence(fence, None);
            }
            for (ready, done) in self.queue_sync.drain(..) {
                self.device.destroy_semaphore(ready, None);
                self.device.destroy_semaphore(done, None);
            }
            self.device.destroy_device(None);
        }
    }
}

type ProgramMap = std::collections::HashMap<([u8; 32], String, usize), Program>;

// A scoped device can survive multiple fits. Clear this mask on session reuse.
#[derive(Clone, Copy)]
pub(super) enum HistogramFallback {
    MappedColumns,
    ExactCapacity,
    Streaming,
    FullTerminal,
}

impl HistogramFallback {
    fn message(self) -> &'static str {
        match self {
            Self::MappedColumns => "device-local column allocation failed, using mapped columns",
            Self::ExactCapacity => "extra histogram capacity unavailable, allocating only the selected bins",
            Self::Streaming => "resident histogram reservation failed, switching to bounded block training",
            Self::FullTerminal => "terminal histogram compaction unavailable for this level, using full storage",
        }
    }

    fn first(self, seen: &AtomicUsize) -> bool {
        let flag = 1usize << self as usize;
        seen.fetch_or(flag, Ordering::Relaxed) & flag == 0
    }
}

pub(crate) struct Gpu {
    histogram_warnings: AtomicUsize,
    // Owned by the scoped training device only. ProgramInner holds GpuInner,
    // never the outer Gpu or any descriptor sets and training buffers.
    programs: Option<Mutex<ProgramMap>>,
    pub(crate) info: Info,
    pub(crate) fp64: bool,
    pub(super) int64: bool,
    pub(super) atomic64: bool,
    pub(super) shared64: bool,
    pub(super) subgroup_size: u32,
    pub(crate) max_range: usize,
    pub(crate) max_threads: usize,
    pub(super) shared_bytes: usize,
    pub(crate) grid: [u32; 3],
    pub(crate) score_threads: usize,
    pub(crate) mapped_columns: bool,
    pub(super) automatic: bool,
    pub(super) auto_blocks: bool,
    inner: Arc<GpuInner>,
}

impl Gpu {
    #[cfg(test)]
    pub(crate) fn new(index: usize, budget: Option<usize>) -> Result<Arc<Self>> {
        let info = enumerate()?
            .into_iter()
            .find(|d| d.index == index)
            .context("Vulkan device index is out of range")?;
        Self::open(info, budget, None, false)
    }

    pub(super) fn prediction(info: Info) -> Result<Arc<Self>> {
        Self::open(info, None, None, false)
    }

    pub(crate) fn training(
        info: Info,
        budget: Option<usize>,
        capacity: usize,
        auto_blocks: bool,
    ) -> Result<Arc<Self>> {
        Self::open(info, budget, Some(capacity), auto_blocks)
    }
    fn open(
        info: Info,
        budget: Option<usize>,
        capacity: Option<usize>,
        auto_blocks: bool,
    ) -> Result<Arc<Self>> {
        let owner = info.owner.clone();
        let index = info.index;
        let physical = info.physical;
        let props = supported_properties(&owner.instance, physical)
            .with_context(|| format!("Vulkan device {index} requires Vulkan 1.1 or newer"))?;
        let families = unsafe {
            owner
                .instance
                .get_physical_device_queue_family_properties(physical)
        };
        let requested_compute_only =
            std::env::var("FB_VULKAN_COMPUTE_FAMILY").is_ok_and(|v| v == "1");
        let dual_requested = std::env::var("FB_VULKAN_DUAL").is_ok_and(|v| v == "1");
        let queue_setting = capacity.and_then(|_| std::env::var("FB_VULKAN_QUEUES").ok());
        let auto_blocks =
            auto_blocks && queue_setting.is_none() && !dual_requested && !requested_compute_only;
        let automatic = auto_blocks || queue_setting.as_deref() == Some("auto");
        let auto_count = capacity.unwrap_or(8).min(8);
        let queue_setting = if automatic {
            Some("auto".to_owned())
        } else {
            queue_setting
        };
        let (requested_queues, prefer_dedicated) = match queue_setting.as_deref() {
            Some("auto") => (auto_count, auto_count > 1),
            Some("1") => (1, false),
            Some("2") => (2, true),
            Some("4") => (4, true),
            Some("8") => (8, true),
            Some(_) => (1, false),
            None if dual_requested => (2, requested_compute_only),
            None => (1, requested_compute_only),
        };
        let dedicated = |q: &vk::QueueFamilyProperties| {
            q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        };
        let ordinary_index = families
            .iter()
            .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .context("Vulkan device has no compute queue")?;
        let chosen_index = if prefer_dedicated || requested_compute_only {
            let dedicated_choice = if queue_setting.is_none() && requested_compute_only {
                families.iter().position(dedicated)
            } else {
                families
                    .iter()
                    .enumerate()
                    .filter(|(_, q)| dedicated(q))
                    .filter(|(_, q)| requested_queues <= 1 || q.queue_count > 1)
                    .max_by_key(|(_, q)| q.queue_count)
                    .map(|(i, _)| i)
            };
            dedicated_choice
                .or_else(|| {
                    if (automatic || queue_setting.is_some()) && requested_queues > 1 {
                        families
                            .iter()
                            .enumerate()
                            .filter(|(_, q)| {
                                q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                            })
                            .max_by_key(|(_, q)| q.queue_count)
                            .map(|(i, _)| i)
                    } else if requested_compute_only {
                        None
                    } else {
                        Some(ordinary_index)
                    }
                })
                .unwrap_or(ordinary_index)
        } else {
            ordinary_index
        };
        let family = chosen_index as u32;
        let compute_only = !families[family as usize]
            .queue_flags
            .contains(vk::QueueFlags::GRAPHICS);
        let available_queues = families[family as usize].queue_count as usize;
        let capped = requested_queues.min(available_queues).min(8);
        let supported_power = if capped == 0 {
            1
        } else {
            1usize << (usize::BITS - 1 - capped.leading_zeros())
        };
        let mut actual_queues = supported_power;
        let timestamp_valid_bits = families[family as usize].timestamp_valid_bits.min(64);
        let mut atom_q = vk::PhysicalDeviceShaderAtomicInt64Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut atom_q);
        unsafe {
            owner
                .instance
                .get_physical_device_features2(physical, &mut f2)
        };
        let supported = f2.features;
        let atomic_ext = CStr::from_bytes_with_nul(b"VK_KHR_shader_atomic_int64\0").unwrap();
        let api12 = props.api_version >= vk::API_VERSION_1_2
            && unsafe { owner._entry.try_enumerate_instance_version() }?
                .is_some_and(|v| v >= vk::API_VERSION_1_2);
        let atomic64 = supported.shader_int64 == vk::TRUE
            && atom_q.shader_buffer_int64_atomics == vk::TRUE
            && (api12 || has_ext(&owner.instance, physical, atomic_ext));
        let shared64 = atomic64 && atom_q.shader_shared_int64_atomics == vk::TRUE;
        let fp64 = supported.shader_float64 == vk::TRUE;
        let max_range =
            usize::try_from(props.limits.max_storage_buffer_range).unwrap_or(usize::MAX);
        let max_threads = props
            .limits
            .max_compute_work_group_invocations
            .min(props.limits.max_compute_work_group_size[0]) as usize;
        // Zero denotes an unavailable compute subgroup size.
        let mut subgroup_size = 0;
        let score_threads = if props.api_version >= vk::API_VERSION_1_1 {
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
            unsafe {
                owner
                    .instance
                    .get_physical_device_properties2(physical, &mut properties)
            };
            if subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            {
                subgroup_size = subgroup.subgroup_size;
            }
            let required = vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::SHUFFLE
                | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE;
            if matches!(subgroup.subgroup_size, 16 | 32 | 64)
                && subgroup
                    .supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && subgroup.supported_operations.contains(required)
            {
                max_threads
            } else {
                0
            }
        } else {
            0
        };
        let grid = props.limits.max_compute_work_group_count;
        ensure!(
            max_range >= 4 && max_threads > 0 && grid.iter().all(|&x| x > 0),
            "Vulkan compute limits are insufficient"
        );
        let memory = unsafe {
            owner
                .instance
                .get_physical_device_memory_properties(physical)
        };
        let timestamps = if std::env::var("FB_VULKAN_TIMESTAMPS").is_ok_and(|v| v == "1") {
            let period_ns = props.limits.timestamp_period;
            if timestamp_valid_bits == 0 {
                eprintln!("FB_VULKAN_TIMING unsupported=device_timestamps reason=queue_timestampValidBits_zero");
                None
            } else if !period_ns.is_finite() || period_ns <= 0.0 {
                eprintln!(
                    "FB_VULKAN_TIMING unsupported=device_timestamps reason=invalid_timestampPeriod"
                );
                None
            } else {
                Some(TimestampSupport {
                    valid_bits: timestamp_valid_bits,
                    period_ns,
                })
            }
        } else {
            None
        };
        let plan = info.budget;
        // planning_budget already handles absent budget information. A
        // reported exhausted heap must not turn into a new size-based cap.
        let limit = budget.unwrap_or(plan);
        ensure!(
            limit > 0,
            "Vulkan device has no usable device-local memory budget"
        );
        let queue_priorities = [1.0f32; 8];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&queue_priorities[..actual_queues])];
        let core = vk::PhysicalDeviceFeatures::default()
            .shader_float64(fp64)
            .shader_int64(supported.shader_int64 == vk::TRUE);
        let mut atomic_enable = vk::PhysicalDeviceShaderAtomicInt64Features::default()
            .shader_buffer_int64_atomics(atomic64)
            .shader_shared_int64_atomics(shared64);
        let ext_names = if atomic64 && !api12 {
            vec![atomic_ext.as_ptr()]
        } else {
            Vec::new()
        };
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_features(&core)
            .enabled_extension_names(&ext_names);
        if atomic64 {
            dci = dci.push_next(&mut atomic_enable);
        }
        let device = match unsafe { owner.instance.create_device(physical, &dci, None) } {
            Ok(device) => device,
            Err(error) if actual_queues > 1 && error != vk::Result::ERROR_DEVICE_LOST => {
                actual_queues = 1;
                let single_queue_ci = [vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&queue_priorities[..1])];
                let mut retry_dci = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&single_queue_ci)
                    .enabled_features(&core)
                    .enabled_extension_names(&ext_names);
                if atomic64 {
                    retry_dci = retry_dci.push_next(&mut atomic_enable);
                }
                if super::enabled("FB_VULKAN_PROFILE", false) {
                    eprintln!("vk_profile queue_fallback=1 reason=multi_queue_device_creation_failed error={error:?}");
                }
                unsafe { owner.instance.create_device(physical, &retry_dci, None) }
                    .context("create Vulkan device with one queue after multi-queue failure")?
            }
            Err(error) => return Err(error).context("create Vulkan device"),
        };
        let queue = unsafe { device.get_device_queue(family, 0) };
        let mut secondary_queues: Vec<_> = (1..actual_queues)
            .map(|i| unsafe { device.get_device_queue(family, i as u32) })
            .collect();
        let mut queue_sync = Vec::with_capacity(actual_queues.saturating_sub(1));
        for _ in 1..actual_queues {
            let semaphores =
                match unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
                {
                    Ok(ready) => match unsafe {
                        device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    } {
                        Ok(done) => Ok((ready, done)),
                        Err(error) => Err((Some(ready), error)),
                    },
                    Err(error) => Err((None, error)),
                };
            match semaphores {
                Ok(pair) => queue_sync.push(pair),
                Err((ready, error)) => {
                    if let Some(ready) = ready {
                        unsafe { device.destroy_semaphore(ready, None) };
                    }
                    for (ready, done) in queue_sync.drain(..) {
                        unsafe {
                            device.destroy_semaphore(ready, None);
                            device.destroy_semaphore(done, None);
                        }
                    }
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        unsafe { device.destroy_device(None) };
                        return Err(error).context("create Vulkan queue semaphores");
                    }
                    secondary_queues.clear();
                    actual_queues = 1;
                    if super::enabled("FB_VULKAN_PROFILE", false) {
                        eprintln!("vk_profile queue_fallback=1 reason=semaphore_creation_failed error={error:?}");
                    }
                    break;
                }
            }
        }
        let mapped_columns = prefer_mapped_columns(
            props.device_type,
            &memory.memory_types[..memory.memory_type_count as usize],
        );

        let inner = Arc::new(GpuInner {
            _owner: owner,
            device,
            queue,
            secondary_queues,
            family,
            queue_sync,
            queue_count: actual_queues,
            memory,
            budget: Arc::new(AllocationBudget::new(
                limit,
                props.limits.max_memory_allocation_count as usize,
            )),
            storage_bindings: storage_binding_limit(&props.limits),
            access: Mutex::new(QueueState::default()),
            timestamps,
            idle_at_close: false,
        });
        if super::enabled("FB_VULKAN_PROFILE", false) {
            eprintln!(
                "vk_profile queue_family={} compute_only={} requested_queues={} queues={} primary_queue=0 secondary_queues={} dual_requested={} dual_enabled={} mapped_columns={mapped_columns}",
                family,
                compute_only,
                requested_queues,
                actual_queues,
                actual_queues.saturating_sub(1),
                dual_requested,
                actual_queues > 1,
            );
        }
        if capacity.is_some() && !atomic64 {
            eprintln!("warning: vulkan:{index} using exact split 32-bit histogram atomics (native buffer atomics unavailable)");
        }
        Ok(Arc::new(Self {
            histogram_warnings: AtomicUsize::new(0),
            programs: None,
            info,
            fp64,
            int64: supported.shader_int64 == vk::TRUE,
            atomic64,
            shared64,
            subgroup_size,
            max_range,
            max_threads,
            shared_bytes: props.limits.max_compute_shared_memory_size as usize,
            grid,
            score_threads,
            mapped_columns,
            automatic,
            auto_blocks,
            inner,
        }))
    }
    #[cfg(feature = "python")]
    pub(crate) fn prepare_session(&mut self) -> Result<()> {
        let budget = &self.inner.budget;
        ensure!(
            budget.allocations.load(Ordering::Acquire) == 0
                && budget.live.load(Ordering::Acquire) == 0,
            "Vulkan training allocations still active"
        );
        let state = self
            .inner
            .access
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan queue poisoned"))?;
        ensure!(!state.failed, "Vulkan queue submission previously failed");
        self.programs.get_or_insert_with(Mutex::default);
        self.histogram_warnings.store(0, Ordering::Relaxed);
        budget.peak.store(0, Ordering::Relaxed);
        Ok(())
    }
    #[cfg(feature = "python")]
    pub(crate) fn close_session(mut self: Arc<Self>) -> Result<()> {
        let gpu = Arc::get_mut(&mut self).context("Vulkan training device still borrowed")?;
        gpu.programs = None;
        let inner = Arc::get_mut(&mut gpu.inner).context("Vulkan device resources still active")?;
        // Exclusive ownership prevents any submissions between this wait and Drop.
        unsafe { inner.device.device_wait_idle() }.context("close Vulkan training session")?;
        inner.idle_at_close = true;
        Ok(())
    }

    // Optional pipelines may select another exact implementation. A lost
    // device must stay unusable even if that caller discards the error.
    fn resource<T>(&self, result: Result<T>) -> Result<T> {
        if let Err(err) = &result {
            if err.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST) {
                if let Ok(mut state) = self.inner.access.lock() {
                    state.failed = true;
                }
            }
        }
        result
    }

    pub(super) fn warn_histogram_fallback(&self, reason: HistogramFallback) {
        if reason.first(&self.histogram_warnings) {
            eprintln!("warning: vulkan:{} {}", self.info.index, reason.message());
        }
    }

    pub(crate) fn peak(&self) -> usize {
        self.inner.budget.peak.load(Ordering::Relaxed)
    }
    pub(super) fn allocation_limit(&self) -> usize {
        self.inner.budget.max_allocations
    }
    pub(super) fn supports_storage_bindings(&self, count: u32) -> bool {
        count <= self.inner.storage_bindings
    }
    pub(crate) fn queue_count(&self) -> usize {
        self.inner.queue_count
    }
    pub(crate) fn spare_bytes(&self) -> usize {
        let budget = &self.inner.budget;
        budget
            .limit
            .saturating_sub(budget.live.load(Ordering::Relaxed))
    }
    pub(crate) fn buffer(
        &self,
        size: usize,
        device_only: bool,
        prefer_cached: bool,
    ) -> Result<Buffer> {
        ensure!(
            size.max(4) <= self.max_range,
            "Vulkan buffer exceeds maxStorageBufferRange"
        );
        self.resource(Buffer::create(
            self.inner.clone(),
            size,
            device_only,
            prefer_cached,
            false,
        ))
    }

    pub(super) fn mapped_bins(&self, bytes: usize) -> Result<Buffer> {
        ensure!(
            bytes.max(4) <= self.max_range,
            "Vulkan column buffer too large"
        );
        self.resource(Buffer::create(
            self.inner.clone(),
            bytes,
            false,
            false,
            self.mapped_columns,
        ))
    }
    pub(crate) fn program(&self, spv: &[u8], entry: &str, bindings: usize) -> Result<Program> {
        let Some(cache) = &self.programs else {
            return self.resource(Program::create(self.inner.clone(), spv, entry, bindings));
        };
        // Only the embedded training shaders can reach this cache.
        let key = (*blake3::hash(spv).as_bytes(), entry.to_owned(), bindings);
        let mut cache = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan pipeline cache poisoned"))?;
        if let Some(program) = cache.get(&key) {
            return Ok(program.clone());
        }
        let program = self.resource(Program::create(self.inner.clone(), spv, entry, bindings))?;
        cache.insert(key, program.clone());
        Ok(program)
    }

    // Every variant writes the same two signed 64-bit sums per bin.
    // A driver can reject an individual compute pipeline despite its feature bits.
    pub(super) fn histogram_program(
        &self,
        entry: &str,
        bindings: usize,
        split: &[u8],
        buffer: &[u8],
        shared: Option<&[u8]>,
    ) -> Result<Program> {
        let profile = super::enabled("FB_VULKAN_PROFILE", false);
        let choices = [
            ("shared64", shared.filter(|_| self.shared64)),
            ("buffer64", self.atomic64.then_some(buffer)),
        ];
        for (mode, code) in choices {
            let Some(code) = code else { continue };
            match self.program(code, entry, bindings) {
                Ok(program) => {
                    if profile {
                        eprintln!("vk_profile histogram={entry} atomics={mode}");
                    }
                    return Ok(program);
                }
                Err(err)
                    if err.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST) =>
                {
                    return Err(err)
                }
                Err(err) => eprintln!(
                    "warning: vulkan:{} {entry} {mode} unavailable, trying exact fallback: {err}",
                    self.info.index
                ),
            }
        }
        let program = self.program(split, entry, bindings)?;
        if profile {
            eprintln!("vk_profile histogram={entry} atomics=split32");
        }
        Ok(program)
    }

    pub(crate) fn command(&self) -> Result<Command> {
        self.resource(Command::create(self.inner.clone()))
    }
    pub(crate) fn submit(&self, cmds: &[&Command]) -> Result<()> {
        submit_inner(&self.inner, cmds)
    }
}

/// Submit independent command buffers across queues in one compute family.
/// Per-queue semaphore pairs establish visibility and completion before
/// returning. Callers own the mapped buffers until the fence completes.
/// Each group stays on one lane between the common prefix and the joined suffix.
pub(crate) fn submit_independent(
    gpu: &Gpu,
    cmds: &[&Command],
    prefix: usize,
    width: usize,
    suffix: usize,
    lanes: usize,
) -> Result<()> {
    submit_independent_inner(&gpu.inner, cmds, prefix, width, suffix, lanes)
}
// One compute stage, one descriptor set, all bindings are storage buffers.
fn storage_binding_limit(limits: &vk::PhysicalDeviceLimits) -> u32 {
    limits
        .max_per_stage_descriptor_storage_buffers
        .min(limits.max_descriptor_set_storage_buffers)
        .min(limits.max_per_stage_resources)
        .min(STORAGE_DESCRIPTORS)
}

struct AllocationBudget {
    limit: usize,
    max_allocations: usize,
    allocations: AtomicUsize,
    live: AtomicUsize,
    peak: AtomicUsize,
}

#[derive(Debug, thiserror::Error)]
enum AllocationLimit {
    #[error("Vulkan maxMemoryAllocationCount reached ({0})")]
    Slots(usize),
    #[error("Vulkan memory budget exceeded: {0} + {1} > {2} bytes")]
    Bytes(usize, usize, usize),
    #[error("no compatible Vulkan memory type")]
    MemoryType,
}

// Only optional allocations can fall back. Propagate device loss, invalid
// requests and unknown errors even when a cheaper path exists.
pub(super) fn optional_allocation<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(e) if allocation_unavailable(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn allocation_unavailable(error: &anyhow::Error) -> bool {
    use vk::Result as Vk;
    error.is::<AllocationLimit>()
        || matches!(
            error.downcast_ref::<Vk>().copied(),
            Some(
                Vk::ERROR_OUT_OF_DEVICE_MEMORY
                    | Vk::ERROR_OUT_OF_HOST_MEMORY
                    | Vk::ERROR_TOO_MANY_OBJECTS
                    | Vk::ERROR_OUT_OF_POOL_MEMORY
                    | Vk::ERROR_FRAGMENTED_POOL
                    | Vk::ERROR_MEMORY_MAP_FAILED
            )
        )
}

impl AllocationBudget {
    fn new(limit: usize, max_allocations: usize) -> Self {
        Self {
            limit,
            max_allocations,
            allocations: AtomicUsize::new(0),
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    fn reserve(self: &Arc<Self>, size: u64) -> Result<Allocation> {
        let bytes = usize::try_from(size).context("Vulkan allocation too large")?;
        self.allocations
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
                (n < self.max_allocations).then(|| n + 1)
            })
            .map_err(|_| AllocationLimit::Slots(self.max_allocations))?;
        // Hold the slot through allocation, binding and mapping. Until byte
        // reservation succeeds, an early return releases just the slot.
        let mut allocation = Allocation {
            budget: self.clone(),
            bytes: 0,
        };
        let old = self
            .live
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |live| {
                live.checked_add(bytes).filter(|&next| next <= self.limit)
            })
            .map_err(|live| AllocationLimit::Bytes(live, bytes, self.limit))?;
        allocation.bytes = bytes;
        self.peak.fetch_max(old + bytes, Ordering::Relaxed);
        Ok(allocation)
    }
}

struct Allocation {
    budget: Arc<AllocationBudget>,
    bytes: usize,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.budget.live.fetch_sub(self.bytes, Ordering::AcqRel);
        self.budget.allocations.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone)]
pub(crate) struct Buffer {
    inner: Arc<BufferInner>,
    pub(crate) size: usize,
    pub(crate) local: bool,
}
struct BufferInner {
    gpu: Arc<GpuInner>,
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    // Released after BufferInner::drop frees the device memory.
    _allocation: Allocation,
    mapped: *mut u8,
    coherent: bool,
}
// The mapping never escapes. Shared access and queue submissions take the
// device mutex. An exclusively owned staging allocation has no other users.
unsafe impl Send for BufferInner {}
unsafe impl Sync for BufferInner {}
impl Drop for BufferInner {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                self.gpu.device.unmap_memory(self.memory);
            }
            self.gpu.device.destroy_buffer(self.raw, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}
// The compatibility mask is per buffer. Prefer dedicated VRAM for device
// work and a coherent host heap for staging, leaving scarce BAR space free.
fn memory_candidates(
    mem: &vk::PhysicalDeviceMemoryProperties,
    req: &vk::MemoryRequirements,
    device_only: bool,
    cached: bool,
) -> Vec<usize> {
    use vk::MemoryPropertyFlags as F;
    let required = if device_only {
        F::DEVICE_LOCAL
    } else {
        F::HOST_VISIBLE
    };
    let mut indices: Vec<_> = (0..mem.memory_type_count as usize)
        .filter(|&i| {
            let ty = mem.memory_types[i];
            req.memory_type_bits & (1 << i) != 0
                && ty.property_flags.contains(required)
                && mem.memory_heaps[ty.heap_index as usize].size >= req.size
        })
        .collect();
    indices.sort_by_key(|&i| {
        let flags = mem.memory_types[i].property_flags;
        if device_only {
            (flags.contains(F::HOST_VISIBLE), false, false)
        } else {
            (
                !flags.contains(F::HOST_COHERENT),
                cached && !flags.contains(F::HOST_CACHED),
                flags.contains(F::DEVICE_LOCAL),
            )
        }
    });
    indices
}

#[cfg(test)]
#[path = "gpu/memory_tests.rs"]
mod memory_tests;

impl Buffer {
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
    pub(super) fn mapped(&self) -> bool {
        !self.inner.mapped.is_null()
    }
    pub(crate) fn coherent(&self) -> bool {
        self.inner.coherent
    }
    fn create(
        gpu: Arc<GpuInner>,
        size: usize,
        device_only: bool,
        cached: bool,
        prefer_local: bool,
    ) -> Result<Self> {
        let size = size.max(4);
        let raw = unsafe {
            gpu.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::INDIRECT_BUFFER,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .context("create Vulkan buffer")?;
        let req = unsafe { gpu.device.get_buffer_memory_requirements(raw) };
        let mut candidates = memory_candidates(&gpu.memory, &req, device_only, cached);
        if prefer_local {
            candidates.sort_by_key(|&i| {
                !gpu.memory.memory_types[i].property_flags.contains(
                    vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            });
        }
        if candidates.is_empty() {
            unsafe { gpu.device.destroy_buffer(raw, None) };
            return Err(AllocationLimit::MemoryType.into());
        }
        let allocation = match gpu.budget.reserve(req.size) {
            Ok(allocation) => allocation,
            Err(e) => {
                unsafe { gpu.device.destroy_buffer(raw, None) };
                return Err(e);
            }
        };
        // Reserve once per buffer. Try another compatible type on heap
        // exhaustion or an unavailable mapping, never on device loss.
        let mut types = candidates.into_iter().peekable();
        let (memory, flags, mapped) = loop {
            let ty = types.next().expect("nonempty compatible memory types");
            let flags = gpu.memory.memory_types[ty].property_flags;
            let memory = match unsafe {
                gpu.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty as u32),
                    None,
                )
            } {
                Ok(m) => m,
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if types.peek().is_some() => continue,
                Err(e) => {
                    unsafe { gpu.device.destroy_buffer(raw, None) };
                    return Err(e).context("allocate Vulkan memory");
                }
            };
            if device_only {
                break (memory, flags, ptr::null_mut());
            }
            match unsafe {
                gpu.device
                    .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => break (memory, flags, p.cast::<u8>()),
                Err(e) => {
                    unsafe { gpu.device.free_memory(memory, None) };
                    if e == vk::Result::ERROR_MEMORY_MAP_FAILED && types.peek().is_some() {
                        continue;
                    }
                    unsafe { gpu.device.destroy_buffer(raw, None) };
                    return Err(e).context("map Vulkan memory");
                }
            }
        };
        if let Err(e) = unsafe { gpu.device.bind_buffer_memory(raw, memory, 0) } {
            unsafe {
                if !mapped.is_null() {
                    gpu.device.unmap_memory(memory);
                }
                gpu.device.destroy_buffer(raw, None);
                gpu.device.free_memory(memory, None)
            };
            return Err(e).context("bind Vulkan memory");
        }
        let local = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let inner = Arc::new(BufferInner {
            gpu,
            raw,
            memory,
            _allocation: allocation,
            mapped,
            coherent: flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
        });
        Ok(Self { inner, size, local })
    }
    // Fill an idle allocation while a different buffer is being submitted.
    // Commands retain their buffers, so an outstanding copy precludes unique access.
    pub(super) fn stage_exclusive(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        ensure!(
            self.mapped()
                && self.coherent()
                && offset
                    .checked_add(bytes.len())
                    .is_some_and(|end| end <= self.size),
            "invalid Vulkan staging write"
        );
        let inner = Arc::get_mut(&mut self.inner).context("Vulkan staging buffer still in use")?;
        // SAFETY: the coherent mapping is exclusive, in bounds, and never
        // exposed as a source slice. The next submit follows the host join.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), inner.mapped.add(offset), bytes.len()) };
        Ok(())
    }

    pub(crate) fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        let end = offset
            .checked_add(bytes.len())
            .context("Vulkan write overflow")?;
        ensure!(end <= self.size, "Vulkan buffer write out of bounds");
        if bytes.is_empty() {
            return Ok(());
        }
        if !self.inner.mapped.is_null() {
            let access = self
                .inner
                .gpu
                .access
                .lock()
                .map_err(|_| anyhow::anyhow!("Vulkan access mutex poisoned"))?;
            ensure!(!access.failed, "Vulkan queue submission previously failed");
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), self.inner.mapped.add(offset), bytes.len())
            };
            if !self.inner.coherent && !bytes.is_empty() {
                let r = [vk::MappedMemoryRange::default()
                    .memory(self.inner.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)];
                unsafe { self.inner.gpu.device.flush_mapped_memory_ranges(&r) }
                    .context("flush Vulkan buffer")?;
            }
            return Ok(());
        }
        let staging = Self::create(self.inner.gpu.clone(), bytes.len(), false, false, false)?;
        staging.write(0, bytes)?;
        let mut cmd = Command::create(self.inner.gpu.clone())?;
        cmd.host_barrier();
        cmd.copy(&staging, self, 0, offset, bytes.len())?;
        cmd.barrier();
        cmd.finish()?;
        submit_inner(&self.inner.gpu, &[&cmd])
    }
    fn mapped_read_guard(&self) -> Result<std::sync::MutexGuard<'_, QueueState>> {
        let access = self
            .inner
            .gpu
            .access
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan access mutex poisoned"))?;
        ensure!(!access.failed, "Vulkan queue submission previously failed");
        if !self.inner.coherent {
            let r = [vk::MappedMemoryRange::default()
                .memory(self.inner.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe { self.inner.gpu.device.invalidate_mapped_memory_ranges(&r) }
                .context("invalidate Vulkan buffer")?;
        }
        Ok(access)
    }

    /// The traversal shader overwrites the first half of the mapped gradient
    /// upload with one f32 delta per row. Consume it before the next upload.
    pub(super) fn add_traversal_delta(&self, pred: &mut [f32]) -> Result<()> {
        let ptr = self.inner.mapped.cast::<f32>();
        ensure!(
            !ptr.is_null() && ptr.is_aligned() && std::mem::size_of_val(pred) <= self.size,
            "invalid Vulkan traversal mapping"
        );
        let _guard = self.mapped_read_guard()?;
        // SAFETY: either upload format initializes at least one word per row. The fence
        // has completed and the guard excludes submissions and host writes.
        // Only this initialized prefix is borrowed, for the duration of the guard.
        let delta = unsafe { std::slice::from_raw_parts(ptr, pred.len()) };
        for (y, d) in pred.iter_mut().zip(delta) {
            *y += *d;
        }
        Ok(())
    }

    pub(crate) fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(dst.len())
            .context("Vulkan read overflow")?;
        ensure!(end <= self.size, "Vulkan buffer read out of bounds");
        if dst.is_empty() {
            return Ok(());
        }
        if !self.inner.mapped.is_null() {
            let _guard = self.mapped_read_guard()?;
            unsafe {
                ptr::copy_nonoverlapping(self.inner.mapped.add(offset), dst.as_mut_ptr(), dst.len())
            };
            return Ok(());
        }
        let staging = Self::create(self.inner.gpu.clone(), dst.len(), false, true, false)?;
        let mut cmd = Command::create(self.inner.gpu.clone())?;
        cmd.barrier();
        cmd.copy(self, &staging, offset, 0, dst.len())?;
        cmd.host_barrier();
        cmd.finish()?;
        submit_inner(&self.inner.gpu, &[&cmd])?;
        staging.read(0, dst)
    }
}
fn submit_inner(g: &Arc<GpuInner>, cmds: &[&Command]) -> Result<()> {
    ensure!(
        !cmds.is_empty() && cmds.iter().all(|c| c.finished && Arc::ptr_eq(g, &c.gpu)),
        "invalid Vulkan queue submission"
    );
    // Queue access is serialized through completion. A single reusable
    // fence also guards host access to persistent mappings on this queue.
    let mut guard = g
        .access
        .lock()
        .map_err(|_| anyhow::anyhow!("Vulkan access mutex poisoned"))?;
    let timing_enabled = g.timestamps.is_some();
    let submit_start = timing_enabled.then(Instant::now);
    let fence = reusable_fence(g, &mut guard)?;
    let raws: Vec<_> = cmds.iter().map(|c| c.raw).collect();
    let submit = [vk::SubmitInfo::default().command_buffers(&raws)];
    if let Err(e) = unsafe { g.device.queue_submit(g.queue, &submit, fence) } {
        retire_queues(g, &mut guard)?;
        return Err(e).context("submit Vulkan commands");
    }
    let submit_ns = submit_start.map_or(0, |t| t.elapsed().as_nanos());
    let wait_start = timing_enabled.then(Instant::now);
    if let Err(e) = wait_fence(g, fence) {
        retire_queues(g, &mut guard)?;
        return Err(e);
    }
    let wait_ns = wait_start.map_or(0, |t| t.elapsed().as_nanos());

    if let Some(support) = g.timestamps {
        eprintln!(
            "FB_VULKAN_TIMING host_submit_ns={} host_wait_ns={} command_count={}",
            submit_ns,
            wait_ns,
            cmds.len()
        );
        eprintln!("FB_VULKAN_TIMING queue_submits=1 lanes=1");
        for (command_index, command) in cmds.iter().enumerate() {
            report_command_timing(g, support, command, command_index, 0)?;
        }
    }
    Ok(())
}

fn reusable_fence(g: &GpuInner, guard: &mut QueueState) -> Result<vk::Fence> {
    ensure!(!guard.failed, "Vulkan queue submission previously failed");
    if let Some(fence) = guard.fence {
        unsafe { g.device.reset_fences(&[fence]) }.context("reset Vulkan fence")?;
        Ok(fence)
    } else {
        let fence = unsafe { g.device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .context("create Vulkan fence")?;
        guard.fence = Some(fence);
        Ok(fence)
    }
}

fn wait_fence(g: &GpuInner, fence: vk::Fence) -> Result<()> {
    unsafe { g.device.wait_for_fences(&[fence], true, u64::MAX) }
        .context("wait for Vulkan commands")
}

fn report_command_timing(
    g: &GpuInner,
    support: TimestampSupport,
    command: &Command,
    command_index: usize,
    queue_index: usize,
) -> Result<()> {
    if let Some(pool) = command.query_pool {
        let mut values = vec![0u64; command.timestamp_ops.len() * 2];
        if !values.is_empty() {
            unsafe {
                g.device
                    .get_query_pool_results(pool, 0, &mut values, vk::QueryResultFlags::TYPE_64)
            }
            .context("read Vulkan timestamp queries")?;
        }
        let mask = if support.valid_bits == 64 {
            u64::MAX
        } else {
            (1u64 << support.valid_bits) - 1
        };
        for op in &command.timestamp_ops {
            let start = values[op.first as usize];
            let end = values[op.last as usize];
            let ticks = end.wrapping_sub(start) & mask;
            let device_ns = ticks as f64 * f64::from(support.period_ns);
            eprintln!(
                "FB_VULKAN_TIMING command={} op={} entry={} device_ns={:.0}",
                command_index, op.kind, op.entry, device_ns
            );
            eprintln!(
                "FB_VULKAN_TIMING raw command={} queue={} op={} entry={} start_ticks={} end_ticks={} valid_bits={} period_ns={}",
                command_index, queue_index, op.kind, op.entry, start, end, support.valid_bits, support.period_ns
            );
        }
    }
    if command.timestamps_omitted != 0 {
        eprintln!(
            "FB_VULKAN_TIMING warning=query_capacity_exceeded capacity={} omitted_ops={}",
            TIMESTAMP_OPS, command.timestamps_omitted
        );
    }
    Ok(())
}

// A failed split submission may have signalled just one of the binary
// semaphores. Retire the queue state, drain outstanding work, and keep the
// handles alive until device teardown. Never recycle an uncertain signal.
fn retire_queues(g: &GpuInner, state: &mut QueueState) -> Result<()> {
    state.failed = true;
    unsafe { g.device.device_wait_idle() }.context("drain failed Vulkan queues")
}

fn submit_independent_inner(
    g: &Arc<GpuInner>,
    cmds: &[&Command],
    prefix: usize,
    width: usize,
    suffix: usize,
    requested_lanes: usize,
) -> Result<()> {
    ensure!(
        !cmds.is_empty() && cmds.iter().all(|c| c.finished && Arc::ptr_eq(g, &c.gpu)),
        "invalid Vulkan queue submission"
    );
    ensure!(
        width > 0
            && requested_lanes > 0
            && prefix.checked_add(suffix).is_some_and(|n| n <= cmds.len()),
        "invalid Vulkan independent command ranges"
    );
    let middle = cmds.len() - prefix - suffix;
    ensure!(middle % width == 0, "invalid Vulkan block grouping");
    let group_count = middle / width;
    let lanes = requested_lanes.min(g.queue_count).min(group_count.max(1));
    if lanes <= 1 {
        return submit_inner(g, cmds);
    }
    let mut guard = g
        .access
        .lock()
        .map_err(|_| anyhow::anyhow!("Vulkan access mutex poisoned"))?;
    ensure!(
        g.queue_sync.len() >= lanes - 1 && g.secondary_queues.len() >= lanes - 1,
        "Vulkan queue synchronization is unavailable"
    );
    let queue_for = |i: usize| {
        if i < prefix || i >= cmds.len() - suffix {
            0
        } else {
            ((i - prefix) / width) % lanes
        }
    };
    let prefix_cmds: Vec<_> = cmds[..prefix].iter().map(|c| c.raw).collect();
    let mut lane_cmds = vec![Vec::new(); lanes];
    for (group, start) in (prefix..prefix + middle).step_by(width).enumerate() {
        let lane = group % lanes;
        lane_cmds[lane].extend(cmds[start..start + width].iter().map(|cmd| cmd.raw));
    }
    let suffix_cmds: Vec<_> = cmds[cmds.len() - suffix..].iter().map(|c| c.raw).collect();
    let timing_enabled = g.timestamps.is_some();
    let submit_start = timing_enabled.then(Instant::now);
    let fence = reusable_fence(g, &mut guard)?;
    let ready: Vec<_> = g.queue_sync[..lanes - 1].iter().map(|p| p.0).collect();
    let done: Vec<_> = g.queue_sync[..lanes - 1].iter().map(|p| p.1).collect();
    let all_commands = [vk::PipelineStageFlags::ALL_COMMANDS; 8];
    let primary_batches = [
        vk::SubmitInfo::default()
            .command_buffers(&prefix_cmds)
            .signal_semaphores(&ready),
        vk::SubmitInfo::default().command_buffers(&lane_cmds[0]),
    ];
    let mut submit_count = 1usize;
    let mut submit_result = unsafe {
        g.device
            .queue_submit(g.queue, &primary_batches, vk::Fence::null())
    };
    for lane in 1..lanes {
        if submit_result.is_err() {
            break;
        }
        let one_ready = [ready[lane - 1]];
        let one_done = [done[lane - 1]];
        let one_wait = [vk::PipelineStageFlags::ALL_COMMANDS];
        let secondary = [vk::SubmitInfo::default()
            .wait_semaphores(&one_ready)
            .wait_dst_stage_mask(&one_wait)
            .command_buffers(&lane_cmds[lane])
            .signal_semaphores(&one_done)];
        submit_result = unsafe {
            g.device
                .queue_submit(g.secondary_queues[lane - 1], &secondary, vk::Fence::null())
        };
        submit_count += 1;
    }
    if submit_result.is_ok() {
        let join = [vk::SubmitInfo::default()
            .wait_semaphores(&done)
            .wait_dst_stage_mask(&all_commands[..lanes - 1])
            .command_buffers(&suffix_cmds)];
        submit_result = unsafe { g.device.queue_submit(g.queue, &join, fence) };
        submit_count += 1;
    }
    if let Err(e) = submit_result {
        retire_queues(g, &mut guard)?;
        return Err(e).context("submit independent Vulkan commands");
    }
    let submit_ns = submit_start.map_or(0, |t| t.elapsed().as_nanos());
    let wait_start = timing_enabled.then(Instant::now);
    if let Err(e) = wait_fence(g, fence) {
        retire_queues(g, &mut guard)?;
        return Err(e);
    }
    let wait_ns = wait_start.map_or(0, |t| t.elapsed().as_nanos());
    if let Some(support) = g.timestamps {
        eprintln!(
            "FB_VULKAN_TIMING host_submit_ns={} host_wait_ns={} command_count={}",
            submit_ns,
            wait_ns,
            cmds.len()
        );
        eprintln!(
            "FB_VULKAN_TIMING queue_submits={} lanes={} prefix_commands={} group_width={} suffix_commands={}",
            submit_count, lanes, prefix, width, suffix
        );
        for (i, command) in cmds.iter().enumerate() {
            report_command_timing(g, support, command, i, queue_for(i))?;
        }
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct Program(Arc<ProgramInner>);
struct ProgramInner {
    gpu: Arc<GpuInner>,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: usize,
    stripe_constants: bool,
    entry: Option<String>,
}

impl Drop for ProgramInner {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_pipeline(self.pipeline, None);
            self.gpu
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.gpu
                .device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
impl Program {
    fn create(gpu: Arc<GpuInner>, spv: &[u8], entry: &str, bindings: usize) -> Result<Self> {
        ensure!(
            !spv.is_empty() && spv.len() % 4 == 0,
            "SPIR-V must be nonempty and word aligned"
        );
        ensure!(
            bindings <= gpu.storage_bindings as usize,
            "Vulkan program {entry} needs {bindings} storage buffer bindings, limit is {}",
            gpu.storage_bindings
        );
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spv)).context("read SPIR-V")?;
        let module = unsafe {
            gpu.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
        }
        .context("create Vulkan shader module")?;
        let name = match CString::new(entry) {
            Ok(s) => s,
            Err(e) => {
                unsafe { gpu.device.destroy_shader_module(module, None) };
                return Err(e).context("shader entry contains NUL");
            }
        };
        let binds: Vec<_> = (0..bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let sl = match unsafe {
            gpu.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds),
                None,
            )
        } {
            Ok(x) => x,
            Err(e) => {
                unsafe { gpu.device.destroy_shader_module(module, None) };
                return Err(e).context("create descriptor layout");
            }
        };
        let pls = [sl];
        let push_constants = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8)];
        let pl = match unsafe {
            gpu.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&pls)
                    .push_constant_ranges(if bindings == 8 { &push_constants } else { &[] }),
                None,
            )
        } {
            Ok(x) => x,
            Err(e) => {
                unsafe {
                    gpu.device.destroy_descriptor_set_layout(sl, None);
                    gpu.device.destroy_shader_module(module, None)
                };
                return Err(e).context("create pipeline layout");
            }
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&name);
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pl)];
        let pipeline = match unsafe {
            gpu.device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
        } {
            Ok(mut xs) => xs.remove(0),
            Err((_, e)) => {
                unsafe {
                    gpu.device.destroy_pipeline_layout(pl, None);
                    gpu.device.destroy_descriptor_set_layout(sl, None);
                    gpu.device.destroy_shader_module(module, None)
                };
                return Err(e).context("create compute pipeline");
            }
        };
        unsafe { gpu.device.destroy_shader_module(module, None) };
        let stripe_constants = bindings == 8;
        let entry = gpu.timestamps.map(|_| entry.to_owned());
        Ok(Self(Arc::new(ProgramInner {
            gpu,
            set_layout: sl,
            pipeline_layout: pl,
            pipeline,
            bindings,
            stripe_constants,
            entry,
        })))
    }
}

pub(crate) struct Command {
    gpu: Arc<GpuInner>,
    pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    raw: vk::CommandBuffer,
    finished: bool,
    buffers: Vec<Buffer>,
    programs: Vec<Program>,
    sets: u32,
    query_pool: Option<vk::QueryPool>,
    timestamp_ops: Vec<TimestampOp>,
    timestamps_omitted: usize,
}

// Staging is packed in selection order. Destination slots can arrive in
// any order, but each must own one disjoint, full column.
fn column_regions(
    regions: &mut [vk::BufferCopy],
    slots: &[usize],
    stride: usize,
    src_bytes: usize,
    dst_bytes: usize,
) -> Result<()> {
    ensure!(
        stride != 0 && stride % 4 == 0 && !slots.is_empty() && slots.len() == regions.len(),
        "invalid Vulkan column copy layout"
    );
    ensure!(
        slots.len() <= src_bytes / stride && u32::try_from(slots.len()).is_ok(),
        "Vulkan column staging overflow"
    );
    let capacity = dst_bytes / stride;
    for (i, (region, &slot)) in regions.iter_mut().zip(slots).enumerate() {
        ensure!(slot < capacity, "Vulkan column destination out of bounds");
        *region = vk::BufferCopy::default()
            .src_offset((i * stride) as u64)
            .dst_offset((slot * stride) as u64)
            .size(stride as u64);
    }
    if !slots.is_sorted() {
        regions.sort_unstable_by_key(|r| r.dst_offset);
    }
    ensure!(
        regions
            .windows(2)
            .all(|w| w[0].dst_offset != w[1].dst_offset),
        "overlapping Vulkan column destinations"
    );
    Ok(())
}

impl Command {
    fn create(gpu: Arc<GpuInner>) -> Result<Self> {
        let pool = unsafe {
            gpu.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )
        }
        .context("create command pool")?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(STORAGE_DESCRIPTORS)];
        let descriptor_pool = match unsafe {
            gpu.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(COMMAND_SETS)
                    .pool_sizes(&sizes),
                None,
            )
        } {
            Ok(x) => x,
            Err(e) => {
                unsafe { gpu.device.destroy_command_pool(pool, None) };
                return Err(e).context("create descriptor pool");
            }
        };
        let raw = match unsafe {
            gpu.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(mut x) => x.remove(0),
            Err(e) => {
                unsafe {
                    gpu.device.destroy_descriptor_pool(descriptor_pool, None);
                    gpu.device.destroy_command_pool(pool, None)
                };
                return Err(e).context("allocate command buffer");
            }
        };
        if let Err(e) = unsafe {
            gpu.device
                .begin_command_buffer(raw, &vk::CommandBufferBeginInfo::default())
        } {
            unsafe {
                gpu.device.destroy_descriptor_pool(descriptor_pool, None);
                gpu.device.destroy_command_pool(pool, None)
            };
            return Err(e).context("begin command buffer");
        }
        let query_pool = if gpu.timestamps.is_some() {
            match unsafe {
                gpu.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count((TIMESTAMP_OPS * 2) as u32),
                    None,
                )
            } {
                Ok(pool) => Some(pool),
                Err(e) => {
                    unsafe {
                        gpu.device.destroy_descriptor_pool(descriptor_pool, None);
                        gpu.device.destroy_command_pool(pool, None);
                    }
                    return Err(e).context("create Vulkan timestamp query pool");
                }
            }
        } else {
            None
        };
        if let Some(query_pool) = query_pool {
            // Recorded into the command buffer so every cached resubmission
            // resets these exact queries after the previous fence completed.
            unsafe {
                gpu.device
                    .cmd_reset_query_pool(raw, query_pool, 0, (TIMESTAMP_OPS * 2) as u32)
            };
        }
        Ok(Self {
            gpu,
            pool,
            descriptor_pool,
            raw,
            finished: false,
            buffers: Vec::new(),
            programs: Vec::new(),
            sets: 0,
            query_pool,
            timestamp_ops: Vec::new(),
            timestamps_omitted: 0,
        })
    }

    fn timestamp_begin(&mut self, kind: &'static str) -> Option<TimestampOp> {
        let pool = self.query_pool?;
        if self.timestamp_ops.len() >= TIMESTAMP_OPS {
            self.timestamps_omitted += 1;
            return None;
        }
        let first = (self.timestamp_ops.len() * 2) as u32;
        unsafe {
            self.gpu.device.cmd_write_timestamp(
                self.raw,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                pool,
                first,
            )
        };
        // Avoid allocating or cloning strings unless timestamp queries are active.
        let entry = if kind != "dispatch" {
            kind.to_owned()
        } else {
            self.programs
                .last()
                .and_then(|program| program.0.entry.as_deref())
                .map(str::to_owned)
                .unwrap_or_else(|| "unbound".to_owned())
        };
        Some(TimestampOp {
            first,
            last: first + 1,
            kind,
            entry,
        })
    }

    fn timestamp_end(&mut self, op: Option<TimestampOp>) {
        let Some(op) = op else { return };
        let pool = self.query_pool.expect("timestamp op requires query pool");
        unsafe {
            self.gpu.device.cmd_write_timestamp(
                self.raw,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                pool,
                op.last,
            )
        };
        self.timestamp_ops.push(op);
    }
    pub(crate) fn bind(&mut self, p: &Program, buffers: &[&Buffer]) -> Result<()> {
        ensure!(!self.finished, "Vulkan command is already finished");
        ensure!(
            Arc::ptr_eq(&self.gpu, &p.0.gpu),
            "program belongs to another device"
        );
        ensure!(buffers.len() == p.0.bindings, "descriptor count mismatch");
        ensure!(self.sets < COMMAND_SETS, "descriptor set limit exceeded");
        let layouts = [p.0.set_layout];
        let sets = unsafe {
            self.gpu.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&layouts),
            )
        }
        .context("allocate descriptor set")?;
        let set = sets[0];
        for (i, b) in buffers.iter().enumerate() {
            ensure!(
                Arc::ptr_eq(&self.gpu, &b.inner.gpu),
                "buffer belongs to another device"
            );
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(b.inner.raw)
                .offset(0)
                .range(b.size as u64)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info)];
            unsafe { self.gpu.device.update_descriptor_sets(&write, &[]) };
            self.buffers.push((*b).clone());
        }
        unsafe {
            self.gpu.device.cmd_bind_pipeline(
                self.raw,
                vk::PipelineBindPoint::COMPUTE,
                p.0.pipeline,
            );
            self.gpu.device.cmd_bind_descriptor_sets(
                self.raw,
                vk::PipelineBindPoint::COMPUTE,
                p.0.pipeline_layout,
                0,
                &[set],
                &[],
            );
        }
        self.programs.push(p.clone());
        self.sets += 1;
        Ok(())
    }
    pub(crate) fn bind_stripe(
        &mut self,
        p: &Program,
        buffers: &[&Buffer],
        lane: u32,
        lanes: u32,
    ) -> Result<()> {
        ensure!(lanes > 0 && lane < lanes, "invalid Vulkan command stripe");
        ensure!(
            p.0.stripe_constants,
            "pipeline has no stripe push-constant range"
        );
        self.bind(p, buffers)?;
        let values = [lane, lanes];
        unsafe {
            self.gpu.device.cmd_push_constants(
                self.raw,
                p.0.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&values),
            )
        };
        Ok(())
    }
    pub(crate) fn dispatch(&mut self, g: [u32; 3]) -> Result<()> {
        ensure!(
            !self.finished && g.iter().all(|&x| x > 0),
            "invalid Vulkan dispatch"
        );
        let timing = self.timestamp_begin("dispatch");
        unsafe { self.gpu.device.cmd_dispatch(self.raw, g[0], g[1], g[2]) };
        self.timestamp_end(timing);
        Ok(())
    }
    // Record a word fill for the initial margin prefix. The label copy in
    // the same command writes only the disjoint suffix.
    pub(super) fn fill_prefix(&mut self, b: &Buffer, bytes: usize, word: u32) -> Result<()> {
        ensure!(
            !self.finished && Arc::ptr_eq(&self.gpu, &b.inner.gpu),
            "invalid Vulkan fill buffer"
        );
        ensure!(
            bytes > 0 && bytes % 4 == 0 && bytes <= b.size,
            "invalid Vulkan fill size"
        );
        // All buffers have TRANSFER_DST usage. Retain the destination through
        // completion just as copy_regions retains its source and destination.
        unsafe {
            self.gpu
                .device
                .cmd_fill_buffer(self.raw, b.inner.raw, 0, bytes as u64, word)
        };
        self.buffers.push(b.clone());
        Ok(())
    }

    pub(crate) fn clear_counter(&mut self, b: &Buffer) -> Result<()> {
        self.fill_prefix(b, 4, 0)
    }
    pub(crate) fn indirect(&mut self, b: &Buffer, offset: usize) -> Result<()> {
        ensure!(
            !self.finished && Arc::ptr_eq(&self.gpu, &b.inner.gpu),
            "invalid Vulkan indirect buffer"
        );
        ensure!(
            offset % 4 == 0 && offset.checked_add(12).is_some_and(|x| x <= b.size),
            "indirect command out of bounds"
        );
        let timing = self.timestamp_begin("indirect");
        unsafe {
            self.gpu
                .device
                .cmd_dispatch_indirect(self.raw, b.inner.raw, offset as u64)
        };
        self.timestamp_end(timing);
        self.buffers.push(b.clone());
        Ok(())
    }
    pub(crate) fn copy(
        &mut self,
        src: &Buffer,
        dst: &Buffer,
        so: usize,
        doff: usize,
        len: usize,
    ) -> Result<()> {
        ensure!(
            len > 0
                && so.checked_add(len).is_some_and(|x| x <= src.size)
                && doff.checked_add(len).is_some_and(|x| x <= dst.size),
            "Vulkan copy out of bounds"
        );
        let region = [vk::BufferCopy::default()
            .src_offset(so as u64)
            .dst_offset(doff as u64)
            .size(len as u64)];
        self.copy_regions(src, dst, &region)
    }

    pub(super) fn copy_columns(
        &mut self,
        src: &Buffer,
        dst: &Buffer,
        slots: &[usize],
        stride: usize,
    ) -> Result<()> {
        ensure!(!src.same(dst), "aliased Vulkan column copy buffers");
        // Ordinary staging holds at most two groups. Reused metadata can
        // hold a larger batch for short columns.
        let mut inline = [vk::BufferCopy::default(); 2 * super::REUSE_COLUMNS];
        let mut spill;
        let regions = if slots.len() <= inline.len() {
            &mut inline[..slots.len()]
        } else {
            spill = vec![vk::BufferCopy::default(); slots.len()];
            spill.as_mut_slice()
        };
        column_regions(regions, slots, stride, src.size, dst.size)?;
        self.copy_regions(src, dst, regions)
    }

    fn copy_regions(
        &mut self,
        src: &Buffer,
        dst: &Buffer,
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        ensure!(
            !self.finished
                && Arc::ptr_eq(&self.gpu, &src.inner.gpu)
                && Arc::ptr_eq(&self.gpu, &dst.inner.gpu),
            "invalid Vulkan copy buffers"
        );
        let timing = self.timestamp_begin("copy");
        unsafe {
            self.gpu
                .device
                .cmd_copy_buffer(self.raw, src.inner.raw, dst.inner.raw, regions)
        };
        self.timestamp_end(timing);
        self.buffers.push(src.clone());
        self.buffers.push(dst.clone());
        Ok(())
    }
    pub(crate) fn barrier(&mut self) {
        let m = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.raw,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &m,
                &[],
                &[],
            )
        };
    }
    pub(crate) fn host_barrier(&mut self) {
        let m = [vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::HOST_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::SHADER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::HOST_READ
                    | vk::AccessFlags::HOST_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            )];
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.raw,
                vk::PipelineStageFlags::HOST
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &m,
                &[],
                &[],
            )
        };
    }
    pub(crate) fn finish(&mut self) -> Result<()> {
        ensure!(!self.finished, "command already finished");
        unsafe { self.gpu.device.end_command_buffer(self.raw) }
            .context("end Vulkan command buffer")?;
        self.finished = true;
        Ok(())
    }
}
impl Drop for Command {
    fn drop(&mut self) {
        unsafe {
            if let Some(pool) = self.query_pool {
                self.gpu.device.destroy_query_pool(pool, None);
            }
            self.gpu
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod limit_tests {
    use super::*;

    #[test]
    fn column_copies_preserve_staging_order_for_sparse_slots() {
        let mut regions = [vk::BufferCopy::default(); 3];
        column_regions(&mut regions, &[5, 0, 3], 12, 36, 72).unwrap();
        assert_eq!(
            regions.map(|r| (r.src_offset, r.dst_offset, r.size)),
            [(12, 0, 12), (24, 36, 12), (0, 60, 12)]
        );
        column_regions(&mut regions[..1], &[2], 4, 4, 12).unwrap();
        assert_eq!(regions[0].dst_offset, 8);
    }

    #[test]
    fn column_copies_reject_overlap_and_invalid_ranges() {
        let valid = |slots: &[usize], stride, src, dst| {
            let mut regions = vec![vk::BufferCopy::default(); slots.len()];
            column_regions(&mut regions, slots, stride, src, dst).is_ok()
        };
        assert!(!valid(&[], 4, 4, 4));
        assert!(!valid(&[1, 0, 1], 4, 12, 12));
        assert!(!valid(&[0, 1], 4, 7, 8));
        assert!(!valid(&[1], 4, 4, 7));
        assert!(!valid(&[usize::MAX], 4, 4, usize::MAX));
        assert!(!valid(&[0], 0, 4, 4));
        assert!(!valid(&[0], 3, 4, 4));
    }

    #[test]
    fn histogram_warnings_are_once_per_device_and_reason() {
        let seen = AtomicUsize::new(0);
        for reason in [
            HistogramFallback::MappedColumns,
            HistogramFallback::ExactCapacity,
            HistogramFallback::Streaming,
            HistogramFallback::FullTerminal,
        ] {
            assert!(reason.first(&seen));
            assert!(!reason.first(&seen));
            assert!(reason.first(&AtomicUsize::new(0)));
        }
        seen.store(0, Ordering::Relaxed);
        assert!(HistogramFallback::FullTerminal.first(&seen));
    }

    #[test]
    fn optional_allocations_only_recover_from_resource_limits() {
        let budget = Arc::new(AllocationBudget::new(8, 1));
        assert!(allocation_unavailable(&budget.reserve(9).err().unwrap()));
        let _live = budget.reserve(4).unwrap();
        assert!(allocation_unavailable(&budget.reserve(1).err().unwrap()));
        let driver = |code: vk::Result| anyhow::Error::new(code).context("allocate Vulkan memory");
        let attempt = |code| optional_allocation::<()>(Err(driver(code)));
        for code in [
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            vk::Result::ERROR_OUT_OF_POOL_MEMORY,
            vk::Result::ERROR_MEMORY_MAP_FAILED,
        ] {
            assert!(attempt(code).unwrap().is_none());
        }
        let lost = attempt(vk::Result::ERROR_DEVICE_LOST).unwrap_err();
        assert_eq!(
            lost.downcast_ref::<vk::Result>(),
            Some(&vk::Result::ERROR_DEVICE_LOST)
        );
        assert!(optional_allocation::<()>(Err(anyhow::anyhow!("unknown failure"))).is_err());
    }

    #[test]
    fn allocation_slots_follow_the_last_owner_per_device() {
        let budget = Arc::new(AllocationBudget::new(64, 1));
        let other = Arc::new(AllocationBudget::new(64, 1));
        let first = Arc::new(budget.reserve(16).unwrap());
        let retained = first.clone();
        drop(first);
        assert!(budget.reserve(1).is_err());
        let independent = other.reserve(64).unwrap();
        assert_eq!(budget.live.load(Ordering::Relaxed), 16);
        drop(retained);
        assert_eq!(budget.allocations.load(Ordering::Relaxed), 0);
        assert_eq!(budget.live.load(Ordering::Relaxed), 0);
        assert!(budget.reserve(64).is_ok());
        assert!(other.reserve(1).is_err());
        drop(independent);
    }

    #[test]
    fn failed_reservations_and_setup_release_their_charges() {
        fn failed_setup(budget: &Arc<AllocationBudget>) -> Result<()> {
            let _allocation = budget.reserve(24)?;
            bail!("simulated setup failure")
        }

        let budget = Arc::new(AllocationBudget::new(32, 2));
        let _live = budget.reserve(8).unwrap();
        assert!(budget.reserve(25).is_err());
        assert!(budget.reserve(u64::MAX).is_err());
        assert_eq!(budget.peak.load(Ordering::Relaxed), 8);
        assert!(failed_setup(&budget).is_err());
        assert_eq!(budget.allocations.load(Ordering::Relaxed), 1);
        assert_eq!(budget.live.load(Ordering::Relaxed), 8);
        assert_eq!(budget.peak.load(Ordering::Relaxed), 32);
        assert!(budget.reserve(24).is_ok());
    }

    #[test]
    fn storage_bindings_obey_stage_set_and_pool_limits() {
        for (stage, set, resources, expected) in [
            (4, 8, 16, 4),
            (8, 5, 16, 5),
            (8, 8, 7, 7),
            (8, 8, 8, 8),
            (512, 512, 512, STORAGE_DESCRIPTORS),
        ] {
            let limits = vk::PhysicalDeviceLimits {
                max_per_stage_descriptor_storage_buffers: stage,
                max_descriptor_set_storage_buffers: set,
                max_per_stage_resources: resources,
                ..Default::default()
            };
            assert_eq!(storage_binding_limit(&limits), expected);
        }
    }
}
