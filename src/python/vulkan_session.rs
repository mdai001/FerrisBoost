//! Optional one-device cache owned by a Python training scope. Dataset state,
//! command buffers, column caches and descriptor sets never cross fits.
use super::vulkan_hist::gpu::{Gpu, Info};
use anyhow::{ensure, Context, Result};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::{Arc, Mutex};

#[derive(PartialEq)]
struct Key {
    ids: ([u8; 16], [u8; 16]),
    index: usize,
    budget: usize,
    capacity: usize,
    auto_blocks: bool,
    settings: [Option<std::ffi::OsString>; 4],
}

type Device = (Key, Arc<Gpu>);

#[derive(Default)]
struct State {
    busy: bool,
    closed: bool,
    idle: Option<Device>,
}

#[pyclass(name = "_VulkanTrainingSession", frozen)]
pub(super) struct Session {
    pid: u32,
    state: Arc<Mutex<State>>,
}

#[pymethods]
impl Session {
    #[new]
    fn new() -> Self {
        Self {
            pid: std::process::id(),
            state: Arc::default(),
        }
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let mut state = self.lock()?;
        if state.busy {
            return Err(PyRuntimeError::new_err("Vulkan training in progress"));
        }
        state.closed = true;
        let idle = state.idle.take();
        drop(state);
        if let Some((_, gpu)) = idle {
            py.detach(move || gpu.close_session())
                .map_err(super::to_py_err)?;
        }
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            // Only the parent may destroy an inherited driver's objects.
            std::mem::forget(std::mem::take(&mut self.state));
        }
    }
}

impl Session {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, State>> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "Cannot reuse Vulkan training session after fork",
            ));
        }
        self.state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Vulkan training session poisoned"))
    }
    pub(super) fn begin(&self) -> PyResult<Fit> {
        let mut state = self.lock()?;
        if state.closed || state.busy {
            return Err(PyRuntimeError::new_err(
                "Vulkan training session closed or busy",
            ));
        }
        state.busy = true;
        Ok(Fit {
            owner: self.state.clone(),
            device: Mutex::new(state.idle.take()),
        })
    }
}

pub(super) struct Fit {
    owner: Arc<Mutex<State>>,
    device: Mutex<Option<Device>>,
}

impl Fit {
    pub(super) fn open(
        &self,
        info: Info,
        budget: Option<usize>,
        capacity: usize,
        auto_blocks: bool,
    ) -> Result<Arc<Gpu>> {
        let key = Key {
            ids: info.device_ids(),
            index: info.index,
            budget: budget.unwrap_or(info.budget),
            capacity,
            auto_blocks,
            settings: [
                "FB_VULKAN_QUEUES",
                "FB_VULKAN_COMPUTE_FAMILY",
                "FB_VULKAN_DUAL",
                "FB_VULKAN_TIMESTAMPS",
            ]
            .map(std::env::var_os),
        };
        let mut slot = self
            .device
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan training device poisoned"))?;
        let cached = match slot.take() {
            Some((old, gpu)) if old == key && key.ids.0 != [0; 16] && key.ids.1 != [0; 16] => {
                Some(gpu)
            }
            Some((_, gpu)) => {
                gpu.close_session()?;
                None
            }
            None => None,
        };
        let reused = cached.is_some();
        let mut gpu = match cached {
            Some(gpu) => gpu,
            None => Gpu::training(info, budget, capacity, auto_blocks)?,
        };
        Arc::get_mut(&mut gpu)
            .context("Vulkan training device is still in use")?
            .prepare_session()?;
        if std::env::var("FB_VULKAN_PROFILE").is_ok_and(|v| v == "1") {
            eprintln!("vk_profile training_device_reused={reused}");
        }
        *slot = Some((key, gpu.clone()));
        Ok(gpu)
    }

    pub(super) fn finish(&self, success: bool) -> Result<()> {
        let Some((key, mut gpu)) = self
            .device
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan training device poisoned"))?
            .take()
        else {
            return Ok(());
        };
        if success {
            Arc::get_mut(&mut gpu)
                .context("Vulkan training device still borrowed")?
                .prepare_session()?;
            let mut state = self
                .owner
                .lock()
                .map_err(|_| anyhow::anyhow!("Vulkan training session poisoned"))?;
            ensure!(
                state.busy && !state.closed,
                "Vulkan training session lost its owner"
            );
            state.idle = Some((key, gpu));
        }
        Ok(())
    }
}

impl Drop for Fit {
    fn drop(&mut self) {
        // Early returns discard the borrowed device. A successful fit has
        // already returned its sole reference explicitly.
        if let Some(device) = self
            .device
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            // Failure while constructing the source or validating the input.
            // No training result exists. Preserve that first exception.
            Python::try_attach(move |py| py.detach(move || drop(device)));
        }
        if let Ok(mut state) = self.owner.lock() {
            state.busy = false;
        }
    }
}
