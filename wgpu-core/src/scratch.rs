use alloc::{
    boxed::Box,
    sync::{Arc, Weak},
};

use wgt::BufferUses;

use crate::device::{Device, DeviceError};
use crate::{hal_label, resource_log};

/// Holds the device weakly, as the device holds one in [`SharedScratch`].
/// The device destroys that one in its `Drop`.
#[derive(Debug)]
pub struct ScratchBuffer {
    raw: Option<Box<dyn hal::DynBuffer>>,
    size: wgt::BufferAddress,
    device: Weak<Device>,
}

impl ScratchBuffer {
    pub(crate) fn new(device: &Arc<Device>, size: wgt::BufferSize) -> Result<Self, DeviceError> {
        let (raw, _) = unsafe {
            device
                .raw()
                .create_buffer(&hal::BufferDescriptor {
                    label: hal_label(Some("(wgpu) scratch buffer"), device.instance_flags),
                    size: size.get(),
                    usage: BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
                    // Long-lived since it is shared between builds.
                    memory_flags: hal::MemoryFlags::empty(),
                })
                .map_err(DeviceError::from_hal)?
        };
        Ok(Self {
            raw: Some(raw),
            size: size.get(),
            device: Arc::downgrade(device),
        })
    }

    pub(crate) fn raw(&self) -> &dyn hal::DynBuffer {
        self.raw
            .as_deref()
            .expect("a scratch buffer is only destroyed with its device")
    }
}

impl Drop for ScratchBuffer {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else {
            return;
        };
        resource_log!("Destroy raw ScratchBuffer");
        match self.device.upgrade() {
            Some(device) => unsafe { device.raw().destroy_buffer(raw) },
            None => log::error!("Leaking a scratch buffer dropped after its device"),
        }
    }
}

/// Submissions without a build using more than a quarter of the shared buffer
/// after which the next build shrinks it. Counted in submissions, not builds,
/// so that small builds between two large ones do not shrink it.
const SHRINK_AFTER_SUBMISSIONS: u64 = 1 << 16;

/// Returns `None` to reuse the current buffer, or the size of a new one.
fn plan(current: Option<u64>, needed: u64, now: u64, last_large: &mut u64) -> Option<u64> {
    if let Some(current) = current.filter(|&c| c >= needed) {
        if needed.saturating_mul(4) > current {
            *last_large = now;
        }
        if now.saturating_sub(*last_large) < SHRINK_AFTER_SUBMISSIONS {
            return None;
        }
    }
    let grown = match current {
        Some(c) if c < needed => c.saturating_add(c / 4),
        _ => 0,
    };
    *last_large = now;
    Some(
        needed
            .max(grown)
            .checked_next_multiple_of(SIZE_GRANULARITY)
            .unwrap_or(needed),
    )
}

/// Submissions without any build after which the shared buffer is freed.
const RELEASE_UNUSED_AFTER_SUBMISSIONS: u64 = 1 << 10;

fn unused(last_used: u64, now: u64) -> bool {
    now.saturating_sub(last_used) >= RELEASE_UNUSED_AFTER_SUBMISSIONS
}

const SIZE_GRANULARITY: wgt::BufferAddress = 1 << 20;

/// The scratch buffer shared by all acceleration structure builds of a device,
/// instead of one buffer per build.
///
/// Every build starts with a scratch to scratch barrier, and command buffers
/// execute in submission order on the single queue, so builds never overlap
/// on it. Each build keeps an `Arc` in its temporary resources, so a replaced
/// buffer lives until its last submission is done.
#[derive(Debug, Default)]
pub(crate) struct SharedScratch {
    buffer: Option<Arc<ScratchBuffer>>,
    last_large: u64,
    last_used: u64,
}

impl SharedScratch {
    pub(crate) fn get(
        &mut self,
        device: &Arc<Device>,
        size: wgt::BufferSize,
    ) -> Result<Arc<ScratchBuffer>, DeviceError> {
        let now = device
            .last_successful_submission_index
            .load(core::sync::atomic::Ordering::Acquire);
        self.last_used = now;
        let current = self.buffer.as_ref().map(|b| b.size);
        let Some(new_size) = plan(current, size.get(), now, &mut self.last_large) else {
            return Ok(self.buffer.clone().expect("a buffer to reuse"));
        };
        let new_size = wgt::BufferSize::new(new_size).unwrap_or(size);
        self.buffer = None;
        log::debug!(
            "Acceleration structure build scratch: {} bytes for a build of {}",
            new_size.get(),
            size.get()
        );
        let buffer = Arc::new(ScratchBuffer::new(device, new_size)?);
        self.buffer = Some(buffer.clone());
        Ok(buffer)
    }

    /// The caller drops the returned buffer after releasing the lock.
    #[must_use]
    pub(crate) fn take_unused(&mut self, now: u64) -> Option<Arc<ScratchBuffer>> {
        if unused(self.last_used, now) {
            self.buffer.take()
        } else {
            None
        }
    }

    #[must_use]
    pub(crate) fn release(&mut self) -> Option<Arc<ScratchBuffer>> {
        self.buffer.take()
    }

    /// Called from `Device::drop`, when the buffer can no longer upgrade its
    /// weak reference to the device.
    pub(crate) fn destroy(&mut self, device: &dyn hal::DynDevice) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        match Arc::try_unwrap(buffer) {
            Ok(mut buffer) => {
                if let Some(raw) = buffer.raw.take() {
                    resource_log!("Destroy raw ScratchBuffer");
                    unsafe { device.destroy_buffer(raw) };
                }
            }
            Err(_) => log::error!("Leaking a scratch buffer still in use when its device dropped"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{plan, unused, RELEASE_UNUSED_AFTER_SUBMISSIONS, SHRINK_AFTER_SUBMISSIONS};

    const MB: u64 = 1 << 20;

    #[test]
    fn first_build_allocates_rounded_up() {
        let mut last = 0;
        assert_eq!(plan(None, 1, 0, &mut last), Some(MB));
        assert_eq!(plan(None, 3 * MB + 1, 0, &mut last), Some(4 * MB));
    }

    #[test]
    fn builds_that_fit_reuse() {
        let mut last = 0;
        for now in 0..1000 {
            assert_eq!(plan(Some(8 * MB), 8 * MB, now, &mut last), None);
            assert_eq!(plan(Some(8 * MB), MB, now, &mut last), None);
        }
    }

    #[test]
    fn grows_by_a_quarter_at_least() {
        let mut last = 0;
        assert_eq!(plan(Some(100 * MB), 101 * MB, 5, &mut last), Some(125 * MB));
        assert_eq!(plan(Some(100 * MB), 200 * MB, 5, &mut last), Some(200 * MB));
        assert_eq!(last, 5);
    }

    #[test]
    fn shrinks_only_after_a_long_run_of_small_builds() {
        let mut last = 0;
        // a large build at submission 10, then only small ones
        assert_eq!(plan(Some(64 * MB), 60 * MB, 10, &mut last), None);
        let end = 10 + SHRINK_AFTER_SUBMISSIONS;
        assert_eq!(plan(Some(64 * MB), MB, end - 1, &mut last), None);
        assert_eq!(plan(Some(64 * MB), MB, end, &mut last), Some(MB));
    }

    #[test]
    fn freed_once_no_build_used_it_for_a_while() {
        assert!(!unused(100, 100));
        assert!(!unused(100, 99 + RELEASE_UNUSED_AFTER_SUBMISSIONS));
        assert!(unused(100, 100 + RELEASE_UNUSED_AFTER_SUBMISSIONS));
        // a submission index read before the build's own one
        assert!(!unused(100, 50));
    }

    #[test]
    fn a_large_build_now_and_then_keeps_the_buffer() {
        let mut last = 0;
        let mut now = 0;
        for _ in 0..10 {
            assert_eq!(plan(Some(64 * MB), 60 * MB, now, &mut last), None);
            for _ in 0..1000 {
                now += 30;
                assert_eq!(plan(Some(64 * MB), MB, now, &mut last), None);
            }
        }
    }
}
