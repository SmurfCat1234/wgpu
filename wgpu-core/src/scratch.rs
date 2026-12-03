use alloc::{boxed::Box, sync::Arc};
use core::mem::ManuallyDrop;

use wgt::BufferUses;

use crate::device::{Device, DeviceError};
use crate::{hal_label, resource_log};

#[derive(Debug)]
pub struct ScratchBuffer {
    raw: ManuallyDrop<Box<dyn hal::DynBuffer>>,
    size: wgt::BufferAddress,
    device: Arc<Device>,
}

impl ScratchBuffer {
    pub(crate) fn new(device: &Arc<Device>, size: wgt::BufferSize) -> Result<Self, DeviceError> {
        let raw = unsafe {
            device
                .raw()
                .create_buffer(&hal::BufferDescriptor {
                    label: hal_label(Some("(wgpu) scratch buffer"), device.instance_flags),
                    size: size.get(),
                    usage: BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
                    memory_flags: hal::MemoryFlags::empty(),
                })
                .map_err(DeviceError::from_hal)?
        };
        Ok(Self {
            raw: ManuallyDrop::new(raw),
            size: size.get(),
            device: device.clone(),
        })
    }
    pub(crate) fn raw(&self) -> &dyn hal::DynBuffer {
        self.raw.as_ref()
    }
}

impl Drop for ScratchBuffer {
    fn drop(&mut self) {
        resource_log!("Destroy raw ScratchBuffer");
        // SAFETY: We are in the Drop impl and we don't use self.raw anymore after this point.
        let raw = unsafe { ManuallyDrop::take(&mut self.raw) };
        unsafe { self.device.raw().destroy_buffer(raw) };
    }
}

/// Submissions without a build that needed more than a quarter of the shared
/// scratch buffer after which it is made again smaller, so that a peak (a
/// large structure built once) does not keep its memory for the life of the
/// device (an app submitting ten times a frame at 60 to 200 frames a second
/// keeps it 30 s to 2 min). Counted in submissions rather than builds: an app
/// that builds a large structure in full only from time to time (and updates
/// it, or builds small ones, in between) keeps its buffer instead of
/// allocating it again at each full build.
const SHRINK_AFTER_SUBMISSIONS: u64 = 1 << 16;

/// Granularity of the shared scratch buffer's size, so that structures that
/// grow by a little at a time do not each cost a new allocation.
const SIZE_GRANULARITY: wgt::BufferAddress = 1 << 20;

/// The scratch buffer that acceleration structure builds share, kept by the
/// device from one build to the next.
///
/// Every `build_acceleration_structures` used to allocate a scratch buffer of
/// its own and free it once its submission retired. Scratch grows with the
/// geometry built: past the allocator's block size, each build of a large
/// structure was a driver allocation and a free, every frame for structures
/// built every frame (skinned meshes).
///
/// Builds now share one buffer. It is safe to share between command buffers
/// in flight: every build is preceded by a barrier on the scratch buffer
/// (`ACCELERATION_STRUCTURE_SCRATCH` to itself, a buffer memory barrier on
/// Vulkan, a UAV barrier on DX12), and command buffers run in submission order
/// on the device's one queue, so two builds never use it at once. Each build
/// holds an `Arc` of the buffer in its command buffer's temporary resources,
/// so a buffer replaced by a larger one is freed once the last submission
/// using it retired.
///
/// The device's `Arc` would keep the device alive through the buffer's own
/// `Arc<Device>`: the device lets go of it when it is dropped or lost.
#[derive(Debug, Default)]
pub(crate) struct SharedScratch {
    buffer: Option<Arc<ScratchBuffer>>,
    /// The last successful submission when a build needed more than a
    /// quarter of `buffer`.
    last_large: u64,
}

impl SharedScratch {
    /// A scratch buffer of at least `size` bytes for one build: the shared
    /// one, made larger when it is too small, or made again smaller once
    /// [`SHRINK_AFTER_SUBMISSIONS`] went by with no build that needed more
    /// than a quarter of it.
    pub(crate) fn get(
        &mut self,
        device: &Arc<Device>,
        size: wgt::BufferSize,
    ) -> Result<Arc<ScratchBuffer>, DeviceError> {
        let needed = size.get();
        let now = device
            .last_successful_submission_index
            .load(core::sync::atomic::Ordering::Acquire);
        if let Some(buffer) = self.buffer.as_ref().filter(|b| b.size >= needed) {
            if needed.saturating_mul(4) > buffer.size {
                self.last_large = now;
            }
            if now.saturating_sub(self.last_large) < SHRINK_AFTER_SUBMISSIONS {
                return Ok(buffer.clone());
            }
        }
        // Grow by at least a quarter, so that a structure growing step by
        // step does not allocate at every step.
        let grown = match self.buffer.as_ref() {
            Some(b) if b.size < needed => b.size.saturating_add(b.size / 4),
            _ => 0,
        };
        let size = needed
            .max(grown)
            .checked_next_multiple_of(SIZE_GRANULARITY)
            .and_then(wgt::BufferSize::new)
            .unwrap_or(size);
        // the old buffer goes once the builds in flight that use it retired
        self.buffer = None;
        self.last_large = now;
        log::debug!(
            "Acceleration structure build scratch: {} bytes for a build of {needed}",
            size.get()
        );
        let buffer = Arc::new(ScratchBuffer::new(device, size)?);
        self.buffer = Some(buffer.clone());
        Ok(buffer)
    }

    /// Lets go of the shared buffer (device dropped or lost).
    pub(crate) fn release(&mut self) {
        self.buffer = None;
    }
}
