//! Opt-in GPU constant copies behind recent GPU-placed title copies.
//! Uses the existing place_source ordering and fence-owned resource holds.
//! No shader/root-layout changes, imported title heaps, or CPU read-ahead.

use super::*;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MOST: usize = 4;
const RECENT_MOST: usize = 256;
const SCRATCH_BYTES: u64 = 64 << 10;
const SPARE_SCRATCH_LIMIT: usize = 256;
const READABLE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);

pub(super) struct Scratch {
    buffer: ID3D12Resource,
    copied_bytes: u64,
}
// SAFETY: D3D12 resources are free-threaded. Only closed lists that have
// reached their fenced reset can transfer scratch to the idle pool.
unsafe impl Send for Scratch {}
static SPARE_SCRATCH: Mutex<Vec<Scratch>> = Mutex::new(Vec::new());

fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_CONSTANT_SCRATCH_POOL").is_some_and(|v| v == "1"))
}
static RECENT: Mutex<Vec<(usize, usize, u64)>> = Mutex::new(Vec::new());
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_CONSTANTS").is_some_and(|v| v == "1"))
}

pub(super) fn note_destination(dst: usize, len: usize) {
    if !on() || len == 0 || len > 1 << 20 { return; }
    let Some(end) = dst.checked_add(len) else { return; };
    let frame = crate::frame::current();
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    recent.retain(|&(a, b, f)| f.saturating_add(2) >= frame && (a, b) != (dst, end));
    if recent.len() >= RECENT_MOST { recent.remove(0); }
    recent.push((dst, end, frame));
}

fn recent_source(src: usize, len: usize) -> bool {
    let Some(end) = src.checked_add(len) else { return false; };
    let frame = crate::frame::current();
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter()
        .any(|&(a, b, f)| f.saturating_add(2) >= frame && a < end && src < b)
}

impl HostList {
    /// Constant bytes whose recent placed copy already exists on the GPU.
    /// Each copy owns its aligned buffer for the entire recording.
    /// The four-buffer cap bounds additional live allocation per recording.
    pub(crate) fn constant_from_gpu(&self, address: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        if !on() || len == 0 || len > SCRATCH_BYTES { return None; }
        // Enhanced dependencies are not encoded by the frame recorder yet.
        #[cfg(feature = "diagnostics")]
        if crate::replay::record::on() { return None; }
        COUNTS[0].fetch_add(1, Relaxed);
        if !recent_source(address as usize, len as usize) {
            COUNTS[3].fetch_add(1, Relaxed);
            return None;
        }
        let shadow = crate::shadow::peek(address, len)?;
        if shadow.in_place() || shadow.card_sides().is_none() || !shadow.written() {
            COUNTS[4].fetch_add(1, Relaxed);
            return None;
        }
        if self.deferred().gpu_constants >= MOST {
            COUNTS[2].fetch_add(1, Relaxed);
            return None;
        }
        let buffer = self.place_source_with(address as usize, len as usize, Self::constant_scratch)?;
        // SAFETY: place_source returned a retained buffer in COPY_SOURCE;
        // all source writes and this copy were ordered on the direct list.
        unsafe {
            self.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, READABLE)]);
        }
        self.deferred().gpu_constants += 1;
        COUNTS[1].fetch_add(1, Relaxed);
        COUNTS[5].fetch_add(len, Relaxed);
        // SAFETY: the buffer is live and place_source keeps it until reset.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Some((buffer, gpu))
    }

    fn constant_scratch(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        if !scratch_pool() {
            return self.between(host, len);
        }
        let spare = {
            let mut pool = SPARE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
            // A shader may read beyond the copied bytes via a root CBV.
            // Every byte previously written must be overwritten by this copy.
            pool.iter().rposition(|scratch| scratch.copied_bytes == len)
                .map(|index| pool.swap_remove(index))
        };
        let scratch = match spare {
            Some(scratch) => scratch,
            None => {
                let buffer = host.uav_buffer(SCRATCH_BYTES)?;
                name(&buffer, || "GPU constant scratch".into());
                Scratch { buffer, copied_bytes: len }
            }
        };
        let buffer = scratch.buffer.clone();
        self.deferred().constant_scratch.push(scratch);
        Some(buffer)
    }

    /// End the recorded lifetime in COMMON before a future recording can
    /// promote the same buffer to COPY_DEST. Keep every buffer until reset.
    pub(super) fn close_constant_scratch(&self) {
        let mut deferred = self.deferred();
        if deferred.constant_scratch.is_empty() {
            return;
        }
        let barriers: Vec<_> = deferred.constant_scratch.iter()
            .map(|scratch| transition(&scratch.buffer, READABLE, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        // SAFETY: the list is open, and every buffer was transitioned to
        // READABLE for the constants this list recorded.
        unsafe { self.list.ResourceBarrier(&barriers) };
        deferred.constant_scratch_common = true;
    }
}

/// Called only after this HostList's completed fence. Scratch from a discarded,
/// unclosed recording never reaches the pool.
pub(super) fn give_constant_scratch(mut buffers: Vec<Scratch>) {
    if buffers.is_empty() {
        return;
    }
    let mut pool = SPARE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let count = buffers.len().min(SPARE_SCRATCH_LIMIT - pool.len());
    pool.extend(buffers.drain(..count));
    drop(pool);
    drop(buffers);
}

#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    if !on() { return; }
    let counts = COUNTS.each_ref().map(|x| x.swap(0, Relaxed) as f64 / frames.max(1.0));
    tracing::info!(attempts=counts[0], copied=counts[1], capped=counts[2],
        not_recent=counts[3], not_two_sided=counts[4], bytes=counts[5],
        "GPU constant copies per frame (VICTORY_GPU_CONSTANTS=1)");
}

#[cfg(test)]
mod tests;
