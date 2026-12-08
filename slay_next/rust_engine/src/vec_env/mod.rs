//! Parallel Heterogeneous Vectorized Unified Environment (`RustVecUnifiedEnv`).
//!
//! Manages `K` independent slots (full-run `mode=1` or combat-practice `mode=0`)
//! inside Rust, parallelizing observation wire encoding (`K * UNIFIED_WIRE_BYTES`)
//! and environment stepping over the persistent `WorkPool` with the GIL released.

mod env;
mod is_tree_batch;
mod macro_vine_batch;
mod slot;

pub use env::{unpack_wire_chunks_into_ptrs, RustVecUnifiedEnv};
pub use is_tree_batch::RustIsTreeBatch;
pub use macro_vine_batch::RustMacroVineBatch;

pub(super) struct SyncMutPtr<T>(pub(super) *mut T);

impl<T> Clone for SyncMutPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SyncMutPtr<T> {}
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

pub(super) struct SyncConstPtr<T>(pub(super) *const T);

impl<T> Clone for SyncConstPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SyncConstPtr<T> {}
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}

#[inline]
pub(super) fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "byte length must be a multiple of 4");
    let n = bytes.len() / 4;
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0f32; n];
        if n > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr() as *mut u8,
                    n * 4,
                );
            }
        }
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}
