//! A byte buffer aligned to 4096 bytes: what unbuffered (direct) reads need (`FILE_FLAG_NO_BUFFERING`, `O_DIRECT`
//! require the buffer address, the file offset and the length to be multiples of the sector size).
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

pub const ALIGN: usize = 4096;

/// Owned, 4096-aligned bytes. Every allocation is zeroed, so no byte is ever uninitialised; a buffer reused with
/// [`AlignedBuf::resize`] keeps whatever it held before (readers overwrite all of it).
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

// SAFETY: AlignedBuf owns its allocation exclusively, like Vec<u8>.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub const fn new() -> AlignedBuf {
        AlignedBuf { ptr: NonNull::dangling(), len: 0, cap: 0 }
    }

    pub fn zeroed(n: usize) -> AlignedBuf {
        let mut b = AlignedBuf::new();
        b.resize(n);
        b
    }

    /// Set the length to `n`. Grows the allocation when needed (the first `len` bytes are kept).
    pub fn resize(&mut self, n: usize) {
        if n > self.cap {
            let cap = n.next_multiple_of(ALIGN);
            let layout = Layout::from_size_align(cap, ALIGN).expect("buffer layout");
            // SAFETY: layout has a non-zero size (n > cap >= 0 so n >= 1).
            let p = NonNull::new(unsafe { alloc_zeroed(layout) }).unwrap_or_else(|| handle_alloc_error(layout));
            if self.len > 0 {
                // SAFETY: both regions are valid for len bytes and do not overlap (fresh allocation).
                unsafe { std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), p.as_ptr(), self.len) };
            }
            self.release();
            self.ptr = p;
            self.cap = cap;
        }
        self.len = n;
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    fn release(&mut self) {
        if self.cap > 0 {
            // SAFETY: allocated in resize with exactly this size and alignment.
            unsafe { dealloc(self.ptr.as_ptr(), Layout::from_size_align_unchecked(self.cap, ALIGN)) };
            self.cap = 0;
            self.len = 0;
            self.ptr = NonNull::dangling();
        }
    }
}

impl Default for AlignedBuf {
    fn default() -> Self {
        AlignedBuf::new()
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.release();
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: ptr is valid for len initialised bytes (or dangling with len 0).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in deref, and &mut self gives exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl From<Vec<u8>> for AlignedBuf {
    fn from(v: Vec<u8>) -> Self {
        let mut b = AlignedBuf::zeroed(v.len());
        b.copy_from_slice(&v);
        b
    }
}

impl Clone for AlignedBuf {
    fn clone(&self) -> Self {
        let mut b = AlignedBuf::zeroed(self.len);
        b.copy_from_slice(self);
        b
    }
}

impl std::fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AlignedBuf({} bytes)", self.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_zeroed_grows_and_keeps_contents() {
        let mut b = AlignedBuf::zeroed(10);
        assert_eq!(b.as_ptr() as usize % ALIGN, 0);
        assert!(b.iter().all(|&x| x == 0));
        b.copy_from_slice(&[7; 10]);
        b.resize(3 * ALIGN + 5);
        assert_eq!(b.as_ptr() as usize % ALIGN, 0);
        assert_eq!(&b[..10], &[7; 10]);
        assert!(b[10..].iter().all(|&x| x == 0));
        assert_eq!(b.capacity(), 4 * ALIGN);
        b.resize(4);
        assert_eq!(b.len(), 4);
        assert_eq!(b.capacity(), 4 * ALIGN);
        let c = b.clone();
        assert_eq!(&c[..], &[7; 4]);
        let e = AlignedBuf::new();
        assert!(e.is_empty());
        let v: AlignedBuf = vec![1u8, 2, 3].into();
        assert_eq!(&v[..], &[1, 2, 3]);
    }
}
