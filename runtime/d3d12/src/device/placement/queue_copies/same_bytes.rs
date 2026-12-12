//! Bytes an image's watch says were written, checked against what its last
//! gather read.
//!
//! A watch sees a store to any of an image's bytes, and a note of a scatter
//! or publication of another image over them. Most of these left the bytes as
//! they were: 4,700 images per 10 s gathered again for a watch's word alone
//! (run 530), each a copy on the GPU and a lease the other queue can block.
//! An image a watch had gather again keeps a digest of its bytes from then
//! on, and the next time its watch says written it gathers only if they
//! changed.
use super::*;

/// The digest of the image's bytes over `pages`, read past any page fault as
/// none.
pub(super) fn digest(texture: &Texture, pages: &[Option<u64>]) -> Option<Digest> {
    digest_footprint(Footprint::of(texture, pages))
}

pub(super) fn digest_footprint(footprint: Footprint<'_>) -> Option<Digest> {
    if !super::super::guarded_copy::available() {
        return None;
    }
    let mut hasher = Hasher::new();
    for run in host_byte_runs(footprint) {
        let bytes = usize::try_from(run.end - run.start).ok()?;
        // SAFETY: the handler is installed (checked above), and a fault on a page of the run is reported.
        if !unsafe { hasher.update_guest(run.start as *const u8, bytes) } {
            return None;
        }
    }
    Some(hasher.finish())
}
