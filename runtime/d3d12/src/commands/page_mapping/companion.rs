//! A placed texture's page buffer, made when GPU work first needs it.
//!
//! GPU work reaches the guest pages of a texture in a GPU reservation through
//! a sparse buffer over them (`State::register_buffer`). ProjectScarlett makes
//! hundreds of textures a second on the threads that write its descriptors,
//! and making that buffer, binding its tiles and later releasing it took about
//! half of each texture's cost there. Most of those textures are never used by
//! GPU work. So the buffer is made by the first caller that asks for it: the
//! submitting thread, for a texture a batch reads or writes, and nobody for
//! the others. Pages remapped before then are bound as they are when it is
//! made, as for a buffer made after the remap.
use std::sync::{Arc, OnceLock};
use windows::core::Result;

/// Makes the buffer. `Ok(None)` when the host has none to give.
pub(crate) type Make<T> = Box<dyn Fn() -> Result<Option<Arc<T>>> + Send + Sync>;

pub(crate) enum Companion<T> {
    /// Made with the texture, or known to be absent.
    Made(Option<Arc<T>>),
    /// Made on first use.
    Deferred { made: OnceLock<Option<Arc<T>>>, make: Make<T> },
}

impl<T> Companion<T> {
    pub(crate) fn deferred(make: Make<T>) -> Self {
        Self::Deferred { made: OnceLock::new(), make }
    }

    /// The buffer, made now if it is deferred and not made yet. A failure to
    /// make it is logged, and the texture then has none.
    pub(crate) fn get(&self) -> Option<&Arc<T>> {
        match self {
            Self::Made(buffer) => buffer.as_ref(),
            Self::Deferred { made, make } => made
                .get_or_init(|| {
                    make().unwrap_or_else(|error| {
                        static FAILED: std::sync::Once = std::sync::Once::new();
                        crate::diagnostics::log_once(&FAILED, || {
                            format!("a placed texture's deferred page buffer could not be made: {:?}", error.code())
                        });
                        None
                    })
                })
                .as_ref(),
        }
    }

    /// Whether the texture has a buffer, or gets one when it is first used,
    /// without making it. Callers that hold the lock making one takes use this.
    pub(crate) fn planned(&self) -> bool {
        match self {
            Self::Made(buffer) => buffer.is_some(),
            Self::Deferred { made, .. } => made.get().is_none_or(Option::is_some),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/commands/page_mapping_companion.rs"]
mod tests;
