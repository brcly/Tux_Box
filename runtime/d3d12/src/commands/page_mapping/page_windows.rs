//! Page buffers that the placed textures of one window of a GPU reservation
//! share.
//!
//! A queue-backed texture reads and writes its Xbox-layout bytes through a
//! reserved buffer whose tiles follow the reservation's page mappings. One
//! per texture cost a reserved resource, a tile bind and a wait for the queue
//! on the thread that made the view: ProjectScarlett streams tens of
//! thousands of textures, and making them took most of its view-making
//! threads' time. Textures in one window of a reservation share its buffer
//! instead, each at its own offset, and the window outlives them.
use super::PAGE;
use std::collections::BTreeMap;
use std::ops::Range;

/// Windows are this large and aligned to it, unless a texture needs more.
pub(super) const WINDOW: u64 = 4 << 20;

/// Whether textures share window page buffers. They do unless
/// `TUXBOX_TEXTURE_WINDOWS=0`.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| on(std::env::var("TUXBOX_TEXTURE_WINDOWS").ok().as_deref()));
    *ON
}

/// Windows were parked off while runs with them on ended in Xid 13. That
/// fault was reads of destroyed placed images, which the recycle pool ended;
/// ProjectScarlett runs 566–569 had windows on and no fault, and fewer frames
/// over 2 s (6–7 against 13 in run 565).
fn on(setting: Option<&str>) -> bool {
    setting != Some("0")
}

/// Where a texture over `pages` finds its page buffer.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Choice {
    /// A live window starting here covers it.
    Live(u64),
    /// A new buffer over this span: the whole windows around the pages when
    /// one reservation holds them, or else the pages alone.
    New(Range<u64>),
}

/// Live windows by reservation and start.
pub(super) type Windows<T> = BTreeMap<(u64, u64), (u64, T)>;

/// The buffer for a texture over the 64 KiB-aligned `pages` of
/// `reservation`. `live` holds each window's end and buffer by reservation
/// and start; `holds(span)` says whether the reservation holds a span.
pub(super) fn choose<T>(
    live: &Windows<T>,
    reservation: u64,
    pages: &Range<u64>,
    holds: impl Fn(&Range<u64>) -> bool,
) -> Choice {
    debug_assert!(pages.start.is_multiple_of(PAGE));
    // A window that holds the pages starts at or below them, and windows
    // longer than one hold the largest textures, so a few back suffice.
    let below = live.range((reservation, 0)..=(reservation, pages.start)).rev().take(4);
    for (&(_, start), &(end, _)) in below {
        if end >= pages.end {
            return Choice::Live(start);
        }
    }
    let start = pages.start & !(WINDOW - 1);
    let span = pages.end.checked_next_multiple_of(WINDOW).map(|end| start..end);
    match span {
        Some(span) if holds(&span) => Choice::New(span),
        _ => Choice::New(pages.start..pages.end.next_multiple_of(PAGE)),
    }
}

#[cfg(test)]
#[path = "../../tests/commands/page_mapping_page_windows.rs"]
mod tests;
