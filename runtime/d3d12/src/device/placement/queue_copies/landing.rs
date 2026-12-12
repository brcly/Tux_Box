//! Where a batch's scatters land, to the byte.
//!
//! Small images share 64 KiB pages: ProjectScarlett packs 1x1 to 20x23
//! targets into one page, and a 2560x1440 target that does not start on a
//! page boundary shares its last page with the next image. Counted by page,
//! each scatter of one landed on all the others, so none kept its gather
//! record and each read gathered it again, the large targets included (run
//! 476). An image's scatter writes only its own bytes.
use std::collections::HashMap;
use std::ops::Range;

use super::super::Texture;

const PAGE: u64 = 65536;

/// An image's host pages and where its bytes lie in them.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct Footprint<'a> {
    /// The host page under each of its pages; `None` for a null tile.
    pub(in super::super) pages: &'a [Option<u64>],
    /// Its first byte's offset into its first page.
    pub(in super::super) first: u64,
    pub(in super::super) size: u64,
}

impl<'a> Footprint<'a> {
    /// `texture` over `pages`, its `gpu_hosts`.
    pub(in super::super) fn of(texture: &Texture, pages: &'a [Option<u64>]) -> Self {
        let first = (texture.queue_offset() + texture.range().start % PAGE) % PAGE;
        Self { pages, first, size: texture.size }
    }

    /// Every byte of every page.
    #[cfg(test)]
    pub(in super::super) fn whole(pages: &'a [Option<u64>]) -> Self {
        Self { pages, first: 0, size: pages.len() as u64 * PAGE }
    }

    /// Each page's host page and the bytes of it the image covers, by offset
    /// into the page; pages it does not reach are left out.
    pub(in super::super) fn spans(&self) -> impl Iterator<Item = (Option<u64>, Range<u64>)> + '_ {
        let end = self.first.saturating_add(self.size);
        self.pages.iter().enumerate().filter_map(move |(index, &host)| {
            let start = (index as u64).checked_mul(PAGE)?;
            let span = self.first.max(start) - start..end.min(start.saturating_add(PAGE)).saturating_sub(start);
            (span.start < span.end).then_some((host, span))
        })
    }
}

/// The bytes of each host page a batch's scatters land on, by lander.
#[derive(Default)]
pub(in super::super) struct Landing(HashMap<u64, Vec<(usize, Range<u64>)>>);

impl Landing {
    pub(in super::super) fn new<'a>(landers: impl IntoIterator<Item = Footprint<'a>>) -> Self {
        let mut pages: HashMap<u64, Vec<(usize, Range<u64>)>> = HashMap::new();
        for (lander, footprint) in landers.into_iter().enumerate() {
            for (host, span) in footprint.spans() {
                if let Some(host) = host {
                    pages.entry(host).or_default().push((lander, span));
                }
            }
        }
        Self(pages)
    }

    pub(in super::super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// How many landers write a byte of `span` of `host`: an image whose two
    /// pages share one host page counts once.
    fn count(&self, host: u64, span: &Range<u64>) -> usize {
        let Some(landed) = self.0.get(&host) else { return 0 };
        let mut landers: Vec<usize> = landed
            .iter()
            .filter(|(_, other)| other.start < span.end && span.start < other.end)
            .map(|(lander, _)| *lander)
            .collect();
        landers.sort_unstable();
        landers.dedup();
        landers.len()
    }
}

/// Whether an image (`None` if its pages are unknown) has a byte another
/// publication of the batch lands on. `own` says whether it is published
/// itself: its own landing leaves its bytes holding what the image does,
/// except at a null page, where the store is dropped.
pub(in super::super) fn landed_on(landing: &Landing, image: Option<Footprint<'_>>, own: bool) -> bool {
    let Some(image) = image else { return !landing.is_empty() };
    image.spans().any(|(host, span)| match host {
        None => own,
        Some(host) => landing.count(host, &span) > usize::from(own),
    })
}

/// Whether a scattered image's bytes hold what it does once its scatter has
/// landed: every page it reaches is backed, and no other scatter of the batch
/// writes one of its bytes.
pub(in super::super) fn sole_lander(landing: &Landing, image: Footprint<'_>) -> bool {
    let mut spans = image.spans().peekable();
    spans.peek().is_some() && spans.all(|(host, span)| host.is_some_and(|host| landing.count(host, &span) == 1))
}
