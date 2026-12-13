//! A guarded page mapped again keeps its copy.
//!
//! The title maps a physical page at more than one address over time. A new
//! view of the page's section shows the page's own bytes, which a guarded
//! page's copy may have moved past, so the guard used to bring the copy's
//! bytes in and end the copy. ProjectScarlett remaps the pages behind its
//! heaviest compute work during loading, and once the copy budget was full
//! they never had a copy again (runs 593–594). Guarding the new view as well
//! keeps the copy: a touch through it faults like one through the first.
use super::{Guards, LIVE, PAGE_NOACCESS, State, lock, protect, view_added};
use crate::physical_pages::Pool;
use core::sync::atomic::Ordering;

impl Pool {
    /// As `set_mapping`, for `at` mapping `token`'s section: a guarded page
    /// keeps its copy, and the new view is guarded with the others.
    pub(in crate::physical_pages) fn set_section_mapping(&mut self, at: usize, token: u64) {
        if let Some(old) = self.mappings.insert(at, token) {
            self.forget_view(old, at);
        }
        self.views_of.entry(token).or_default().push(at);
        if LIVE.load(Ordering::Acquire) == 0 {
            return;
        }
        let guarded = lock().as_mut().is_some_and(|guards| guard_new_view(self, guards, at, token));
        if !guarded {
            view_added(token);
        }
    }
}

/// Guards `at`, a new view of `token`'s section, when the page is guarded and
/// nothing else holds the view: true when nothing more is needed, false when
/// the copy must end as for any other new view.
fn guard_new_view(pool: &Pool, guards: &mut Guards, at: usize, token: u64) -> bool {
    let Some(record) = guards.tokens.get_mut(&token) else { return true };
    // The views of a page touched since are open, and a home has no page.
    if !matches!(record.state, State::Guarded | State::Promoting(_)) {
        return false;
    }
    // As `guard_again`: a view the CPU cannot reach needs no guard.
    if !crate::physical_pages::reservations::cpu_reachable(pool, at) {
        return true;
    }
    if pool.secondary_aliases.contains(&at)
        || pool.readonly_secondary_aliases.contains(&at)
        || pool.view_holds.get(&at).is_some_and(|&n| n != 0)
    {
        return false;
    }
    match protect(at, PAGE_NOACCESS) {
        Some(old) if old != PAGE_NOACCESS => {
            record.views.push((at, old));
            guards.views.insert(at, token);
            guards.known.insert(at);
            true
        }
        // Someone else's guard, or none possible: the copy ends.
        Some(old) => {
            protect(at, old);
            false
        }
        None => false,
    }
}
