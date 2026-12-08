//! The inline ray scenes a compute dispatch recorded, checked again when its
//! list is submitted.
use super::*;

// A private root descriptor captures its value when recording. A guest
// descriptor table may change until submission, especially under root v1.0.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum SceneLocation {
    Table(D3D12_CPU_DESCRIPTOR_HANDLE),
    Address(u64),
}

impl SceneLocation {
    /// Whether a submission keeps the scene recorded here although the
    /// location now names `current`. A heap descriptor may be rewritten until
    /// the list runs, and the recorded list cannot follow it; a root view's
    /// address is fixed in the recorded list.
    pub(super) fn keeps_recorded<T: PartialEq>(self, current: Option<&T>, recorded: &T) -> bool {
        matches!(self, Self::Table(_)) && current != Some(recorded)
    }

    /// # Safety
    ///
    /// `owner` must be the list's controlling guest device.
    pub(super) unsafe fn resolve(self, owner: &IUnknown) -> Result<crate::device::blas::SceneView> {
        // SAFETY: `owner` is the list's controlling guest device (`# Safety`), as each scene helper requires.
        unsafe {
            match self {
                Self::Table(cpu) => crate::device::blas::inline_scene(owner, cpu),
                Self::Address(va) => crate::device::blas::inline_scene_address(owner, va),
            }
        }
    }
}

#[derive(PartialEq)]
pub(in crate::commands) struct SceneCheck {
    pub(super) locations: Vec<(SceneLocation, crate::device::blas::SceneView)>,
    /// One native scene per private scene register, in register order.
    pub(in crate::commands) scenes: Vec<(ID3D12Resource, u64)>,
    pub(in crate::commands) geometry: Option<[(ID3D12Resource, u64); 2]>,
}

impl SceneCheck {
    pub(in crate::commands) fn recheck_on_submit(&self) -> bool {
        !self.locations.is_empty() || self.geometry.is_some()
    }

    pub(in crate::commands) fn validate(&self, list: &crate::commands::List) -> Result<()> {
        let owner = list.parent.as_ref().ok_or(E_INVALIDARG)?;
        for ((location, recorded), scene) in self.locations.iter().zip(&self.scenes) {
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            let current = unsafe { location.resolve(owner) };
            if location.keeps_recorded(current.as_ref().ok(), recorded) {
                // The dispatch reads the scene it recorded, whose storage
                // `scenes` holds, rather than the batch being refused.
                static FIRST: std::sync::Once = std::sync::Once::new();
                crate::diagnostics::log_once(&FIRST, || {
                    "inline ray scene descriptor rewritten after recording, keeping the recorded scene".into()
                });
                continue;
            }
            if current? != *recorded
                // SAFETY: `owner` is the list's controlling guest device (commands module docs).
                || unsafe { recorded.submitted_address(owner)? } != scene.1
            {
                return Err(E_INVALIDARG.into());
            }
        }
        if let Some(geometry) = &self.geometry
            // SAFETY: `owner` is the list's controlling guest device (commands module docs).
            && unsafe { crate::device::blas::inline_geometry(owner, self.scenes[0].1)? } != *geometry
        {
            return Err(E_INVALIDARG.into());
        }
        Ok(())
    }
}
