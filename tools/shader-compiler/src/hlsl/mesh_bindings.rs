//! Mesh resource bindings and any corresponding desktop root changes.
use crate::ShaderExtract;
pub(super) use tuxbox_dxbc::mesh_table::MeshLayout as MeshBindings;

pub(super) fn read(ex: &ShaderExtract) -> Option<MeshBindings> {
    let resources: Vec<_> = ex.resources.iter().map(|r| [r.res_type, r.space, r.lower, r.upper]).collect();
    MeshBindings::read(&ex.fssm, &resources, ex.root_sig.as_ref()?)
}

#[cfg(feature = "direct-dxil")]
/// Bindings against the host root the mesh stage actually reads.
///
/// The title's root can name different registers or spaces, or deny mesh
/// access. The runtime rewrites those parameters before linking. Direct
/// translation applies the same register map so a recorded guest root is
/// enough to compile. Without one, FSSM and PSV must agree on the declared
/// interface; the runtime still checks the actual pipeline root.
pub(super) fn host_layout(ex: &ShaderExtract) -> Result<MeshBindings, String> {
    let resources: Vec<_> = ex.resources.iter().map(|r| [r.res_type, r.space, r.lower, r.upper]).collect();
    let Some(root) = ex.root_sig.as_ref() else {
        return MeshBindings::declared(&ex.fssm, &resources)
            .ok_or_else(|| "direct: mesh resource metadata does not define a consistent binding interface".into());
    };
    if root.flags & 0x200 != 0 {
        return Err("direct: mesh resources need their matching host root layout".into());
    }
    let layout =
        MeshBindings::read(&ex.fssm, &resources, root).ok_or("direct: mesh resources need a verified pipeline root")?;
    if layout.replacements.is_empty() {
        return Ok(layout);
    }
    let mut host = root.clone();
    for (index, change) in layout.replacements {
        let param = host.params.get_mut(index).ok_or("direct: mesh host layout replacement is out of range")?;
        param.kind = change;
        param.visibility = 7;
    }
    let layout = MeshBindings::read(&ex.fssm, &resources, &host)
        .ok_or("direct: mesh resources need their matching host root layout")?;
    if !layout.replacements.is_empty() {
        return Err("direct: mesh resources need their matching host root layout".into());
    }
    Ok(layout)
}
