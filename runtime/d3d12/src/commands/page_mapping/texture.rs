//! Byte access to the GPU page bindings held by a translated texture.
use super::PAGE;
use crate::device::GpuTile;
use std::collections::BTreeMap;
use std::ops::Range;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
use windows::core::{Error, Result};

pub(crate) trait TileBytes {
    fn read(&self, offset: u64, bytes: &mut [u8]) -> Result<()>;
    fn write(&self, offset: u64, bytes: &[u8]) -> Result<()>;
}

impl TileBytes for GpuTile {
    fn read(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        if self.read(offset, bytes) { Ok(()) } else { Err(Error::from_hresult(E_FAIL)) }
    }

    fn write(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.write(offset, bytes)
    }
}

/// Only explicit GPU overrides are stored. An absent entry still uses the
/// title's original backing, while an explicit null entry reads zeroes.
pub(crate) struct TexturePages<T = GpuTile> {
    span: Range<u64>,
    pages: BTreeMap<u64, Option<T>>,
}

pub(crate) enum Source<'a, T> {
    Original(u64),
    Null,
    Mapped(&'a T, u64),
}

impl<T> TexturePages<T> {
    pub(crate) fn new(span: Range<u64>, overrides: impl IntoIterator<Item = (u64, Option<T>)>) -> Self {
        let first = span.start & !(PAGE - 1);
        let pages = overrides.into_iter().filter(|(va, _)| first <= *va && *va < span.end).collect();
        Self { span, pages }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub(crate) fn visit(
        &self,
        start: u64,
        bytes: usize,
        mut copy: impl FnMut(Source<'_, T>, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let end = start.checked_add(bytes as u64).ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
        if start < self.span.start || end > self.span.end {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        if bytes == 0 {
            return Ok(());
        }
        let offset = |at| usize::try_from(at - start).expect("offset in supplied byte slice");
        let mut cursor = start;
        for (&page, tile) in self.pages.range((start & !(PAGE - 1))..end) {
            if cursor < page {
                copy(Source::Original(cursor), offset(cursor)..offset(page))?;
                cursor = page;
            }
            let next = page.saturating_add(PAGE).min(end);
            let source = tile.as_ref().map_or(Source::Null, |tile| Source::Mapped(tile, cursor - page));
            copy(source, offset(cursor)..offset(next))?;
            cursor = next;
        }
        if cursor < end {
            copy(Source::Original(cursor), offset(cursor)..bytes)?;
        }
        Ok(())
    }
}

impl<T: TileBytes> TexturePages<T> {
    pub(crate) fn read(
        &self,
        address: u64,
        bytes: &mut [u8],
        mut original: impl FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.visit(address, bytes.len(), |source, range| match source {
            Source::Original(at) => original(at, &mut bytes[range]),
            Source::Null => {
                bytes[range].fill(0);
                Ok(())
            }
            Source::Mapped(tile, offset) => tile.read(offset, &mut bytes[range]),
        })
    }

    pub(crate) fn write(
        &self,
        address: u64,
        bytes: &[u8],
        mut original: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.visit(address, bytes.len(), |source, range| match source {
            Source::Original(at) => original(at, &bytes[range]),
            Source::Null => Ok(()),
            Source::Mapped(tile, offset) => tile.write(offset, &bytes[range]),
        })
    }
}

#[cfg(test)]
#[path = "../../tests/commands/page_mapping_texture.rs"]
mod tests;
