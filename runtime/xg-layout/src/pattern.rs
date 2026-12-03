//! Swizzle pattern information reported by the XG ABI.
use super::*;

/// `XG_SWIZZLE_PATTERN_INFO`. The equation index is internal to the hardware;
/// the block dimensions are in storage elements.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwizzlePatternInfo {
    /// The hardware swizzle equation index.
    pub equation: u32,
    /// Block width in elements.
    pub block_width: u32,
    /// Block height in elements.
    pub block_height: u32,
    /// Block depth in slices.
    pub block_slices: u32,
}

/// A flat tile's element dimensions for one element size.
fn flat_tile_shape(element_bytes: u32, tile_bytes: u32) -> Option<(u32, u32)> {
    Some(match (tile_bytes, element_bytes) {
        (256, 1) => (16, 16),
        (256, 2) => (16, 8),
        (256, 4) => (8, 8),
        (256, 8) => (8, 4),
        (256, 16) => (4, 4),
        (4096, 1) => (64, 64),
        (4096, 2) => (64, 32),
        (4096, 4) => (32, 32),
        (4096, 8) => (32, 16),
        (4096, 16) => (16, 16),
        (65536, 1) => (256, 256),
        (65536, 2) => (256, 128),
        (65536, 4) => (128, 128),
        (65536, 8) => (128, 64),
        (65536, 16) => (64, 64),
        _ => return None,
    })
}

impl Plane {
    /// The `XG_SWIZZLE_PATTERN_INFO` for the primary plane.
    ///
    /// `dimension` is the XG resource dimension: 2 for a 1D texture, 3 for 2D
    /// and 4 for a volume. The equation index is the console's table index for
    /// the swizzle mode and element size; linear resources report `0xffffffff`.
    #[must_use]
    pub fn swizzle_pattern_info(&self, dimension: u32) -> Option<SwizzlePatternInfo> {
        let mip = &self.mips[0];
        let bytes = self.element_bytes;
        if bytes == 0 {
            return None;
        }
        let mode = abi_swizzle_mode(self.alignment, mip.swizzle);
        let (base, block_width, block_height, block_slices) = match (dimension, mode) {
            (_, 0) => (u32::MAX, 256 / bytes, 1, 1),
            // The console's 1D computers are linear only.
            (2, _) => return None,
            (4, 5) => {
                let (width, height, depth, _, _, _) = volume_tile(bytes)?;
                (0x50, width, height, depth)
            }
            (4, _) => return None,
            (_, 1) => {
                let (width, height) = flat_tile_shape(bytes, 256)?;
                (0, width, height, 1)
            }
            (_, 2) => {
                let (width, height) = flat_tile_shape(bytes, 256)?;
                (5, width, height, 1)
            }
            (_, 5) => {
                let (width, height) = flat_tile_shape(bytes, 4096)?;
                (10, width, height, 1)
            }
            (_, 6) => {
                let (width, height) = flat_tile_shape(bytes, 4096)?;
                (15, width, height, 1)
            }
            (_, 9) => {
                let (width, height) = flat_tile_shape(bytes, 65536)?;
                (20, width, height, 1)
            }
            (_, 10) => {
                let (width, height) = flat_tile_shape(bytes, 65536)?;
                (25, width, height, 1)
            }
            (_, 17) => {
                let (width, height) = flat_tile_shape(bytes, 65536)?;
                (30, width, height, 1)
            }
            (_, 18) => {
                let (width, height) = flat_tile_shape(bytes, 65536)?;
                (35, width, height, 1)
            }
            (_, 27) => {
                let (width, height) = flat_tile_shape(bytes, 65536)?;
                (65, width, height, 1)
            }
            _ => return None,
        };
        let equation = if base == u32::MAX { base } else { base + bytes.trailing_zeros() };
        Some(SwizzlePatternInfo { equation, block_width, block_height, block_slices })
    }
}
