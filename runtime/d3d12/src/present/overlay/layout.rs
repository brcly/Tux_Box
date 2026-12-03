//! Geometry, pixel packing and bar animation for the overlay panels. Pure
//! functions with no platform calls.

/// Shared typography and spacing metrics at 1080p (scale = 1).
pub(super) const ACCENT_STRIP: u32 = 3;
pub(super) const PAD: u32 = 12;
pub(super) const TOP_PAD: u32 = 10;
pub(super) const LINE_HEIGHT: u32 = 18;
pub(super) const FONT_HEIGHT: u32 = 14;
/// Conservative monospace cell width at `FONT_HEIGHT` across Windows and Wine.
pub(super) const CELL_WIDTH: u32 = 8;
/// Vertical offset added below the title line for the header divider.
pub(super) const HEADER_GAP: u32 = 5;

pub(crate) const PROGRESS_COLUMNS: u32 = 54;
pub(crate) const PERF_COLUMNS: u32 = 42;

pub(super) const BASE_WIDTH: u32 = panel_width_for(PROGRESS_COLUMNS);
pub(super) const BASE_HEIGHT: u32 = panel_height_for(5, 32 + HEADER_GAP);
const MARGIN: u32 = 16;

/// Minimum panel width at 1080p that fits `columns` fixed-pitch characters
/// without clipping on either Windows or Wine.
pub(super) const fn panel_width_for(columns: u32) -> u32 {
    ACCENT_STRIP + 2 * PAD + columns * CELL_WIDTH
}

/// Minimum panel height at 1080p for `lines` rows of text plus `footer` pixels.
pub(super) const fn panel_height_for(lines: u32, footer: u32) -> u32 {
    TOP_PAD + lines * LINE_HEIGHT + footer
}

/// Filled width on a `track`-pixel progress bar for `done` out of `total`.
pub(super) fn progress_fill(track: u32, done: u32, total: u32) -> u32 {
    if total == 0 || track == 0 {
        return 0;
    }
    let clamped = done.min(total);
    u32::try_from((u64::from(clamped) * u64::from(track)) / u64::from(total)).expect("at most track")
}

/// Whole-number scale so the panel reads the same at 1080p and 4K.
pub(super) fn scale_for(height: u32) -> u32 {
    (height / 1080).clamp(1, 3)
}

/// A panel of `width` by `height` pixels at 1080p, at `scale`.
pub(super) fn panel_size((width, height): (u32, u32), scale: u32) -> (u32, u32) {
    (width * scale, height * scale)
}

/// Buffer-to-texture copies need each row to start on a 256-byte boundary.
pub(super) fn row_pitch(width: u32) -> u32 {
    (width * 4).next_multiple_of(256)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Corner {
    /// `TUXBOX_PROGRESS_OVERLAY_POS`: `tl`, `tr`, `bl` or `br`. The top right
    /// is the default, away from a MangoHud panel in the top left.
    pub(super) fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("tl" | "top-left") => Self::TopLeft,
            Some("bl" | "bottom-left") => Self::BottomLeft,
            Some("br" | "bottom-right") => Self::BottomRight,
            _ => Self::TopRight,
        }
    }
}

/// Top-left pixel of the panel, or `None` if it does not fit the screen.
pub(super) fn origin(corner: Corner, panel: (u32, u32), screen: (u32, u32), scale: u32) -> Option<(u32, u32)> {
    let margin = MARGIN * scale;
    let (width, height) = panel;
    let free_x = screen.0.checked_sub(width + 2 * margin)?;
    let free_y = screen.1.checked_sub(height + 2 * margin)?;
    let x = match corner {
        Corner::TopLeft | Corner::BottomLeft => margin,
        Corner::TopRight | Corner::BottomRight => margin + free_x,
    };
    let y = match corner {
        Corner::TopLeft | Corner::TopRight => margin,
        Corner::BottomLeft | Corner::BottomRight => margin + free_y,
    };
    Some((x, y))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PixelFormat {
    Rgba8,
    Rgb10A2,
}

/// Pack an 8-bit colour into one pixel of the swap chain's format, opaque.
pub(super) fn pack(format: PixelFormat, [r, g, b]: [u8; 3]) -> u32 {
    match format {
        PixelFormat::Rgba8 => u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16 | 0xff << 24,
        PixelFormat::Rgb10A2 => {
            let wide = |c: u8| (u32::from(c) << 2) | (u32::from(c) >> 6);
            wide(r) | wide(g) << 10 | wide(b) << 20 | 3 << 30
        }
    }
}

/// The part of a bar of `track` pixels that a marching block covers at step
/// `phase` of `period`. The block enters on the left and leaves on the right.
pub(super) fn marching_block(track: u32, phase: u32, period: u32) -> (u32, u32) {
    let block = (track / 4).max(1);
    let travel = track + block;
    let head = u32::try_from(u64::from(phase % period.max(1)) * u64::from(travel) / u64::from(period.max(1)))
        .expect("below travel");
    let end = head.min(track);
    let start = head.saturating_sub(block).min(track);
    (start, end)
}

#[cfg(test)]
#[path = "../../tests/present/overlay/layout.rs"]
mod tests;
