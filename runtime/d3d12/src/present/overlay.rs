//! MangoHud-style panels over the presented frame: shader translation and
//! pipeline building progress, and performance readings.
//!
//! Each panel is rasterized with GDI into a small bitmap, written into a
//! per-frame upload buffer and copied onto the back buffer in the same command
//! list as the frame itself. It uses only D3D12 and GDI, so it behaves the same
//! on Windows and under Wine, and it never touches the guest's own image.

pub(crate) mod layout;
pub(crate) mod locale;
mod performance;

pub(crate) use locale::Locale;
pub(super) use performance::PerformancePanel;

use crate::progress::{self, Mode, Snapshot};
use core::ffi::c_void;
use layout::{Corner, PixelFormat};
use std::mem::{ManuallyDrop, size_of};
use std::time::Instant;
use windows::Win32::Foundation::{COLORREF, E_POINTER};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Gdi::*;
use windows::core::{Result, w};

// Colours follow the progress map and MangoHud's dark panel (0xRRGGBB).
const BACKGROUND: u32 = 0x0e0e14;
const BORDER: u32 = 0x3c3c4b;
const TRACK: u32 = 0x272733;
const ACCENT: u32 = 0x6fc7d4;
const TEXT: u32 = 0xd7d7de;
const MUTED: u32 = 0xa0a0b1;
const WARNING: u32 = 0xe2bc8c;
/// Steps in one sweep of the busy bar, and milliseconds per step.
const PERIOD: u32 = 24;
const STEP_MS: u128 = 60;

/// One panel's pixels and its per-frame upload buffers.
struct Surface {
    format: PixelFormat,
    dxgi_format: DXGI_FORMAT,
    scale: u32,
    size: (u32, u32),
    /// `None` when the panel cannot be shown on this swap chain.
    origin: Option<(u32, u32)>,
    pixels: Vec<u32>,
    version: u64,
    uploads: [Option<Upload>; 2],
}

pub(super) struct Overlay {
    mode: Mode,
    surface: Surface,
    key: Option<([String; 5], u32)>,
    started: Instant,
}

struct Upload {
    buffer: ID3D12Resource,
    mapped: usize,
    pitch: u32,
    version: u64,
}

/// Where to copy the panel on this frame.
pub(super) struct Placement {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    x: u32,
    y: u32,
}

impl Surface {
    /// A panel of `base` pixels at 1080p in `corner` of the screen.
    fn new(format: DXGI_FORMAT, screen: (u32, u32), base: (u32, u32), corner: Corner) -> Self {
        let pixel_format = match format {
            DXGI_FORMAT_R10G10B10A2_UNORM => PixelFormat::Rgb10A2,
            _ => PixelFormat::Rgba8,
        };
        let supported = matches!(format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM);
        let scale = layout::scale_for(screen.1);
        let size = layout::panel_size(base, scale);
        Self {
            format: pixel_format,
            dxgi_format: format,
            scale,
            size,
            origin: layout::origin(corner, size, screen, scale).filter(|_| supported),
            pixels: Vec::new(),
            version: 0,
            uploads: [None, None],
        }
    }

    fn set(&mut self, pixels: Vec<u32>) {
        self.pixels = pixels;
        self.version += 1;
    }

    /// Frame `index`'s copy of the current pixels. Call after waiting for that
    /// frame's previous use to retire.
    fn place(&mut self, device: &ID3D12Device, index: usize) -> Option<Placement> {
        let (x, y) = self.origin?;
        if self.version == 0 {
            return None;
        }
        let pitch = layout::row_pitch(self.size.0);
        let slot = self.uploads.get_mut(index)?;
        if slot.is_none() {
            match create_upload(device, pitch, self.size.1) {
                Ok(upload) => *slot = Some(upload),
                Err(error) => {
                    crate::diagnostics::log(&format!("overlay panel disabled: upload buffer {:?}", error.code()));
                    self.origin = None;
                    return None;
                }
            }
        }
        let upload = slot.as_mut()?;
        if upload.version != self.version {
            // SAFETY: the buffer is mapped for its lifetime and holds
            // `pitch * height` bytes. The caller waited for the frame that
            // last read it, so the GPU is not using it.
            unsafe { write_pixels(upload, &self.pixels, self.size, self.format) };
            upload.version = self.version;
        }
        Some(Placement {
            buffer: upload.buffer.clone(),
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: self.dxgi_format,
                    Width: self.size.0,
                    Height: self.size.1,
                    Depth: 1,
                    RowPitch: upload.pitch,
                },
            },
            x,
            y,
        })
    }
}

impl Overlay {
    pub(super) fn new(format: DXGI_FORMAT, width: u32, height: u32) -> Self {
        let corner = Corner::parse(std::env::var("TUXBOX_PROGRESS_OVERLAY_POS").ok().as_deref());
        let surface = Surface::new(format, (width, height), (layout::BASE_WIDTH, layout::BASE_HEIGHT), corner);
        let mode = if surface.origin.is_some() { Mode::from_env() } else { Mode::Off };
        Self { mode, surface, key: None, started: Instant::now() }
    }

    /// Draw the panel into frame `index`'s upload buffer when it should be on
    /// screen. Call after waiting for that frame's previous use to retire.
    pub(super) fn prepare(&mut self, device: &ID3D12Device, index: usize) -> Option<Placement> {
        if self.mode == Mode::Off {
            return None;
        }
        let snapshot = progress::snapshot();
        if !progress::visible(self.mode, &snapshot) {
            return None;
        }
        let phase = if snapshot.working() {
            u32::try_from((self.started.elapsed().as_millis() / STEP_MS) % u128::from(PERIOD)).expect("below PERIOD")
        } else {
            0
        };
        let text = progress::lines_for(&snapshot, Locale::from_env());
        let key = (text.clone(), phase);
        if self.key.as_ref() != Some(&key) {
            let drawing = progress_drawing(self.surface.size, self.surface.scale, text, &snapshot, phase);
            self.surface.set(rasterize(self.surface.size, self.surface.scale, &drawing)?);
            self.key = Some(key);
        }
        self.surface.place(device, index)
    }
}

/// Record the panel copy. The target must be in the COPY_DEST state.
pub(super) fn record(list: &ID3D12GraphicsCommandList, target: &ID3D12Resource, placement: &Placement) {
    let mut source = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(placement.buffer.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: placement.footprint },
    };
    let mut destination = D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(target.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // SAFETY: the list is open, both resources belong to its device, and the
    // copy descriptors are consumed during the call. The cloned references
    // inside the ManuallyDrop fields are released right after.
    unsafe {
        list.CopyTextureRegion(&destination, placement.x, placement.y, 0, &source, None);
        ManuallyDrop::drop(&mut source.pResource);
        ManuallyDrop::drop(&mut destination.pResource);
    }
}

fn create_upload(device: &ID3D12Device, pitch: u32, height: u32) -> Result<Upload> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(pitch) * u64::from(height),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut mapped: *mut c_void = core::ptr::null_mut();
    // SAFETY: the descriptors outlive the calls; Map on an upload buffer
    // returns a CPU pointer that stays valid until the resource is released.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut buffer,
        )?;
        let buffer = buffer.ok_or(E_POINTER)?;
        crate::device::charges::committed(device, &buffer, &heap, crate::device::charges::Category::Present);
        buffer.Map(0, None, Some(&mut mapped))?;
        if mapped.is_null() {
            return Err(E_POINTER.into());
        }
        Ok(Upload { buffer, mapped: mapped as usize, pitch, version: 0 })
    }
}

/// # Safety
///
/// `upload` must be mapped and hold `size.1` rows of `upload.pitch` bytes, each wide enough for `size.0`
/// pixels.
unsafe fn write_pixels(upload: &Upload, pixels: &[u32], size: (u32, u32), format: PixelFormat) {
    let (width, height) = (size.0 as usize, size.1 as usize);
    for row in 0..height {
        let line = (upload.mapped + row * upload.pitch as usize) as *mut u32;
        for column in 0..width {
            let rgb = pixels.get(row * width + column).copied().unwrap_or(0);
            let packed =
                layout::pack(format, [((rgb >> 16) & 0xff) as u8, ((rgb >> 8) & 0xff) as u8, (rgb & 0xff) as u8]);
            // SAFETY: row and column are inside the pitch-by-height buffer.
            unsafe { line.add(column).write(packed) };
        }
    }
}

fn colorref(rgb: u32) -> COLORREF {
    // COLORREF is 0x00BBGGRR.
    COLORREF((rgb & 0xff) << 16 | (rgb & 0xff00) | (rgb >> 16 & 0xff))
}

/// A panel's contents: filled rectangles, then lines of text over them.
#[derive(Default)]
struct Drawing {
    /// x, y, width, height, colour.
    fills: Vec<(u32, u32, u32, u32, u32)>,
    /// x, y, text, colour, semibold.
    texts: Vec<(i32, i32, String, u32, bool)>,
}

impl Drawing {
    /// The bordered background every panel starts from, with a left accent strip.
    fn panel((width, height): (u32, u32), scale: u32, strip_colour: u32) -> Self {
        Self {
            fills: vec![
                (0, 0, width, height, BORDER),
                (scale, scale, width - 2 * scale, height - 2 * scale, BACKGROUND),
                (scale, scale, layout::ACCENT_STRIP * scale, height - 2 * scale, strip_colour),
            ],
            texts: Vec::new(),
        }
    }

    /// Lines of text down from the top of the panel (line 0 in semibold).
    fn lines(&mut self, scale: u32, lines: impl IntoIterator<Item = (String, u32)>) {
        self.lines_with_header_gap(scale, 0, lines);
    }

    /// Lines of text with an optional extra vertical gap after line 0.
    fn lines_with_header_gap(&mut self, scale: u32, header_gap: u32, lines: impl IntoIterator<Item = (String, u32)>) {
        let left = ((layout::ACCENT_STRIP + layout::PAD) * scale).cast_signed();
        let top = (layout::TOP_PAD * scale).cast_signed();
        let step = (layout::LINE_HEIGHT * scale).cast_signed();
        let gap = (header_gap * scale).cast_signed();
        for (index, (line, colour)) in lines.into_iter().enumerate() {
            let extra = if index > 0 { gap } else { 0 };
            self.texts.push((
                left,
                top + i32::try_from(index).expect("a few lines") * step + extra,
                line,
                colour,
                index == 0,
            ));
        }
    }
}

fn progress_drawing(size: (u32, u32), scale: u32, text: [String; 5], snapshot: &Snapshot, phase: u32) -> Drawing {
    let strip = if snapshot.compiling > 0 || snapshot.queued > 0 {
        WARNING
    } else if snapshot.working() {
        ACCENT
    } else {
        MUTED
    };
    let mut drawing = Drawing::panel(size, scale, strip);
    let left = (layout::ACCENT_STRIP + layout::PAD) * scale;
    let right_pad = layout::PAD * scale;
    let track_width = size.0 - left - right_pad;
    // Subtle divider separating the header from the counters below.
    let divider_y = (layout::TOP_PAD + layout::LINE_HEIGHT) * scale;
    drawing.fills.push((left, divider_y, track_width, scale, TRACK));

    // Right-aligned percentage badge in the header row when total is known.
    if snapshot.total > 0 {
        let pct = u32::try_from(
            (u64::from(snapshot.shaders.compiled().min(snapshot.total)) * 100) / u64::from(snapshot.total),
        )
        .expect("at most 100");
        let badge = format!("{pct}%");
        let badge_w = u32::try_from(badge.len()).expect("a short badge") * layout::CELL_WIDTH * scale;
        let badge_x = (size.0 - right_pad).saturating_sub(badge_w).cast_signed();
        drawing.texts.push((badge_x, (layout::TOP_PAD * scale).cast_signed(), badge, TEXT, true));
    }

    // Progress bar: deterministic fill when total is known, with a subtle
    // activity sweep while work is in flight; marching block otherwise.
    let bar_y = size.1 - 18 * scale;
    let bar_height = 6 * scale;
    drawing.fills.push((left, bar_y, track_width, bar_height, TRACK));
    if snapshot.total > 0 {
        let fill = layout::progress_fill(track_width, snapshot.shaders.compiled(), snapshot.total);
        let fill_colour = if snapshot.working() { ACCENT } else { MUTED };
        if fill > 0 {
            drawing.fills.push((left, bar_y, fill, bar_height, fill_colour));
        }
        if snapshot.working() {
            let (start, end) = layout::marching_block(track_width, phase, PERIOD);
            let pulse_colour = if end <= fill { TEXT } else { ACCENT };
            drawing.fills.push((left + start, bar_y, end - start, bar_height, pulse_colour));
        }
    } else if snapshot.working() {
        let (start, end) = layout::marching_block(track_width, phase, PERIOD);
        drawing.fills.push((left + start, bar_y, end - start, bar_height, ACCENT));
    } else {
        drawing.fills.push((left, bar_y, track_width, bar_height, MUTED));
    }
    let problems = if snapshot.shaders.timed_out > 0 { WARNING } else { MUTED };
    let pending = if snapshot.compiling > 0 || snapshot.queued > 0 { WARNING } else { MUTED };
    drawing.lines_with_header_gap(
        scale,
        layout::HEADER_GAP,
        text.into_iter().zip([ACCENT, TEXT, problems, MUTED, pending]),
    );
    drawing
}

/// Render a panel to 0x00RRGGBB pixels, top row first.
fn rasterize(size: (u32, u32), scale: u32, drawing: &Drawing) -> Option<Vec<u32>> {
    let (width, height) = size;
    let scale = scale.cast_signed();
    // SAFETY: every handle below is created here, checked, and released
    // before returning. The DIB section memory lives until its bitmap is
    // deleted, and is copied out first.
    unsafe {
        let dc = CreateCompatibleDC(None);
        if dc.is_invalid() {
            return None;
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: u32::try_from(size_of::<BITMAPINFOHEADER>()).expect("a small record"),
                biWidth: width.cast_signed(),
                biHeight: -height.cast_signed(),
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut c_void = core::ptr::null_mut();
        let bitmap = match CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(bitmap) if !bits.is_null() => bitmap,
            _ => {
                let _ = DeleteDC(dc);
                return None;
            }
        };
        let previous = SelectObject(dc, bitmap.into());
        let pixels = core::slice::from_raw_parts_mut(bits.cast::<u32>(), (width * height) as usize);
        for &(x0, y0, w, h, colour) in &drawing.fills {
            for y in y0..(y0 + h).min(height) {
                for x in x0..(x0 + w).min(width) {
                    pixels[(y * width + x) as usize] = colour;
                }
            }
        }

        let make_font = |weight: FONT_WEIGHT| {
            CreateFontW(
                -(layout::FONT_HEIGHT * scale.cast_unsigned()).cast_signed(),
                0,
                0,
                0,
                weight.0.cast_signed(),
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                u32::from(FIXED_PITCH.0 | FF_MODERN.0),
                w!("Consolas"),
            )
        };
        let font = make_font(FW_NORMAL);
        let bold_font = make_font(FW_SEMIBOLD);
        let old_font = SelectObject(dc, font.into());
        SetBkMode(dc, TRANSPARENT);
        for (x, y, line, colour, bold) in &drawing.texts {
            SelectObject(dc, if *bold { bold_font } else { font }.into());
            SetTextColor(dc, colorref(*colour));
            let wide: Vec<u16> = line.encode_utf16().collect();
            let _ = TextOutW(dc, *x, *y, &wide);
        }
        let _ = GdiFlush();
        let out: Vec<u32> = pixels.iter().map(|p| p & 0x00ff_ffff).collect();
        SelectObject(dc, old_font);
        let _ = DeleteObject(bold_font.into());
        let _ = DeleteObject(font.into());
        SelectObject(dc, previous);
        let _ = DeleteObject(bitmap.into());
        let _ = DeleteDC(dc);
        Some(out)
    }
}
