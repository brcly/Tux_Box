//! Lightweight static localization for the progress and performance overlays.
//!
//! `TUXBOX_OVERLAY_LANG` selects the language (`en` by default, `es` for
//! Spanish). Adding another language only requires a new `Locale` variant and
//! a static `Labels` table; panel widths are derived from `layout::CELL_WIDTH`.

use std::sync::LazyLock;

/// Supported overlay languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Locale {
    En,
    Es,
}

impl Locale {
    /// All supported locales, used by layout-fit tests so no language clips.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 2] = [Self::En, Self::Es];

    /// Parse `TUXBOX_OVERLAY_LANG` (`es` / `es-*` -> `Es`, anything else -> `En`).
    pub(crate) fn parse(value: Option<&str>) -> Self {
        let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::En;
        };
        let lower = raw.to_ascii_lowercase();
        let primary = lower.split(['-', '_', '.']).next().unwrap_or("");
        match primary {
            "es" => Self::Es,
            _ => Self::En,
        }
    }

    pub(crate) fn from_env() -> Self {
        static LOCALE: LazyLock<Locale> =
            LazyLock::new(|| Locale::parse(std::env::var("TUXBOX_OVERLAY_LANG").ok().as_deref()));
        *LOCALE
    }

    pub(crate) const fn labels(self) -> &'static Labels {
        match self {
            Self::En => &EN,
            Self::Es => &ES,
        }
    }
}

/// Static text fragments shared by the progress and performance overlays.
pub(crate) struct Labels {
    pub(crate) idle: &'static str,
    pub(crate) translating: &'static str,
    pub(crate) building: &'static str,
    pub(crate) shaders_compiled: &'static str,
    pub(crate) new_suffix: &'static str,
    pub(crate) unsupported: &'static str,
    pub(crate) timed_out: &'static str,
    pub(crate) pipelines: &'static str,
    pub(crate) failed: &'static str,
    pub(crate) empty: &'static str,
    pub(crate) compiling: &'static str,
    pub(crate) queued: &'static str,
    pub(crate) longest: &'static str,
    pub(crate) no_compiles_pending: &'static str,
    // Performance panel labels
    pub(crate) perf_frame: &'static str,
    pub(crate) perf_longest: &'static str,
    pub(crate) perf_game: &'static str,
    pub(crate) perf_committed: &'static str,
    pub(crate) perf_game_memory: &'static str,
    pub(crate) perf_shaders: &'static str,
    pub(crate) perf_compiling: &'static str,
    pub(crate) perf_none: &'static str,
}

const EN: Labels = Labels {
    idle: "idle",
    translating: "translating",
    building: "building",
    shaders_compiled: "shaders compiled",
    new_suffix: "new",
    unsupported: "unsupported",
    timed_out: "timed out",
    pipelines: "pipelines",
    failed: "failed",
    empty: "empty",
    compiling: "compiling",
    queued: "queued",
    longest: "longest",
    no_compiles_pending: "no pipeline compiles pending",
    perf_frame: "Frame",
    perf_longest: "longest",
    perf_game: "Game",
    perf_committed: "committed",
    perf_game_memory: "Game memory",
    perf_shaders: "Shaders",
    perf_compiling: "Compiling",
    perf_none: "none",
};

const ES: Labels = Labels {
    idle: "inactivo",
    translating: "traduciendo",
    building: "creando",
    shaders_compiled: "shaders compilados",
    new_suffix: "nuevos",
    unsupported: "no soportados",
    timed_out: "expirados",
    pipelines: "pipelines",
    failed: "fallos",
    empty: "vacios",
    compiling: "compilando",
    queued: "cola",
    longest: "mayor",
    no_compiles_pending: "sin compilaciones pendientes",
    perf_frame: "Cuadro",
    perf_longest: "mayor",
    perf_game: "Juego",
    perf_committed: "asignada",
    perf_game_memory: "Memoria juego",
    perf_shaders: "Shaders",
    perf_compiling: "Compilando",
    perf_none: "ninguno",
};
