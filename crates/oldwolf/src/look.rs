//! How the picture of the world is finished for the window: the ready looks of
//! `LOOK_STYLE` and the player's own values on top (the LOOK page of the menu).
//! With the console's look and every value at 0 nothing is drawn.

use crate::live::{self, Id};

/// The push constants of `oldwolf_look.hlsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Values {
    exposure: f32,
    contrast: f32,
    pivot: f32,
    shadows: f32,
    vibrance: f32,
    clarity: f32,
    sharp: f32,
    vignette: f32,
    dark: [f32; 4],
    light: [f32; 3],
    /// Size of the wide ring: 1 at 1080 lines.
    far: f32,
    white: [f32; 4],
    texel: [f32; 4],
}

pub(crate) const SIZE: u32 = size_of::<Values>() as u32;
const _: () = assert!(SIZE == 96, "as the shader's block, and every card has 128");

/// The values that leave a picture as it is.
const PLAIN: Values = Values {
    exposure: 1.0, contrast: 1.0, pivot: 0.4, shadows: 0.0, vibrance: 0.0, clarity: 0.0, sharp: 0.0, vignette: 0.0,
    dark: [0.0; 4], light: [0.0; 3], far: 1.0, white: [1.0; 4], texel: [0.0; 4],
};

const fn style(a: [f32; 8], dark: [f32; 3], light: [f32; 3], white: [f32; 3]) -> Values {
    let [exposure, contrast, pivot, shadows, vibrance, clarity, sharp, vignette] = a;
    Values {
        exposure, contrast, pivot, shadows, vibrance, clarity, sharp, vignette,
        dark: [dark[0], dark[1], dark[2], 0.0], light, far: 1.0, white: [white[0], white[1], white[2], 0.0], texel: [0.0; 4],
    }
}

/// By `LOOK_STYLE`: console, Cinema, Vivid, Vice, Clear, Night.
const STYLES: [Values; 6] = [
    PLAIN,
    style([1.00, 1.20, 0.40, 0.10, 0.12, 0.34, 0.35, 0.20], [-0.110, 0.006, 0.120], [0.085, 0.012, -0.100], [1.0, 1.0, 1.0]),
    style([1.05, 1.13, 0.40, 0.20, 0.55, 0.38, 0.42, 0.00], [-0.010, 0.000, 0.020], [0.010, 0.004, -0.010], [1.0, 1.0, 1.02]),
    style([1.03, 1.13, 0.42, 0.16, 0.38, 0.30, 0.35, 0.14], [0.065, -0.055, 0.120], [0.090, -0.016, -0.050], [1.01, 0.992, 1.015]),
    style([1.05, 1.16, 0.42, 0.14, 0.26, 0.50, 0.50, 0.00], [-0.010, 0.000, 0.014], [0.0, 0.0, 0.0], [0.965, 0.985, 1.075]),
    style([1.08, 1.06, 0.32, 0.60, 0.34, 0.36, 0.35, 0.08], [-0.060, 0.004, 0.090], [0.030, 0.006, -0.040], [1.0, 1.0, 1.02]),
];

/// The player's own values, each -100 to 100 and 0 in every look.
pub(crate) const OWN: [Id; 9] = [
    Id::LookBrightness, Id::LookContrast, Id::LookShadows, Id::LookColour, Id::LookClarity, Id::LookSharpness,
    Id::LookWarmth, Id::LookTint, Id::LookVignette,
];

/// What to draw a picture of `size` with; `None`: as it is.
pub(crate) fn now(size: [u32; 2]) -> Option<Values> {
    of(live::int(Id::LookStyle), live::int(Id::LookStylePower), OWN.map(live::int), size)
}

fn of(style: i64, power: i64, own: [i64; 9], [width, height]: [u32; 2]) -> Option<Values> {
    let base = STYLES[usize::try_from(style).unwrap_or(0).min(STYLES.len() - 1)];
    let k = power as f32 / 100.0;
    if own == [0; 9] && (base == PLAIN || power == 0) {
        return None;
    }
    let [brightness, contrast, shadows, colour, clarity, sharp, warmth, tint, vignette] = own.map(|v| v as f32 / 100.0);
    let one = |v: f32| 1.0 + (v - 1.0) * k;
    let [r, g, b, _] = base.white;
    Some(Values {
        exposure: one(base.exposure) + brightness * 0.35,
        contrast: (one(base.contrast) + contrast * 0.4).max(0.5),
        pivot: base.pivot,
        shadows: (base.shadows * k + shadows * 0.7).max(-0.8),
        vibrance: (base.vibrance * k + colour).max(-1.0),
        clarity: base.clarity * k + clarity * 0.5,
        sharp: base.sharp * k + sharp * 0.6,
        vignette: (base.vignette * k + vignette * 0.5).clamp(0.0, 0.9),
        dark: base.dark.map(|v| v * k),
        light: base.light.map(|v| v * k),
        far: height as f32 / 1080.0,
        white: [one(r) * (1.0 + warmth * 0.14) * (1.0 + tint * 0.04), one(g) * (1.0 - tint * 0.08),
            one(b) * (1.0 - warmth * 0.18) * (1.0 + tint * 0.04), 0.0],
        texel: [1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32, 0.0, 0.0],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_console_picture_is_not_touched() {
        let size = [1920, 1080];
        assert_eq!(of(0, 100, [0; 9], size), None);
        assert_eq!(of(3, 0, [0; 9], size), None, "a look with no strength");
        assert!(of(1, 100, [0; 9], size).is_some());
        let own = of(0, 100, [0, 0, 0, -100, 0, 0, 0, 0, 0], size).unwrap();
        assert_eq!(own, Values { vibrance: -1.0, texel: own.texel, white: [1.0, 1.0, 1.0, 0.0], ..PLAIN });
    }

    #[test]
    fn no_value_leaves_what_the_shader_can_do() {
        for style in 0..6 {
            for end in [-100, 100] {
                let v = of(style, 150, [end; 9], [1280, 720]).unwrap();
                assert!(v.exposure > 0.3 && v.contrast >= 0.5 && v.shadows > -1.0 && v.vibrance >= -1.0, "{v:?}");
                assert!((0.0..1.0).contains(&v.vignette) && v.white[..3].iter().all(|w| *w > 0.5), "{v:?}");
            }
        }
    }
}
