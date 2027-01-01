//! CPU diagnostic on the probe's position exports. These never feed the
//! timed filter. VS, CS and CPU rounding can differ near a boundary.
use super::{read, visit, words};
use anyhow::{Context, Result, ensure};
use std::path::Path;

#[derive(Debug, PartialEq)]
enum Reason {
    Keep,
    Outside,
    NoSample,
    Face,
}

fn classify(v: [[f32; 4]; 3], cull: u32, front: u32, flip: bool) -> Reason {
    use Reason::*;
    if v.iter()
        .any(|p| p[3] < 1e-5 || p.iter().any(|x| !x.is_finite()))
    {
        return Keep;
    }
    let p = v.map(|[x, y, z, w]| [x / w, y / w, z / w]);
    let lo: [f32; 3] = std::array::from_fn(|i| p[0][i].min(p[1][i]).min(p[2][i]));
    let hi: [f32; 3] = std::array::from_fn(|i| p[0][i].max(p[1][i]).max(p[2][i]));
    if (0..3).any(|i| lo[i] > 1.0001 || hi[i] < [-1.0001, -1.0001, -0.0001][i]) {
        return Outside;
    }
    if (0..3).any(|i| lo[i] < [-0.9999, -0.9999, 0.0001][i] || hi[i] > 0.9999) {
        return Keep;
    }
    let [a, b, c] = p.map(|[x, y, _]| {
        [
            x * 640. + 640.,
            y * (if flip { -360. } else { 360. }) + 360.,
        ]
    });
    const PAD: f32 = 0.03125;
    for i in 0..2 {
        let first = (a[i].min(b[i]).min(c[i]) - (0.5 + PAD)).ceil();
        let last = (a[i].max(b[i]).max(c[i]) - (0.5 - PAD)).floor();
        if first > last {
            return NoSample;
        }
    }
    let (ex, ey, fx, fy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]);
    let det = ex * fy - ey * fx;
    let bound = 2. * PAD * ((ex.abs() + fx.abs()) + (ey.abs() + fy.abs())) + 0.5;
    let is_front = (det > 0.) == (front == 1);
    if det.abs() > bound && cull & (if is_front { 1 } else { 2 }) != 0 {
        Face
    } else {
        Keep
    }
}

#[test]
#[ignore = "requires one capture, no Vulkan"]
fn tiny_triangles_counts() -> Result<()> {
    let path = std::env::var_os("OLDWOLF_TINY_DRAW").context("set OLDWOLF_TINY_DRAW")?;
    let dir = Path::new(&path);
    let state = words(&read(dir, "state.bin")?)?;
    ensure!(
        state.len() == 23 && state[0] <= 2 && state[1] <= 1 && state[2] <= 1,
        "invalid state"
    );
    let positions = read(dir, "positions.bin")?;
    let draws = read(dir, "draws.bin")?;
    ensure!(
        positions.len() == draws.len() * 128,
        "invalid position length"
    );
    let mut counts = [0u64; 4];
    let n = visit(&draws, &read(dir, "indices.bin")?, |g, indices| {
        for tri in indices.chunks_exact(3) {
            let mut vertices = [[0.; 4]; 3];
            for (out, &i) in vertices.iter_mut().zip(tri) {
                let at = (g * 128 + i as usize) * 20;
                ensure!(
                    positions[at + 16..at + 20] == 1u32.to_le_bytes(),
                    "missing vertex {g}/{i}"
                );
                for (x, b) in out.iter_mut().zip(positions[at..at + 16].chunks_exact(4)) {
                    *x = f32::from_le_bytes(b.try_into()?);
                }
            }
            counts[classify(vertices, state[0], state[1], state[2] != 0) as usize] += 1;
        }
        Ok(())
    })?;
    let [left, outside, no_sample, face] = counts;
    println!(
        "{} CPU triangles in={n} culled_face={face} cull_mode={} outside={outside} no_sample={no_sample} left={left}",
        dir.display(),
        state[0]
    );
    Ok(())
}

#[test]
fn tiny_cpu_reasons() {
    use Reason::*;
    let a = [0., 0., 0.5, 1.];
    let tri = [a, [0.5, 0., 0.5, 1.], [0., 0.5, 0.5, 1.]];
    assert_eq!(classify(tri, 2, 0, false), Face);
    assert_eq!(classify(tri, 2, 0, true), Keep);
    assert_eq!(classify(tri, 1, 1, false), Face);
    assert_eq!(classify(tri, 0, 0, false), Keep);
    assert_eq!(classify([a; 3], 2, 0, false), NoSample);
    assert_eq!(classify([[1.1, 0., 0.5, 1.]; 3], 0, 0, false), Outside);
    for v in [
        [0., 0., 0.5, 0.],
        [f32::NAN, 0., 0., 1.],
        [1., 0., 0.5, 1.],
        [0., 0., 0., 1.],
    ] {
        assert_eq!(classify([v; 3], 2, 0, false), Keep);
    }
}
