//! mlxbench [threads]: matvec speed of MLX affine (MLXA) codes vs huff4 bf16, on Qwen4-35B-A3B expert shapes.
//! Also checks MLXA against a scalar dequantize-then-dot reference.
use cube_engine::kernels::mat_of;
use cube_vault::Codec;
use cube_vault::{huff4, mlxa};
use std::time::Instant;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

fn main() {
    let th: usize = std::env::args().nth(1).map_or(2, |x| x.parse().unwrap());
    rayon::ThreadPoolBuilder::new().num_threads(th).build_global().unwrap();
    let mut s = 7u64;
    for (r, c) in [(512usize, 2048usize), (2048, 512), (4096, 2048)] {
        let bf: Vec<u16> = (0..r * c).map(|_| { let v = ((lcg(&mut s) % 2001) as f32 - 1000.0) * 2e-5; (v.to_bits() >> 16) as u16 }).collect();
        let hb = huff4::compress(&bf, r, c).unwrap();
        let mut blobs = vec![("huff4 bf16".to_string(), hb)];
        for bits in [4u32, 5, 8] {
            let gs = 64;
            let codes: Vec<u8> = (0..r * c * bits as usize / 8).map(|_| lcg(&mut s) as u8).collect();
            let sc: Vec<u8> = (0..r * c / gs).flat_map(|_| (0x3A00u16 + (lcg(&mut s) % 256) as u16).to_le_bytes()).collect();
            let bi: Vec<u8> = (0..r * c / gs).flat_map(|_| (0xBA00u16 + (lcg(&mut s) % 256) as u16).to_le_bytes()).collect();
            blobs.push((format!("MLXA {bits}-bit"), mlxa::blob(bits, gs, r, c, &codes, &sc, &bi).unwrap()));
        }
        for (name, b) in &blobs {
            let m = mat_of(Codec::Huff4, b).unwrap();
            let x: Vec<f32> = (0..c).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
            let mut y = vec![0f32; r];
            m.mv(&x, &mut y, 1);
            if name.starts_with("MLXA") {
                let a = mlxa::MlxA::parse(b).unwrap();
                let w = a.decode();
                let mut worst = 0f64;
                for i in 0..r {
                    let want: f64 = (0..c).map(|j| w[i * c + j] as f64 * x[j] as f64).sum();
                    worst = worst.max((y[i] as f64 - want).abs() / want.abs().max(1e-3));
                }
                assert!(worst < 1e-3, "{name}: kernel vs reference rel err {worst}");
            }
            let it = 200;
            let t = Instant::now();
            for _ in 0..it {
                m.mv(&x, &mut y, 1);
            }
            let ns = t.elapsed().as_secs_f64() * 1e9 / it as f64 / (r * c) as f64;
            println!("{r:5}x{c:<5} {name:12} {:6.2} MB  {ns:.3} ns/weight", b.len() as f64 / 1e6);
        }
    }
}
