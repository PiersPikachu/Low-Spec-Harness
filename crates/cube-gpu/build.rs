// The GPU kernels (src/kernels.cu) are compiled by NVRTC at run time, for the GPU they run on: the default, and what
// the GPU layer-major rebuild (fast reload) and the sm_80 decode kernels need. With CUBE_NVCC set (1 = `nvcc` on PATH,
// or the path to nvcc; on Windows from a shell where cl.exe is on PATH, e.g. after vcvars64.bat) they are compiled here
// to PTX for compute_70 instead: no NVRTC needed at run time, but the rebuild and the sm_80 kernels are then off.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/kernels.cu");
    println!("cargo:rerun-if-env-changed=CUBE_NVCC");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("kernels.ptx");
    let nvcc = match std::env::var("CUBE_NVCC") {
        Ok(v) if !v.trim().is_empty() && v.trim() != "0" => {
            if v.trim() == "1" {
                "nvcc".to_string()
            } else {
                v.trim().to_string()
            }
        }
        _ => {
            std::fs::write(&out, "").unwrap();
            return;
        }
    };
    let ok = Command::new(&nvcc)
        .args(["--ptx", "-O3", "-arch=compute_70", "-o"])
        .arg(&out)
        .arg("src/kernels.cu")
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        std::fs::write(&out, "").unwrap();
        println!("cargo:warning=CUBE_NVCC is set but {nvcc} did not compile the kernels: they will be compiled by NVRTC at run time");
    }
}
