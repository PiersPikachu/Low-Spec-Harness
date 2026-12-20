#!/bin/sh
# CPU emulation of the NVF4 / F8E4 GPU kernels (one OS thread per CUDA thread) against float64 references.
# Extracts the kernels from crates/cube-gpu/src/kernels.cu, builds with g++ (C++20) and runs. Linux / WSL.
set -e
cd "$(dirname "$0")"
python3 - <<'PY'
s = open('../../../crates/cube-gpu/src/kernels.cu').read()
a = s.index('#define HG_M 128'); b = s.index('// Causal attention over a layer')
c = s.index('// Y[t][r] (+)= bias[r] + g * sum_b s_b')
r0 = s.index('__device__ __forceinline__ void rb_store'); r1 = s.index('extern "C" __global__ void __launch_bounds__(64) unpack_huff_n')
sec = s[a:b] + '\n' + s[r0:r1] + '\n' + s[c:]
open('nvf_section.cu', 'w').write(sec.replace('extern "C" __global__', 'static').replace('__constant__', 'static const'))
PY
g++ -O1 -std=c++20 -ffp-contract=off -pthread emu_nvf.cpp -o emu_nvf
./emu_nvf
