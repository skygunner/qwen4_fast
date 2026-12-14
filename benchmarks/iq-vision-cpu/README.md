# CPU vision dispatch and parity

The [serial run](cpu.txt) compares the original CPU encoder at `000a5ea`, automatic dispatch and a forced portable build on a Core Ultra 7 265K. Each process loads the same F16 mmproj. Times cover encoding one synthetic frame after loading, with 20 threads. They exclude HTTP, image decoding, GPU transfer and language model prefill. Treat single runs as local measurements. The FP16 comparison covers all 972 × 2048 elements at 72 × 54 patches.

The Linux probe preallocates a host destination and uses GNU linker wrapping for the final copy and synchronization. It runs the full vision tower without needing a GPU. Use a baseline x86-64 toolchain. On the test host the distribution's default startup object requires x86-64-v3, so these probes used baseline Arch glibc startup objects via `-Xcompiler=-B<sysroot>/usr/lib/`.

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" Q4_CPU_THREADS=20
dir=$(mktemp -d)
model=models/iq3_xxs/mmproj-F16.gguf
git show 000a5ea:csrc/kernels_vision.cuh > "$dir/kernels_vision.cuh"
probe() {
    name=$1
    shift
    nvcc -O3 -std=c++17 "$@" -Icsrc --use_fast_math -arch=sm_86 -ccbin g++-11 \
        tests/check_vision_cpu.cu -lcublas \
        -Xlinker=--wrap=cudaMemcpyAsync,--wrap=cudaStreamSynchronize -o "$dir/$name"
    "$dir/$name" "$model" 72 54 "$dir/$name.bin"
}
probe original -I"$dir"
probe auto
probe portable -DQ4_VISION_FORCE_PORTABLE
cmp "$dir/original.bin" "$dir/auto.bin"
cmp "$dir/original.bin" "$dir/portable.bin"
```

For runtime dispatch, the same CUDA 13.5 auto probe selected `packed avx2` natively and `portable` under `qemu-x86_64-static -cpu Nehalem` with baseline user libraries. A 2 × 2 patch input matched the original native result. No timing claims are based on emulation. CUDA 12.8 also matched the 2 × 2 reference with one thread. Native 32 × 24 results matched the original on both CUDA 13.5 paths.
