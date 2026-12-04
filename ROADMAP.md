# Roadmap

MIND-Ray is a path tracer written in MIND. Today the MIND renderer runs on the CPU
and a separate hand-written CUDA kernel exists for benchmarking; the two do not
share code. The roadmap closes that gap in the only direction that fits the
project: the GPU render comes from the MIND source.

1. **GPU rendering from the MIND renderer.** Compile `src/main.mind` to the GPU
   through the MIND toolchain and render the three scenes. Gate: the GPU build
   prints the same FNV-1a image hashes as the recorded CPU hashes
   (`b190b3bd`, `6a1239f6`, `842975cb`) for the same arguments; `scripts/test.sh`
   gains a `gpu` leg. When it passes, `native-cuda/` moves to
   `archive/cuda_reference/` beside the earlier reference and the README table is
   rewritten from the CI run. Status: blocked on the compiler's GPU target for
   this program's feature set (f64 scalar math, raw memory intrinsics, stdin/stdout).
2. **Native CPU build.** Build the CPU renderer through the compiler's native
   backend instead of the MLIR route, with unchanged hashes. Status: blocked on f64
   and the memory intrinsics entering the native construct allowlist.
3. **Benchmark honesty.** Until item 1 passes, every published MIND-Ray GPU number
   is labelled as the CUDA reference kernel's number, and the MIND renderer's
   numbers are CPU numbers.
## Research watch — implicit field / SDF rendering (2026-10-28)

**Status: proposed for architectural review; NOT APPROVED, implemented, or release-qualified.** Existing CPU/GPU provenance gates take precedence.

Explore an optional CPU-first MIND renderer path for analytic signed-distance and implicit fields: sphere, box, plane, translation, CSG union/min, intersection/max, difference/max with negation, and ray marching/sphere tracing. Preserve current path-tracer scenes and image-hash fixtures.

Review sign convention, coordinates, step safety factors, Lipschitz bounds, hit/miss thresholds, normals, transforms and CSG seams. An arbitrary implicit function or CSG composition does not necessarily give a true Euclidean signed distance; no blanket guarantees of convergence or reliability.

**Evaluation gate:** compare rays and images with independent analytic references and current renderer; record miss-rate, boundary error, steps, throughput and deterministic image fixtures. GPU experiments require MIND-generated GPU compilation, proven provenance and separate numerical qualification; do not present hand-written CUDA benchmark numbers as MIND compiler results. Only then decide whether to implement the optional feature, without modifying the compiler.

## Hadwiger 3D geometric proof reconstruction (2026-11-30)

Based on recent research (verify claims, revision and artifact rights before reproduction). Status: Proposed; implementation and validation pending. Investigate 3D convex visibility and directional illumination as a separate geometry benchmark; do not replace existing CPU/GPU parity priority. For convex mesh fixtures implement support-plane tests, silhouettes, direction selection and strict visibility margins; verify entire facets or certified continuous coverage rather than sampled vertices alone. Compare against brute-force direction search and existing ray intersection baseline with identical scenes, runtime, memory, coverage and CPU/GPU canonical outputs. Include cube, sphere approximations, tangent rays and nonconvex rejection. The existence theorem is not a finite-sensor placement algorithm.

## Verified native computation and research quality (2026-11-30)

Status: Proposed; implementation and validation pending. Existing technical, rights and release requirements remain in force.

Owned work: Standalone visualization of numerical computation, synthetic activation traces and deterministic replay; no proprietary model data or private dependencies.

Acceptance: pinned fixtures, independent reference, matched budgets where applicable, negative tests, explicit unsupported outcomes; preserve required license notices and confidentiality. No duplicate subsystem or promotion without existing gates.

## Deterministic synthetic fixtures for joint visual output evaluation — 2026-12-01

Extend existing deterministic path tracing and standalone synthetic visualization fixtures for joint visual output evaluation. Produce rights-cleared paired scene/condition/image fixtures with fixed camera, geometry, material, seed and renderer revision; verify exact replay on admitted substrates, conditional consistency and decode comparison through pinned external artifact interfaces. No model engine, training subsystem or private dependency; distinguish renderer performance from neural generation.

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force.

## Float policy, parallel pixel loops and benchmark controls (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. Documentation only. No code of this section exists. No performance claim. The existing items above keep their priority. The renderer keeps its random generator and its image hash function, because the recorded image hashes pin both. An image hash counts as the same on CPU (x86-64 and AArch64), GPU, TPU and NPU only when a run record exists for that substrate. A substrate with no run record has the state UNVERIFIED. This repository has no TPU path and no NPU path today. No result carries the name NPU unless an NPU path computed it.

### GPU image hashes under the float policy (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows item 1 above and the entry "Float fusion policy and bit-equal function versions (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the GPU build of the renderer comes from the MIND source. It uses no fused multiply-add unless the source calls the named fused operation. No estimate instruction enters the square root, which stays the fixed-iteration solve of the source. Each cast between integer and float follows the cells of the compiler entry "One normative table of integer, conversion and evaluation-order results (2026-12-01)". Each substrate gets one run record: the image hash of each scene at the same arguments.

Acceptance: the GPU build prints the recorded CPU image hash for each of the three scenes at the same arguments. An emitted-code check finds no fused instruction in the program. A copy of the program with one planted fused operation fails that check (positive control). The hashes are equal on CPU (x86-64 and AArch64) and GPU. TPU and NPU stay UNVERIFIED until a run record exists. The hand-written reference kernel is outside this entry and stays labelled as a reference.

### Pixel chunks on the parallel loop (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entry "Value-deterministic parallel loops on native threads (2026-12-01)" of the compiler roadmap (2026-12-01) and waits for it.

Owned work: the render loop splits the image into chunks of whole pixels. The chunk size depends on the image size only. The worker count is an input and changes time only. Each chunk owns its work buffers and its generator state. A worker writes only the bytes of its own chunk. The seed of a pixel stays a function of its position and the run seed, so no pixel reads the result of another pixel. The program computes the image hash after the loop, over the whole image in pixel order. No environment value and no hardware probe enters a result.

Acceptance: the image bytes are equal for 1, 2, 3 and 4 workers. They are also equal for the logical processor count and for a count above the number of chunks. A run with injected delays gives the same bytes. A variant that shares the generator state between two chunks fails the test (positive control). The recorded image hashes do not change. A device build uses no host thread and its hashes are those of the entry above.

### Benchmark honesty on the measurement controls (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows item 3 above and the entry "Measurement controls for performance gates (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the benchmark scripts and the benchmark contract of this repository take the measurement controls of that compiler entry. Each label names its statistic, its sample count, its tier and the build flags. The rule that numbers of different tiers are never compared stays. Each timed row prints the image hash, and a row with a different hash is void.

Acceptance: a control of one image against itself gives an interval that contains 1.00. A planted slow-down fails the gate. No performance claim comes from a run with a failed control. A published number from a run that did not follow these controls carries that label.


## Native RISC-V RV64/RVV qualification (2026-12-04)

Status: BACKLOG / NOT_RUN. All new implementation, tests and tooling in Pure MIND; compiler gaps are prerequisites. Existing gates prevail; no procurement or deployment authorized.

- [ ] Consume shared compiler/runtime RVV vectorization for ray intersections, traversal, shading and pixel batches; no handwritten foreign backend.
- [ ] Preserve sampling order, seeds and strict arithmetic profile; qualify tails and masked rays across VLENs. Gate each scene against existing CPU image hashes for exact profiles, and separately label any approved bounded-error profile.
- [ ] Compare matched image quality, rays/s, latency and energy on actual RISC-V hardware; retain scalar fallback. Compiler/runtime own ISA support; mind-lab owns cross-substrate campaigns.
