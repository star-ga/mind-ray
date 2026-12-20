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

## Sparse volumetric rendering research (2026-12-09)

Status: Proposed; implementation and validation pending. Documentation-only proposal for later independent review; default off. Existing ownership, holds, release gates and priorities prevail. Reuse qualified components before adding interfaces; no implementation authorized.

After the current MIND-source GPU rendering gate, evaluate sparse volume traversal, active-index processing for field updates, narrow-band distance fields and volume/mesh representations alongside current BVH/analytic SDF paths. Keep random-access traversal for rays when appropriate; benchmark coherent/incoherent rays and empty-space skipping, build/update cost, memory and image/reference correctness. Do not assume arbitrary implicit functions are true Euclidean SDFs. MIND source remains authoritative; external kernels are references, not a replacement for native lowering.

Acceptance: pin exact source, numeric profile and inputs; use independent references and positive/negative controls; compare matched correctness, work, memory, end-to-end latency and failure/refusal behavior as applicable. Report actual measured substrates and scope, not projected parity or novelty; unrun targets UNVERIFIED.

### Geometry preview and projection qualification (2026-12-10)

Status: Proposed; implementation and validation pending. Extend existing rendering research after the native GPU rendering gate. Evaluate deterministic scene ingestion of admitted meshes and implicit surfaces, bounded CPU previews, orthographic and perspective projections and multi-view image references. Separate mesh/topology validity from image correctness; do not infer watertightness or dimensional accuracy from appearance. Compare cold/warm startup, traversal, image fidelity, memory and export overhead on matched scenes. Exact pixel identity only for declared qualified profiles; other profiles use explicit tolerances. No new solid-modeling kernel or external engine dependency. Existing release gates prevail.

## Renderer specification and checked numerical bounds (2026-12-19)

Status: Proposed; implementation and validation pending. Documentation only; default off. Based on recent research. It waits for item 2 above and for the compiler roadmap item GP-06. Item 1 above keeps its priority. Existing ownership, holds, release gates and priorities prevail.

Owned work: a written mathematical specification of what `src/main.mind` computes for one pixel: the camera ray, the ray-sphere, ray-plane and ray-rectangle intersections, the material scatter rules, the seeded sample sequence and the average over the samples. For each step it states the exact real-number result and a declared error bound under the strict `f64` profile. The bounds come from a separately validated interval library, not from the renderer. First step: the intersection routines, checked against an exact or interval reference on a fixed set of rays, with grazing rays, rays that start inside a sphere and rays parallel to a plane. A proof for the whole estimator waits for an approved proof calculus. The recorded image hashes do not change. The hand-written reference kernel is outside this entry.

Acceptance: each intersection result on the fixed ray set lies inside its declared bound. A planted change of one comparison (a strict test made non-strict) fails on a named ray. A case outside the declared domain is reported as outside, never as inside the bound. The recorded image hashes stay as recorded. An image hash counts as the same on CPU (x86-64 and AArch64), GPU, TPU and NPU only when a run record exists for that substrate; a substrate with no run record is UNVERIFIED. No performance claim, no proof claim and no claim of a correct whole image follows from this entry.
