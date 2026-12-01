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

Status: BACKLOG / NOT_RUN. Source: recent research; pin exact revision, statements and rights before reuse. Investigate 3D convex visibility and directional illumination as a separate geometry benchmark; do not replace existing CPU/GPU parity priority. For convex mesh fixtures implement support-plane tests, silhouettes, direction selection and strict visibility margins; verify entire facets or certified continuous coverage rather than sampled vertices alone. Compare against brute-force direction search and existing ray intersection baseline with identical scenes, runtime, memory, coverage and CPU/GPU canonical outputs. Include cube, sphere approximations, tangent rays and nonconvex rejection. The existence theorem is not a finite-sensor placement algorithm.

## Verified native computation and research quality (2026-11-30)

Status: BACKLOG / NOT_RUN. Existing priorities, rights, budget and owner gates prevail. No implementation or training launched by this documentation update.

Owned work: Standalone visualization of numerical computation, synthetic activation traces and deterministic replay; no proprietary model data or private dependencies.

Acceptance: pinned fixtures, independent reference, matched budgets where applicable, negative tests, explicit unsupported outcomes; preserve required license notices and confidentiality. No duplicate subsystem or promotion without existing gates.

## PCG-RAY — 2026-12-01

Extend existing deterministic path tracing and standalone synthetic visualization fixtures for joint visual output evaluation. Produce rights-cleared paired scene/condition/image fixtures with fixed camera, geometry, material, seed and renderer revision; verify exact replay on admitted substrates, conditional consistency and decode comparison through pinned external artifact interfaces. No model engine, training subsystem or private dependency; distinguish renderer performance from neural generation.

Status: BACKLOG / NOT_RUN — actionable queued work within existing gates. Local CLI: inspect HEAD and existing interfaces, implement/test earliest eligible owned native task (specification only where gated), debug, record commands, fixture/toolchain hashes and actual results, commit. NOT_RUN alone is not a blocker; record exact prerequisite, owner and unblock condition and continue independent eligible tasks. Existing priorities, rights, confidentiality, budget, native requirements and owner/release gates prevail. Default off; no unsupported promotion. Documentation only; no implementation, training, spend or deployment launched.
