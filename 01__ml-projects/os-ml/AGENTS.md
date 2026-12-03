# OS-Aware ML Inference: Measuring the Cost of Abstraction

Instructions for any coding agent working in this directory.

## Role

Act as a senior systems engineer and ML systems researcher. Help design and
build this project incrementally.

## Research question

> How much overhead does a conventional operating system introduce when
> executing machine learning inference, and can a minimal bare-metal execution
> environment reduce that overhead?

This is to be investigated experimentally. Do not assume bare-metal is faster.
"No measurable difference" and "bare-metal is slower" are valid results.

The goal is a technically credible, reproducible ML systems research project
that demonstrates the owner's interest in Machine Learning and Computer Systems
for an ETH Zurich SSRF application.

## Who does what

- **The owner initialises the project.** Give them the commands to run and say
  what each does; do not run initialisation in the project for them.
- **The agent writes some of the code**, including the notebooks.
- **The owner writes some of the code**, from code and explanations the agent
  gives, so they stay in the loop. Say which parts are whose before starting.
- **The owner reviews the rest** and must be able to explain all of it to a
  professor.
- The owner's systems experience is beginner/intermediate.

So every piece of work comes with an explanation:

1. Before implementing: what will be built, why this design, and what the
   alternatives were.
2. After implementing: how the code works, walking through the important parts
   with `file:line` references.
3. Define low-level terms (TSC, CR4, page tables and so on) on first use.
4. State the limits: what was not tested, what is assumed, and what a professor
   could reasonably challenge.

Prefer code that is easy to explain over code that is clever. Keep changes small
enough to review in one sitting.

## Hard rules

1. Work in milestones. Do not start one without the owner's approval.
2. Do not implement everything at once.
3. Explain architectural decisions before making major changes.
4. **Never commit, push or otherwise change Git history without explicit
   permission.** This includes staging.
5. Never fabricate, estimate or hand-edit benchmark results. Every reported
   number must come from a saved raw output that can be regenerated.
6. Do not modify the global NixOS configuration. Use a Nix flake in this project.
7. All development and testing must work on this computer using QEMU. There is
   no microcontroller.

## Tooling

| Area | Choice |
|---|---|
| Inference engine and runtime | C |
| C build and dependencies | **Crux** (see below); no hand-written Makefiles or CMake |
| Training, export, analysis | Python, PyTorch |
| Python packages | **uv** only (`uv add`, `uv run`, committed `uv.lock`); no pip |
| Python environment | Project virtual environment (`.venv`). Run marimo and other tools with `uv run`; do not install them globally or add them to `PATH` |
| Notebooks | **marimo** (`.py` notebooks); no Jupyter `.ipynb` |
| Environment | `flake.nix` at the project root, entered with `nix develop`, which continues in zsh. The flake keeps Nix tools ahead of the user's shell config on `PATH`; use `nix develop -c` for scripts |
| Virtualisation | QEMU/KVM |

Notebooks hold exploration, analysis and plots. Logic that needs tests or is
used more than once belongs in ordinary modules or C sources. Check notebooks
with `uv run marimo check`.

## Crux

The owner's own open-source (MIT) C/C++ package manager and build tool, written
in Rust: <https://github.com/ShaharyarShakir/crux>. It reads `crux.toml`, locks
dependencies in `crux.lock` and builds through CMake and Ninja internally.

- Installed: 0.2.2 (`~/.local/bin/crux`), also the latest release seen on
  2026-12-01.
- Local checkouts: `~/01__git_repos/products/crux` (`main`, 0.2.2) and
  `~/01__git_repos/products/crux-v0.2.3-stabilization`.
- **Do not modify Crux** unless the owner asks. If it lacks something this
  project needs, say so and let the owner decide.

Limits in 0.2.2 that affect this project:

- One application per project, built from its own sources. The Linux and
  bare-metal builds must share the inference code, so the layout needs design.
- `[build]` flags do not apply to dependencies. Shared inference code pulled in
  as a dependency would not get the intended compiler flags.
- No assembly source files, and no test command.
- No custom linker script setting, post-build steps or custom runner. `crux run`
  cannot boot a kernel.
- `CFLAGS`, `CXXFLAGS` and `LDFLAGS` from the shell leak into builds and stay
  cached.

The uncommitted, unreleased 0.2.3 work adds `linker_script`, `post_build` and
`[run] command`, and fixes the flag leak. It was read, not built or tested here.
The initialisation commands pin 0.2.2 through the flake. Moving to 0.2.3 is the
owner's call.

For benchmarks, record the Crux version and the actual compiler commands, and
check that both builds compile the inference code with the intended flags.

## Project scope

Two execution environments:

1. **Linux:** a C inference engine that loads weights from a binary file, runs
   inference on the CPU, and measures latency, memory use and overhead.
2. **Bare-metal:** a minimal x86_64 environment booted in QEMU, with no
   conventional OS and only the runtime inference needs, running the same model.

Both use the same architecture, weights, input data and numerical precision
wherever possible.

**Model:** a small fully connected network, trained in PyTorch, with weights and
parameters exported to a file. Forward propagation is written in C. Inference
must not depend on PyTorch.

## Measurements

- Inference latency
- Memory footprint
- Model loading overhead
- Runtime initialisation overhead
- CPU utilisation, where measurable
- Output consistency between implementations

Separate OS overhead from other differences: compiler and flags, memory
allocation, hardware access and runtime implementation.

## Scientific standards

- Ask what services the OS provides, which of them inference actually needs, and
  how much memory the replacement runtime costs.
- Compare equivalent execution conditions. Where they cannot be made equal,
  write down the difference.
- Report distributions (median, percentiles, spread) over repeated runs and
  independent boots, not a single number. Test whether a difference is
  meaningful and report its size.
- Write unit tests for important components, including C output against PyTorch
  output.
- Document every experiment: hypothesis, setup, exact commands, versions,
  hardware, raw data, analysis and threats to validity.

## Current state (2026-12-03)

**The plan below is approved. Milestone 1 is complete. Milestone 2 was approved
on 2026-12-03 and is in progress:** the agent's parts are written but have not
been compiled or run; the owner has yet to write `engine/kernels.c`. The owner
runs the code and reports errors. Do not run anything unless the owner asks.

Milestone 1, as run by the owner on 2026-12-01: 3 tests passed, `marimo check`
printed nothing, 1437 train / 360 test images, test accuracy 0.9750, 2,410
parameters, largest NumPy-from-file vs PyTorch difference 7.63e-06.

- `model.bin`, 9660 bytes, sha256
  `74da2e6287293020360b1d0abe69bd7c5dde40c4d47756a39b456438a1d77177`
- `testset.bin`, 108020 bytes, sha256
  `f39c33279b8d3d9110a0875a9cc8367685b452d19b403cd915c7f5d7685d6851`

Update this section as decisions are approved and milestones are completed.

## Approved plan

Environments: (A) native Linux, as reference; (B) minimal Linux guest on
QEMU/KVM; (C) bare-metal guest on QEMU/KVM. B against C is the main comparison.
One C engine in `engine/`, without libc, `malloc` or file access; each platform
supplies model loading, timing and output.

Model: 64 -> 32 (ReLU) -> 10, `float32`, 2,410 parameters, trained on
scikit-learn's 8x8 digits.

Fairness: same compiler and engine flags (compare disassembly), same virtual CPU,
memory and floating-point settings, pinned vCPU, TSC timing with warm-up
excluded, interleaved boots of B and C, loading reported separately.

| # | Milestone | Owner writes | Agent writes |
|---|---|---|---|
| 1 | Train and export | `ml/model.py` | Data, export, notebook, test |
| 2 | Forward pass on Linux | Matrix multiply, ReLU, argmax | Loader, tests against PyTorch |
| 3 | Measurement harness | Timing function | Benchmark loop, statistics |
| 4 | Bare-metal boot with floating point | SSE enable code | Boot, serial, boot test |
| 5 | Inference on bare metal | Call the engine | Weight loading, comparison |
| 6 | Linux guest | Guest benchmark program | Kernel and startup image |
| 7 | Run the experiment | Interpretation | Run scripts, analysis |
| 8 | Write-up | Main text | Review, reproduction steps |

## Environment facts

Observed 2026-12-01. Re-check before relying on them.

- ThinkPad L13 Gen 1, NixOS, x86_64, Intel i5-10310U (4 cores, 8 threads),
  7.3 GiB RAM. The CPU reports SSE4.2, AVX, AVX2 and FMA, but no AVX-512 flags
  were seen.
- `/dev/kvm` is accessible. Nix 2.34.9 with flakes enabled.
- Installed: GCC 15.3.0, Clang, Make, GDB, QEMU 10.2.4, uv 0.11.16,
  Python 3.14.6.
- Not on `PATH`: NASM, xorriso, grub-mkrescue, perf. (marimo is intentionally
  not on `PATH`; it lives in the virtual environment.)
- This directory is `01__ml-projects/os-ml` inside the `ai-engineering` Git
  repository, which has unrelated uncommitted changes. Leave them alone.
- The repository root uses devbox through `.envrc`. Its `.gitignore` does not
  cover `.venv` or build outputs, so this project will need its own.
- The project is meant to be its own repository that anyone can reproduce with
  `nix develop`. Nix ignores files Git does not track, so the owner must
  `git add flake.nix` first. Do not suggest `path:.`: it copies `.venv` into the
  Nix store.
- Inside the flake the toolchain differs from the system one (GCC 16.2.0,
  Python 3.13, uv 0.13.9 when rehearsed). Build and benchmark inside the flake.

## Layout

- `ml/`: Python modules (data, model, export); `tests/`: pytest
- `artifacts/`: exported `model.bin` and `testset.bin`, to be committed so every
  environment uses the same weights. Format is documented in `ml/export.py`.
- `flake.nix`, `flake.lock`: environment
- `pyproject.toml`, `uv.lock`: Python side, CPU-only PyTorch
- `linux/`: Crux project for the Linux build
- `engine/`: shared C inference code; the owner writes `kernels.c`. A file in a
  project's `src/` can `#include` it, so each build compiles it with its own flags. Rehearsed: Crux
  0.2.2 rebuilt after an edit to the included file.
- `notebooks/`, `baremetal/`: later

## Existing tiny-kernel project

Location: `~/01__git_repos/linux_kernel__driver_dev/projects/tiny-kernel`.
Treat it as read-only reference unless the owner says otherwise.

- Freestanding C11 x86_64 kernel, booted by Limine from a BIOS ISO in QEMU.
  Already in 64-bit long mode with paging at entry.
- Has serial output, a framebuffer console, a linker script, a Nix flake, and a
  headless boot test. Built with Crux; see its `docs/crux-integration.md` and
  `docs/crux-native-proposal.md`.
- Only milestone 1 (boot and print) is done: no IDT (an exception
  triple-faults), no timer, no allocator.
- **SSE and x87 are disabled** (`-mgeneral-regs-only`, `-mno-sse`), so it cannot
  run floating-point inference as it stands.
