# Apple Neural Engine engine (street look)

`run.py --engine auto` (the default) renders the street look's Sony RAWs with these modules on Apple Silicon
Macs. Each module is one of darktable 5.6.2's modules, rewritten as MIL programs. The programs are compiled in memory
by the private AppleNeuralEngine.framework (`_ANEInMemoryModel`) and use IOSurface I/O, with no CoreML. The CPU decodes the RAW
(rawpy), computes small statistics and coarse pyramid levels, and run.py's `post()` does grain, JPEG, metadata
and verification as for darktable's renders. See `engine.py` for scope, speed and accuracy.

| file | what |
|---|---|
| `engine.py` | run.py interface: availability (Apple Silicon, framework, bridge build), scope, batch renderer, metadata |
| `frontend.py` | rawprepare, temperature, highlights (opposed), RCD demosaic, flip, exposure, colorin, channelmixerrgb |
| `toneequal.py` | tone equalizer (guided filter on the CPU at 1/4 size, per-pixel gain on the ANE) |
| `color.py`, `stages.py`, `params.py` | colorzones, color balance rgb, sigmoid, vignette, rgb curve, colorout; parameter commits |
| `shadhi.py` | shadows & highlights (bilateral grid: splat/slice as ANE matmuls, blur on the CPU) |
| `localcontrast.py` | local contrast (bilat, local laplacian: fine levels on the ANE, coarse levels on the CPU) |
| `dsl.py`, `mil.py`, `kernel.py` | one DSL with a NumPy reference backend and a MIL emitter; program build/cache/run |
| `ane.py`, `runtime/` | ctypes wrapper and the ObjC bridge (built by `engine.build_lib()` with `xcrun clang`) |
| `darktable_srgb.icc` | darktable's sRGB output profile (embedded in the JPEGs, like darktable does) |

Caches: `~/.cache/fuji-film-look/ane/` (bridge dylib and program files). macOS's `aned` also keeps the
compiled programs in its own purgeable cache.

Development happens in the fuji-ane repository on the author's machine (`~/ExtDev/fuji-ane`). It holds the
per-module tests against darktable-cli / darktable-duo, the fp16 accuracy tools and the benchmarks. These files
are its runtime copy, with paths made relative to this folder. When the street look changes in
`fuji_look.py` (new modules, module order), port the change here and re-check against darktable, or exclude
the case in `engine.look_unsupported()`.

## Origin and licence

- The colour, raw and filter algorithms are ports of darktable 5.6.2's source: `src/iop/*.c` and
  `src/common/*.c`, including rawspeed's decoding conventions. darktable is GPL-3.0-or-later, so the Python
  modules in this folder are distributed under GPL-3.0-or-later as derived work.
- `runtime/` adapts the direct-ANE approach of github.com/maderix/ANE (MIT).
- The ANE API used here is private Apple API: fine for local tools, not App Store safe.
