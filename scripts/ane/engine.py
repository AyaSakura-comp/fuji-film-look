"""Apple Neural Engine renderer for run.py (Apple Silicon Macs only).

The `street` look's darktable 5.6.2 pipeline rewritten as native ANE programs: MIL text compiled in memory with the
private AppleNeuralEngine.framework (`_ANEInMemoryModel`), IOSurface inputs/outputs, no CoreML. The CPU only decodes
the RAW (rawpy), computes a few small statistics and hands a 16-bit render to run.py's normal post-processing
(grain, JPEG, metadata, verification, report), exactly like darktable-cli's 16-bit TIFFs.

  frontend      rawprepare, temperature, highlights (opposed), demosaic RCD, flip, exposure, colorin,
                channelmixerrgb (+ the plan's custom-WB CAT)                       frontend.py (CPU decode + ANE)
  toneequal     sign recovery (plan["signs"])                                     toneequal.py
  P1            colorzones "reds first" -> color balance rgb -> sigmoid           stages.py / color.py
  shadhi        shadows & highlights (plan["shadhi"])                             shadhi.py
  LC            local contrast (bilat, local laplacian)                           localcontrast.py
  P2            colorzones + highlight shoulder -> vignette -> rgb curve -> sRGB  stages.py / color.py

Measured 2026-12-04 (Mac mini M4, 16 GB, 331 Sony A7CR 61 MP RAWs): 4.5 s/photo, all on the ANE, vs 3 h 56 min for
the darktable-cli batch of the same folder. Against darktable-cli's 16-bit render rounded to 8 bit: 63-81% of
pixels identical, <0.2% more than one level off (fp16 on the ANE; the largest single-pixel differences sit on
gamut-compressed neon). Developed and validated in the fuji-ane project (per-module tests vs darktable).

Scope (anything else goes to darktable-cli, see run.py --engine): look `street` with default look knobs,
full resolution, Bayer RAWs; `--engine auto` only picks Sony ARW (the validated cameras). The first run builds the
ObjC bridge with `xcrun clang` (Xcode command line tools) and compiles the ANE programs (~1-2 min, cached by
macOS's aned; later runs load them in seconds). Caches: ~/.cache/fuji-film-look/ane.
"""
from __future__ import annotations

import hashlib
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fuji-film-look" / "ane"
ICC = HERE / "darktable_srgb.icc"
LOOKS = {"street"}
VALIDATED_EXT = {".arw"}  # Sony Bayer RAWs (incl. compressed cRAW): validated against darktable-cli
DEFAULT_KNOBS = dict(strength=1.0, brightness=0.0, shadows=0.0, highlights=0.0, vignette=1.0, local_contrast=1.0)
GB_BASE, GB_PER_MP = 0.4, 0.045  # RAM with 2 photos in flight (decode + fp16 stages + 16-bit render)
WORKERS = 2                      # photos in flight: CPU decode / copies of one overlap the other's ANE time


# ------------------------------------------------------------------------------------------------ setup
def build_lib() -> Path:
    """The ObjC bridge (runtime/*.m) as a dylib in the cache, rebuilt when the sources change."""
    rt = HERE / "runtime"
    srcs = [rt / "qa_bridge.m", rt / "ane_rt.m"]
    h = hashlib.sha1(b"".join(p.read_bytes() for p in srcs + sorted((rt / "include").glob("*.h")))).hexdigest()[:12]
    out = CACHE / f"libqa-{h}.dylib"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f".libqa-{os.getpid()}.tmp"
    cmd = ["xcrun", "clang", "-O2", "-fobjc-arc", "-dynamiclib", "-I", str(rt / "include"), "-o", str(tmp),
           *map(str, srcs), "-framework", "Foundation", "-framework", "IOSurface", "-ldl"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"cannot run xcrun clang ({e}); install the Xcode command line tools: xcode-select --install")
    if r.returncode:
        raise RuntimeError("building the ANE bridge failed (Xcode command line tools? xcode-select --install): "
                           + r.stderr.strip()[-400:])
    os.replace(tmp, out)
    for old in CACHE.glob("libqa-*.dylib"):
        if old != out:
            old.unlink(missing_ok=True)
    return out


def cameras_xml(cli: str | None) -> Path | None:
    """darktable's rawspeed cameras.xml (CFA layout, crop, black/white levels), next to darktable-cli."""
    cands = []
    if cli:
        p = Path(cli).resolve()
        cands += [p.parents[1] / "Resources/share/darktable/rawspeed/cameras.xml",
                  p.parents[1] / "share/darktable/rawspeed/cameras.xml"]
    cands.append(Path("/Applications/darktable.app/Contents/Resources/share/darktable/rawspeed/cameras.xml"))
    return next((c for c in cands if c.exists()), None)


def available(cli: str | None = None) -> tuple[bool, str]:
    """(True, "") when this machine can run the ANE engine; sets up the bridge and the caches."""
    if os.environ.get("FUJI_LOOK_NO_ANE"):
        return False, "FUJI_LOOK_NO_ANE is set"
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False, "not an Apple Silicon Mac"
    if not Path("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework").exists():
        return False, "AppleNeuralEngine.framework not found"
    cx = cameras_xml(cli)
    if cx is None:
        return False, "darktable's rawspeed/cameras.xml not found"
    try:
        lib = build_lib()
    except Exception as e:
        return False, str(e)
    os.environ["FUJIANE_LIB"] = str(lib)                      # read when ane.py / kernel.py / frontend.py load
    os.environ["FUJIANE_CACHE"] = str(CACHE / "programs")
    os.environ["FUJIANE_CAMERAS_XML"] = str(cx)
    return True, ""


def look_unsupported(a) -> str | None:
    """Why run.py's look arguments need darktable-cli, or None when the ANE engine renders them."""
    if a.look not in LOOKS:
        return f"look {a.look} is darktable-only (ANE engine: {', '.join(sorted(LOOKS))})"
    if a.size:
        return "--size: the ANE engine renders full resolution only"
    for k, v in DEFAULT_KNOBS.items():
        if abs(float(getattr(a, k, v)) - v) > 1e-9:
            return f"--{k.replace('_', '-')} {getattr(a, k):g}: the ANE engine has the default look knobs only"
    if getattr(a, "zone", None):
        return "--zone: the ANE engine has the default look knobs only"
    return None


def photo_ok(path, forced: bool) -> bool:
    """auto: validated cameras only; --engine ane: any RAW (non-Bayer ones fail and fall back to darktable)."""
    return forced or Path(path).suffix.lower() in VALIDATED_EXT


def mem_gb(mp: float) -> float:
    return GB_BASE + GB_PER_MP * mp


# ----------------------------------------------------------------------------------------------- engine
class Renderer:
    """Compiled ANE programs for one look, shared by every photo (per-photo values travel in z_par)."""

    def __init__(self, look="street"):
        import fuji_look as FL
        import frontend
        import params
        import stages
        from localcontrast import LocalContrast
        self.look, self.s = look, 1.0
        self.P, self.stages, self.frontend = params, stages, frontend
        self.st, self.p1, self.p2 = stages.build(look, s=self.s)
        self.lc = LocalContrast()
        self.detail = FL.LOOKS[look].get("local_contrast", 0.0) * self.s
        self.locks = {k: threading.Lock() for k in ("front", "lc", "shadhi")}
        self._shadhi = None
        self._wcache = {}
        self.p1.build()
        self.p2.build()

    def _weight(self, H, W):
        if (H, W) not in self._wcache:
            self._wcache[(H, W)] = self.stages.vignette_weight(self.st, H, W).astype(np.float16)
        return self._wcache[(H, W)]

    def render(self, path, plan, timing):
        """-> sRGB-encoded float16 [3, H, W] in [0, 1] (darktable's colorout), EXIF orientation applied."""
        stg = self.stages
        t0 = time.time()
        with self.locks["front"]:
            rgb, meta = self.frontend.develop(str(path), ev=float(plan.get("ev", 0.0)),
                                              black=float(plan.get("black", 0.0)), wb_xy=plan.get("wb_xy"))
        if plan.get("signs", 0.0) > 0:  # tone equalizer sign recovery (before colorin in darktable)
            from toneequal import toneequal
            rgb = toneequal(np.asarray(rgb, np.float16), float(plan["signs"]), meta["cam_from_out"],
                            sensor_size=meta["sensor_size"], out=None)
        t1 = time.time()
        dyn = self.P.look_dynamic(self.look, self.s, k=float(plan.get("chroma_keep", 1.0)),
                                  shadows_add=float(plan.get("shadows_add", 0.0)))
        x = self.p1.run([np.asarray(rgb, np.float16)], stg.p1_par(dyn))[0]
        del rgb
        if plan.get("shadhi"):  # shadows & highlights (bilateral), after sigmoid
            with self.locks["shadhi"]:
                if self._shadhi is None:
                    from shadhi import Shadhi
                    self._shadhi = Shadhi()
                sh, hl = plan["shadhi"]
                x = self._shadhi(x, float(sh), float(hl))
        t2 = time.time()
        if self.detail > 0:
            with self.locks["lc"]:
                x = self.lc(x, detail=self.detail)
        t3 = time.time()
        H, W = x.shape[1:]
        y = self.p2.run([np.asarray(x, np.float16), self._weight(H, W)], stg.p2_par(dyn))[0]
        timing.update(frontend=round(t1 - t0, 2), p1=round(t2 - t1, 2), lc=round(t3 - t2, 2),
                      p2=round(time.time() - t3, 2))
        return y


def to_u16(y):
    """[3, H, W] float in [0, 1] -> [H, W, 3] uint16 (darktable's 16-bit TIFF scale), per channel."""
    H, W = y.shape[1:]
    out = np.empty((H, W, 3), np.uint16)
    for c in range(3):
        v = y[c].astype(np.float32)
        v *= 65535.0
        v += 0.5
        np.clip(v, 0, 65535, out=v)
        out[..., c] = v
    return out


# --------------------------------------------------------------------------------------------- metadata
IFD0_KEEP = (0x010E, 0x010F, 0x0110, 0x011A, 0x011B, 0x0128, 0x0131, 0x0132, 0x013B, 0x8298)


def raw_exif(path):
    """EXIF of a TIFF-based RAW (IFD0 subset + Exif + GPS IFDs, no MakerNote), orientation 1 (pixels are
    rotated already), as bytes for PIL's save(exif=...)."""
    from PIL import Image
    try:
        with open(path, "rb") as fh:
            b = fh.read(4 << 20)
        src = Image.Exif()
        src.load(b"Exif\x00\x00" + b)
        ex = Image.Exif()
        for t in IFD0_KEEP:
            v = src.get(t)
            if v not in (None, "", b""):
                ex[t] = v
        ex[0x0112] = 1
        ex[0x0131] = "fuji-film-look ANE engine (darktable 5.6.2 pipeline on the Apple Neural Engine)"
        for ifd in (0x8769, 0x8825):
            d = {k: v for k, v in src.get_ifd(ifd).items() if v not in (None, "", b"") and k != 0x927C}
            if d:
                ex[ifd] = d
        out = ex.tobytes()
        return out if len(out) < 65000 else None
    except Exception:
        return None


def metadata(src, xmp_text: str | None):
    """What run.py's post() writes into the JPEG: darktable's sRGB ICC, the RAW's EXIF, the darktable history
    (the photo's XMP sidecar: the same modules, so the history check applies)."""
    kw = {"icc_profile": ICC.read_bytes()}
    ex = raw_exif(src)
    if ex:
        kw["exif"] = ex
    if xmp_text:
        x = xmp_text.strip()
        if x.startswith("<?xml"):
            x = x.split("?>", 1)[1].lstrip()
        xb = x.encode()
        if len(xb) < 65000:
            kw["xmp"] = xb
    return kw


# ------------------------------------------------------------------------------------------------ batch
def run_batch(items, workdir: Path, on_render, on_fail, gate=None, workers=WORKERS):
    """Render items ({name, src, plan}) in background threads; returns the controlling thread.
    on_render(item, npy_path, timing) / on_fail(item, reason) run on worker threads; gate() blocks a worker
    until the consumer has room (renders are ~0.4 GB each at 61 MP)."""
    def main():
        try:
            R = Renderer()
        except Exception as e:
            for it in items:
                on_fail(it, f"ANE engine start failed: {e!r}")
            return
        q = queue.Queue()
        for it in items:
            q.put(it)

        def worker():
            while True:
                try:
                    it = q.get_nowait()
                except queue.Empty:
                    return
                if gate:
                    gate()
                try:
                    t = {}
                    y = R.render(it["src"], it["plan"], t)
                    arr = to_u16(y)
                    del y
                    p = Path(workdir) / f"{it['name']}.npy"
                    np.save(p, arr)
                    del arr
                    on_render(it, p, t)
                except Exception as e:
                    on_fail(it, repr(e)[:300])

        ths = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(workers, len(items))))]
        for th in ths:
            th.start()
        for th in ths:
            th.join()

    th = threading.Thread(target=main, daemon=True, name="ane-engine")
    th.start()
    return th
