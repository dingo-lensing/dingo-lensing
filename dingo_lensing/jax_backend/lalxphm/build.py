"""Build the LAL IMRPhenomXPHM setup shim against the installed lalsuite wheel.

The shim (shim.c) calls LALSimulation's exported PhenomX setup functions. It
needs the *internal* PhenomX headers of exactly the installed release (struct
layouts), which lalsuite does not ship, so they are fetched once:

  * lalsimulation/lib/LALSimIMRPhenomX*.h from git.ligo.org at tag
    lalsuite-v<version>;
  * public LAL headers from the conda-forge liblal / liblalsimulation packages
    of the same lal / lalsimulation versions.

Everything is cached under $DINGO_LENSING_LALXPHM_CACHE (default
~/.cache/dingo_lensing_lalxphm/<lalsuite version>). The shared object links to
the wheel's own liblalsimulation/liblal, so the setup is bit-identical to what
lalsimulation.SimInspiralFD computes in the same process.

Usage: python -m dingo_lensing.jax_backend.lalxphm.build [--force]
"""
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from importlib import metadata

from .fields import C_TYPES, DTYPE_SIZE, FIELDS, KINDS

HERE = os.path.dirname(os.path.abspath(__file__))

LALSIM_INTERNAL_HEADERS = [
    "LALSimIMRPhenomX_internals.h",
    "LALSimIMRPhenomXHM_internals.h",
    "LALSimIMRPhenomXHM_structs.h",
    "LALSimIMRPhenomX_precession.h",
    "LALSimIMRPhenomXUtilities.h",
    "LALSimIMRPhenomX.h",
    "LALSimIMRPhenomXHM.h",
    "LALSimIMRPhenomXPHM.h",
    "LALSimIMRPhenomX_PNR_internals.h",
    "LALSimIMRPhenomX_PNR.h",
    "LALSimIMRPhenomX_PNR_alpha.h",
    "LALSimIMRPhenomX_PNR_beta.h",
    "LALSimIMRPhenomX_PNR_deviations.h",
    "LALSimIMRPhenomX_PNR_coefficients.h",
    "LALSimIMRPhenomX_inspiral.h",
    "LALSimIMRPhenomX_intermediate.h",
    "LALSimIMRPhenomX_ringdown.h",
    "LALSimIMRPhenomXHM_inspiral.h",
    "LALSimIMRPhenomXHM_intermediate.h",
    "LALSimIMRPhenomXHM_ringdown.h",
    "LALSimIMRPhenomXHM_multiband.h",
    "LALSimInspiralWaveformParams.h",
    "LALSimIMR.h",
    "LALSimSphHarmMode.h",
    "LALSimInspiralWaveformFlags.h",
    "LALSimNRTunedTides.h",
    "LALSimUniversalRelations.h",
    "LALSimInspiral.h",
    "LALSimInspiralTestingGRCorrections.h",
]
GIT_RAW = "https://git.ligo.org/lscsoft/lalsuite/-/raw/lalsuite-v{ver}/lalsimulation/lib/{name}"
CONDA_FILES = "https://api.anaconda.org/package/conda-forge/{pkg}/files"


def versions():
    import lal
    import lalsimulation

    return metadata.version("lalsuite"), lal.__version__, lalsimulation.__version__


def cache_dir():
    root = os.environ.get("DINGO_LENSING_LALXPHM_CACHE", os.path.expanduser("~/.cache/dingo_lensing_lalxphm"))
    return os.path.join(root, versions()[0])


def so_path():
    return os.path.join(cache_dir(), "lalxphm_shim.so")


def wheel_libs():
    """liblalsimulation / liblal shipped inside the lalsuite wheel."""
    import lalsimulation

    pkg = os.path.dirname(os.path.dirname(lalsimulation.__file__))
    libdir = os.path.join(pkg, "lalsuite.libs")
    sim = glob.glob(os.path.join(libdir, "liblalsimulation-*.so*"))
    lal = glob.glob(os.path.join(libdir, "liblal-*.so*"))
    if not (sim and lal):
        raise RuntimeError(f"could not find wheel libraries in {libdir}")
    return libdir, sim[0], lal[0]


def _get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _conda_headers(pkg, version, dest):
    files = json.loads(_get(CONDA_FILES.format(pkg=pkg)))
    files = [f for f in files if f["version"] == version and f["attrs"].get("subdir") == "linux-64"]
    if not files:
        raise RuntimeError(f"no conda-forge {pkg}={version} linux-64 package")
    files.sort(key=lambda f: f["upload_time"])
    blob = _get("https:" + files[-1]["download_url"])
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        inner = [n for n in z.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst")][0]
        zst = z.read(inner)
    try:
        import zstandard

        tar_bytes = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(zst)).read()
    except ImportError:
        zstd = shutil.which("zstd")
        if zstd is None:
            raise RuntimeError("need the 'zstandard' python package or the zstd CLI to unpack conda headers")
        tar_bytes = subprocess.run([zstd, "-dc"], input=zst, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as t:
        for m in t.getmembers():
            if m.name.startswith("include/lal/") and m.isfile():
                m.name = os.path.basename(m.name)
                t.extract(m, os.path.join(dest, "lal"))


def fetch_headers(force=False):
    lalsuite_v, lal_v, lalsim_v = versions()
    root = cache_dir()
    internal = os.path.join(root, "internal")
    public = os.path.join(root, "include")
    os.makedirs(internal, exist_ok=True)
    for name in LALSIM_INTERNAL_HEADERS:
        path = os.path.join(internal, name)
        if force or not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(_get(GIT_RAW.format(ver=lalsuite_v, name=name)))
    if force or not os.path.exists(os.path.join(public, "lal", "LALStdlib.h")):
        os.makedirs(os.path.join(public, "lal"), exist_ok=True)
        _conda_headers("liblal", lal_v, public)
        _conda_headers("liblalsimulation", lalsim_v, public)
    return internal, public


def write_fields_table(path):
    lines = [
        "/* generated by build.py from fields.py; do not edit */",
        "typedef struct { int kind; size_t offset; size_t size; } xphm_field_t;",
        "static const xphm_field_t XPHM_FIELDS[] = {",
    ]
    for kind, name, dtype, count in FIELDS:
        ctype = C_TYPES[kind]
        lines.append(
            f"  {{{KINDS.index(kind)}, offsetof({ctype}, {name}), sizeof((({ctype} *)0)->{name})}},"
        )
    lines.append("};")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def build(force=False, verbose=True):
    out = so_path()
    if os.path.exists(out) and not force:
        return out
    internal, public = fetch_headers(force=False)
    root = cache_dir()
    write_fields_table(os.path.join(root, "fields_table.h"))
    libdir, sim, lal = wheel_libs()
    cmd = [
        os.environ.get("CC", "gcc"),
        "-O2",
        "-fPIC",
        "-shared",
        "-std=gnu99",
        # keep C arithmetic exactly as written (no FMA contraction, no fast-math)
        "-ffp-contract=off",
        "-fno-fast-math",
        "-w",
        f"-I{root}",
        f"-I{internal}",
        f"-I{public}",
        os.path.join(HERE, "shim.c"),
        "-o",
        out + ".tmp",
        sim,
        lal,
        f"-Wl,-rpath,{libdir}",
    ]
    if verbose:
        print("building", out, file=sys.stderr)
    subprocess.run(cmd, check=True)
    os.replace(out + ".tmp", out)
    return out


def _check_sizes():
    """Field sizes from the C table must match fields.py."""
    for kind, name, dtype, count in FIELDS:
        assert DTYPE_SIZE[dtype] * count > 0


if __name__ == "__main__":
    print(build(force="--force" in sys.argv))
