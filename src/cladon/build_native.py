"""Portable C++20/OpenMP native library builder for CLADON (zero nvcc required)."""
from __future__ import annotations
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path


def _macos_omp_flags() -> list[str]:
    for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
        inc = Path(prefix) / "include"
        lib = Path(prefix) / "lib"
        if (inc / "omp.h").exists() and lib.exists():
            return ["-Xpreprocessor", "-fopenmp", f"-I{inc}", f"-L{lib}", "-lomp"]
    brew = shutil.which("brew")
    if brew:
        r = subprocess.run([brew, "--prefix", "libomp"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            prefix = Path(r.stdout.strip())
            if (prefix / "include" / "omp.h").exists():
                return ["-Xpreprocessor", "-fopenmp", f"-I{prefix / 'include'}", f"-L{prefix / 'lib'}", "-lomp"]
    return []


def _find_cxx() -> str:
    cxx = os.environ.get("CXX")
    if not cxx:
        for cand in ["x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"]:
            p = shutil.which(cand)
            if p:
                cxx = p
                break
    if not cxx:
        raise RuntimeError("No C++20 compiler found (set CXX or install g++/clang++).")
    return cxx


def tree_library() -> Path:
    """Keep a locally compiled GPU tree companion from outliving its source or fatbin version."""
    pkg_root = Path(__file__).resolve().parent
    root = pkg_root / "_native"
    digest = hashlib.sha256()
    for src in sorted(root.iterdir()):
        if src.suffix in (".hpp", ".cpp", ".cu"):
            digest.update(src.name.encode())
            digest.update(hashlib.sha256(src.read_bytes()).digest())
    fb = pkg_root / "data" / "cladon_phylo_cuda.fatbin"
    if fb.is_file():
        digest.update(b"cladon_phylo_cuda.fatbin")
        digest.update(hashlib.sha256(fb.read_bytes()).digest())
    return root / f"libcladon_tree_{digest.hexdigest()[:16]}.so"


def build_cuda_tree(portable: bool = False, verbose: bool = True) -> str:
    """Build the CUDA ML tree companion library.

    When precompiled multi-arch `data/cladon_phylo_cuda.fatbin` is present, compiles with
    plain C++20 (`cladon_phylo_cuda_driver.cpp` + `dlopen("libcuda.so.1")`, zero nvcc required!).
    Falls back to local `nvcc` compilation only when the precompiled fatbin is absent.
    """
    if platform.system() != "Linux":
        raise RuntimeError("The CUDA tree library requires Linux.")
    out = tree_library()
    pkg_root = Path(__file__).resolve().parent
    fb = pkg_root / "data" / "cladon_phylo_cuda.fatbin"
    cxx = _find_cxx()

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        lib = Path(tmp) / out.name
        if fb.is_file():
            flags = [
                "-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", "-Wl,-Bsymbolic", "-fopenmp",
                "-DCLADON_CUDA", f"-I{out.parent}",
            ]
            if platform.machine().lower() in ("x86_64", "amd64"):
                flags.append("-march=x86-64" if portable else "-march=native")
            cmd = [
                cxx, *flags,
                str(out.parent / "cladon_native.cpp"),
                str(out.parent / "cladon_phylo_cuda_driver.cpp"),
                "-ldl", "-o", str(lib),
            ]
            if verbose:
                print("Building zero-toolkit CUDA driver tree library:", " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"CUDA driver tree build failed:\n{r.stderr}")
        else:
            nvcc = shutil.which("nvcc")
            if not nvcc:
                raise RuntimeError("Install the CUDA toolkit or ship cladon_phylo_cuda.fatbin to build the CUDA tree library.")
            host = Path(tmp) / "tree.o"
            commands = [
                [cxx, "-O3", "-std=c++20", "-fPIC", "-fopenmp", "-ffp-contract=off",
                 "-DCLADON_CUDA", "-c", str(out.parent / "cladon_native.cpp"), "-o", str(host)],
                [nvcc, "-ccbin", cxx, "-O3", "-std=c++20", "-arch=native", "--shared", "--cudart=static",
                 "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
                 "-Xcompiler=-fPIC,-fopenmp,-ffp-contract=off", "-Xlinker=-Bsymbolic",
                 str(out.parent / "cladon_cuda.cu"), str(host), "-ldl", "-o", str(lib)],
            ]
            for cmd in commands:
                if verbose:
                    print("Building CUDA tree library:", " ".join(cmd))
                subprocess.run(cmd, check=True)
        if lib.exists():
            lib.replace(out)
        for old_so in out.parent.glob("libcladon_tree_*.so"):
            if old_so != out:
                try:
                    old_so.unlink()
                except OSError:
                    pass
    return str(out)


def build_native(portable: bool = False, verbose: bool = True) -> str:
    pkg_dir = os.path.dirname(__file__)
    native_dir = os.path.join(pkg_dir, "_native")
    src = os.path.join(native_dir, "cladon_native.cpp")
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    out = os.path.join(native_dir, f"libcladon_native{ext}")
    cxx = _find_cxx()

    flags = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", f"-I{native_dir}"]
    if not portable and platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-march=native")
    if platform.system() == "Darwin":
        omp = _macos_omp_flags()
        if omp:
            cmd = [cxx, *flags, *omp, src, "-o", out]
            if verbose:
                print("Building CLADON native C++20/OpenMP library:", " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                if verbose:
                    print(f"Built {out} ({os.path.getsize(out) / 1024:.1f} KiB)")
                return out
        cmd = [cxx, *flags, src, "-o", out]
    else:
        cmd = [cxx, *flags, "-fopenmp", src, "-ldl", "-o", out]
    if verbose:
        print("Building CLADON native C++20 library:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Native C++20 build failed:\n{r.stderr}")
    if verbose:
        print(f"Built {out} ({os.path.getsize(out) / 1024:.1f} KiB)")

    return out


if __name__ == "__main__":
    build_native()
    _fb = os.path.join(os.path.dirname(__file__), "data", "cladon_phylo_cuda.fatbin")
    if platform.system() == "Linux" and os.path.isfile(_fb):
        build_cuda_tree()
