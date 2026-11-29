#!/usr/bin/env python3
"""RUSTSEC-2026-0620 semantic probe: build curve25519-dalek 4.x as this job would, and look.

check-dalek-avx512.py reads the build files for settings that could compile the AVX-512 (IFMA)
backend of curve25519-dalek 4.x. This probe does not depend on reading them: it builds every
curve25519-dalek below 5.1.0 in Cargo.lock with the repo's own toolchain, .cargo config and
the job's environment (RUSTFLAGS and friends are inherited, not set), then fails if
(the same signals as citrate-comms#73's check_dalek_build.py; keep them in step)

1. the build script reported cfg(nightly), or a backend other than serial, fiat or simd, in
   cargo's JSON build-script-executed message;
2. the compiled rlib carries AVX-512 IFMA code: a vpmadd52luq/vpmadd52huq instruction
   (objdump -d) or an ifma symbol (nm -C);
3. the probe is blind: no build-script message or rlib, no objdump or nm, a target that is not
   x86_64, or the control fails (the default build must show the AVX2 backend's symbols, so an
   empty scan means "absent", not "unread").

It builds the dev profile: this workspace's release profile uses LTO, which leaves LLVM bitcode
in the rlib that objdump and nm cannot read (the AVX2 control would then fail closed). The cfgs
that select the backend come from the toolchain, RUSTFLAGS and the build script, not from the
profile.

Measured 2026-11-29 on citrate-core-linux-build (stable 1.98.1, x86_64): the default release
build of 4.1.3 has 0 IFMA symbols; with RUSTC_BOOTSTRAP=1 and RUSTFLAGS=--cfg=nightly it has
44 (and the build script still emits no nightly cfg, which is why the code is checked).

Scope: a probe proves the one job it runs in: its toolchain, target, .cargo config and
environment. Here that is the dalek-0620 job, x86_64 Linux with the pinned 1.96.0. A build with another
toolchain, target or flags needs its own run (--target for its triple).

--self-test builds the same crate with RUSTC_BOOTSTRAP=1 and RUSTFLAGS=--cfg=nightly and fails
unless the probe detects the backend.

Usage: probe-dalek-backend.py [--self-test] [--lock Cargo.lock] [--target TRIPLE] [--target-dir DIR]
"""
import argparse
import json
import os
import platform
import shutil
import re
import subprocess
import sys
from pathlib import Path

ADVISORY = "RUSTSEC-2026-0620"
FIXED = (5, 1, 0)
IFMA = re.compile(r"ifma", re.IGNORECASE)
IFMA_INSN = re.compile(r"\bvpmadd52[lh]uq\b")
AVX2 = re.compile(r"avx2")
OK_BACKENDS = {"serial", "fiat", "simd"}
PROFILE: list[str] = []  # dev: see the docstring


def vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("-")[0].split("+")[0].split(".")[:3])


def old_versions(lock_path: Path) -> list[str]:
    # Cargo.lock writes each package as name = "..." then version = "..."; no TOML parser needed.
    text = lock_path.read_text(encoding="utf-8")
    found = re.findall(r'^name = "curve25519-dalek"\nversion = "([^"]+)"$', text, re.MULTILINE)
    return sorted({v for v in found if vtuple(v) < FIXED})


def compiled_for(version: str, env: dict, triple: str) -> bool | None:
    """Whether the build for `triple` compiles curve25519-dalek@version (None: cargo could not say)."""
    r = subprocess.run(["cargo", "tree", "--locked", "-i", f"curve25519-dalek@{version}", "-e", "normal,build",
                        "--target", triple], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    if r.stdout.strip():
        return True
    return False if "nothing to print" in r.stderr else None


def host_triple() -> str:
    r = subprocess.run(["rustc", "-vV"], capture_output=True, text=True)
    m = re.search(r"^host: (\S+)$", r.stdout, re.MULTILINE)
    return m.group(1) if m else ""


def probe(version: str, target_dir: Path, env: dict, triple: str | None = None, standalone: bool = False) -> list[str]:
    """Build curve25519-dalek@version and return the findings (empty = backend not compiled).

    standalone: the self-test of a version no target of this workspace compiles builds it in a
    one-crate scratch package instead (cargo cannot build a package outside the target's graph),
    with this job's toolchain and environment."""
    cwd = None
    if standalone:
        cwd = target_dir / "standalone"
        (cwd / "src").mkdir(parents=True, exist_ok=True)
        (cwd / "Cargo.toml").write_text(f'[package]\nname = "dalek-probe"\nversion = "0.0.0"\nedition = "2021"\npublish = false\n'
                                        f'[dependencies]\ncurve25519-dalek = "={version}"\n[workspace]\n')
        (cwd / "src" / "lib.rs").write_text("pub use curve25519_dalek::EdwardsPoint;\n")
    cmd = ["cargo", "build", *([] if standalone else ["--locked"]), *PROFILE, "-p", f"curve25519-dalek@{version}", "--message-format=json"]
    if triple:
        cmd += ["--target", triple]
    r = subprocess.run(cmd, cwd=cwd, env={**env, "CARGO_TARGET_DIR": str(target_dir)}, capture_output=True, text=True)
    if r.returncode != 0:
        return [f"curve25519-dalek {version}: the probe build failed:\n{r.stderr[-2000:]}"]
    rlib = None
    cfgs = None
    for line in r.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if f"curve25519-dalek@{version}" not in m.get("package_id", "") and f"curve25519-dalek#{version}" not in m.get("package_id", ""):
            continue
        if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "curve25519_dalek":
            rlib = next((f for f in m.get("filenames", []) if f.endswith(".rlib")), rlib)
        if m.get("reason") == "build-script-executed":
            cfgs = m.get("cfgs")
    findings = []
    if not isinstance(cfgs, list):
        return [f"curve25519-dalek {version}: blind: cargo reported no build-script message for it"]
    if rlib is None:
        return [f"curve25519-dalek {version}: blind: no rlib in the build output"]
    if "nightly" in cfgs:
        findings.append(f"curve25519-dalek {version}: its build script set cfg(nightly) (a nightly compiler)")
    backends = {m.group(1) for c in cfgs if (m := re.fullmatch(r'curve25519_dalek_backend="?([a-z0-9_]+)"?', c))}
    if not backends or not backends <= OK_BACKENDS:
        findings.append(f"curve25519-dalek {version}: backend cfg {sorted(backends) or 'missing'} is not one of {sorted(OK_BACKENDS)}")
    dis = subprocess.run(["objdump", "-d", rlib], capture_output=True, text=True)
    if dis.returncode != 0:
        return findings + [f"curve25519-dalek {version}: blind: objdump could not read {rlib}: {dis.stderr[-300:]}"]
    if IFMA_INSN.search(dis.stdout):
        findings.append(f"curve25519-dalek {version}: AVX-512 IFMA instructions (vpmadd52*) in {Path(rlib).name}")
    nm = subprocess.run(["nm", "-C", rlib], capture_output=True, text=True)
    if nm.returncode != 0:
        return findings + [f"curve25519-dalek {version}: blind: nm could not read {rlib}: {nm.stderr[-300:]}"]
    hits = sorted({l.split()[-1] for l in nm.stdout.splitlines() if IFMA.search(l)})
    if hits:
        findings.append(f"curve25519-dalek {version}: {len(hits)} AVX-512 IFMA symbol(s) in {Path(rlib).name}, e.g. {hits[0]}")
    if not AVX2.search(nm.stdout):
        findings.append(f"curve25519-dalek {version}: control failed: no AVX2 backend symbols, so the scan may be blind")
    return findings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--lock", default="Cargo.lock")
    ap.add_argument("--target", default=None, help="target triple (default: the host)")
    ap.add_argument("--target-dir", default="target/dalek-probe")
    args = ap.parse_args()
    arch = args.target.split("-")[0] if args.target else platform.machine()
    if arch not in ("x86_64", "AMD64"):
        print(f"{ADVISORY} probe: blind: must probe an x86_64 target (AVX-512 is x86_64 only), not {arch}")
        sys.exit(1)
    for tool in ("cargo", "objdump", "nm"):
        if shutil.which(tool) is None:
            print(f"{ADVISORY} probe: blind: {tool} not found")
            sys.exit(1)
    versions = old_versions(Path(args.lock))
    if not versions:
        print(f"{ADVISORY} probe: no curve25519-dalek below 5.1.0 in {args.lock}: the acceptance is stale, remove it")
        sys.exit(1)
    target = Path(args.target_dir)
    if args.self_test:
        env = {**os.environ, "RUSTC_BOOTSTRAP": "1", "RUSTFLAGS": (os.environ.get("RUSTFLAGS", "") + " --cfg=nightly").strip()}
        missed = {}
        for v in versions:
            found = probe(v, target / "self-test", env, args.target, standalone=not compiled_for(v, dict(os.environ), args.target or host_triple()))
            if not any("IFMA" in f and "control" not in f for f in found):
                missed[v] = found
        if missed:
            print(f"{ADVISORY} probe self-test FAILED: the forced backend was not detected:",
                  *(f"{v}: {f}" for v, fs in missed.items() for f in (fs or ["no findings"])), sep="\n  ")
            sys.exit(1)
        print(f"{ADVISORY} probe self-test: the forced AVX-512 backend is detected ({', '.join(versions)})")
        return
    triple = args.target or host_triple()
    env = dict(os.environ)
    findings, skipped = [], []
    for v in versions:
        used = compiled_for(v, env, triple)
        if used is None:
            findings.append(f"curve25519-dalek {v}: blind: cargo tree could not say whether {triple} compiles it")
        elif not used:
            skipped.append(v)  # lockfile only for this target: nothing of it is built
        else:
            findings += probe(v, target / "job", env, args.target)
    if skipped:
        print(f"{ADVISORY} probe: curve25519-dalek {', '.join(skipped)} is not compiled for {triple} (cargo tree: no path); lockfile only")
    if findings:
        print(f"{ADVISORY} probe failed:", *findings, sep="\n  ")
        sys.exit(1)
    if len(skipped) == len(versions):
        return
    print(f"{ADVISORY} probe: curve25519-dalek {', '.join(v for v in versions if v not in skipped)} built with this job's toolchain, config and "
          f"environment{' for ' + args.target if args.target else ''} has no AVX-512 IFMA backend and no nightly cfg")


if __name__ == "__main__":
    main()
