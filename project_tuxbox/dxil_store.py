"""Reuse validated DXIL when a compiler update leaves a shader's HLSL unchanged.

The runtime cache is keyed by the translator binary, so each translator change
starts an empty cache. Most shaders still translate to the same HLSL, and DXC
is nearly all of the compile time. This store keys DXIL by what DXC's output
depends on: the HLSL, the target profile, and the DXC and validator in use.
"""
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
from tempfile import mkstemp

from .inspect import digest
from .shader_prep import has_dxil_container
from .shader_blob import MAX_SHADER_BYTES, bounded_shader, exact_marker, bounded_regular


# Bump when a policy change can make cached DXIL unacceptable under validation.
# Output-equivalent optimisation and fallback variants share the policy value.
POLICY = 1
IDENTITY_FILE = "dxil-identity"
LIBRARIES = ("libdxcompiler*", "libdxil*", "dxcompiler.dll", "dxil.dll")
reused = Counter()

# Compute programs that fix their wave size. Unoptimised, their DXIL has about
# four times the code blocks, and vkd3d-proton's control-flow pass takes minutes
# on the largest: 364 s against 30 s for one ProjectScarlett program. At default
# settings DXC spends nearly all its time in Jump Threading instead, which turning
# lifetime markers off avoids.
COMPUTE_FLAGS = ("-O1", "-disable-lifetime-markers")
# Targets whose cached DXIL depends on the flags above.
VARIANTS = {"cs_6_6": " ".join(COMPUTE_FLAGS)}


def write_identity(cache, version, dxc, dxv, *, compiler_digests=None):
    """Record which DXC toolchain fills this runtime cache. This turns reuse on."""
    dxc, dxv = Path(dxc), Path(dxv)
    libraries = sorted({path for directory in (dxc.parent, dxc.parent.parent / "lib")
                        for pattern in LIBRARIES for path in directory.glob(pattern) if path.is_file()})
    identity = hashlib.sha256(f"{POLICY}\n".encode() + version)
    if compiler_digests is None:
        compiler_digests = (bytes.fromhex(digest(tool)) for tool in (dxc, dxv))
    for tool_digest in compiler_digests:
        identity.update(tool_digest)
    for library in libraries:
        identity.update(bytes.fromhex(digest(library)))
    _publish(cache / IDENTITY_FILE, identity.hexdigest().encode("ascii"))


def _publish(path, data):
    """Replace `path` atomically with `data`."""
    handle, pending = mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(pending, path)
    finally:
        Path(pending).unlink(missing_ok=True)


class DxilStore:
    def __init__(self, root):
        self.root = root

    @classmethod
    def for_cache(cls, cache):
        """The store behind `cache`, or None when reuse is not enabled for it."""
        try:
            identity = bounded_regular(cache / IDENTITY_FILE, 64).decode("ascii")
            if not re.fullmatch(r"[a-f0-9]{64}", identity):
                return None
            # <cache root>/runtime/<translator fingerprint> -> <cache root>/dxil/<toolchain>
            root = cache.parent.parent / "dxil" / identity
            root.mkdir(parents=True, exist_ok=True)
        except (OSError, UnicodeError, ValueError):
            return None
        return cls(root)

    @staticmethod
    def _key_hasher(target):
        tag = f"{target} {VARIANTS[target]}" if target in VARIANTS else target
        return hashlib.sha256(f"{tag}\n".encode("ascii"))

    @staticmethod
    def key(hlsl, target):
        digest = DxilStore._key_hasher(target)
        digest.update(hlsl)
        return digest.hexdigest()

    @staticmethod
    def key_file(hlsl, target):
        """Hash private generated HLSL with bounded memory and unchanged keys."""
        digest = DxilStore._key_hasher(target)
        with hlsl.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def fetch(self, key, output, *, accept=None):
        """Return and stage one bounded, verified snapshot of stored DXIL."""
        try:
            data = bounded_shader(self.root / f"{key}.cso")
            checksum = hashlib.sha256(data).hexdigest().encode("ascii")
            if (exact_marker(self.root / f"{key}.sha256", checksum) and has_dxil_container(data)
                    and (accept is None or accept(data))):
                output.write_bytes(data)
                reused["dxil"] += 1
                return data
        except (OSError, ValueError):
            pass
        output.unlink(missing_ok=True)
        return None

    def save(self, key, data):
        """Keep already-validated DXIL bytes. Failure only costs a later compile."""
        if len(data) > MAX_SHADER_BYTES:
            return
        try:
            _publish(self.root / f"{key}.cso", data)
            _publish(self.root / f"{key}.sha256", hashlib.sha256(data).hexdigest().encode("ascii"))
        except OSError:
            pass

    def is_slow(self, request, target):
        """Whether this request's optimised compile has timed out before."""
        return (self.root / f"{request}.{target}.slow").is_file()

    def mark_slow(self, request, target, limit=None):
        """Record a timeout. `limit` is set when the program had longer than usual."""
        marker = self.root / f"{request}.{target}.slow"
        try:
            if limit is None:
                marker.touch()
            else:
                _publish(marker, f"{limit:.0f}\n".encode("ascii"))
        except OSError:
            pass

    def slow_requests(self, target):
        """The requests whose optimised compile has timed out, now or before one succeeded."""
        return {path.name.removesuffix(f".{target}.{kind}")
                for kind in ("slow", "optimised") for path in self.root.glob(f"*.{target}.{kind}")}

    def slow_limit(self, request, target):
        """Seconds the last timed-out compile was given; 0 for the usual limit, None without one."""
        try:
            text = bounded_regular(self.root / f"{request}.{target}.slow", 32)
        except (OSError, ValueError):
            return None
        return int(text) if text.strip().isdigit() else 0

    def optimised(self, request, target):
        """{DXIL digest: content key} of the long compiles of this request that succeeded."""
        try:
            lines = bounded_regular(self.root / f"{request}.{target}.optimised", 4096).decode("ascii").split("\n")
        except (OSError, ValueError):
            return {}
        return dict(line.split(" ") for line in lines if re.fullmatch(r"[a-f0-9]{64} [a-f0-9]{64}", line))

    def mark_optimised(self, request, target, checksum, content):
        """Record a finished long compile, which clears the slow marker."""
        # The newest few: each translator build can write different HLSL.
        kept = {**{k: v for k, v in self.optimised(request, target).items() if k != checksum}, checksum: content}
        lines = [" ".join(item) for item in list(kept.items())[-16:]]
        try:
            _publish(self.root / f"{request}.{target}.optimised", ("\n".join(lines) + "\n").encode("ascii"))
            (self.root / f"{request}.{target}.slow").unlink(missing_ok=True)
        except OSError:
            pass
