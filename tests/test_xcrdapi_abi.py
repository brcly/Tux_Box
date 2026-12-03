"""The XCRDAPI provider must export the surface it declares, at the documented order.

`tests/fixtures/xcrdapi-surface.json` records the expected entry points, their
ordinals and the interface identities the provider answers. A Windows loader
resolves the whole import table of a consumer before its `DllMain` runs, so one
missing name stops that consumer from loading even when it never calls the
function; the fixture is what the `.def`, the built DLL and `src/abi.rs` are
checked against, with no external material involved.
"""
import json
from pathlib import Path
import re
import unittest

from project_tuxbox.inspect import export_table

ROOT = Path(__file__).resolve().parents[1]
DEF = ROOT / "runtime/xcrdapi/xcrdapi.def"
ABI = ROOT / "runtime/xcrdapi/src/abi.rs"
FIXTURE = ROOT / "tests/fixtures/xcrdapi-surface.json"
BUILT = ROOT / "build/xcrdapi/xcrdapi.dll"


def surface():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def def_exports(path=DEF):
    """The names the linker exports from the provider, read from its .def."""
    exports = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split(";", 1)[0].strip()
        if not line or line == "EXPORTS" or line.startswith("LIBRARY"):
            continue
        name, _, ordinal = line.partition("@")
        exports[name.strip()] = int(ordinal) if ordinal else None
    return exports


class XcrdapiExportTests(unittest.TestCase):
    def test_def_exports_the_declared_surface(self):
        expected = surface()["exports"]
        self.assertEqual(def_exports(), {name: ordinal for name, ordinal in expected.items()})

    def test_built_provider_exports_the_declared_surface(self):
        if not BUILT.is_file():
            self.skipTest("build/xcrdapi/xcrdapi.dll has not been built")
        slots, _ = export_table(BUILT)
        names = {name for aliases in slots.values() for name in aliases}
        self.assertEqual(sorted(set(surface()["exports"]) - names), [],
                         "the built provider is missing declared exports")


class XcrdapiInterfaceTests(unittest.TestCase):
    """Each interface identity is declared on the trait that answers it."""

    def test_abi_declares_the_interface_identities(self):
        abi = ABI.read_text(encoding="utf-8")
        for trait, iid in surface()["interfaces"].items():
            self.assertRegex(abi, rf'#\[interface\("{iid}"\)\]\s*pub unsafe trait {trait}\b',
                             f"{trait} does not declare the identity {iid}")

    def test_abi_asserts_the_queue_and_request_layout(self):
        abi = ABI.read_text(encoding="utf-8")
        layout = surface()["request_layout"]
        self.assertRegex(abi, rf"assert!\(size_of::<Request>\(\) == {layout['bytes']}\)",
                         "abi.rs does not assert the request size")
        for size in ("QueueDesc", "QueueInfo", "QueueDesc1", "QueueInfo1"):
            self.assertRegex(abi, rf"assert!\(size_of::<{size}>\(\) == \d+\)",
                             f"abi.rs does not assert the size of {size}")
        for field, offset in layout["offsets"].items():
            self.assertRegex(abi, rf"assert!\(core::mem::offset_of!\(Request, {field}\) == {offset}\)",
                             f"abi.rs does not assert the {field} offset {offset}")


if __name__ == "__main__":
    unittest.main()
