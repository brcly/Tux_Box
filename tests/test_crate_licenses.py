from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def section(text, name):
    """The body of a TOML table such as [package]; tomllib needs Python 3.11."""
    found = re.search(rf"^\[{re.escape(name)}\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    return found.group(1) if found else ""


def license_of(text, table):
    """`Apache-2.0` for `license = "Apache-2.0"`, `workspace` for `license.workspace = true`."""
    body = section(text, table)
    if re.search(r"^license\.workspace\s*=\s*true\s*$", body, re.M):
        return "workspace"
    found = re.search(r'^license\s*=\s*"([^"]*)"\s*$', body, re.M)
    return found.group(1) if found else None


class CrateLicenses(unittest.TestCase):
    def test_every_workspace_crate_declares_apache_2(self):
        root = (ROOT / "Cargo.toml").read_text()
        members = re.findall(r'"([^"]+)"', re.search(r"^members\s*=\s*\[(.*?)\]", section(root, "workspace"),
                                                     re.M | re.S).group(1))
        self.assertIn("runtime/d3d12", members)
        inherited = license_of(root, "workspace.package")
        for member in members:
            with self.subTest(member=member):
                license = license_of((ROOT / member / "Cargo.toml").read_text(), "package")
                self.assertEqual(inherited if license == "workspace" else license, "Apache-2.0")

    def test_the_shader_compiler_declares_apache_2(self):
        text = (ROOT / "tools/shader-compiler/Cargo.toml").read_text()
        self.assertEqual(license_of(text, "package"), "Apache-2.0")

    def test_reads_both_forms(self):
        self.assertEqual(license_of('[package]\nname = "a"\nlicense.workspace = true\n', "package"), "workspace")
        self.assertEqual(license_of('[package]\nlicense = "MIT"\n[dependencies]\nlicense = "x"\n', "package"),
                         "MIT")
        self.assertIsNone(license_of('[package]\nname = "a"\n[dependencies]\nlicense = "x"\n', "package"))


if __name__ == "__main__":
    unittest.main()
