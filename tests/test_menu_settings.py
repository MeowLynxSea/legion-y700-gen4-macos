# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Exercise the actual UniXNU save and reload paths with simulated EFI media."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
PATCH = TESTS.parent / "patches/v1.1.0-elden/08-build-tools-and-signing.patch"


def menu_sources():
    patch = PATCH.read_text()
    bridge = patch.split("+++ b/firmware/boot-manager/ErhaiBootBridge.c\n", 1)[1].split("diff --git", 1)[0]
    config = patch.split("+++ b/package/UniXNUPkg/Library/UniXNULib/Config.c\n", 1)[1].split("diff --git", 1)[0]
    bridge_code = "\n".join(line[1:] for line in bridge.splitlines() if line.startswith("+"))
    config_code = "\n".join(line[2:] for line in config.splitlines() if line.startswith("++"))
    return (
        bridge_code[bridge_code.index("VOID ErhaiUpdateConfiguredTimeout"):bridge_code.index("VOID ErhaiRememberLastOs")],
        bridge_code[bridge_code.index("#define MENU_PREFS_FIRST"):bridge_code.index("#define ERHAI_SCM_")],
        config_code[config_code.index("STATIC BOOLEAN\nIsSafeTomlId"):config_code.index("STATIC BOOLEAN\nBufAppend")],
        config_code[config_code.index("EFI_STATUS\nUniXNUConfigSavePrefs"):],
    )


class MenuSettingsTest(unittest.TestCase):
    def test_menu_settings_boot_order(self):
        patch = PATCH.read_text()
        self.assertIn("Config->MenuSourceCrc = boot_guard_crc32 ((CONST UINT8 *)Text, (unsigned)Size);", patch)
        self.assertIn(
            "FilterUninstalledEntries(Config, mInstalledOs);\n"
            "+    LoadMenuPrefs(Config);\n"
            "+    ErhaiApplyRememberedDefault(Config);", patch,
        )

    @unittest.skipUnless(shutil.which("clang"), "clang required for EFI menu tests")
    def test_menu_settings_save_and_reboot(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp)
            (fixture / "MenuPrefs.h").write_text("\n".join(menu_sources()) + "\n")
            exe = fixture / "menu-prefs"
            subprocess.run([
                "clang", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", fixture,
                TESTS / "menu_settings.c", "-lz", "-o", exe,
            ], check=True)
            subprocess.run([exe], check=True)
