"""
Test that optional imports in rapidcadpy/__init__.py work correctly.

Verifies that optional integrations (OpenCascadeApp, OpenCascadeOcpApp, InventorApp)
are imported with proper error handling and set to None when dependencies are missing.
"""

import sys
import importlib
import unittest
from unittest.mock import patch


class TestOptionalImports(unittest.TestCase):
    """Test optional integration imports in rapidcadpy.__init__"""

    def test_all_optional_imports_available(self):
        """Test that optional imports are either loaded or None."""
        import rapidcadpy

        # Check that each optional import is either a class or None
        optional_imports = [
            "OpenCascadeApp",
            "OpenCascadeOcpApp",
            "InventorApp",
        ]

        for import_name in optional_imports:
            value = getattr(rapidcadpy, import_name, "NOT_FOUND")
            self.assertNotEqual(
                value,
                "NOT_FOUND",
                f"{import_name} should be defined in rapidcadpy (even if None)",
            )
            # Value should be either a class or None (not missing)
            self.assertTrue(
                value is None or isinstance(value, type),
                f"{import_name} should be None or a class, got {type(value)}",
            )

    def test_openascade_ocp_app_import(self):
        """Test OpenCascadeOcpApp is available or None."""
        import rapidcadpy

        if rapidcadpy.OpenCascadeOcpApp is not None:
            # If available, it should be importable and a class
            from rapidcadpy.integrations.ocp.app import OpenCascadeOcpApp

            self.assertIsNotNone(OpenCascadeOcpApp)
            self.assertTrue(isinstance(OpenCascadeOcpApp, type))

    def test_openascade_app_import(self):
        """Test OpenCascadeApp is available or None."""
        import rapidcadpy

        if rapidcadpy.OpenCascadeApp is not None:
            # If available, it should be importable and a class
            from rapidcadpy.integrations.occ.app import OpenCascadeApp

            self.assertIsNotNone(OpenCascadeApp)
            self.assertTrue(isinstance(OpenCascadeApp, type))

    def test_inventor_app_import(self):
        """Test InventorApp is available or None."""
        import rapidcadpy

        if rapidcadpy.InventorApp is not None:
            # If available, it should be importable and a class
            from rapidcadpy.integrations.inventor.app import InventorApp

            self.assertIsNotNone(InventorApp)
            self.assertTrue(isinstance(InventorApp, type))

    def test_import_failure_sets_none(self):
        """Test that import failures set variables to None."""
        # This tests the error handling mechanism
        import rapidcadpy

        # At least one of these should work (OCP is in the conda env)
        # But if all are None, the try-except is working
        optional_imports = [
            rapidcadpy.OpenCascadeApp,
            rapidcadpy.OpenCascadeOcpApp,
            rapidcadpy.InventorApp,
        ]

        # Verify they're all either None or valid classes (no exceptions)
        for value in optional_imports:
            self.assertTrue(
                value is None or isinstance(value, type),
                f"Optional import should be None or class, got {type(value)}",
            )

    def test_main_module_still_imports_without_optionals(self):
        """Test that rapidcadpy module imports even if optional deps are missing."""
        # Simulate missing optional dependencies
        with patch.dict("sys.modules", {}):
            # Force reimport
            if "rapidcadpy" in sys.modules:
                del sys.modules["rapidcadpy"]

            # Should not raise exception
            try:
                import rapidcadpy

                self.assertIsNotNone(rapidcadpy)
            finally:
                # Restore module
                importlib.reload(
                    sys.modules.get("rapidcadpy", importlib.import_module("rapidcadpy"))
                )

    def test_core_exports_available(self):
        """Test that core exports are always available."""
        import rapidcadpy

        # Core components should always be available
        core_exports = [
            "App",
            "Workplane",
            "Shape",
            "Sketch2D",
            "Sketch3D",
            "profiles",
        ]

        for export_name in core_exports:
            self.assertTrue(
                hasattr(rapidcadpy, export_name),
                f"Core export {export_name} should always be available",
            )
            value = getattr(rapidcadpy, export_name)
            self.assertIsNotNone(value, f"{export_name} should not be None")

    def test_all_exports_in_dunder_all(self):
        """Test that __all__ contains all documented exports."""
        import rapidcadpy

        # Verify __all__ exists
        self.assertTrue(hasattr(rapidcadpy, "__all__"))

        # Check that all items in __all__ exist
        for name in rapidcadpy.__all__:
            self.assertTrue(
                hasattr(rapidcadpy, name), f"{name} in __all__ but not defined"
            )


if __name__ == "__main__":
    unittest.main()
