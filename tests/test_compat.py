"""The version check that guards the optional LangGraph and LangChain features."""

import unittest

from langchain_anchorbrowser._compat import require


class TestRequire(unittest.TestCase):
    def test_passes_when_the_package_is_new_enough(self):
        require("pydantic", (2, 7), "needs pydantic 2.7")

    def test_names_the_installed_version_when_it_is_too_old(self):
        with self.assertRaisesRegex(ImportError, r"needs pydantic 99\.0\. Found pydantic \d"):
            require("pydantic", (99, 0), "needs pydantic 99.0.")

    def test_compares_the_minor_version_as_a_number(self):
        with self.assertRaisesRegex(ImportError, "Found pydantic"):
            require("pydantic", (2, 1000), "needs a later pydantic.")

    def test_reports_a_package_that_is_not_installed(self):
        with self.assertRaisesRegex(ImportError, "needs no-such-package"):
            require("no-such-package", (1, 0), "needs no-such-package")
