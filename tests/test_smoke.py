import variantcontext


def test_package_imports_and_version_exists():
    assert hasattr(variantcontext, "__version__")
