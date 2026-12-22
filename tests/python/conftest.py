import pytest

FAST_FILES = {
    "test_degree_baseline.py", "test_enrich_audit.py", "test_enrichment.py",
    "test_extract_audit.py", "test_invariants.py", "test_learning_and_leakage.py",
    "test_load_data.py", "test_ml_audit.py", "test_operating_points.py", "test_protdcal.py",
    "test_structure_encoders_synthetic.py", "test_svm.py",
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name in FAST_FILES:
            item.add_marker(pytest.mark.fast)
