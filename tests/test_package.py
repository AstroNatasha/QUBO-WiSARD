"""Package import and top-level surface."""

import qubo_wisard


def test_import_and_version():
    assert qubo_wisard.__version__ == "0.1.1"


def test_top_level_exports():
    assert hasattr(qubo_wisard, "WiSARD")
    assert hasattr(qubo_wisard, "QUBOSelector")


def test_lower_level_modules_directly_importable():
    from qubo_wisard.activation import build_activation_tensor
    from qubo_wisard.encoding import encode_thermometer, load_tabular_splits
    from qubo_wisard.inference import predict_sparse, random_baseline_weights
    from qubo_wisard.qubo import build_qubo_for_all_classes, build_qubo_matrix
    from qubo_wisard.redundancy import compute_redundancy_matrix
    from qubo_wisard.solver import QUBOSolver, SimulatedAnnealingSolver
    from qubo_wisard.utility import compute_margin_utility

    assert callable(build_activation_tensor)
    assert callable(encode_thermometer)
    assert callable(load_tabular_splits)
    assert callable(predict_sparse)
    assert callable(random_baseline_weights)
    assert callable(build_qubo_for_all_classes)
    assert callable(build_qubo_matrix)
    assert callable(compute_redundancy_matrix)
    assert issubclass(SimulatedAnnealingSolver, QUBOSolver)
    assert callable(compute_margin_utility)


def test_legacy_qubo_wizard_alias_still_works():
    """Compatibility shim: old imports must keep working, re-exporting qubo_wisard."""
    import qubo_wizard
    from qubo_wizard.qubo import build_qubo_matrix
    from qubo_wizard.wisard import WiSARD as WiSARD_alias

    import qubo_wisard as canonical

    assert qubo_wizard.WiSARD is canonical.WiSARD
    assert WiSARD_alias is canonical.WiSARD
    assert build_qubo_matrix is canonical.qubo.build_qubo_matrix
