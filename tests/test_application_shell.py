from PySide6.QtWidgets import QTabWidget

from model_forge.app.evaluation_page import EvaluationPage
from model_forge.app.export_page import ExportPage
from model_forge.app.inference_page import InferencePage
from model_forge.app.registry_page import RegistryPage
from model_forge.app.window import MainWindow


def test_main_window_has_expected_workflow_tabs(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    tabs = window.findChild(QTabWidget)
    assert tabs is not None

    labels = [tabs.tabText(index) for index in range(tabs.count())]
    assert isinstance(tabs.widget(labels.index("Evaluation")), EvaluationPage)
    assert isinstance(tabs.widget(labels.index("Registry")), RegistryPage)
    assert isinstance(tabs.widget(labels.index("Export")), ExportPage)
    assert isinstance(tabs.widget(labels.index("Inference")), InferencePage)
    assert labels == [
        "Dashboard",
        "Hardware",
        "Architecture Studio",
        "Dataset Studio",
        "Tokenizer Studio",
        "Jobs",
        "Training Studio",
        "Fine-Tuning Studio",
        "Training Advisor",
        "Live Timeline",
        "Evaluation",
        "Registry",
        "Settings",
        "Export",
        "Inference",
    ]


def test_main_window_has_product_title(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    assert window.windowTitle() == "Model Forge"
    assert window.minimumWidth() >= 900
