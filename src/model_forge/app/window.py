"""Main desktop window and initial navigation shell."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMainWindow, QTabWidget, QVBoxLayout, QWidget

from model_forge import __version__
from model_forge.app.architecture_page import ArchitecturePage
from model_forge.app.dataset_page import DatasetPage
from model_forge.app.hardware_page import HardwarePage
from model_forge.app.jobs_page import JobsPage
from model_forge.app.live_timeline_page import LiveTimelinePage
from model_forge.app.settings_page import SettingsPage
from model_forge.app.tokenizer_page import TokenizerPage
from model_forge.app.training_page import TrainingPage
from model_forge.app.training_advisor_page import TrainingAdvisorPage
from model_forge.core.jobs import JobManager


class MainWindow(QMainWindow):
    """Minimal, responsive shell for the Model Forge workflow."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Model Forge")
        self.resize(1180, 760)
        self.setMinimumSize(900, 600)

        self.job_manager = JobManager(parent=self)
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self._dashboard_page(), "Dashboard")
        tabs.addTab(HardwarePage(), "Hardware")
        tabs.addTab(ArchitecturePage(), "Architecture Studio")
        tabs.addTab(DatasetPage(self.job_manager), "Dataset Studio")
        tabs.addTab(TokenizerPage(self.job_manager), "Tokenizer Studio")
        tabs.addTab(JobsPage(self.job_manager), "Jobs")
        training_page = TrainingPage(self.job_manager)
        advisor_page = TrainingAdvisorPage()
        advisor_page.recommendation_ready.connect(training_page.apply_recommendation)
        tabs.addTab(training_page, "Training Studio")
        tabs.addTab(advisor_page, "Training Advisor")
        tabs.addTab(LiveTimelinePage(self.job_manager), "Live Timeline")
        tabs.addTab(self._placeholder_page(
            "Evaluation Lab",
            "Measure instruction following, tool use and regressions.",
        ), "Evaluation")
        tabs.addTab(self._placeholder_page(
            "Model Registry",
            "Track model lineage, adapters, checkpoints and releases.",
        ), "Registry")
        tabs.addTab(SettingsPage(), "Settings")
        tabs.addTab(self._placeholder_page(
            "Export Centre",
            "Package Hugging Face models and validated GGUF/Ollama exports.",
        ), "Export")

        self.setCentralWidget(tabs)
        self.statusBar().showMessage(f"Model Forge {__version__} | Foundation build")

    @staticmethod
    def _dashboard_page() -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(14)

        heading = QLabel("Build models. Understand every step.")
        heading.setObjectName("dashboardHeading")
        heading.setStyleSheet("font-size: 25px; font-weight: 600;")
        layout.addWidget(heading)

        intro = QLabel(
            "Your local model-development workspace. Start with a scratch model, "
            "prepare a dataset, or fine-tune a pretrained assistant."
        )
        intro.setWordWrap(True)
        intro.setMaximumWidth(760)
        layout.addWidget(intro)

        section = QLabel("Development status")
        section.setStyleSheet("font-size: 17px; font-weight: 600; margin-top: 18px;")
        layout.addWidget(section)

        status = QLabel(
            "Scratch-training workflow is now connected\n"
            "• Prepare datasets, train a tokenizer and synchronise model vocabulary.\n"
            "• Launch scratch training with validation, cancellation and checkpoint resume.\n"
            "• Follow real training and validation loss in Live Timeline.\n"
            "• PyTorch and fine-tuning dependencies remain optional; nothing downloads automatically."
        )
        status.setWordWrap(True)
        status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        status.setStyleSheet(
            "QLabel { padding: 18px; border: 1px solid palette(mid); "
            "border-radius: 8px; line-height: 1.5; }"
        )
        layout.addWidget(status)
        layout.addStretch(1)

        footer = QLabel("Local-first • Reproducible • Small-GPU aware")
        footer.setStyleSheet("color: palette(mid);")
        layout.addWidget(footer)
        return page

    @staticmethod
    def _placeholder_page(title: str, description: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        heading = QLabel(title)
        heading.setStyleSheet("font-size: 22px; font-weight: 600;")
        detail = QLabel(description)
        detail.setWordWrap(True)
        detail.setMaximumWidth(720)
        state = QLabel("Planned feature. This area will become functional in a later milestone.")
        state.setStyleSheet("color: palette(mid); margin-top: 18px;")
        layout.addWidget(heading)
        layout.addWidget(detail)
        layout.addWidget(state)
        layout.addStretch(1)
        return page
