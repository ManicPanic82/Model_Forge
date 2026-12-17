"""Main desktop window and guided workflow navigation."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QLabel, QMainWindow, QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from model_forge import __version__
from model_forge.app.architecture_page import ArchitecturePage
from model_forge.app.dataset_page import DatasetPage
from model_forge.app.hardware_page import HardwarePage
from model_forge.app.inference_page import InferencePage
from model_forge.app.finetuning_page import FineTuningPage
from model_forge.app.evaluation_page import EvaluationPage
from model_forge.app.export_page import ExportPage
from model_forge.app.registry_page import RegistryPage
from model_forge.app.jobs_page import JobsPage
from model_forge.app.live_timeline_page import LiveTimelinePage
from model_forge.app.settings_page import SettingsPage
from model_forge.app.tokenizer_page import TokenizerPage
from model_forge.app.training_page import TrainingPage
from model_forge.app.training_advisor_page import TrainingAdvisorPage
from model_forge.app.workspace_state import WorkspaceState
from model_forge.core.jobs import JobManager


class MainWindow(QMainWindow):
    """Main shell with shared workspace state and a live workflow stepper."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Model Forge")
        self.resize(1180, 760)
        self.setMinimumSize(900, 600)

        self.job_manager = JobManager(parent=self)
        self.workspace = WorkspaceState()
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        self.tabs = tabs
        self.dashboard = self._dashboard_page(tabs)
        tabs.addTab(self.dashboard, "Dashboard")
        tabs.addTab(HardwarePage(), "Hardware")
        tabs.addTab(ArchitecturePage(self.workspace), "Architecture Studio")
        tabs.addTab(DatasetPage(self.job_manager, workspace=self.workspace), "Dataset Studio")
        tabs.addTab(TokenizerPage(self.job_manager, workspace=self.workspace), "Tokenizer Studio")
        tabs.addTab(JobsPage(self.job_manager), "Jobs")
        training_page = TrainingPage(self.job_manager, self.workspace)
        advisor_page = TrainingAdvisorPage()
        advisor_page.recommendation_ready.connect(training_page.apply_recommendation)
        tabs.addTab(training_page, "Training Studio")
        tabs.addTab(FineTuningPage(self.job_manager, self.workspace), "Fine-Tuning Studio")
        tabs.addTab(advisor_page, "Training Advisor")
        tabs.addTab(LiveTimelinePage(self.job_manager), "Live Timeline")
        tabs.addTab(EvaluationPage(self.job_manager), "Evaluation")
        tabs.addTab(RegistryPage(self.job_manager), "Registry")
        tabs.addTab(SettingsPage(), "Settings")
        tabs.addTab(ExportPage(self.job_manager, self.workspace), "Export")
        tabs.addTab(InferencePage(self.job_manager), "Inference")
        for index in (2, 3, 4):
            tabs.widget(index).navigation_requested.connect(self._navigate_to_tab)

        self.workspace.changed.connect(lambda: self._refresh_dashboard(tabs))
        tabs.currentChanged.connect(lambda _index: self._refresh_dashboard(tabs))
        self.setCentralWidget(tabs)
        self.statusBar().showMessage(f"Model Forge {__version__} | Local model-development workspace")

    def _dashboard_page(self, tabs: QTabWidget) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)

        heading = QLabel("Build models. Understand every step.")
        heading.setObjectName("dashboardHeading")
        heading.setStyleSheet("font-size: 25px; font-weight: 600;")
        layout.addWidget(heading)

        intro = QLabel(
            "Your model-development workflow, connected. Model Forge tracks the artifacts "
            "you create and points to the next step. Files remain in your configured workspace."
        )
        intro.setWordWrap(True)
        intro.setMaximumWidth(820)
        layout.addWidget(intro)

        section = QLabel("Your workflow")
        section.setStyleSheet("font-size: 17px; font-weight: 600; margin-top: 12px;")
        layout.addWidget(section)

        self.workflow_rows: list[tuple[QLabel, str, str]] = []
        steps = [
            ("Dataset prepared", "train_split_path", "Dataset Studio"),
            ("Tokenizer trained", "tokenizer_path", "Tokenizer Studio"),
            ("Architecture configured", "config_path", "Architecture Studio"),
            ("Training token stream ready", "train_token_stream_path", "Tokenizer Studio"),
            ("Validation token stream ready", "validation_token_stream_path", "Tokenizer Studio"),
            ("Model training completed", "last_run_path", "Training Studio"),
        ]
        for label, key, _ in steps:
            row = QLabel()
            row.setStyleSheet(
                "QLabel { padding: 10px 12px; border: 1px solid palette(mid); "
                "border-radius: 6px; }"
            )
            layout.addWidget(row)
            self.workflow_rows.append((row, key, label))

        self.validation_note = QLabel("Validation token stream: optional, but recommended.")
        self.validation_note.setStyleSheet("color: palette(mid);")
        layout.addWidget(self.validation_note)

        self.next_button = QPushButton("Next step")
        self.next_button.setMinimumHeight(38)
        self.next_button.clicked.connect(self.open_next_step)
        layout.addWidget(self.next_button)

        footer = QLabel("Local-first • Reproducible • Small-GPU aware")
        footer.setStyleSheet("color: palette(mid); margin-top: 12px;")
        layout.addWidget(footer)
        layout.addStretch(1)
        self._refresh_dashboard(tabs)
        return page

    def _refresh_dashboard(self, tabs: QTabWidget) -> None:
        for row, key, label in self.workflow_rows:
            if key == "validation_token_stream_path" and not self.workspace.has("validation_split_path"):
                row.setText(f"—   {label} (no validation split)")
                continue
            ready = self.workspace.has(key)
            row.setText(f"{'✔' if ready else '✗'}   {label}")
        if not self.workspace.has("train_split_path"):
            self._next_tab = 3
            self.next_button.setText("Next step: Prepare a dataset")
        elif not self.workspace.has("tokenizer_path"):
            self._next_tab = 4
            self.next_button.setText("Next step: Train a tokenizer")
        elif not self.workspace.has("config_path"):
            self._next_tab = 2
            self.next_button.setText("Next step: Configure architecture")
        elif not self.workspace.has("train_token_stream_path"):
            self._next_tab = 4
            self.next_button.setText("Next step: Prepare training token stream")
        elif self.workspace.has("validation_split_path") and not self.workspace.has("validation_token_stream_path"):
            self._next_tab = 4
            self.next_button.setText("Next step: Prepare validation token stream")
        elif not self.workspace.has("last_run_path"):
            self._next_tab = 6
            self.next_button.setText("Next step: Train your model")
        else:
            self._next_tab = 10
            self.next_button.setText("Next step: Evaluate your model (planned)")
        validation = self.workspace.has("validation_token_stream_path")
        validation_split = self.workspace.has("validation_split_path")
        self.validation_note.setText(
            "✔ Validation token stream ready." if validation
            else ("○ Validation split detected. Prepare its token stream before training."
                  if validation_split else "○ No validation split available. Training can proceed without validation.")
        )

    def open_next_step(self) -> None:
        self.tabs.setCurrentIndex(self._next_tab)

    def _navigate_to_tab(self, title: str) -> None:
        for index in range(self.tabs.count()):
            if self.tabs.tabText(index) == title:
                self.tabs.setCurrentIndex(index)
                return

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
