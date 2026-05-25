#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对话框子包。"""
from yolov8.gui.dialogs.train_dialog             import TrainDialog
from yolov8.gui.dialogs.dataset_dialog           import DatasetDialog
from yolov8.gui.dialogs.model_marketplace_dialog import ModelMarketplaceDialog
from yolov8.gui.dialogs.dataset_factory_dialog   import DatasetFactoryDialog
from yolov8.gui.dialogs.about_dialog            import AboutDialog
from yolov8.gui.dialogs.settings_dialog         import SettingsDialog
from yolov8.gui.dialogs.model_optimizer_dialog  import ModelOptimizerDialog
from yolov8.gui.dialogs.attention_config_dialog import AttentionConfigDialog
from yolov8.gui.dialogs.batch_process_dialog    import BatchProcessDialog
from yolov8.gui.dialogs.dataset_check_dialog    import DatasetCheckDialog
from yolov8.gui.dialogs.welcome_wizard_dialog   import WelcomeWizardDialog
from yolov8.gui.dialogs.error_recovery_dialog   import ErrorRecoveryDialog
from yolov8.gui.dialogs.shortcuts_dialog        import ShortcutsDialog
from yolov8.gui.dialogs.command_panel_dialog    import CommandPanelDialog
from yolov8.gui.dialogs.shortcut_settings_dialog_enhanced import ShortcutSettingsDialogEnhanced

__all__ = [
    "AboutDialog",
    "AttentionConfigDialog",
    "BatchProcessDialog",
    "CommandPanelDialog",
    "TrainDialog",
    "DatasetDialog",
    "DatasetCheckDialog",
    "ErrorRecoveryDialog",
    "ModelMarketplaceDialog",
    "ModelOptimizerDialog",
    "DatasetFactoryDialog",
    "SettingsDialog",
    "ShortcutsDialog",
    "ShortcutSettingsDialogEnhanced",
    "WelcomeWizardDialog",
]
