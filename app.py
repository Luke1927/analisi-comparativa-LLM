import sys
import threading

from PyQt6 import uic
from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import (
	QColor,
	QIntValidator,
	QTextBlockFormat,
	QTextCharFormat,
	QTextCursor,
)
from PyQt6.QtWidgets import (
	QApplication,
	QDialog,
	QDialogButtonBox,
	QLabel,
	QLineEdit,
	#QSpinBox,
	QVBoxLayout,
	QWidget,
)

import chatGPT

DIALOG_QSS = """
QDialog { background-color: #14161c; }
QLabel { color: #e6e8ee; font-size: 13px; }
#hintLabel { color: #7b8296; font-size: 11px; }
QLineEdit { background-color: #262a36; color: #e6e8ee; border: 1px solid #333849;
			border-radius: 12px; padding: 8px 12px; font-size: 14px; }
QLineEdit:focus { border: 1px solid #6c5ce7; }
QPushButton { background-color: #262a36; color: #e6e8ee; border: 1px solid #333849;
			  border-radius: 14px; padding: 6px 18px; font-size: 12px; min-width: 60px; }
QPushButton:hover { background-color: #2f3445; }
#okButton { background-color: #6c5ce7; color: white; border: none; font-weight: 600; }
#okButton:hover { background-color: #7d6ff0; }
#okButton:disabled { background-color: #262a36; color: #5c6378; border: 1px solid #333849; }
"""
MIN_AGE = 6
MAX_AGE = 100
STATUS_ONLINE = ("● online", "#4cd964")
STATUS_THINKING = ("● pensando...", "#f5c542")
STATUS_ERROR = ("● errore", "#ff5c5c")


class Bridge(QObject):
	finished = pyqtSignal(str)  # answer text
	failed = pyqtSignal(str)  # error message


class AgeDialog(QDialog):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("LUCE")
		# title bar + close button only: no minimize / maximize
		self.setWindowFlags(
			Qt.WindowType.Dialog
			| Qt.WindowType.WindowTitleHint
			| Qt.WindowType.WindowCloseButtonHint
		)
		self.setFixedSize(360, 200)  # not resizable
		self.setStyleSheet(DIALOG_QSS)

		layout = QVBoxLayout(self)
		layout.setContentsMargins(24, 20, 24, 20)
		layout.setSpacing(10)

		layout.addWidget(QLabel("Quanti anni hai?"))

		self.edit = QLineEdit()
		self.edit.setPlaceholderText("Età")
		self.edit.setValidator(QIntValidator(MIN_AGE, MAX_AGE, self))
		layout.addWidget(self.edit)

		hint = QLabel(f"Inserisci un numero tra {MIN_AGE} e {MAX_AGE}")
		hint.setObjectName("hintLabel")
		layout.addWidget(hint)

		layout.addStretch()

		buttons = QDialogButtonBox(
			QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
		)
		self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
		self.ok_button.setObjectName("okButton")
		buttons.accepted.connect(self.accept)
		buttons.rejected.connect(self.reject)
		layout.addWidget(buttons)

		self.edit.textChanged.connect(self.update_ok)
		self.update_ok()
		self.edit.setFocus()

	def update_ok(self):
		# enabled only if the text is a complete, valid age
		self.ok_button.setEnabled(self.edit.hasAcceptableInput())

	@property
	def age(self):
		return int(self.edit.text())


class MyApp(QWidget):
	def __init__(self, age):
		super().__init__()
		chatGPT.init(age)
		uic.loadUi("app.ui", self)
		self.messageView.clear()
		self.busy = False
		self.pending_text = ""
		self.bridge = Bridge(self)
		self.bridge.finished.connect(self.on_answer)
		self.bridge.failed.connect(self.on_error)
		self.sendButton.clicked.connect(self.on_send)
		self.add_message(chatGPT.welcome_message, outgoing=False)
		self.messageInput.installEventFilter(self)

	def set_status(self, status):
		text, color = status
		self.statusLabel.setText(text)
		self.statusLabel.setStyleSheet(f"color: {color};")

	def set_busy(self, busy):
		self.busy = busy
		self.sendButton.setEnabled(not busy)
		self.messageInput.setReadOnly(busy)  # keeps focus, unlike setEnabled(False)
		self.set_status(STATUS_THINKING if busy else STATUS_ONLINE)

	def eventFilter(self, obj, event):
		if (
			obj is self.messageInput
			and event.type() == QEvent.Type.KeyPress
			and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
		):
			if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
				return False  # let Qt insert the newline
			self.on_send()
			return True  # consume the key: no newline added
		return super().eventFilter(obj, event)

	def add_message(self, text, outgoing=True):
		doc = self.messageView.document()
		cursor = self.messageView.textCursor()
		cursor.movePosition(QTextCursor.MoveOperation.End)

		if not doc.isEmpty():
			cursor.insertBlock()  # new paragraph (inherits the previous format...)

		block = QTextBlockFormat()  # ...so we set everything explicitly
		block.setAlignment(
			Qt.AlignmentFlag.AlignRight if outgoing else Qt.AlignmentFlag.AlignLeft
		)
		block.setBottomMargin(6)
		cursor.setBlockFormat(block)

		char = QTextCharFormat()
		char.setForeground(QColor("#8a7dff" if outgoing else "#aab0c0"))
		cursor.setCharFormat(char)

		cursor.insertText(text)  # plain text: no html escaping needed

		bar = self.messageView.verticalScrollBar()
		bar.setValue(bar.maximum())  # scroll to the newest message

	def on_send(self):
		if self.busy:
			return
		out_msg = self.messageInput.toPlainText().strip()
		if not out_msg:
			return

		self.pending_text = out_msg
		self.add_message(out_msg, outgoing=True)
		self.messageInput.clear()
		self.set_busy(True)

		kwargs = {
			"web_search": self.toggle1.isChecked(),
			"file_search": self.toggle2.isChecked(),
			"model": self.optionsComboBox.currentText(),
		}
		threading.Thread(
			target=self._worker, args=(out_msg, kwargs), daemon=True
		).start()

	def _worker(self, msg, options):
		try:
			reply = chatGPT.chat(msg, **options)
		except Exception as e:  # noqa: BLE001
			self.bridge.failed.emit(str(e))
		else:
			self.bridge.finished.emit(reply)

	def on_answer(self, reply):
		self.add_message(reply, outgoing=False)
		self.set_busy(False)
		self.messageInput.setFocus()

	def on_error(self, err):
		self.set_busy(False)
		self.set_status(STATUS_ERROR)
		self.messageInput.setPlainText(
			self.pending_text
		)  # give the text back to the user
		self.messageInput.setFocus()
		self.add_message(f"Errore: {err}", outgoing=False)


if __name__ == "__main__":
	app = QApplication(sys.argv)
	dialog = AgeDialog()
	if dialog.exec() != QDialog.DialogCode.Accepted:
		sys.exit(0)
	window = MyApp(dialog.age)
	window.show()
	sys.exit(app.exec())
