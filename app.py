"""Nexter desktop app: type a message and see which intent the model predicts.

Usage (from the project folder, after 'python train.py'):

    python app.py
"""

from __future__ import annotations

from pathlib import Path

import customtkinter as ctk

from src.classifier import (
    BASELINE_MODEL_PATH,
    NETWORK_MODEL_PATH,
    ModelError,
    Prediction,
    load_model,
    predict,
)
from src.data import LABELS
from src.feedback import FEEDBACK_PATH, save_correction
from src.inputs import MessageError

MODEL_DESCRIPTIONS = {
    "network_pipeline": "neural network",
    "baseline_pipeline": "baseline",
}


def default_model_path() -> Path:
    """The neural network if it has been trained, otherwise the baseline."""
    return NETWORK_MODEL_PATH if NETWORK_MODEL_PATH.is_file() else BASELINE_MODEL_PATH


LABEL_NAMES = {
    "reminder": "Reminder",
    "learning_help": "Learning help",
    "planning": "Planning",
    "motivation": "Motivation",
}
NAME_TO_LABEL = {name: label for label, name in LABEL_NAMES.items()}

ERROR_COLOR = ("#b3261e", "#f2b8b5")
MUTED_COLOR = ("gray35", "gray70")


class NexterApp(ctk.CTk):
    def __init__(self, model_path: Path | None = None, feedback_path: Path = FEEDBACK_PATH):
        super().__init__()
        model_path = Path(model_path) if model_path is not None else default_model_path()
        self.model_name = model_path.stem
        description = MODEL_DESCRIPTIONS.get(self.model_name, self.model_name)
        self.title(f"Nexter ({description})")
        self.geometry("560x600")
        self.minsize(480, 560)

        self.feedback_path = feedback_path
        self.prediction: Prediction | None = None

        self.pipeline = None
        load_error = None
        try:
            self.pipeline = load_model(model_path)
        except ModelError as error:
            load_error = str(error)

        self._build()

        if load_error:
            self.predict_button.configure(state="disabled")
            self.entry.configure(state="disabled")
            self._set_status(load_error, error=True)
        else:
            self.entry.focus_set()

    def _build(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        pad = {"padx": 24}

        ctk.CTkLabel(self, text="Nexter", font=ctk.CTkFont(size=26, weight="bold")).grid(
            row=0, column=0, sticky="w", pady=(20, 0), **pad
        )
        ctk.CTkLabel(
            self,
            text="Type a message and Nexter will predict what you want.",
            text_color=MUTED_COLOR,
        ).grid(row=1, column=0, sticky="w", **pad)

        input_row = ctk.CTkFrame(self, fg_color="transparent")
        input_row.grid(row=2, column=0, sticky="ew", pady=(16, 0), **pad)
        input_row.grid_columnconfigure(0, weight=1)
        self.entry = ctk.CTkEntry(
            input_row, height=36, placeholder_text="e.g. Remind me to study Java tonight"
        )
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", self.on_predict)
        self.predict_button = ctk.CTkButton(
            input_row, text="Predict", width=96, height=36, command=self.on_predict
        )
        self.predict_button.grid(row=0, column=1, padx=(8, 0))

        result = ctk.CTkFrame(self)
        result.grid(row=3, column=0, sticky="ew", pady=(16, 0), **pad)
        result.grid_columnconfigure(1, weight=1)
        self.result_label = ctk.CTkLabel(
            result, text="No prediction yet", font=ctk.CTkFont(size=20, weight="bold")
        )
        self.result_label.grid(row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(12, 0))
        self.confidence_label = ctk.CTkLabel(result, text="", text_color=MUTED_COLOR,
                                             justify="left", wraplength=470)
        self.confidence_label.grid(row=1, column=0, columnspan=3, sticky="w", padx=16, pady=(0, 8))

        self.bars: dict[str, tuple[ctk.CTkProgressBar, ctk.CTkLabel]] = {}
        for i, label in enumerate(LABELS, start=2):
            ctk.CTkLabel(result, text=LABEL_NAMES[label], width=110, anchor="w").grid(
                row=i, column=0, sticky="w", padx=(16, 8), pady=2
            )
            bar = ctk.CTkProgressBar(result)
            bar.set(0)
            bar.grid(row=i, column=1, sticky="ew", pady=2)
            percent = ctk.CTkLabel(result, text="", width=48, anchor="e")
            percent.grid(row=i, column=2, padx=(8, 16), pady=2)
            self.bars[label] = (bar, percent)
        ctk.CTkFrame(result, height=10, fg_color="transparent").grid(row=len(LABELS) + 2, column=0)

        correction = ctk.CTkFrame(self, fg_color="transparent")
        correction.grid(row=4, column=0, sticky="ew", pady=(16, 0), **pad)
        ctk.CTkLabel(correction, text="Wrong? Choose the right category:").grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        self.correction_menu = ctk.CTkOptionMenu(
            correction, values=[LABEL_NAMES[label] for label in LABELS], state="disabled"
        )
        self.correction_menu.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.save_button = ctk.CTkButton(
            correction, text="Save correction", state="disabled", command=self.on_save
        )
        self.save_button.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(4, 0))

        self.status_label = ctk.CTkLabel(self, text="", justify="left", wraplength=510)
        self.status_label.grid(row=5, column=0, sticky="w", pady=(12, 20), **pad)

    def on_predict(self, _event=None) -> None:
        if self.pipeline is None:
            return
        try:
            prediction = predict(self.pipeline, self.entry.get())
        except MessageError as error:
            self._set_status(str(error), error=True)
            return

        self.prediction = prediction
        self.result_label.configure(text=LABEL_NAMES[prediction.label])
        details = f"Model confidence: {prediction.confidence:.0%}"
        if prediction.known_terms == 0:
            details += ("\nNone of these words appeared in the training data, "
                        "so this is close to a guess.")
        self.confidence_label.configure(text=details)
        for label, (bar, percent) in self.bars.items():
            bar.set(prediction.scores[label])
            percent.configure(text=f"{prediction.scores[label]:.0%}")

        self.correction_menu.configure(state="normal")
        self.correction_menu.set(LABEL_NAMES[prediction.label])
        self.save_button.configure(state="normal")
        self._set_status("")

    def on_save(self) -> None:
        if self.prediction is None:
            return
        corrected = NAME_TO_LABEL[self.correction_menu.get()]
        if corrected == self.prediction.label:
            self._set_status("That is the category Nexter predicted. "
                             "Pick a different one to save a correction.")
            return
        try:
            save_correction(
                text=self.prediction.text,
                predicted_label=self.prediction.label,
                corrected_label=corrected,
                confidence=self.prediction.confidence,
                model=self.model_name,
                path=self.feedback_path,
            )
        except OSError as error:
            self._set_status(f"Could not save the correction: {error}", error=True)
            return
        self.save_button.configure(state="disabled")
        self._set_status(
            f"Saved “{self.prediction.text}” as {LABEL_NAMES[corrected]}. "
            "The model will only learn from it after the next retraining."
        )

    def _set_status(self, message: str, error: bool = False) -> None:
        self.status_label.configure(
            text=message, text_color=ERROR_COLOR if error else MUTED_COLOR
        )


def main() -> None:
    ctk.set_appearance_mode("system")
    NexterApp().mainloop()


if __name__ == "__main__":
    main()
