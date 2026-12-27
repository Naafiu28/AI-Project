"""AI Cyberbullying Guardian v3.0 — Desktop GUI Application.

Fixes all threading, placeholder, data-leakage, confidence-calibration, layout,
and startup-latency issues from earlier versions:
  - Loads pre-trained calibrated soft-voting ensembles instantaneously from models/
  - If models are missing, trains them asynchronously with a live progress dialog
  - All UI updates run strictly on the Tkinter main thread (via root.after)
  - Real calibrated binary confidence + 6-class cyberbullying category breakdown
  - Per-model voting breakdown, behavioral feature metrics, and smart suggestions
  - Scrollable responsive layout that works cleanly on standard laptop screens
  - Session analysis history viewer, CSV batch analyzer, and model evaluation view
"""

from __future__ import annotations

import os
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import (
    BINARY_MODEL_PATH,
    CATEGORY_DISPLAY_NAMES,
    CyberbullyingPredictor,
    EVALUATION_PLOT_PATH,
    MULTICLASS_MODEL_PATH,
    PredictionResult,
    train_and_evaluate,
)

PLACEHOLDER_TEXT = "Type or paste a message here to analyze for cyberbullying..."
MAX_CHARS = 5000
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

POSITIVE_SUGGESTIONS = (
    "• Your message promotes respectful and constructive communication.",
    "• No aggressive, harassing, or abusive patterns were strongly detected.",
    "• Continue keeping conversations empathetic and focused on ideas.",
)

IMPROVEMENT_SUGGESTIONS = (
    "• Consider rephrasing with calm, respectful, and empathetic language.",
    "• Use 'I feel / I disagree with...' statements instead of personal attacks.",
    "• Focus on the topic or behavior rather than insulting the person.",
    "• Pause and ask: would I feel comfortable saying this face-to-face?",
)

COLORS = {
    "bg": "#f1f5f9",
    "card": "#ffffff",
    "border": "#cbd5e1",
    "header": "#4f46e5",
    "header_sub": "#e0e7ff",
    "text": "#1e293b",
    "muted": "#64748b",
    "placeholder": "#94a3b8",
    "primary": "#4f46e5",
    "primary_hover": "#4338ca",
    "secondary": "#e2e8f0",
    "secondary_text": "#334155",
    "success": "#16a34a",
    "success_bg": "#f0fdf4",
    "warning": "#d97706",
    "danger": "#dc2626",
    "danger_bg": "#fef2f2",
    "accent": "#7c3aed",
    "footer": "#1e293b",
    "footer_text": "#cbd5e1",
    "footer_muted": "#94a3b8",
}


class CyberbullyingGuardianApp:
    """Main Tkinter desktop application controller."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AI Cyberbullying Guardian v3.0")
        self.root.geometry("940x740")
        self.root.minsize(780, 620)
        self.root.configure(bg=COLORS["bg"])

        self.predictor: CyberbullyingPredictor | None = None
        self.is_placeholder = True
        self.is_analyzing = False
        self.spinner_after_id: str | None = None
        self.spinner_idx = 0
        self.history: list[dict[str, Any]] = []

        self._configure_styles()
        self._build_header()
        self._build_scrollable_body()
        self._build_footer()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._initialize_model_async()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Prob.Horizontal.TProgressbar",
            troughcolor="#e2e8f0",
            background=COLORS["primary"],
            thickness=10,
            borderwidth=0,
        )
        style.configure(
            "Safe.Horizontal.TProgressbar",
            troughcolor="#dcfce7",
            background=COLORS["success"],
            thickness=12,
            borderwidth=0,
        )
        style.configure(
            "Danger.Horizontal.TProgressbar",
            troughcolor="#fee2e2",
            background=COLORS["danger"],
            thickness=12,
            borderwidth=0,
        )

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=COLORS["header"], pady=18, padx=28)
        header.pack(fill="x")

        tk.Label(
            header,
            text="AI Cyberbullying Guardian",
            font=("Segoe UI", 21, "bold"),
            bg=COLORS["header"],
            fg="white",
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Calibrated Ensemble Detection  •  6-Class Category Analysis  •  Batch CSV & History",
            font=("Segoe UI", 10),
            bg=COLORS["header"],
            fg=COLORS["header_sub"],
        ).pack(anchor="w", pady=(3, 0))

    def _build_scrollable_body(self) -> None:
        container = tk.Frame(self.root, bg=COLORS["bg"])
        container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(container, bg=COLORS["bg"], highlightthickness=0)
        self.v_scroll = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.v_scroll.set)

        self.v_scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.scroll_inner = tk.Frame(self.canvas, bg=COLORS["bg"])
        self.canvas_window = self.canvas.create_window((0, 0), window=self.scroll_inner, anchor="nw")

        self.scroll_inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Main Card
        self.card = tk.Frame(
            self.scroll_inner,
            bg=COLORS["card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=26,
            pady=22,
        )
        self.card.pack(fill="x", padx=24, pady=20)

        self._build_input_section(self.card)
        self._build_buttons_section(self.card)
        self._build_result_section(self.card)

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.canvas_window, width=event.width)

    def _on_mousewheel(self, event: tk.Event) -> None:
        # Avoid hijacking scrolling inside text boxes
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is not None and isinstance(widget, tk.Text):
            return
        if self.canvas.winfo_exists():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _build_input_section(self, parent: tk.Frame) -> None:
        title_row = tk.Frame(parent, bg=COLORS["card"])
        title_row.pack(fill="x", pady=(0, 8))

        tk.Label(
            title_row,
            text="Enter a message to analyze",
            font=("Segoe UI", 13, "bold"),
            bg=COLORS["card"],
            fg=COLORS["text"],
        ).pack(side="left")

        tk.Label(
            title_row,
            text="Tip: Ctrl+Enter to analyze",
            font=("Segoe UI", 9),
            bg=COLORS["card"],
            fg=COLORS["muted"],
        ).pack(side="right")

        text_frame = tk.Frame(
            parent,
            bg="#f8fafc",
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        text_frame.pack(fill="x")

        self.text_entry = tk.Text(
            text_frame,
            height=6,
            font=("Segoe UI", 11),
            wrap=tk.WORD,
            relief="flat",
            padx=12,
            pady=10,
            bg="#f8fafc",
            fg=COLORS["placeholder"],
            insertbackground=COLORS["primary"],
            selectbackground=COLORS["primary"],
            selectforeground="white",
        )
        self.text_entry.pack(side="left", fill="both", expand=True)

        text_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.text_entry.yview)
        text_scroll.pack(side="right", fill="y")
        self.text_entry.configure(yscrollcommand=text_scroll.set)

        self.text_entry.insert("1.0", PLACEHOLDER_TEXT)
        self.text_entry.bind("<FocusIn>", self._on_focus_in)
        self.text_entry.bind("<FocusOut>", self._on_focus_out)
        self.text_entry.bind("<KeyRelease>", self._on_text_change)
        self.text_entry.bind("<<Paste>>", lambda _e: self.root.after(10, self._on_text_change))
        self.text_entry.bind("<Control-Return>", self._on_ctrl_enter)

        meta_row = tk.Frame(parent, bg=COLORS["card"])
        meta_row.pack(fill="x", pady=(6, 0))

        self.char_label = tk.Label(
            meta_row,
            text=f"Characters: 0 / {MAX_CHARS:,}",
            font=("Segoe UI", 9),
            bg=COLORS["card"],
            fg=COLORS["muted"],
        )
        self.char_label.pack(side="left")

        self.status_label = tk.Label(
            meta_row,
            text="Loading trained models...",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["card"],
            fg=COLORS["warning"],
        )
        self.status_label.pack(side="right")

    def _build_buttons_section(self, parent: tk.Frame) -> None:
        btn_row = tk.Frame(parent, bg=COLORS["card"])
        btn_row.pack(fill="x", pady=(16, 6))

        self.analyze_btn = tk.Button(
            btn_row,
            text="Analyze Message",
            font=("Segoe UI", 11, "bold"),
            bg=COLORS["primary"],
            fg="white",
            activebackground=COLORS["primary_hover"],
            activeforeground="white",
            disabledforeground="#cbd5e1",
            relief="flat",
            padx=24,
            pady=10,
            cursor="hand2",
            state="disabled",
            command=self.analyze_current_text,
        )
        self.analyze_btn.pack(side="left", padx=(0, 10))

        self.clear_btn = tk.Button(
            btn_row,
            text="Clear",
            font=("Segoe UI", 10),
            bg=COLORS["secondary"],
            fg=COLORS["secondary_text"],
            activebackground="#cbd5e1",
            relief="flat",
            padx=16,
            pady=10,
            cursor="hand2",
            command=self.clear_input,
        )
        self.clear_btn.pack(side="left", padx=(0, 10))

        self.batch_btn = tk.Button(
            btn_row,
            text="Batch CSV",
            font=("Segoe UI", 10),
            bg="#0ea5e9",
            fg="white",
            activebackground="#0284c7",
            activeforeground="white",
            relief="flat",
            padx=14,
            pady=10,
            cursor="hand2",
            state="disabled",
            command=self.run_batch_csv_dialog,
        )
        self.batch_btn.pack(side="left", padx=(0, 10))

        self.history_btn = tk.Button(
            btn_row,
            text="History (0)",
            font=("Segoe UI", 10),
            bg=COLORS["secondary"],
            fg=COLORS["secondary_text"],
            activebackground="#cbd5e1",
            relief="flat",
            padx=14,
            pady=10,
            cursor="hand2",
            command=self.show_history_dialog,
        )
        self.history_btn.pack(side="left", padx=(0, 10))

        self.details_btn = tk.Button(
            btn_row,
            text="Model Details",
            font=("Segoe UI", 10),
            bg=COLORS["accent"],
            fg="white",
            activebackground="#6d28d9",
            activeforeground="white",
            relief="flat",
            padx=14,
            pady=10,
            cursor="hand2",
            command=self.show_model_details,
        )
        self.details_btn.pack(side="right")

    def _build_result_section(self, parent: tk.Frame) -> None:
        self.result_frame = tk.Frame(
            parent,
            bg="#f8fafc",
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=20,
            pady=16,
        )
        # Packed dynamically when a result is ready

        # Top verdict banner
        top_row = tk.Frame(self.result_frame, bg="#f8fafc")
        top_row.pack(fill="x")
        self.verdict_label = tk.Label(
            top_row,
            text="",
            font=("Segoe UI", 16, "bold"),
            bg="#f8fafc",
        )
        self.verdict_label.pack(side="left")

        self.severity_badge = tk.Label(
            top_row,
            text="",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
            fg="white",
        )
        self.severity_badge.pack(side="right")

        self.summary_label = tk.Label(
            self.result_frame,
            text="",
            font=("Segoe UI", 10),
            bg="#f8fafc",
            fg=COLORS["text"],
            wraplength=760,
            justify="left",
        )
        self.summary_label.pack(anchor="w", pady=(6, 8))

        self.confidence_bar = ttk.Progressbar(
            self.result_frame,
            orient="horizontal",
            mode="determinate",
            maximum=100,
        )
        self.confidence_bar.pack(fill="x", pady=(0, 10))

        self.metrics_label = tk.Label(
            self.result_frame,
            text="",
            font=("Segoe UI", 9),
            bg="#f8fafc",
            fg=COLORS["muted"],
            justify="left",
        )
        self.metrics_label.pack(anchor="w", pady=(0, 10))

        # Two-column breakdown: Model Votes | Category Probabilities
        breakdown = tk.Frame(self.result_frame, bg="#f8fafc")
        breakdown.pack(fill="x", pady=(4, 10))
        breakdown.columnconfigure(0, weight=1, uniform="col")
        breakdown.columnconfigure(1, weight=1, uniform="col")

        self.votes_frame = tk.LabelFrame(
            breakdown,
            text=" Ensemble Model Votes ",
            font=("Segoe UI", 9, "bold"),
            bg="#f8fafc",
            fg=COLORS["text"],
            padx=10,
            pady=8,
        )
        self.votes_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.categories_frame = tk.LabelFrame(
            breakdown,
            text=" Category Probabilities (6-Class) ",
            font=("Segoe UI", 9, "bold"),
            bg="#f8fafc",
            fg=COLORS["text"],
            padx=10,
            pady=8,
        )
        self.categories_frame.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        # Suggestions box
        tk.Label(
            self.result_frame,
            text="Communication Guidance",
            font=("Segoe UI", 10, "bold"),
            bg="#f8fafc",
            fg=COLORS["text"],
        ).pack(anchor="w", pady=(4, 3))

        self.suggestions_label = tk.Label(
            self.result_frame,
            text="",
            font=("Segoe UI", 9),
            bg="#f8fafc",
            fg=COLORS["secondary_text"],
            justify="left",
            wraplength=760,
        )
        self.suggestions_label.pack(anchor="w")

        self._result_bg_widgets = [
            self.result_frame,
            top_row,
            self.verdict_label,
            self.summary_label,
            self.metrics_label,
            breakdown,
            self.votes_frame,
            self.categories_frame,
            self.suggestions_label,
        ]

    def _build_footer(self) -> None:
        footer = tk.Frame(self.root, bg=COLORS["footer"], padx=26, pady=12)
        footer.pack(fill="x", side="bottom")

        left = tk.Frame(footer, bg=COLORS["footer"])
        left.pack(side="left")

        tk.Label(
            left,
            text="AI Cyberbullying Guardian v3.0",
            font=("Segoe UI", 10, "bold"),
            bg=COLORS["footer"],
            fg="white",
        ).pack(anchor="w")

        tk.Label(
            left,
            text="Built with Python & Scikit-learn  •  Calibrated Soft-Voting Ensemble",
            font=("Segoe UI", 8),
            bg=COLORS["footer"],
            fg=COLORS["footer_muted"],
        ).pack(anchor="w")

        self.footer_metrics_label = tk.Label(
            footer,
            text="Initializing model metrics...",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["footer"],
            fg="#4ade80",
            justify="right",
        )
        self.footer_metrics_label.pack(side="right")

    # ---------------- Model Loading / Auto-Training ----------------

    def _initialize_model_async(self) -> None:
        def worker() -> None:
            try:
                if not BINARY_MODEL_PATH.is_file() or not MULTICLASS_MODEL_PATH.is_file():
                    self.root.after(
                        0,
                        lambda: self.status_label.config(
                            text="Training models (first run)...", fg=COLORS["warning"]
                        ),
                    )
                    train_and_evaluate(verbose=False)
                predictor = CyberbullyingPredictor()
                self.root.after(0, lambda: self._on_model_ready(predictor))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._on_model_error(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_model_ready(self, predictor: CyberbullyingPredictor) -> None:
        self.predictor = predictor
        self.analyze_btn.config(state="normal")
        self.batch_btn.config(state="normal")
        self.status_label.config(text="Ready to analyze", fg=COLORS["success"])

        metrics = predictor.metrics
        if metrics:
            bin_acc = metrics.get("binary", {}).get("accuracy", 0.0) * 100
            mc_acc = metrics.get("multiclass", {}).get("accuracy", 0.0) * 100
            cv_mean = metrics.get("binary", {}).get("cv_mean", 0.0) * 100
            self.footer_metrics_label.config(
                text=f"Binary Acc: {bin_acc:.1f}%  •  5-Fold CV: {cv_mean:.1f}%  •  6-Class Acc: {mc_acc:.1f}%"
            )
        else:
            self.footer_metrics_label.config(text="Models loaded successfully")

    def _on_model_error(self, exc: Exception) -> None:
        self.status_label.config(text="Model load failed", fg=COLORS["danger"])
        self.footer_metrics_label.config(text="Model unavailable", fg="#f87171")
        messagebox.showerror("Initialization Error", f"Could not load or train models:\n\n{exc}")

    # ---------------- Input Handling ----------------

    def _get_real_text(self) -> str:
        if self.is_placeholder:
            return ""
        return self.text_entry.get("1.0", "end-1c").strip()

    def _on_focus_in(self, _event: tk.Event) -> None:
        if self.is_placeholder:
            self.is_placeholder = False
            self.text_entry.delete("1.0", tk.END)
            self.text_entry.config(fg=COLORS["text"])
            self._update_char_count()

    def _on_focus_out(self, _event: tk.Event) -> None:
        if not self.text_entry.get("1.0", "end-1c").strip():
            self.is_placeholder = True
            self.text_entry.delete("1.0", tk.END)
            self.text_entry.insert("1.0", PLACEHOLDER_TEXT)
            self.text_entry.config(fg=COLORS["placeholder"])
            self._update_char_count()

    def _on_text_change(self, _event: tk.Event | None = None) -> None:
        if self.is_placeholder:
            return
        content = self.text_entry.get("1.0", "end-1c")
        if len(content) > MAX_CHARS:
            self.text_entry.delete(f"1.0+{MAX_CHARS}c", tk.END)
        self._update_char_count()

    def _update_char_count(self) -> None:
        count = 0 if self.is_placeholder else len(self.text_entry.get("1.0", "end-1c"))
        color = COLORS["danger"] if count > 4500 else COLORS["warning"] if count > 3000 else COLORS["muted"]
        self.char_label.config(text=f"Characters: {count:,} / {MAX_CHARS:,}", fg=color)

    def _on_ctrl_enter(self, _event: tk.Event) -> str:
        if not self.is_analyzing and self.predictor is not None:
            self.analyze_current_text()
        return "break"

    def clear_input(self) -> None:
        self.text_entry.delete("1.0", tk.END)
        self.result_frame.pack_forget()
        if self.root.focus_get() == self.text_entry:
            self.is_placeholder = False
            self.text_entry.config(fg=COLORS["text"])
        else:
            self.is_placeholder = True
            self.text_entry.insert("1.0", PLACEHOLDER_TEXT)
            self.text_entry.config(fg=COLORS["placeholder"])
        self._update_char_count()
        self.text_entry.focus_set()

    # ---------------- Analysis Flow (Thread-Safe) ----------------

    def _start_spinner(self) -> None:
        self.spinner_idx = 0
        self._tick_spinner()

    def _tick_spinner(self) -> None:
        if not self.is_analyzing:
            return
        glyph = SPINNER_FRAMES[self.spinner_idx % len(SPINNER_FRAMES)]
        self.spinner_idx += 1
        self.analyze_btn.config(text=f"{glyph} Analyzing...")
        self.spinner_after_id = self.root.after(80, self._tick_spinner)

    def _stop_spinner(self) -> None:
        if self.spinner_after_id is not None:
            self.root.after_cancel(self.spinner_after_id)
            self.spinner_after_id = None
        self.analyze_btn.config(text="Analyze Message", state="normal")

    def analyze_current_text(self) -> None:
        if self.predictor is None:
            messagebox.showinfo("Please Wait", "Models are still loading. Try again in a moment.")
            return
        if self.is_analyzing:
            return

        user_text = self._get_real_text()
        if not user_text:
            messagebox.showwarning("Input Required", "Please enter a message to analyze.")
            return

        self.is_analyzing = True
        self.analyze_btn.config(state="disabled")
        self.status_label.config(text="Analyzing message...", fg=COLORS["primary"])
        self._start_spinner()

        predictor = self.predictor

        def worker() -> None:
            try:
                result = predictor.analyze(user_text)
                self.root.after(0, lambda: self._on_analysis_complete(result))
            except ValueError as exc:
                self.root.after(0, lambda e=exc: self._on_analysis_warning(str(e)))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._on_analysis_error(str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_analysis_warning(self, message: str) -> None:
        self.is_analyzing = False
        self._stop_spinner()
        self.status_label.config(text="Ready to analyze", fg=COLORS["success"])
        messagebox.showwarning("Invalid Input", message)

    def _on_analysis_error(self, message: str) -> None:
        self.is_analyzing = False
        self._stop_spinner()
        self.status_label.config(text="Analysis error", fg=COLORS["danger"])
        messagebox.showerror("Analysis Error", f"An error occurred during analysis:\n\n{message}")

    def _on_analysis_complete(self, result: PredictionResult) -> None:
        self.is_analyzing = False
        self._stop_spinner()
        self.status_label.config(text="Analysis complete", fg=COLORS["success"])

        self.history.insert(
            0,
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "text": result.text,
                "label": result.binary_label,
                "confidence": result.binary_confidence,
                "category": result.category_display,
                "severity": result.severity,
            },
        )
        self.history_btn.config(text=f"History ({len(self.history)})")

        if result.is_cyberbullying:
            bg = COLORS["danger_bg"]
            fg = COLORS["danger"]
            border = "#fca5a5"
            verdict = "Potential Cyberbullying Detected"
            summary = (
                f"Binary Confidence: {result.binary_confidence * 100:.1f}%  •  "
                f"Top Category: {result.category_display} ({result.category_confidence * 100:.1f}%)"
            )
            bar_style = "Danger.Horizontal.TProgressbar"
            badge_bg = COLORS["danger"] if result.severity == "High" else COLORS["warning"]
            suggestions = "\n".join(IMPROVEMENT_SUGGESTIONS)
        else:
            bg = COLORS["success_bg"]
            fg = COLORS["success"]
            border = "#86efac"
            verdict = "Message Appears Safe"
            summary = (
                f"Binary Confidence: {result.binary_confidence * 100:.1f}%  •  "
                f"Top Category: {result.category_display} ({result.category_confidence * 100:.1f}%)"
            )
            bar_style = "Safe.Horizontal.TProgressbar"
            badge_bg = COLORS["success"]
            suggestions = "\n".join(POSITIVE_SUGGESTIONS)

        self.result_frame.config(bg=bg, highlightbackground=border)
        for widget in self._result_bg_widgets:
            if widget is not self.result_frame:
                widget.config(bg=bg)

        self.verdict_label.config(text=verdict, fg=fg)
        self.severity_badge.config(text=f"Severity: {result.severity}", bg=badge_bg)
        self.summary_label.config(text=summary, fg=COLORS["text"])
        self.confidence_bar.config(
            style=bar_style,
            value=result.binary_confidence * 100.0,
        )

        feats = result.features
        self.metrics_label.config(
            text=(
                f"Words: {int(feats['word_count'])}   |   "
                f"VADER Sentiment: {feats['sentiment_compound']:+.2f}   |   "
                f"Caps: {feats['caps_ratio'] * 100:.1f}%   |   "
                f"Exclamations: {int(feats['exclamation_count'])}   |   "
                f"Offensive terms: {int(feats['offensive_word_count'])}"
            )
        )

        # Render per-model votes
        for child in self.votes_frame.winfo_children():
            child.destroy()
        for model_name, vote in result.model_votes.items():
            row = tk.Frame(self.votes_frame, bg=bg)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=model_name, font=("Segoe UI", 9), bg=bg, fg=COLORS["text"]).pack(side="left")
            vote_color = COLORS["danger"] if vote["is_cyberbullying"] else COLORS["success"]
            vote_txt = f"{'Flagged' if vote['is_cyberbullying'] else 'Safe'} ({vote['confidence'] * 100:.1f}%)"
            tk.Label(row, text=vote_txt, font=("Segoe UI", 9, "bold"), bg=bg, fg=vote_color).pack(side="right")

        # Render top 6 category probabilities
        for child in self.categories_frame.winfo_children():
            child.destroy()
        for cat_key, prob in result.category_probabilities.items():
            row = tk.Frame(self.categories_frame, bg=bg)
            row.pack(fill="x", pady=2)
            short_name = CATEGORY_DISPLAY_NAMES.get(cat_key, cat_key).replace("-based Bullying", "")
            tk.Label(row, text=short_name, font=("Segoe UI", 8), bg=bg, fg=COLORS["text"], width=18, anchor="w").pack(side="left")
            bar = ttk.Progressbar(
                row,
                orient="horizontal",
                mode="determinate",
                maximum=100,
                value=prob * 100.0,
                style="Prob.Horizontal.TProgressbar",
            )
            bar.pack(side="left", fill="x", expand=True, padx=(4, 6))
            tk.Label(row, text=f"{prob * 100:.1f}%", font=("Segoe UI", 8, "bold"), bg=bg, fg=COLORS["muted"], width=6, anchor="e").pack(side="right")

        self.suggestions_label.config(text=suggestions, bg=bg)
        self.result_frame.pack(fill="x", pady=(14, 4))

    # ---------------- Secondary Dialogs ----------------

    def run_batch_csv_dialog(self) -> None:
        if self.predictor is None:
            return
        csv_path = filedialog.askopenfilename(
            title="Select CSV file for batch analysis",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not csv_path:
            return

        save_path = filedialog.asksaveasfilename(
            title="Save batch analysis results as...",
            defaultextension=".csv",
            initialfile="cyberbullying_analysis_results.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not save_path:
            return

        self.status_label.config(text="Running batch CSV analysis...", fg=COLORS["primary"])
        self.batch_btn.config(state="disabled")
        predictor = self.predictor

        def worker() -> None:
            try:
                df = pd.read_csv(csv_path)
                if df.empty:
                    raise ValueError("Selected CSV file is empty.")
                text_col = df.columns[0]
                for candidate in ("text", "tweet_text", "message", "comment", "content"):
                    if candidate in df.columns:
                        text_col = candidate
                        break
                results = predictor.analyze_batch(df[text_col].fillna("").astype(str).tolist())
                out_df = pd.DataFrame(
                    {
                        "text": df[text_col],
                        "binary_label": [r["binary_label"] for r in results],
                        "binary_confidence": [round(r["binary_confidence"], 4) for r in results],
                        "predicted_category": [r["predicted_category"] for r in results],
                        "category_confidence": [round(r["category_confidence"], 4) for r in results],
                        "severity": [r["severity"] for r in results],
                        "error": [r["error"] for r in results],
                    }
                )
                out_df.to_csv(save_path, index=False, encoding="utf-8")
                flagged = int((out_df["binary_label"] == "Cyberbullying").sum())
                total = len(out_df)
                self.root.after(
                    0,
                    lambda: self._on_batch_done(save_path, text_col, flagged, total),
                )
            except Exception as exc:
                self.root.after(0, lambda e=exc: self._on_batch_error(str(e)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_done(self, save_path: str, text_col: str, flagged: int, total: int) -> None:
        self.batch_btn.config(state="normal")
        self.status_label.config(text="Batch CSV complete", fg=COLORS["success"])
        messagebox.showinfo(
            "Batch Analysis Complete",
            f"Analyzed {total:,} rows from column '{text_col}'.\n"
            f"Flagged as cyberbullying: {flagged:,}\n"
            f"Safe: {total - flagged:,}\n\n"
            f"Saved to:\n{save_path}",
        )

    def _on_batch_error(self, message: str) -> None:
        self.batch_btn.config(state="normal")
        self.status_label.config(text="Batch CSV failed", fg=COLORS["danger"])
        messagebox.showerror("Batch Analysis Error", f"Failed to process CSV:\n\n{message}")

    def show_history_dialog(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Session Analysis History")
        win.geometry("760x400")
        win.configure(bg=COLORS["card"])

        cols = ("time", "label", "confidence", "category", "severity", "text")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        headings = {
            "time": ("Time", 70),
            "label": ("Verdict", 125),
            "confidence": ("Conf.", 65),
            "category": ("Category", 160),
            "severity": ("Severity", 70),
            "text": ("Message Preview", 250),
        }
        for col, (title, width) in headings.items():
            tree.heading(col, text=title)
            tree.column(col, width=width, anchor="w")

        for item in self.history:
            preview = item["text"].replace("\n", " ")
            if len(preview) > 65:
                preview = preview[:62] + "..."
            tree.insert(
                "",
                "end",
                values=(
                    item["time"],
                    item["label"],
                    f"{item['confidence'] * 100:.1f}%",
                    item["category"],
                    item["severity"],
                    preview,
                ),
            )

        scroll = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True, padx=(12, 0), pady=12)
        scroll.pack(side="right", fill="y", padx=(0, 12), pady=12)

    def show_model_details(self) -> None:
        if self.predictor is None or not self.predictor.metrics:
            messagebox.showinfo("Model Details", "Model metrics are not available yet.")
            return

        m = self.predictor.metrics
        ds = m["dataset"]
        b = m["binary"]
        mc = m["multiclass"]

        lines = [
            f"AI Cyberbullying Guardian v{m.get('version', '3.0.0')}",
            "",
            f"Dataset: {ds['total_unique_tweets']:,} unique tweets (6 classes)",
            f"Binary Balanced Split: {ds['binary_train_size']:,} train / {ds['binary_test_size']:,} test",
            f"Multi-Class Split: {ds['multiclass_train_size']:,} train / {ds['multiclass_test_size']:,} test",
            "",
            f"Binary Soft-Voting Ensemble: {b['accuracy'] * 100:.2f}% (F1: {b['weighted_f1'] * 100:.2f}%)",
            f"  {b['cv_folds']}-Fold Stratified CV: {b['cv_mean'] * 100:.2f}% (+/- {b['cv_std'] * 2 * 100:.2f}%)",
        ]
        for name, acc in b["individual_accuracies"].items():
            lines.append(f"  - {name}: {acc * 100:.2f}%")

        lines.extend(
            [
                "",
                f"6-Class Soft-Voting Ensemble: {mc['accuracy'] * 100:.2f}% (F1: {mc['weighted_f1'] * 100:.2f}%)",
            ]
        )
        for name, acc in mc["individual_accuracies"].items():
            lines.append(f"  - {name}: {acc * 100:.2f}%")

        lines.extend(
            [
                "",
                "Key Improvements in v3.0:",
                "  • Zero data leakage (Pipelines fit strictly on train folds)",
                "  • Calibrated soft-voting probabilities (no hardcoded 80%)",
                "  • Fixed hashtag preservation & word-boundary matching",
                "  • Multi-class category breakdown (6 cyberbullying types)",
                "  • Thread-safe GUI with instant cached model loading",
            ]
        )

        win = tk.Toplevel(self.root)
        win.title("Model Technical Details")
        win.geometry("560x500")
        win.configure(bg=COLORS["card"])

        text_box = tk.Text(
            win,
            font=("Consolas", 9),
            wrap=tk.WORD,
            bg="#f8fafc",
            fg=COLORS["text"],
            padx=14,
            pady=14,
            relief="flat",
        )
        text_box.insert("1.0", "\n".join(lines))
        text_box.config(state="disabled")
        text_box.pack(fill="both", expand=True, padx=14, pady=(14, 8))

        btn_bar = tk.Frame(win, bg=COLORS["card"])
        btn_bar.pack(fill="x", padx=14, pady=(0, 12))

        if EVALUATION_PLOT_PATH.is_file():
            tk.Button(
                btn_bar,
                text="Open Evaluation Dashboard PNG",
                font=("Segoe UI", 9, "bold"),
                bg=COLORS["primary"],
                fg="white",
                relief="flat",
                padx=12,
                pady=6,
                cursor="hand2",
                command=lambda: self._open_file(EVALUATION_PLOT_PATH),
            ).pack(side="left")

        tk.Button(
            btn_bar,
            text="Close",
            font=("Segoe UI", 9),
            bg=COLORS["secondary"],
            fg=COLORS["secondary_text"],
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2",
            command=win.destroy,
        ).pack(side="right")

    @staticmethod
    def _open_file(path: Path) -> None:
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                import subprocess

                subprocess.Popen(["open", str(path)])
            else:
                import subprocess

                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Open Error", f"Could not open file:\n{exc}")

    def _on_close(self) -> None:
        if self.spinner_after_id is not None:
            try:
                self.root.after_cancel(self.spinner_after_id)
            except tk.TclError:
                pass
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    CyberbullyingGuardianApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
