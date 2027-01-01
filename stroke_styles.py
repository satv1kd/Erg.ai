"""Stroke styles: what the catch, drive, finish and recovery should look like.

Each row of stroke_styles.db is one style, described in plain words. gpt_wrapper puts
the chosen style in the "Optimal stroke" section of its system prompt. Row 1 is the
default and is created along with the database.

    python stroke_styles.py    # ask to add a style, then show the text boxes
"""

import os
import sqlite3
import subprocess
import sys
import textwrap
from contextlib import closing

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stroke_styles.db")
DEFAULT_STYLE_ID = 1
PHASES = ("catch", "drive", "finish", "recovery")  # column names, in stroke order

# Seeds row 1 of a new database. After that the row is what's used, not this dict.
DEFAULT_STYLE = {
    "name": "Default",
    "catch": """\
- Body held forward in the catch and stable during first half of drive
    - Hips and torso should move as one unit""",
    "drive": """\
- Body opens through second half of drive as hips are moving
    - Don't open the back as soon as you push with the legs""",
    "finish": """\
- The handle should end at the bottom of the sternum, not too low or too high""",
    "recovery": """\
- For the recovery reset arms first, then the body, then finally the knees
    - Arms and body must be set in recovery position before the slide moves
    - Small overlap between body and arm motion is fine, especially at higher stroke ratings""",
}


# ------------------Database------------------

def _connect(path):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    with con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS stroke_styles (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                "catch" TEXT NOT NULL,
                drive TEXT NOT NULL,
                finish TEXT NOT NULL,
                recovery TEXT NOT NULL
            )""")
        con.execute("INSERT OR IGNORE INTO stroke_styles VALUES (:id, :name, :catch, :drive, :finish, :recovery)",
                    {"id": DEFAULT_STYLE_ID, **DEFAULT_STYLE})
    return con


def add_style(name, catch, drive, finish, recovery, path=DB_PATH):
    """Save a style and return its id. Raises ValueError on a blank field or a name already in use."""
    style = {"name": name, "catch": catch, "drive": drive, "finish": finish, "recovery": recovery}
    style = {field: text.strip() for field, text in style.items()}
    blank = [field for field, text in style.items() if not text]
    if blank:
        raise ValueError(f"Please fill in: {', '.join(blank)}.")
    with closing(_connect(path)) as con:
        try:
            with con:
                return con.execute('INSERT INTO stroke_styles (name, "catch", drive, finish, recovery) '
                                   "VALUES (:name, :catch, :drive, :finish, :recovery)", style).lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"A style named '{style['name']}' already exists.") from None


def get_style(style_id=DEFAULT_STYLE_ID, path=DB_PATH):
    with closing(_connect(path)) as con:
        row = con.execute("SELECT * FROM stroke_styles WHERE id = ?", (style_id,)).fetchone()
    if row is None:
        raise ValueError(f"No stroke style with id {style_id}.")
    return dict(row)


def list_styles(path=DB_PATH):
    with closing(_connect(path)) as con:
        return [dict(row) for row in con.execute("SELECT * FROM stroke_styles ORDER BY id")]


def find_style(name, path=DB_PATH):
    styles = list_styles(path)
    for style in styles:
        if style["name"].lower() == name.strip().lower():
            return style
    raise ValueError(f"No stroke style named '{name}'. Saved styles: {', '.join(s['name'] for s in styles)}")


def format_style(style):
    """The style as prompt text: one heading per phase with its directions indented below."""
    return "\n".join(f"{phase.capitalize()}:\n{textwrap.indent(style[phase], '    ')}" for phase in PHASES)


# ------------------Text boxes------------------

HINTS = {
    "catch": "Body position as the legs start to push",
    "drive": "How the legs, back and arms work together",
    "finish": "Layback and where the handle ends",
    "recovery": "The order the arms, body and knees reset",
}


def style_dialog(path=DB_PATH):
    """Ask whether to add a style and, on yes, show the text boxes. Returns the new id or None."""
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("Erg.ai: add a stroke style")
    root.withdraw()
    root.attributes("-topmost", True)  # otherwise it can open behind the terminal
    if not messagebox.askyesno("Erg.ai", "Do you want to add a stroke style?", parent=root):
        root.destroy()
        return None

    saved_id = None
    form = tk.Frame(root, padx=20, pady=16)
    form.pack(fill="both", expand=True)
    form.columnconfigure(0, weight=1)

    tk.Label(form, text="Style name").grid(sticky="w")
    name_box = tk.Entry(form)
    name_box.grid(sticky="ew", pady=(2, 10))

    def focus_next(event):
        event.widget.tk_focusNext().focus()
        return "break"  # don't also type a tab

    boxes = {}
    for phase in PHASES:
        tk.Label(form, text=f"{phase.capitalize()}: {HINTS[phase].lower()}").grid(sticky="w")
        box = tk.Text(form, width=64, height=4, wrap="word", undo=True, highlightthickness=1)
        box.grid(sticky="nsew", pady=(2, 10))
        box.bind("<Tab>", focus_next)
        form.rowconfigure(box.grid_info()["row"], weight=1)
        boxes[phase] = box

    error = tk.Label(form, fg="#d33", anchor="w")
    error.grid(sticky="ew")

    def save():
        nonlocal saved_id
        try:
            saved_id = add_style(name_box.get(), **{p: b.get("1.0", "end") for p, b in boxes.items()}, path=path)
        except (ValueError, sqlite3.Error) as exc:
            error.config(text=str(exc))  # keep the form open so nothing typed is lost
        else:
            root.destroy()

    buttons = tk.Frame(form)
    buttons.grid(sticky="e", pady=(8, 0))
    tk.Button(buttons, text="Cancel", command=root.destroy).pack(side="left", padx=(0, 8))
    tk.Button(buttons, text="Save style", command=save).pack(side="left")

    root.deiconify()
    root.lift()
    name_box.focus_force()
    root.mainloop()
    return saved_id


def prompt_for_style():
    """Run the dialog and return the style to coach with: the new one, or the default.

    The dialog gets its own process because Tk and OpenCV windows can clash on macOS
    when they share one.
    """
    result = subprocess.run([sys.executable, os.path.abspath(__file__)], stdout=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print("Could not open the stroke style window, using the default style.")
    new_id = result.stdout.strip() if result.returncode == 0 else ""
    return get_style(int(new_id)) if new_id else get_style()


if __name__ == "__main__":
    new_style_id = style_dialog()
    if new_style_id is not None:
        print(new_style_id)  # stdout carries only the id; prompt_for_style reads it
