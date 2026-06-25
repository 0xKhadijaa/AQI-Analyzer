# =============================================================================
# AIR QUALITY INDEX PREDICTION GUI – MULTIPLE MODELS
# =============================================================================
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import os
import numpy as np
import itertools
import re
from CCP import calculate_aqi, aqi_to_category

# --- Load all models ---
FEATURES = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'Temperature', 'Humidity', 'Wind Speed']
models = {}
model_files = [f for f in os.listdir() if f.startswith('model_') and f.endswith('.pkl')]

if not model_files:
    messagebox.showerror("Error", "No trained models found!\nRun the training pipeline first.")
    exit()

for file in model_files:
    try:
        name = file.replace('model_', '').replace('.pkl', '').replace("_", " ")
        models[name] = joblib.load(file)
    except Exception as e:
        print(f"Failed to load {file}: {e}")

# Load scaler and label encoder
try:
    scaler = joblib.load('feature_scaler.pkl')
    le = joblib.load('label_encoder.pkl')
except FileNotFoundError:
    messagebox.showerror("Error", "Preprocessing files missing!")
    exit()

# Try to load an imputer (optional). If not available we'll use sensible defaults.
try:
    imputer = joblib.load('imputer.pkl')
except Exception:
    imputer = None

# Health advice (4-class scheme)
HEALTH_ADVICE = {
    'Good': ("Air quality is satisfactory.", "green"),
    'Slightly Unhealthy': ("Some sensitive individuals may notice symptoms; avoid prolonged outdoor exertion.", "orange"),
    'Unhealthy': ("Increased health risk for everyone; reduce outdoor activities.", "red"),
    'Hazardous': ("Health alert: emergency conditions — avoid all outdoor exposure.", "maroon")
}

# --- GUI ---
root = tk.Tk()
root.title("Air Quality Index Predictor – Multi-Model")
root.geometry("720x760")
# Center window
root.update_idletasks()
width = 720
height = 760
x = (root.winfo_screenwidth() // 2) - (width // 2)
y = (root.winfo_screenheight() // 2) - (height // 2)
root.geometry(f"{width}x{height}+{x}+{y}")

# Modern styling (ttk)
BG = "#F7FAFC"
ACCENT = "#0F766E"  # teal
SECONDARY = "#2563EB"  # blue
root.configure(bg=BG)
style = ttk.Style(root)
try:
    style.theme_use('clam')
except Exception:
    pass

DEFAULT_FONT = ("Segoe UI", 10)
style.configure('.', background=BG, font=DEFAULT_FONT)
style.configure('Title.TLabel', font=("Segoe UI", 20, 'bold'), foreground=SECONDARY, background=BG)
style.configure('Card.TFrame', background='white', relief='flat')
style.configure('Accent.TButton', foreground='white', background=ACCENT, font=("Segoe UI", 10, 'bold'))
style.map('Accent.TButton', background=[('active', '#0b5e52')])
style.configure('Secondary.TButton', foreground='white', background=SECONDARY)

# Utility: simple tooltip
class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip = None
        widget.bind('<Enter>', self.show)
        widget.bind('<Leave>', self.hide)
    def show(self, _=None):
        if self.tip: return
        x, y, cx, cy = self.widget.bbox("insert") if hasattr(self.widget, 'bbox') else (0,0,0,0)
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + 20
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        lbl = tk.Label(self.tip, text=self.text, background="#333", foreground='white', font=("Segoe UI", 9), padx=6, pady=4)
        lbl.pack()
    def hide(self, _=None):
        if self.tip:
            self.tip.destroy(); self.tip = None

# Basic allowed ranges for display and quick validation guidance
LIMITS = {
    'PM2.5': (0, 500),
    'PM10': (0, 600),
    'NO2': (0, 400),
    'SO2': (0, 500),
    'CO': (0, 50),
    'O3': (0, 300),
    'Temperature': (-50, 60),  # allow negative temperatures
    'Humidity': (0, 100),
    'Wind Speed': (0, 60)
}

# Default fill values (mid-point of allowed range) used when no imputer is available
DEFAULT_FILL = {f: (mn + mx) / 2.0 for f, (mn, mx) in LIMITS.items()}

# Validation for numeric inputs (allow empty). Uses widget name to detect which field is being edited
entries = {}
widget_to_feature = {}

def is_valid_number(P, widget_name):
    # Allow blank while editing
    if P == "":
        return True
    s = P.strip().replace('%','')
    # quick character-level guard (digits, dot, dash, spaces, 'to')
    if re.fullmatch(r"[\d\.\-\s,toTO]+", s) is None:
        return False
    feature = widget_to_feature.get(widget_name)
    # Try parsing numeric parts (single or range separated by '-' or 'to')
    try:
        parts = re.split(r"\s*(?:-|to)\s*", s, flags=re.IGNORECASE)
        for part in parts:
            if part == '':
                return False
            val = float(part)
            if feature is not None and feature != 'Temperature' and val < 0:
                return False
            if feature in LIMITS:
                mn, mx = LIMITS[feature]
                if val < mn - 1000 or val > mx + 10000:
                    return False
    except Exception:
        return False
    return True

vcmd = (root.register(is_valid_number), '%P', '%W')

# Layout
container = ttk.Frame(root, padding=(20, 20), style='Card.TFrame')
container.place(relx=0.5, rely=0.02, anchor='n', relwidth=0.96, relheight=0.94)

# Header: logo + title
header_frame = ttk.Frame(container, style='Card.TFrame')
header_frame.pack(fill='x', pady=(4, 12))

# Try to load an external logo image if provided, else draw a simple canvas logo
try:
    logo_img = tk.PhotoImage(file='logo.png')
    logo_lbl = tk.Label(header_frame, image=logo_img, bg=BG)
    logo_lbl.image = logo_img
    logo_lbl.pack(side='left', padx=(0,12))
except Exception:
    logo_canvas = tk.Canvas(header_frame, width=56, height=56, bg=BG, highlightthickness=0)
    # simple stylized circular logo
    logo_canvas.create_oval(4,4,52,52, fill=ACCENT, outline='')
    logo_canvas.create_text(28,28, text='AQI', fill='white', font=("Segoe UI", 10, 'bold'))
    logo_canvas.pack(side='left', padx=(0,12))

# Main title and subtitle
title = ttk.Label(header_frame, text="Air Quality Index (AQI) Predictor", style='Title.TLabel')
title.pack(anchor='w')
subtitle = ttk.Label(header_frame, text='Multi-model predictions • enter values or ranges', font=("Segoe UI", 9), foreground='gray', background=BG)
subtitle.pack(anchor='w')

# Top row: Model selection + status
top_row = ttk.Frame(container, style='Card.TFrame')
top_row.pack(fill='x', padx=6, pady=(0,10))

ttk.Label(top_row, text='Select Model:', font=("Segoe UI", 10)).pack(side='left')
model_var = tk.StringVar(value=list(models.keys())[0])
model_menu = ttk.Combobox(top_row, textvariable=model_var, values=list(models.keys()), state='readonly', width=38)
model_menu.pack(side='left', padx=(8, 12))
ToolTip(model_menu, 'Choose the model to use for prediction')

# Status
status_lbl = ttk.Label(top_row, text=f"{len(models)} models loaded", foreground='gray')
status_lbl.pack(side='right')

# Input grid (2 columns)
input_card = ttk.Frame(container, padding=12, style='Card.TFrame')
input_card.pack(fill='x', padx=6, pady=(0, 12))

col_count = 2
for idx, feature in enumerate(FEATURES):
    r = idx // col_count
    c = (idx % col_count)
    frame = ttk.Frame(input_card)
    frame.grid(row=r, column=c, padx=6, pady=6, sticky='ew')
    frame.columnconfigure(0, weight=1)

    # Show limits in label for clarity
    limits_text = ""
    if feature in LIMITS:
        mn, mx = LIMITS[feature]
        limits_text = f" ({mn}–{mx})"
    ttk.Label(frame, text=f"{feature}{limits_text}:", font=("Segoe UI", 9)).grid(row=0, column=0, sticky='w')

    ent = ttk.Entry(frame, width=18, validate='key', validatecommand=vcmd)
    ent.grid(row=1, column=0, sticky='we', pady=(4,0))
    ent.insert(0, '')
    entries[feature] = ent
    widget_to_feature[str(ent)] = feature  # map widget path to feature
    # Add tooltip giving the basic limits
    if feature in LIMITS:
        mn, mx = LIMITS[feature]
        ToolTip(ent, f"Allowed: {mn} to {mx}. Enter a single value (e.g., 12), a range (e.g., 10-20 or 10 to 20), or leave blank to impute.")

# Add small helper note
note = ttk.Label(container, text='Tip: Leave blank to impute, or enter a number or range (e.g., 10 or 10-20). Ranges evaluate best and worst cases.', foreground='gray', font=("Segoe UI", 9))
note.pack(pady=(0,10))

# Result card
result_card = ttk.Frame(container, padding=12, style='Card.TFrame')
result_card.pack(fill='both', expand=True, padx=6, pady=6)

result_title = ttk.Label(result_card, text='Prediction', font=("Segoe UI", 12, 'bold'))
result_title.pack(anchor='w')

# Visual improvements for result label
result_label = tk.Label(result_card, text='—', font=("Segoe UI", 20, 'bold'), bg='white', bd=2, relief='groove', padx=12, pady=10, justify='center')
result_label.pack(pady=(8,6), fill='x')
advice_label = ttk.Label(result_card, text='', wraplength=620, font=("Segoe UI", 10))
advice_label.pack()

# Buttons row
btn_row = ttk.Frame(container)
btn_row.pack(fill='x', pady=10)

def _clear_inputs():
    for e in entries.values():
        e.delete(0, 'end')
    result_label.config(text='—', fg='black', bg='white')
    advice_label.config(text='')

# Insert prompt to confirm default imputation when no imputer is present
# (placed near the top of _predict, right after creating values_per_feature)


predict_btn = ttk.Button(btn_row, text='✅ Predict (Selected)', style='Accent.TButton', command=lambda: _predict(single=True))
predict_btn.pack(side='left', padx=6)
ToolTip(predict_btn, 'Run prediction with the chosen model')

all_btn = ttk.Button(btn_row, text='🔁 Predict (All Models)', style='Secondary.TButton', command=lambda: _predict(single=False))
all_btn.pack(side='left', padx=6)
ToolTip(all_btn, 'Run predictions for all available models and compare')

clear_btn = ttk.Button(btn_row, text='🧹 Clear', command=_clear_inputs)
clear_btn.pack(side='left', padx=6)
ToolTip(clear_btn, 'Clear all input fields')

# Keyboard: Enter triggers predict for selected model
root.bind('<Return>', lambda e: _predict(single=True))

# Reusable predict implementation for new controls
# Helper to decode label-encoder outputs into human-readable categories
def _decode_label(pred):
    # Try to inverse transform using saved encoder
    try:
        label = le.inverse_transform([pred])[0]
    except Exception:
        label = pred

    # If the encoder returns numeric labels (e.g., 0,1,2), map them to sensible defaults for the 4-class scheme
    DEFAULT_CATEGORIES = ['Good', 'Slightly Unhealthy', 'Unhealthy', 'Hazardous']
    try:
        if isinstance(label, (int, np.integer)):
            idx = int(label)
            if 0 <= idx < len(DEFAULT_CATEGORIES):
                return DEFAULT_CATEGORIES[idx]
            return str(label)
        if isinstance(label, str) and label.isdigit():
            idx = int(label)
            if 0 <= idx < len(DEFAULT_CATEGORIES):
                return DEFAULT_CATEGORIES[idx]
            return label
    except Exception:
        return str(label)

    return label


# ------------ Range & parsing helpers -------------------------------------
RANGE_LIMIT = 512  # maximum combinations allowed to evaluate

def parse_field_tokens(text, feature):
    s = text.strip()
    if s == '':
        raise ValueError(f"Please enter a numeric value or range for '{feature}' (e.g., 12 or 10-20).")
    s = s.replace(',', '').replace('%','')
    parts = re.split(r'\s*(?:-|to)\s*', s, flags=re.IGNORECASE)
    nums = []
    try:
        for p in parts:
            nums.append(float(p))
    except Exception:
        raise ValueError(f"Could not parse numeric value(s) in '{text}' for {feature}. Use '10' or '10-20' syntax.")
    if len(nums) == 1:
        return nums
    if len(nums) > 2:
        raise ValueError(f"Please enter at most one range for {feature}")
    a, b = sorted(nums)
    return [a, b]


def aggregate_categories_ordered(categories_set):
    # Order consistent with the 4-class AQI scheme (from least to worst)
    ORDER = ['Good', 'Slightly Unhealthy', 'Unhealthy', 'Hazardous']
    return [c for c in ORDER if c in categories_set]


def _predict(single=True):
    try:
        # Enforce that user fills every input (no runtime imputation)
        missing = [f for f in FEATURES if entries[f].get().strip() == ""]
        if missing:
            lines = []
            for f in missing:
                mn_mx = LIMITS.get(f)
                if mn_mx:
                    mn, mx = mn_mx
                    lines.append(f"{f}: {mn}–{mx}")
                else:
                    lines.append(f"{f}")
            messagebox.showwarning("Missing inputs", "Please enter values for all fields before predicting. Missing:\n" + "\n".join(lines))
            return

        # Parse inputs into per-feature value lists (single value or min/max for ranges)
        values_per_feature = []
        for f in FEATURES:
            txt = entries[f].get().strip()
            vals = parse_field_tokens(txt, f)
            values_per_feature.append(vals) 

        # Estimate combinations
        combos_count = 1
        for v in values_per_feature:
            combos_count *= len(v)
        if combos_count > RANGE_LIMIT:
            proceed = messagebox.askyesno('Too many combinations', f"You entered ranges that produce {combos_count} combinations. This may take time to evaluate. Continue?")
            if not proceed:
                return



        combos = list(itertools.product(*values_per_feature))
        if not combos:
            messagebox.showerror('Input Error', 'No valid inputs provided')
            return

        imputed_any = False
        all_preds = []  # tuples: (model_name, category, aqi)

        for combo in combos:
            # combo contains numeric floats (single values or range endpoints)
            inputs = np.asarray(combo, dtype=float) 

            # Compute AQI (from pollutant values) after imputation
            try:
                aqi_val = calculate_aqi(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5])
            except Exception:
                aqi_val = None

            inputs_scaled = scaler.transform([inputs])

            if single:
                model_name = model_var.get()
                pred = models[model_name].predict(inputs_scaled)[0]
                cat = _decode_label(pred)
                all_preds.append((model_name, cat, aqi_val))
            else:
                for name, model in models.items():
                    pred = model.predict(inputs_scaled)[0]
                    cat = _decode_label(pred)
                    all_preds.append((name, cat, aqi_val))

        # Summarize results (AQI values hidden per request)
        if single:
            model_name = model_var.get()
            cats = {cat for (m, cat, a) in all_preds if m == model_name}
            cats_ordered = aggregate_categories_ordered(cats)

            # Choose the worst category to display
            display_cat = cats_ordered[-1] if cats_ordered else 'Unknown'
            advice, color = HEALTH_ADVICE.get(display_cat, ("", "black"))

            result_label.config(text=f"{display_cat}", fg=color, bg='white')
            advice_label.config(text=advice, foreground=color)

            # Extra summary if multiple categories
            details = []
            if len(cats) > 1:
                details.append(f"Possible categories: {', '.join(cats_ordered)}")
            if details:
                messagebox.showinfo('Prediction Summary', '\n'.join(details))

        else:
            # Aggregate per model
            summary = {}
            for name, cat, a in all_preds:
                summary.setdefault(name, {'cats': set()})
                summary[name]['cats'].add(cat)

            popup = tk.Toplevel(root)
            popup.title('All Model Predictions')
            popup.geometry('640x420')
            txt = tk.Text(popup, wrap='word', font=("Segoe UI", 10))
            txt.pack(expand=True, fill='both', padx=8, pady=8)
            lines = []
            for name, v in summary.items():
                cats_list = aggregate_categories_ordered(v['cats'])
                lines.append(f"{name}: {', '.join(cats_list)}")
            txt.insert('1.0', '\n'.join(lines))
            txt.config(state='disabled')

    except ValueError as e:
        messagebox.showerror('Input Error', str(e))
    except Exception as e:
        messagebox.showerror('Error', f'Prediction failed: {e}')

# Footer / instructions
footer = ttk.Label(container, text="Enter readings, pick a model, then click Predict — results appear above.", foreground='gray')
footer.pack(side='bottom', pady=(6,0))

# Start
root.mainloop()