# sample.py
import pickle
import io
import matplotlib.pyplot as plt

print("🔄 Loading model.pkl...")

# ---------------------------------------------
# Load everything from model.pkl
# ---------------------------------------------
with open("model.pkl", "rb") as f:
    saved_data = pickle.load(f)

print("✅ Successfully loaded model.pkl!")

# ---------------------------------------------
# Separate variables and figures
# ---------------------------------------------
variables = saved_data.get("variables", {})
figures = saved_data.get("figures", {})

print(f"📦 Variables found: {len(variables)}")
print(f"🖼️ Figures found: {len(figures)}")

# ---------------------------------------------
# List all variable names
# ---------------------------------------------
if variables:
    print("\n🔍 Variables available:")
    for key in list(variables.keys())[:10]:  # show first 10 only
        print(" -", key)
else:
    print("⚠️ No variables found!")

# ---------------------------------------------
# Try to access the trained model
# ---------------------------------------------
model = variables.get("model")
if model:
    print("\n✅ Model loaded successfully!")
else:
    print("⚠️ No 'model' variable found in the file!")

# ---------------------------------------------
# Try prediction if X_test exists
# ---------------------------------------------
if "X_test" in variables and model:
    X_test = variables["X_test"]
    y_pred = model.predict(X_test)
    print("\n📊 Sample Predictions:", y_pred[:10])
else:
    print("\n⚠️ Skipping prediction (no model or X_test found).")

# ---------------------------------------------
# Show one saved figure
# ---------------------------------------------
if figures:
    print("\n🖼️ Displaying first saved figure...")
    first_fig_key = list(figures.keys())[0]
    fig_bytes = io.BytesIO(figures[first_fig_key])
    img = plt.imread(fig_bytes)
    plt.imshow(img)
    plt.axis('off')
    plt.title(first_fig_key)
    plt.show()
else:
    print("⚠️ No saved figures to display.")
