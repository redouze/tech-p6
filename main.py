import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.signal import find_peaks

FILES = {
    "Асфальт": "asphalt.csv",
    "Бетон":  "concrete.csv",
    "Трава":   "grass.csv",
}

COLORS = {
    "Асфальт": "#E74C3C",
    "Бетон":  "#3498DB",
    "Трава":   "#2ECC71",
}

def load_file(path):
    df = pd.read_csv(path)
    df.columns = ["time", "acc_x", "acc_y", "acc_z", "acc_abs"]
    return df

surfaces = {}
for name, path in FILES.items():
    try:
        surfaces[name] = load_file(path)
        print(f"✓ {name}: {len(surfaces[name])} рядків")
    except FileNotFoundError:
        print(f"X Файл не знайдено: {path}")

if not surfaces:
    print("Жодного файлу не знайдено !! ! !! ! ! ")
    exit()

def extract_step_amplitudes(df, min_distance_sec=0.3):
    """
    Знаходить піки (кроки) у сигналі абсолютного прискорення.
    min_distance_sec — мінімальна відстань між кроками у секундах.
    """
    signal = df["acc_abs"].values
    time   = df["time"].values

    # avrg step in sec
    dt = np.mean(np.diff(time))
    min_distance_samples = int(min_distance_sec / dt)

    # threshold to remove noise
    threshold = np.percentile(signal, 75)

    peaks, properties = find_peaks(
        signal,
        height=threshold,
        distance=min_distance_samples
    )

    amplitudes = signal[peaks]
    return peaks, amplitudes, time

results = {}
for name, df in surfaces.items():
    peaks, amplitudes, time = extract_step_amplitudes(df)
    results[name] = {
        "df":         df,
        "peaks":      peaks,
        "amplitudes": amplitudes,
        "mean":       np.mean(amplitudes),
        "std":        np.std(amplitudes),
        "median":     np.median(amplitudes),
        "max":        np.max(amplitudes),
        "steps":      len(peaks),
    }
    print(f"\n{name}:")
    print(f"  Кроків знайдено:    {len(peaks)}")
    print(f"  Середня амплітуда:  {np.mean(amplitudes):.4f} m/s^2")
    print(f"  Медіана:            {np.median(amplitudes):.4f} m/s^2")
    print(f"  Станд. відхилення:  {np.std(amplitudes):.4f} m/s^2")
    print(f"  Максимум:           {np.max(amplitudes):.4f} m/s^2")

# visualizations
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
fig.suptitle("Аналіз амортизації поверхонь при ходьбі", fontsize=16, fontweight="bold", y=0.98)

for i, (name, data) in enumerate(results.items()):
    df      = data["df"]
    peaks   = data["peaks"]
    color   = COLORS[name]
    signal  = df["acc_abs"].values
    time    = df["time"].values

    # -signals in time with steps
    ax_left = axes[i][0]
    ax_left.plot(time, signal, color=color, alpha=0.7, linewidth=0.8, label="Прискорення")
    ax_left.plot(time[peaks], signal[peaks], "v", color="black",
                 markersize=5, alpha=0.8, label="Кроки")
    ax_left.set_title(f"{name} — сигнал у часі", fontsize=12, fontweight="bold")
    ax_left.set_xlabel("Час (с)")
    ax_left.set_ylabel("Прискорення (m/s^2)")
    ax_left.legend(fontsize=9)
    ax_left.grid(True, alpha=0.3)

    # amplitudes
    ax_right = axes[i][1]
    ax_right.hist(data["amplitudes"], bins=20, color=color, alpha=0.8, edgecolor="white")
    ax_right.axvline(data["mean"], color="black", linestyle="--", linewidth=1.5,
                     label=f'Середня: {data["mean"]:.3f}')
    ax_right.axvline(data["median"], color="gray", linestyle=":", linewidth=1.5,
                     label=f'Медіана: {data["median"]:.3f}')
    ax_right.set_title(f"{name} — розподіл амплітуд", fontsize=12, fontweight="bold")
    ax_right.set_xlabel("Амплітуда (m/s^2)")
    ax_right.set_ylabel("Кількість кроків")
    ax_right.legend(fontsize=9)
    ax_right.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("vibration_signals.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✓ Збережено: vibration_signals.png")

# comparsion
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 6))
fig2.suptitle("Порівняння амортизації поверхонь", fontsize=14, fontweight="bold")

names  = list(results.keys())
means  = [results[n]["mean"]   for n in names]
stds   = [results[n]["std"]    for n in names]
colors = [COLORS[n]            for n in names]

# стовпчатсий графік середніх амплітуд
ax1 = axes2[0]
bars = ax1.bar(names, means, color=colors, edgecolor="white", width=0.5)
ax1.errorbar(names, means, yerr=stds, fmt="none", color="black",
             capsize=6, capthick=1.5, linewidth=1.5)
ax1.set_title("Середня амплітуда кроку\n(менше = краща амортизація)", fontsize=12)
ax1.set_ylabel("Прискорення (m/s^2)")
ax1.grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars, means):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
             f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

# box plot
ax2 = axes2[1]
box_data = [results[n]["amplitudes"] for n in names]
bp = ax2.boxplot(box_data, labels=names, patch_artist=True, widths=0.4)
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax2.set_title("Розподіл амплітуд (Box Plot)", fontsize=12)
ax2.set_ylabel("Прискорення (m/s^2)")
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("vibration_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("✓ Збережено: vibration_comparison.png")

# RESULTS!!!!!

print("\n" + "-"*30)
print("ВИСНОВОК")
print("-"*30)
sorted_surfaces = sorted(results.items(), key=lambda x: x[1]["mean"])
print("\nРейтинг амортизації (від найкращої до найгіршої):")
for rank, (name, data) in enumerate(sorted_surfaces, 1):
    print(f"  {rank}. {name}: {data['mean']:.4f} m/s^2 (+-{data['std']:.4f})")

best  = sorted_surfaces[0][0]
worst = sorted_surfaces[-1][0]
diff  = (results[worst]["mean"] - results[best]["mean"]) / results[worst]["mean"] * 100
print(f"\n{best} амортизує на {diff:.1f}% краще, ніж {worst}.")