# chart_utils.py
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

def create_chart(root):
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.set_title("Attention Status")
    ax.set_ylim(0, 100)
    bars = ax.bar(["Attentive", "Distracted"], [0, 0], color=["green", "red"])
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side="right", fill="both", expand=True)
    return fig, ax, bars, canvas

def update_chart(bars, attentive_pct, distracted_pct, canvas):
    bars[0].set_height(attentive_pct)
    bars[1].set_height(distracted_pct)
    canvas.draw()
