from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
mpl.rcParams.update({"pdf.fonttype":42,"font.size":7.3,"axes.edgecolor":"#64748b"})
with (base/"reported_ci.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(3.5,1.85))
fig.subplots_adjust(left=.25,right=.965,bottom=.24,top=.98)
ax.set(xlim=(-5.6,.4),ylim=(-.45,2.75),xticks=range(-5,1),xlabel="FRD difference (balanced minus comparator)")
ax.set_yticks([2,1,0], [r['comparator'] for r in rows])
ax.tick_params(length=0,pad=3)
ax.spines[['left','right','top']].set_visible(False)
ax.grid(axis="x", color="#e2e8f0",linewidth=.55)
ax.axvline(0,color="#334155",lw=.85)
for y,r in zip([2,1,0],rows):
    x,lo,hi = [float(r[k]) for k in ('mean_difference','ci_low','ci_high')]
    ax.errorbar(x,y, xerr=[[x-lo],[hi-x]],fmt='o',ms=4,color="#006d72",lw=1.35,capsize=3)
    ax.text(max(-3.95,min(x,-1.48)),y+.15,f'{x:.2f} [{lo:.2f}, {hi:.2f}]'.replace('-','−'),fontsize=7,ha='center',va='bottom',color="#17273c")
fig.savefig(base/"paired_frd.pdf")
