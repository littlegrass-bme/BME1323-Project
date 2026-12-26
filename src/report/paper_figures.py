"""Build the print-size figures in the standalone LaTeX paper directory."""
from pathlib import Path
import json
import shutil
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from figure_style import ROOT, O, BLUE, GREEN, RED, DARK, GRAY, BORDER, MODELS, multi, stats

DEST = ROOT / "deliverables/paper/figures"
DEST.mkdir(exist_ok=True, parents=True)
mpl.rcParams.update({"font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
                     "axes.labelsize": 8, "xtick.major.pad": 3, "ytick.major.pad": 3})
META={"CreationDate":None,"ModDate":None}


def forest():
    """One common x scale in percentage points. The CIs are pointwise."""
    f=plt.figure(figsize=(7.12,2.56),dpi=300)
    f.text(.009,.788,"Model",weight="bold")
    y0, ht=.212,.536
    for i,m in enumerate(MODELS):
        f.text(.009,y0+ht*(1-(i+.5)/6),m,fontsize=8.5,va="center",weight="bold")
    for panel,(ds,x,key,head,caption) in enumerate([
        ("ddi",.083,"d_sens","A   DDI sensitivity","FST V–VI minus I–II"),
        ("pad",.553,"d_spec","B   PAD specificity","Age ≥65 minus age <50")]):
        metric=stats(ds)
        data=multi(ds)["spec=0.80"]["models"]
        f.text(x,.926,head,weight="bold",fontsize=10.2,color=BLUE if panel==0 else GREEN)
        f.text(x,.856,caption,color=GRAY,fontsize=8.2)
        a=f.add_axes([x+.074,y0,.227,ht])
        a.set(ylim=(5.5,-.5), yticks=[],xticks=[-40,-20,0,20])
        a.set_xlim(-50,30)
        a.grid(axis="x",lw=.48)
        a.spines["left"].set_visible(False)
        a.axvline(0,ls=(0,(3,2)),color=GRAY,lw=.76)
        for u,t in [(.033,"AUC"),(.187,"Gap (pp)"),(.341,"Gap"),(.411,"Holm p")]:
            f.text(x+u,.788,t,weight="bold",ha="center",fontsize=7.8)
        for i,m in enumerate(MODELS):
            row=data[m]["gaps"][key]
            y=y0+ht*(1-(i+.5)/6)
            val=row["point"]*100
            lo,hi=np.array(row["ci95"])*100
            c=BLUE if panel==0 else GREEN
            a.plot([lo,hi],[i,i],color=c,lw=1.26,solid_capstyle="round")
            a.plot(val,i,"o" if panel==0 else "s",mec="white",mew=.4,ms=4.5,color=c)
            for u,t in [(.033,f"{metric[m]['Overall']['auc']['point']:.3f}"),
                        (.341,f"{val:+.1f}".replace("-","−")),(.411,f"{row['p_holm']:.3f}")]:
                hilite=u==.411 and row["p_holm"]<.05
                f.text(x+u,y,t,ha="center",va="center",weight="bold" if hilite else "normal",
                       color=DARK,fontsize=8.2)
    f.add_artist(Line2D([.53,.53],[.115,.975],lw=.55,color=BORDER,transform=f.transFigure))
    f.text(.5,.024,"Negative values indicate lower performance in FST V–VI or at age ≥65.",ha="center",fontsize=8.2)
    f.savefig(DEST/"model_gaps.pdf",metadata=META)
    plt.close(f)


def main():
    for stem in ("flow02_validation_EN","flow03_disparity_EN"):
        shutil.copyfile(O / "workflows/EN" / (stem+".pdf"),DEST/(stem+".pdf"))
    forest()


if __name__=="__main__":
    main()
