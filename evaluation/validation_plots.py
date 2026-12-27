"""Render publication figures from aggregate validation statistics and stored scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, precision_recall_curve
import numpy as np
import pandas as pd
from evaluation.validation_results import DENSE, TABLES, RUN_DIR, BASE, RUN, FIGURES

INK = "#112E43"
GREY = "#526B7D"
BLUE = "#295CBC"
TEAL = "#007D74"
RED = "#BE5031"
GRID = "#DFE7EC"
LIGHT = "#F0F5F9"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,
    "axes.labelcolor":GREY,"axes.titlecolor":INK,"text.color":INK,"xtick.color":GREY,
    "ytick.color":GREY,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":GRID,"xtick.major.size":0,"ytick.major.size":0,
    "axes.titleweight":"bold","axes.titlepad":14,"axes.labelpad":9})


def canvas(header, subtitle, height=6.6):
    fig=plt.figure(figsize=(13.2,height), facecolor="white")
    fig.text(.042,1-.29/height,header,fontsize=19,weight="bold",va="top")
    fig.text(.043,1-.73/height,subtitle,color=GREY,fontsize=11.2,va="top")
    return fig


def axis(fig,x,w,b=.15,t=.75):
    ax=fig.add_axes([x,b,w,t-b])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,linewidth=.8)
    ax.tick_params(pad=7,labelsize=10.5)
    return ax


def save(fig,name):
    fig.savefig(FIGURES / (name+".png"),dpi=155,facecolor="white")
    plt.close(fig)


def key(ax,items):
    for name,color in items:
        ax.plot([],[],lw=3,color=color,label=name)
    ax.legend(loc="upper left",bbox_to_anchor=(0,1.16),ncol=3,frameon=False,borderaxespad=0,
              fontsize=10.5,handlelength=1.4,columnspacing=1.3)


def learning(history):
    x=np.arange(1,len(history)+1)
    count=history.stage.eq("head").sum()
    best=history.auroc.idxmax()
    fig=canvas("Learning across ten epochs","The first two epochs train the head. Fine-tuning starts at epoch 3. Selection uses validation AUROC.")
    for pos,cols in zip([.09,.565],[[("train_loss","Training loss",BLUE),("val_loss","Validation loss",TEAL)],
                                      [("auroc","AUROC",BLUE),("auprc","Average precision",TEAL)]]):
        ax=axis(fig,pos,.383)
        ax.axvspan(.7,count+.5,color=LIGHT)
        ax.axvline(count+.5,color=GREY,lw=1,ls="--")
        key(ax,[(name,color) for _,name,color in cols])
        for col,_,color in cols:
            ax.plot(x,history[col],color=color,lw=2.4,marker="o",ms=5.5)
        ax.set(xticks=x,xlim=(.7,len(x)+.4),xlabel="Epoch")
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.margins(y=.14)
    ax.scatter(best+1,history.auroc[best],s=110,facecolors="none",edgecolors=BLUE,zorder=5)
    ax.annotate(f"{history.auroc[best]:.4f}",(best+1,history.auroc[best]),xytext=(-6,12),
                textcoords="offset points",ha="right",color=BLUE,weight="bold")
    save(fig,"01_learning")


def discrimination(frame,r):
    y,p=frame.label,frame.prob_uncalibrated
    fpr,tpr,_=roc_curve(y,p)
    prec,rec,_=precision_recall_curve(y,p)
    fig=canvas("How well does DenseNet rank abnormal images?",
        f"Validation only   /   {r.images:,} images   /   Orange dots mark the selected threshold of {r.threshold:.3f}.")
    for i,(title,xlabel,ylabel,x,z,ref,point) in enumerate([
        (f"ROC curve    ·    AUROC {r.auroc:.3f}","False positive rate","Sensitivity",fpr,tpr,
         [0,1],(1-r.specificity,r.sensitivity)),
        (f"Precision–recall    ·    AP {r.auprc:.3f}","Recall","Precision",rec,prec,
         [y.mean()]*2,(r.sensitivity,r.precision))]):
        ax=axis(fig,[.095,.577][i],.374)
        ax.set_title(title,loc="left")
        ax.plot([0,1],ref,ls="--",color="#8296A2",lw=1.5)
        ax.plot(x,z,color=[BLUE,TEAL][i],lw=2)
        ax.scatter(*point,s=80,c=RED,edgecolors="white",zorder=6)
        ax.set(xlim=(-.01,1.01),ylim=(-.01,1.02),xlabel=xlabel,ylabel=ylabel)
        ax.text(.98,.055,"Chance ranking" if not i else "Abnormal share = 50%",
                transform=ax.transAxes,ha="right",color=GREY,fontsize=10)
    save(fig,"02_curves")


def errors(r):
    fig=canvas("Where the classifier makes mistakes",
        f"DenseNet-121   /   Threshold {r.threshold:.3f}   /   Each row contains 1,500 images with the same reference label.",6.0)
    ax=fig.add_axes([.04,.07,.508,.72])
    ax.axis("off")
    ax.set(xlim=(0,3.04),ylim=(0,2.52))
    for i,label in enumerate(["Normal","Abnormal"]):
        ax.text(1.28+i*1.13,2.21,"Predicted "+label.lower(),ha="center",weight="bold",fontsize=10.3)
        ax.text(.655,1.57-i,label,va="center",ha="right",weight="bold",fontsize=11)
    for j,(value,title) in enumerate([(r.tn,"True negatives"),(r.fp,"False positives"),
                                       (r.fn,"False negatives"),(r.tp,"True positives")]):
        i=j%2
        y=1.1-j//2
        x=.75+i*1.13
        good=j in [0,3]
        ax.add_patch(FancyBboxPatch((x,y),1.065,.925,boxstyle="round,pad=0.007,rounding_size=.045",
                                    fc=TEAL if good else "#FBE8E2",ec="none"))
        ax.text(x+.53,y+.55,f"{int(value):,}",ha="center",color="white" if good else RED,
                fontsize=23,weight="bold")
        ax.text(x+.53,y+.25,title,ha="center",color="white" if good else RED,fontsize=10)
    ax=fig.add_axes([.695,.145,.25,.59])
    ax.set(xlim=(0,1),ylim=(-.6,4.6),xticks=[0,.5,1],yticks=range(5),
           yticklabels=["Specificity","Precision","Accuracy","F1","Sensitivity"])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x",color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(pad=8)
    metrics=[r.specificity,r.precision,r.accuracy,r.f1,r.sensitivity]
    ax.barh(range(5),metrics,color=[RED,BLUE,BLUE,BLUE,TEAL],height=.48)
    for i,v in enumerate(metrics):
        ax.text(v+.025,i,f"{v:.1%}",va="center",weight="bold")
    save(fig,"03_errors")


def group_charts(table,quality):
    names=["Brightness","Contrast","Sharpness"] if quality else ["View","Age","Sex"]
    df=table[table.variable.isin(names)].copy()
    if df.empty:
        return
    order=["AP","PA","1-17","18-39","40-59","60+","F","M","Low","Medium","High"]
    df=df.sort_values(["variable","group"], key=lambda s:s.map(
        {v:i for i,v in enumerate(names if s.name=="variable" else order)})).reset_index(drop=True)
    fig=canvas("Image quality and model performance" if quality else "View, age and sex",
        ("Training tertiles define each band separately. Laplacian variance is a sharpness proxy." if quality else
         "Dots show validation AUROC with 95% patient bootstrap intervals. Sensitivity and specificity use one shared threshold."),7.25)
    ax=fig.add_axes([.34,.12,.305,.666])
    ax.set(xlim=(.5,.9),ylim=(len(df)-.5,-.5),yticks=[],xticks=[.5,.6,.7,.8,.9])
    ax.grid(axis="x",color=GRID)
    ax.spines["left"].set_visible(False)
    for x,title in [(.045,"Variable"),(.17,"Group"),(.278,"Images"),(.45,"AUROC · 95% CI"),
                    (.68,"AUROC"),(.783,"Sensitivity"),(.89,"Specificity")]:
        fig.text(x,.82,title,fontsize=10.5,weight="bold",color=GREY)
    for i,r in df.iterrows():
        y=.12+.666*(1-(i+.5)/len(df))
        if i==0 or r.variable!=df.iloc[i-1].variable:
            fig.text(.045,y,r.variable,va="center",weight="bold")
            if i:
                fig.add_artist(plt.Line2D([.045,.96],[y+.333/len(df)]*2,transform=fig.transFigure,color=GRID))
        label={"F":"Female","M":"Male"}.get(r.group,r.group)
        for x,t,c in [(.17,label,INK),(.278,f"{r.images:,}",GREY),(.685,f"{r.auroc:.3f}",BLUE),
                       (.792,f"{r.sensitivity:.1%}",TEAL),(.90,f"{r.specificity:.1%}",RED)]:
            fig.text(x,y,t,va="center",color=c,weight="bold" if x>.6 else "normal")
        ax.plot([r.auroc_low,r.auroc_high],[i,i],color=BLUE,lw=1.8)
        ax.scatter(r.auroc,i,s=50,color=BLUE,zorder=4)
    fig.text(.045,.032,"DenseNet-121    /    Seed 42    /    Validation only    /    Intervals reflect patient sampling variability.",color=GREY,fontsize=10)
    save(fig,"05_quality" if quality else "04_groups")


def compare(df):
    s=df[df.variable.eq("Overall") & df.seed.fillna(42).eq(42)].sort_values("auroc",ascending=False)
    fig=canvas("Validation comparison across model families",
               "Each model scores the same 3,000 images. Intervals use 2,000 patient resamples. Thresholds are model-specific.",5.7)
    ax=fig.add_axes([.245,.17,.325,.55])
    ax.set(xlim=(.70,.87),ylim=(len(s)-.5,-.5),xticks=[.70,.75,.80,.85],yticks=[])
    ax.grid(axis="x",color=GRID)
    ax.spines["left"].set_visible(False)
    for x,label in [(.045,"Model"),(.34,"AUROC · 95% CI"),(.595,"AUROC"),(.678,"AP"),(.743,"F1"),(.816,"Sens."),(.90,"Spec.")]:
        fig.text(x,.76,label,weight="bold",color=GREY)
    for i,r in enumerate(s.itertuples()):
        color=TEAL if r.model==DENSE else BLUE
        y=.17+.55*(1-(i+.5)/len(s))
        ax.plot([r.auroc_low,r.auroc_high],[i,i],color=color,lw=2)
        ax.scatter(r.auroc,i,color=color,zorder=3,s=52)
        fig.text(.045,y,r.model,va="center",color=color if r.model==DENSE else INK,weight="bold")
        for x,val in zip([.598,.676,.74,.814,.897],
                          [f"{r.auroc:.3f}",f"{r.auprc:.3f}",f"{r.f1:.3f}",f"{r.sensitivity:.1%}",f"{r.specificity:.1%}"]):
            fig.text(x,y,val,va="center",weight="bold" if x==.598 else "normal",color=color if x==.598 else INK)
    fig.text(.045,.044,"AP = average precision. Thresholds were selected on validation data. Performance on the held-out test set remains unknown.",color=GREY,fontsize=10)
    save(fig,"06_comparison")


def matrix(df):
    data=df[df.variable.ne("Overall") & df.seed.fillna(42).eq(42)]
    columns=df[df.variable.eq("Overall") & df.seed.fillna(42).eq(42)].sort_values("auroc",ascending=False).model.tolist()
    labels=[]
    for group in ["View","Age","Sex","Brightness","Contrast","Sharpness"]:
        names=["Low","Medium","High"] if group in ["Brightness","Contrast","Sharpness"] else sorted(data.loc[data.variable.eq(group),"group"].unique())
        labels.extend([(group,n) for n in names if n in set(data.loc[data.variable.eq(group),"group"])])
    grid=data.pivot(index=["variable","group"],columns="model",values="auroc").loc[labels,columns]
    fig=canvas("AUROC by subgroup", "Darker cells indicate higher AUROC. Each row compares the same validation images across all models.", 2.15+.395*len(labels))
    h=fig.get_figheight()
    ax=fig.add_axes([.23,.56/h,.74,1-2.03/h])
    cmap=LinearSegmentedColormap.from_list("field",["#F2F8FB","#A3D7D1","#167C80","#143A59"])
    ax.imshow(grid.values,cmap=cmap,vmin=.60,vmax=.90,aspect="auto")
    ax.set_xticks(range(len(columns)),columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)),[f"{a}   /   {b}" for a,b in labels])
    ax.tick_params(pad=8)
    ax.spines[:].set_visible(False)
    for i,row in enumerate(grid.values):
        for j,val in enumerate(row):
            ax.text(j,i,f"{val:.3f}",ha="center",va="center",color="white" if val>.765 else INK,weight="bold")
        if i and labels[i][0]!=labels[i-1][0]:
            ax.axhline(i-.5,color="white",lw=3)
    for j in range(1,len(columns)):
        ax.axvline(j-.5,color="white",lw=2)
    fig.text(.04,.14/h,"Group sizes and confidence intervals are available in the accompanying CSV.",color=GREY,fontsize=10)
    save(fig,"07_heatmap")


def seeds(table):
    r=table[(table.model==DENSE) & (table.variable=="Overall")].sort_values("seed")
    if len(r)<2:
        return
    fig=canvas("DenseNet stability across training seeds",
        "Same patient split and training schedule. The last column shows the mean and sample standard deviation.",5.55)
    metrics=["auroc","auprc","f1","sensitivity","specificity"]
    for i, (metric,label) in enumerate(zip(metrics,["AUROC","Average precision","F1","Sensitivity","Specificity"])):
        y=.675-i*.126
        fig.text(.045,y,label,weight="bold")
        for j,v in enumerate(r[metric]):
            x=.243+j*.14
            if not i: fig.text(x,.766,f"Seed {int(r.seed.iloc[j])}",weight="bold",color=GREY)
            fig.text(x,y,f"{v:.4f}",color=BLUE,fontsize=12)
        fig.text(.707,y,f"{r[metric].mean():.4f}   ±   {r[metric].std():.4f}",color=TEAL,weight="bold",fontsize=12)
        fig.add_artist(plt.Line2D([.04,.95],[y-.04]*2,transform=fig.transFigure,color=GRID))
    fig.text(.707,.766,"Mean ± SD",weight="bold",color=GREY)
    fig.text(.045,.051,"Each run selects its own checkpoint by AUROC and threshold by validation F1.",color=GREY,fontsize=10)
    save(fig,"08_seeds")


def render():
    FIGURES.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(TABLES/"all_groups.csv")
    dense=df[df.model.eq(DENSE) & df.seed.eq(42)]
    r=dense.loc[dense.variable.eq("Overall")].iloc[0]
    history=pd.read_csv(RUN_DIR/"history.csv")
    frame=pd.read_csv(BASE/RUN/"densenet121_seed_42_validation_predictions.csv")
    learning(history)
    discrimination(frame,r)
    errors(r)
    group_charts(dense,False)
    group_charts(dense,True)
    compare(df)
    matrix(df)
    seeds(df)


if __name__=="__main__":
    render()
