# -*- coding: utf-8 -*-
"""QUBO-WiSARD - 24 slides. Gera figuras+equacoes e monta o .pptx num processo unico.
   deps: pip install python-pptx matplotlib numpy Pillow"""
import os, random
os.makedirs("/tmp/fig", exist_ok=True); FIG = "/tmp/fig"

# ============================ FIGURAS E EQUACOES ============================
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle, Polygon
from matplotlib.colors import ListedColormap
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
NAVY_H="#14243A"; TERRA_H="#B4472E"; PETROL_H="#1D5C7A"; FOREST_H="#3F6B3A"
CREAM_H="#F5F1E8"; TAN_H="#D9CFB8"; GRAY_H="#6E675A"

def render_eq(tex, name, fs=30, color=NAVY_H):
    fig = plt.figure(figsize=(8,1.4)); fig.patch.set_alpha(0)
    fig.text(0.5,0.5,f"${tex}$",fontsize=fs,color=color,ha="center",va="center")
    fig.savefig(f"{FIG}/{name}.png",dpi=300,transparent=True,bbox_inches="tight",pad_inches=0.06)
    plt.close(fig)

EQS = {
 "grad": r"w \leftarrow w - \eta\,\nabla E",
 "pow2R": r"2^{R}\;\mathrm{subconjuntos}",
 "nphard": r"R=84 \;\Rightarrow\; 2^{84} > 10^{25}",
 "qubo": r"E(w)=-\alpha\sum_{r} U_r w_r \;+\; \beta\sum_{r<s}\rho_{rs}\,w_r w_s \;+\; \lambda\left(\sum_r w_r - k\right)^{2}",
 "spinmap": r"w_r \in \{0,1\}\;\longleftrightarrow\;s_r \in \{-1,+1\}",
 "isingH": r"H=\sum_i h_i s_i \;+\; \sum_{i<j} J_{ij}\,s_i s_j",
 "sub": r"w=\frac{1-s}{2}", "quad": r"E(w)=w^{\top} Q\,w",
 "planck": r"E=h\nu", "schr": r"\hat{H}\,|\psi\rangle=E\,|\psi\rangle",
 "twoN": r"n\ \mathrm{qubits}\;\longrightarrow\;2^{n}\ \mathrm{estados}",
 "prob": r"P=|\psi|^{2}",
}
for n,t in EQS.items(): render_eq(t,n)

def _clean(ax):
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

def fig_cost():
    fig,ax=plt.subplots(figsize=(7.4,4.2)); fig.patch.set_alpha(0); ax.set_facecolor("none")
    R=np.linspace(10,240,200)
    ax.fill_between([0,240],0,50,color=TAN_H,alpha=0.55,zorder=0)
    ax.plot(R,R,color=PETROL_H,lw=3.2,zorder=3,label="memória / latência  (~ R)")
    ax.axhline(50,ls="--",color=FOREST_H,lw=2.2,zorder=2)
    ax.text(232,44,"orçamento de bordo",color=FOREST_H,fontsize=12,ha="right",va="top",fontweight="bold")
    ax.set_xlim(0,240); ax.set_ylim(0,240)
    ax.set_xlabel("número de RAMs (R)",color=NAVY_H,fontsize=12)
    ax.set_ylabel("custo relativo",color=NAVY_H,fontsize=12)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
    for s in ["left","bottom"]: ax.spines[s].set_color(NAVY_H)
    ax.tick_params(colors=NAVY_H,labelsize=10)
    ax.legend(loc="upper left",frameon=False,fontsize=11,labelcolor=NAVY_H)
    fig.tight_layout(); fig.savefig(f"{FIG}/cost.png",dpi=150,transparent=True,bbox_inches="tight"); plt.close(fig)

def fig_land3d():
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig=plt.figure(figsize=(6.8,5.2)); fig.patch.set_alpha(0)
    ax=fig.add_subplot(111,projection="3d")
    X,Y=np.meshgrid(np.linspace(-3,3,90),np.linspace(-3,3,90))
    Z=(8-6.5*np.exp(-((X+1.3)**2+(Y+1.2)**2)/1.1)-3.2*np.exp(-((X-1.5)**2+(Y-1.1)**2)/0.9)
       +5.0*np.exp(-((X-0.1)**2+(Y+0.2)**2)/0.5))
    ax.plot_surface(X,Y,Z,cmap="viridis",linewidth=0,antialiased=True,rstride=2,cstride=2,alpha=0.97)
    ax.set_xlabel("w",color=NAVY_H,labelpad=-8); ax.set_ylabel(r"$\theta$",color=NAVY_H,labelpad=-8)
    ax.set_zlabel("E",color=NAVY_H,labelpad=-8); ax.tick_params(colors=NAVY_H,labelsize=7)
    ax.text2D(0.11,0.16,"mínimo local",transform=ax.transAxes,color=NAVY_H,fontsize=11,fontweight="bold")
    ax.text2D(0.60,0.05,"mínimo global",transform=ax.transAxes,color=TERRA_H,fontsize=11,fontweight="bold")
    for a in (ax.xaxis,ax.yaxis,ax.zaxis): a.set_pane_color((1,1,1,0.0))
    ax.view_init(elev=32,azim=-58)
    fig.savefig(f"{FIG}/land3d.png",dpi=150,transparent=True,bbox_inches="tight"); plt.close(fig)

DIGIT=np.array([[0,0,1,1,1,1,1,1,0,0],[0,1,1,1,1,1,1,1,1,0],[1,1,0,0,0,0,1,1,1,0],
 [0,0,0,0,0,0,1,1,1,0],[0,0,0,0,0,1,1,1,0,0],[0,0,0,1,1,1,1,0,0,0],
 [0,0,0,1,1,1,1,0,0,0],[0,0,0,0,0,1,1,1,0,0],[0,0,0,0,0,0,1,1,1,0],
 [1,1,0,0,0,0,1,1,1,0],[0,1,1,1,1,1,1,1,1,0],[0,0,1,1,1,1,1,1,0,0]],dtype=float)

def fig_pipeline():
    fig,ax=plt.subplots(1,4,figsize=(11.4,3.1)); fig.patch.set_alpha(0)
    ax[0].imshow(DIGIT,cmap="gray_r",vmin=-0.3,vmax=1.3,interpolation="bilinear")
    ax[0].set_title("1. a imagem",color=NAVY_H,fontsize=12,fontweight="bold")
    ax[1].imshow(DIGIT,cmap=ListedColormap([CREAM_H,NAVY_H]),interpolation="nearest")
    ax[1].set_title("2. vira bits",color=NAVY_H,fontsize=12,fontweight="bold")
    ax[2].imshow(DIGIT,cmap=ListedColormap([CREAM_H,"#C9C0AC"]),interpolation="nearest")
    ax[2].set_title("3. grupos de bits (tuplas)",color=NAVY_H,fontsize=11.5,fontweight="bold")
    rng=random.Random(7); cols=[TERRA_H,PETROL_H,FOREST_H,NAVY_H]
    ys,xs=np.where(DIGIT==1); pts=list(zip(xs,ys))
    for k in range(4):
        sel=rng.sample(pts,3)
        for i in range(len(sel)-1):
            ax[2].plot([sel[i][0],sel[i+1][0]],[sel[i][1],sel[i+1][1]],color=cols[k],lw=1.6,marker="s",ms=3,alpha=0.9)
    ax[3].set_xlim(0,10); ax[3].set_ylim(0,12); ax[3].invert_yaxis()
    for k in range(4):
        yy=1.2+k*2.6
        ax[3].add_patch(Rectangle((2.4,yy),6.2,1.7,fill=False,edgecolor=cols[k],lw=2.0))
        ax[3].add_patch(plt.Circle((1.2,yy+0.85),0.42,color=cols[k]))
        ax[3].text(5.5,yy+0.95,f"RAM {k+1}",ha="center",va="center",color=NAVY_H,fontsize=11)
    ax[3].set_title("4. cada tupla abre uma RAM",color=NAVY_H,fontsize=11.5,fontweight="bold")
    for a in ax: _clean(a)
    for x in (0.255,0.505,0.755): fig.text(x,0.5,"→",ha="center",va="center",fontsize=22,color=GRAY_H)
    fig.tight_layout(); fig.savefig(f"{FIG}/pipeline.png",dpi=150,transparent=True,bbox_inches="tight"); plt.close(fig)

def fig_thermo():
    fig,ax=plt.subplots(1,3,figsize=(11.4,3.4)); fig.patch.set_alpha(0)
    x=np.linspace(-4,4,500); bell=np.exp(-x**2/2); rng=np.random.default_rng(3)
    gdata=rng.normal(0,1,60000)
    bdata=np.concatenate([rng.normal(-1.2,0.5,30000),rng.normal(1.1,0.6,30000)])
    ax[0].plot(x,bell,color=NAVY_H,lw=2.4); ax[0].fill_between(x,0,bell,color=TAN_H,alpha=0.5)
    for v in np.linspace(-3,3,6): ax[0].axvline(v,color=TERRA_H,lw=1.8)
    ax[0].set_title("uniforme",color=NAVY_H,fontsize=13,fontweight="bold")
    ax[0].set_xlabel("limiares igualmente espaçados",color=TERRA_H,fontsize=10.5,fontweight="bold")
    ax[1].plot(x,bell,color=NAVY_H,lw=2.4); ax[1].fill_between(x,0,bell,color=TAN_H,alpha=0.5)
    for v in np.quantile(gdata,np.linspace(0.08,0.92,6)): ax[1].axvline(v,color=FOREST_H,lw=1.8)
    ax[1].set_title("gaussiano",color=NAVY_H,fontsize=13,fontweight="bold")
    ax[1].set_xlabel("limiares em quantis da normal",color=FOREST_H,fontsize=10.5,fontweight="bold")
    ax[2].hist(bdata,bins=60,density=True,color="#C9C0AC",alpha=0.75)
    kx=np.linspace(-3.5,3.5,400)
    dens=(np.exp(-((kx+1.2)**2)/(2*0.5**2))*0.5+np.exp(-((kx-1.1)**2)/(2*0.6**2))*0.5)
    ax[2].plot(kx,dens,color=NAVY_H,lw=2.4)
    for v in np.quantile(bdata,np.linspace(0.08,0.92,6)): ax[2].axvline(v,color=PETROL_H,lw=1.8)
    ax[2].set_title("quantil (empírico)",color=NAVY_H,fontsize=13,fontweight="bold")
    ax[2].set_xlabel("limiares nos dados reais",color=PETROL_H,fontsize=10.5,fontweight="bold")
    for a in ax:
        _clean(a); a.spines["bottom"].set_visible(True); a.spines["bottom"].set_color(NAVY_H)
    fig.tight_layout(); fig.savefig(f"{FIG}/thermo.png",dpi=150,transparent=True,bbox_inches="tight"); plt.close(fig)

def fig_pandion():
    fig,ax=plt.subplots(figsize=(6.8,4.4)); fig.patch.set_alpha(0); ax.axis("off")
    ax.set_xlim(0,10); ax.set_ylim(0,7)
    ax.add_patch(Rectangle((0,1.4),10,4.0,color="#AEB8BF",alpha=0.85))
    xs=np.linspace(0,10,200); seabed=1.4+0.55*np.sin(xs*1.1)+0.35*np.sin(xs*2.3+1)
    ax.fill_between(xs,0,seabed,color="#7A5A44"); ax.plot(xs,seabed,color="#5C4230",lw=1.5)
    bx=5.0; ax.add_patch(Polygon([(bx-0.7,5.4),(bx+0.7,5.4),(bx+0.45,5.9),(bx-0.45,5.9)],color=NAVY_H))
    ax.add_patch(Rectangle((bx-0.18,5.9),0.36,0.32,color=TERRA_H))
    for dx in np.linspace(-1.4,1.4,9):
        tx=bx+dx; ti=max(0,min(199,int((tx/10)*199)))
        ax.plot([bx,tx],[5.4,seabed[ti]],color=TERRA_H,lw=1.0,alpha=0.55)
    ax.plot(bx,seabed[int((bx/10)*199)],"o",color=TERRA_H,ms=6)
    ax.text(bx,6.55,"USV BlueBoat",ha="center",color=NAVY_H,fontsize=12,fontweight="bold")
    ax.text(9.7,4.2,"cada eco\nno lugar certo",ha="right",color=TERRA_H,fontsize=10.5)
    ax.text(0.3,4.2,"onde estava\no barco?",ha="left",color=NAVY_H,fontsize=10.5)
    ax.text(bx,0.5,"carta batimétrica",ha="center",color="white",fontsize=11,fontweight="bold")
    fig.savefig(f"{FIG}/pandion.png",dpi=150,transparent=True,bbox_inches="tight"); plt.close(fig)

fig_cost(); fig_land3d(); fig_pipeline(); fig_thermo(); fig_pandion()

# ================================ DECK =====================================
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn
from PIL import Image

NAVY=RGBColor(0x14,0x24,0x3A); TERRA=RGBColor(0xB4,0x47,0x2E)
PETROL=RGBColor(0x1D,0x5C,0x7A); FOREST=RGBColor(0x3F,0x6B,0x3A)
CREAM=RGBColor(0xF5,0xF1,0xE8); WHITE=RGBColor(0xFF,0xFF,0xFF)
GRAY=RGBColor(0x6E,0x67,0x5A); TAN=RGBColor(0xDD,0xD5,0xC2)
FAINT=RGBColor(0xC9,0xC0,0xAC); ORANGE=RGBColor(0xE0,0x91,0x3C)
LT=RGBColor(0xB9,0xC2,0xCE)
FONT="Cambria Math"; L=PP_ALIGN.LEFT; C=PP_ALIGN.CENTER; R=PP_ALIGN.RIGHT
TOP=MSO_ANCHOR.TOP; MID=MSO_ANCHOR.MIDDLE
S=Inches
prs=Presentation(); prs.slide_width=S(13.333); prs.slide_height=S(7.5)
BLANK=prs.slide_layouts[6]; MX=S(0.7)

def solid(sh,rgb,line=None,lw=0):
    sh.fill.solid(); sh.fill.fore_color.rgb=rgb
    if line is None: sh.line.fill.background()
    else: sh.line.color.rgb=line; sh.line.width=Pt(lw or 1)
    sh.shadow.inherit=False; return sh

def txt(slide,l,t,w,h,runs,size=14,color=NAVY,bold=False,italic=False,
        align=L,anchor=TOP,font=FONT,ls=1.12):
    tb=slide.shapes.add_textbox(l,t,w,h); tf=tb.text_frame
    tf.word_wrap=True; tf.vertical_anchor=anchor
    tf.margin_left=0; tf.margin_right=0; tf.margin_top=0; tf.margin_bottom=0
    p=tf.paragraphs[0]; p.alignment=align
    if ls: p.line_spacing=ls
    if isinstance(runs,str): runs=[(runs,{})]
    for s,ov in runs:
        r=p.add_run(); r.text=s; f=r.font
        f.size=Pt(ov.get("size",size)); f.name=ov.get("font",font)
        f.bold=ov.get("bold",bold); f.italic=ov.get("italic",italic)
        f.color.rgb=ov.get("color",color)
    return tb

def paras(slide,l,t,w,h,items,size=14,color=NAVY,align=L,anchor=TOP,font=FONT,ls=1.14,sa=6):
    tb=slide.shapes.add_textbox(l,t,w,h); tf=tb.text_frame
    tf.word_wrap=True; tf.vertical_anchor=anchor
    tf.margin_left=0; tf.margin_right=0; tf.margin_top=0; tf.margin_bottom=0
    for i,runs in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align; p.line_spacing=ls
        if sa: p.space_after=Pt(sa)
        if isinstance(runs,str): runs=[(runs,{})]
        for s,ov in runs:
            r=p.add_run(); r.text=s; f=r.font
            f.size=Pt(ov.get("size",size)); f.name=ov.get("font",font)
            f.bold=ov.get("bold",False); f.italic=ov.get("italic",False)
            f.color.rgb=ov.get("color",color)
    return tb

def card(slide,l,t,w,h,border,fill=WHITE,radius=0.06,bw=1.75):
    c=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,l,t,w,h)
    c.adjustments[0]=radius; c.fill.solid(); c.fill.fore_color.rgb=fill
    c.line.color.rgb=border; c.line.width=Pt(bw); c.shadow.inherit=False; return c

def line(slide,x1,y1,x2,y2,color,w=2.0,dash=None,arrow=False):
    cn=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,int(x1),int(y1),int(x2),int(y2))
    cn.line.color.rgb=color; cn.line.width=Pt(w); cn.shadow.inherit=False
    ln=cn.line._get_or_add_ln()
    if dash: ln.append(ln.makeelement(qn("a:prstDash"),{"val":dash}))
    if arrow: ln.append(ln.makeelement(qn("a:tailEnd"),{"type":"triangle","w":"med","len":"med"}))
    return cn

def polyline(slide,pts,color,w=2.4):
    for a,b in zip(pts,pts[1:]): line(slide,a[0],a[1],b[0],b[1],color,w)

def pic(slide,path,l,t,mw,mh,ha="c",va="c"):
    im=Image.open(path); iw,ih=im.size; ar=iw/ih
    W=mw; H=int(W/ar)
    if H>mh: H=mh; W=int(H*ar)
    Lx = l+(mw-W)//2 if ha=="c" else (l if ha=="l" else l+(mw-W))
    Ty = t+(mh-H)//2 if va=="c" else (t if va=="t" else t+(mh-H))
    slide.shapes.add_picture(path,int(Lx),int(Ty),int(W),int(H)); return (Lx,Ty,W,H)

def scaffold(kicker,depth,level,title,page,footer):
    s=prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb=CREAM
    txt(s,MX,S(0.40),S(8),S(0.3),kicker,size=12.5,color=TERRA,bold=True)
    pw,ph,g=S(0.42),S(0.12),S(0.07); tot=pw*3+g*2; x0=S(12.63)-tot
    txt(s,S(7.6),S(0.40),x0-S(7.7),S(0.3),depth,size=10.5,color=GRAY,bold=True,align=R)
    lvlc={1:FOREST,2:PETROL,3:TERRA}[level]
    for i in range(3):
        p=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,x0+i*(pw+g),S(0.45),pw,ph)
        p.adjustments[0]=0.5; solid(p,lvlc if i<level else TAN)
    txt(s,MX,S(0.80),S(11.9),S(0.9),title,size=31,color=NAVY,bold=True)
    txt(s,MX,S(7.06),S(6),S(0.3),[(f"{page:02d}  ",{"color":TERRA,"bold":True,"size":11}),
        (footer,{"color":GRAY,"size":11})])
    return s

def eq(slide,name,l,t,w,h,ha="c",va="c"): return pic(slide,f"{FIG}/{name}.png",l,t,w,h,ha,va)

def nn(slide,x,y,w,h,layers=(3,4,2),r=S(0.16),seed=1):
    cols=len(layers); rnd=random.Random(seed); pos=[]
    for i,n in enumerate(layers):
        cx=x+i*(w//(cols-1)); pos.append([(cx,y+(j+1)*h//(n+1)) for j in range(n)])
    for ci in range(cols-1):
        for (x1,y1) in pos[ci]:
            for (x2,y2) in pos[ci+1]:
                strong=rnd.random()<0.35
                line(slide,x1,y1,x2,y2,FOREST if strong else FAINT,2.2 if strong else 1.0)
    for col in pos:
        for (cx,cy) in col:
            o=s_oval(slide,cx,cy,r); solid(o,PETROL,WHITE,1.4)
    return pos

def s_oval(slide,cx,cy,r):
    return slide.shapes.add_shape(MSO_SHAPE.OVAL,int(cx-r),int(cy-r),int(2*r),int(2*r))

def ram_rows(slide,x,y,w,rowh,rows=4,cells=6,seed=2):
    rnd=random.Random(seed); g=S(0.12)
    for rr in range(rows):
        ry=y+rr*(rowh+g); card(slide,x,ry,w,rowh,TERRA,WHITE,0.14,1.6)
        pad=S(0.14); cw=(w-2*pad)//cells
        for c in range(cells):
            on=rnd.random()<0.4
            sq=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,x+pad+c*cw,ry+S(0.1),cw-S(0.06),rowh-S(0.2))
            solid(sq,NAVY if on else RGBColor(0xE7,0xE0,0xCF))
        txt(slide,x+w+S(0.1),ry,S(0.9),rowh,f"RAM {rr+1}",size=10.5,color=GRAY,anchor=MID)

# ------------------------------ 1 CAPA -------------------------------------
s=prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb=NAVY
txt(s,S(0.9),S(1.45),S(6),S(0.35),"PANDION · DOUTORADO",size=13,color=ORANGE,bold=True)
txt(s,S(0.88),S(2.05),S(8.7),S(2.7),
    "Modelos quânticos e de compressão em hardwares clássicos para sistemas embarcados",
    size=39,color=WHITE,bold=True,ls=1.06)
txt(s,S(0.9),S(5.35),S(8),S(0.4),"Natasha Costa da Fonseca",size=17,color=WHITE)
txt(s,S(0.9),S(6.7),S(9),S(0.4),"Instituto de Pesquisas da Marinha  ·  PESC / COPPE - UFRJ",size=12,color=LT)

# ------------------------------ 2 ROTEIRO ----------------------------------
s=prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb=CREAM
txt(s,MX,S(0.5),S(6),S(0.3),"ROTEIRO",size=12.5,color=TERRA,bold=True)
blocks=[("01","Redes neurais sem peso","reconhecer padrões anotando em memória",FOREST),
 ("02","O gargalo do embarcado","memória e latência limitam o que roda a bordo",PETROL),
 ("03","Otimização e o quântico","clássico hoje, quântico como opção de futuro",TERRA),
 ("04","QUBO e Ising","a seleção como energia a minimizar",PETROL),
 ("05","Resultados","o que já temos, de forma qualitativa",FOREST),
 ("06","Aplicações e IPqM","Pandion, impacto e próximos passos",TERRA)]
for i,(num,tt,sub,col) in enumerate(blocks):
    cx=S(0.9)+(i%2)*S(6.2); cy=S(1.7)+(i//2)*S(1.75)
    txt(s,cx,cy,S(1.0),S(1.0),num,size=40,color=col,bold=True,anchor=TOP)
    txt(s,cx+S(1.1),cy+S(0.05),S(4.9),S(0.5),tt,size=17,color=NAVY,bold=True)
    txt(s,cx+S(1.1),cy+S(0.55),S(4.9),S(0.6),sub,size=12,color=GRAY)

# --------------------------- 3 REDE NEURAL ---------------------------------
s=scaffold("01 · O PROBLEMA","INTUIÇÃO",1,"Redes neurais",3,"Rede neural")
paras(s,MX,S(1.75),S(5.4),S(3.5),[
 "Uma rede neural é feita de neurônios ligados por conexões. Cada conexão tem um ",
 [("peso",{"bold":True,"color":TERRA}),(": o quanto aquele sinal importa.",{})],
 "Ajustar bem milhões de pesos é o que faz a rede acertar. Poderoso, mas caro em dado e cálculo."],
 size=15,color=NAVY,sa=8)
nn(s,S(6.6),S(1.9),S(5.5),S(4.2))
txt(s,S(6.6),S(6.2),S(5.5),S(0.4),"peso: força de cada conexão",size=11,color=FOREST,italic=True,align=C)

# ----------------------------- 4 GRADIENTE ---------------------------------
s=scaffold("01 · O PROBLEMA","INTUIÇÃO",1,"Como ela aprende: o gradiente",4,"Gradiente")
paras(s,MX,S(1.75),S(5.4),S(3.2),[
 "O ajuste é por gradiente: uma bolinha rolando ladeira abaixo, repetida milhares de vezes até o erro parar de cair.",
 "Guardem a imagem de descer até o ponto mais baixo, ela volta."],size=15,color=NAVY,sa=8)
eq(s,"grad",MX,S(4.5),S(4.6),S(0.7),ha="l")
txt(s,MX,S(5.25),S(5.2),S(0.6),"ando na direção contrária ao gradiente, com passo eta",size=11.5,color=GRAY,italic=True)
# curva de descida (nativa)
ox,oy=S(6.7),S(5.7); w,h=S(5.2),S(3.0)
xs=np.linspace(0,1,60); ys=(xs-0.62)**2*2.6
pts=[(ox+int(x*w),oy-int((0.05+y)*h)) for x,y in zip(xs,ys/ys.max())]
polyline(s,pts,NAVY,2.6)
minp=pts[int(0.62*59)]; b=s_oval(s,minp[0],minp[1],S(0.11)); solid(b,FOREST,WHITE,1.2)
txt(s,minp[0]-S(0.5),minp[1]+S(0.12),S(1.2),S(0.3),"erro mínimo",size=10,color=FOREST,bold=True,align=C)
txt(s,S(6.4),S(2.05),S(1.6),S(0.3),"erro da rede",size=10,color=GRAY)
txt(s,S(9.6),S(6.0),S(2.2),S(0.3),"valor de um peso",size=10,color=GRAY)

# ------------------------------ 5 WiSARD -----------------------------------
s=scaffold("01 · O PROBLEMA","INTUIÇÃO",1,"WiSARD: reconhecer sem pesos",5,"WiSARD")
paras(s,MX,S(1.75),S(11.9),S(1.2),[
 [("A WiSARD segue outro paradigma: ",{}),("aprende escrevendo em memória",{"bold":True,"color":TERRA}),
  (", sem pesos, sem gradiente. Treina em uma passada e roda em hardware simples. Para quem programa, é quase uma hash table.",{})]],
 size=15,color=NAVY)
txt(s,S(0.9),S(3.05),S(4.8),S(0.3),"rede neural comum",size=12.5,color=NAVY,bold=True,align=C)
nn(s,S(0.9),S(3.5),S(4.6),S(2.9),r=S(0.13),seed=4)
txt(s,S(7.0),S(3.05),S(4.8),S(0.3),"WiSARD (sem peso)",size=12.5,color=NAVY,bold=True,align=C)
ram_rows(s,S(7.0),S(3.5),S(4.0),S(0.55))
txt(s,S(7.0),S(6.55),S(4.8),S(0.35),"inferência O(n de RAMs), sem multiplicação de matriz",
    size=10.5,color=GRAY,italic=True,align=C)

# -------------------------- 6 IMAGEM->MEMORIA ------------------------------
s=scaffold("01 · O PROBLEMA","INTUIÇÃO",1,"Da imagem à memória",6,"Pipeline WiSARD")
paras(s,MX,S(1.7),S(11.9),S(1.0),[
 "Imagem vira bits, bits viram tuplas, cada tupla endereça uma RAM. Reconhecer é perguntar a cada RAM se aquele endereço já foi visto e contar votos."],
 size=14.5,color=NAVY)
pic(s,f"{FIG}/pipeline.png",MX,S(2.9),S(11.9),S(3.3))
txt(s,MX,S(6.35),S(11.9),S(0.35),
    "endereço de n bits -> 2^n posições; memória esparsa guarda só o observado",
    size=11,color=GRAY,italic=True,align=C)

# ----------------------------- 7 GARGALO -----------------------------------
s=scaffold("01 · O PROBLEMA","INTUIÇÃO",1,"O gargalo do embarcado",7,"O gargalo")
paras(s,MX,S(1.7),S(11.9),S(1.1),[
 "Para reconhecer bem, a rede acumula centenas de RAMs. Cada uma ocupa memória e soma latência. Num drone, USV ou satélite, o computador de bordo é modesto: o custo cresce com o número de RAMs e vira o teto do que dá para embarcar."],
 size=14.5,color=NAVY)
pic(s,f"{FIG}/cost.png",S(2.6),S(2.9),S(8.1),S(3.9))

# --------------------------- 8 REDUNDANTES ---------------------------------
s=scaffold("01 · O PROBLEMA","CONCEITO",2,"Muitas memórias são redundantes",8,"Redundância")
paras(s,MX,S(1.7),S(6.4),S(1.6),[
 "Como as tuplas são sorteadas, muitas RAMs observam regiões correlacionadas: repetem evidência e dobram o custo sem melhorar a decisão. Remover as redundantes é uma escolha combinatória."],
 size=14,color=NAVY)
citems=[("Redundância","RAMs correlacionadas repetem evidência",TERRA),
 ("Explosão combinatória","2^R subconjuntos possíveis: exaustão inviável",FOREST),
 ("Custo de bordo","cada RAM extra gasta memória e latência",PETROL)]
for i,(tt,sub,col) in enumerate(citems):
    cy=S(3.35)+i*S(1.05); card(s,MX,cy,S(6.4),S(0.9),col,WHITE,0.12,1.6)
    d=s_oval(s,MX+S(0.5),cy+S(0.45),S(0.18)); solid(d,col)
    txt(s,MX+S(0.95),cy+S(0.13),S(5.2),S(0.35),tt,size=13.5,color=NAVY,bold=True)
    txt(s,MX+S(0.95),cy+S(0.48),S(5.2),S(0.35),sub,size=11,color=GRAY)
# antes/depois
rnd=random.Random(9)
for row,(lab,ty) in enumerate([("antes",1.85),("depois",4.35)]):
    txt(s,S(9.6),S(ty-0.35),S(2.4),S(0.3),lab,size=11,color=GRAY,bold=True,align=C)
    for r in range(3):
        for c in range(5):
            keep=rnd.random()<0.55
            col=rnd.choice([TERRA,PETROL,TAN])
            if row==1 and not keep: continue
            o=s_oval(s,S(8.7)+c*S(0.62),S(ty)+r*S(0.6),S(0.2))
            solid(o,col,FOREST if row==1 else None,1.4 if row==1 else 0)
txt(s,S(8.6),S(6.35),S(3.4),S(0.4),"Quais RAMs manter?",size=15,color=TERRA,bold=True,align=C)
card(s,MX,S(6.44),S(6.4),S(0.5),NAVY,RGBColor(0xEC,0xE6,0xD7),0.2,1.2)
eq(s,"nphard",MX+S(0.2),S(6.47),S(6.0),S(0.44),ha="l")

# ---------------------------- 9 OTIMIZACAO ---------------------------------
s=scaffold("02 · FORMULAÇÃO","CONCEITO",2,"Otimização",9,"Otimização")
paras(s,MX,S(1.75),S(5.2),S(3.2),[
 "A melhor combinação entre muitíssimas é um problema de otimização. Cada ponto é uma escolha de RAMs; a altura é o custo. Queremos o vale mais fundo, e há vales rasos (mínimos locais) e selas onde é fácil parar cedo."],
 size=14.5,color=NAVY)
# curva 1D nativa
ox,oy=S(0.9),S(6.0); w,h=S(5.0),S(2.4)
xs=np.linspace(0,1,80); ys=0.5+0.42*np.sin(6.0*xs-1.2)-0.5*xs
ys=(ys-ys.min())/(ys.max()-ys.min())
pts=[(ox+int(x*w),oy-int(y*h)) for x,y in zip(xs,ys)]; polyline(s,pts,NAVY,2.6)
lp=pts[8]; o=s_oval(s,lp[0],lp[1],S(0.1)); solid(o,GRAY)
txt(s,lp[0]-S(0.4),lp[1]-S(0.4),S(1.4),S(0.3),"mínimo local",size=9.5,color=GRAY,align=C)
gp=min(pts,key=lambda p:p[1]) if False else pts[int(np.argmax(ys*0+ (1-ys)))]
gp=pts[int(np.argmin(ys))]
o=s_oval(s,gp[0],gp[1],S(0.12)); solid(o,TERRA)
txt(s,gp[0]-S(0.7),gp[1]+S(0.12),S(1.8),S(0.3),"melhor solução",size=9.5,color=TERRA,bold=True,align=C)
pic(s,f"{FIG}/land3d.png",S(6.4),S(1.8),S(6.3),S(5.0))

# ------------------------------ 10 QUBO ------------------------------------
s=scaffold("02 · FORMULAÇÃO","FORMULAÇÃO",3,"A seleção vira um QUBO",10,"QUBO")
paras(s,MX,S(1.7),S(11.9),S(0.9),[
 [("QUBO",{"bold":True}),(" escreve otimização binária como energia: recompensas por variável e penalidades entre pares. Cada variável é 0 ou 1: manter ou remover uma RAM.",{})]],
 size=14,color=NAVY)
# matriz Q 6x6
mx,my,cell=S(0.9),S(2.9),S(0.5); rnd=random.Random(5)
for i in range(6):
    for j in range(6):
        sq=slide=slide if False else s.shapes.add_shape(MSO_SHAPE.RECTANGLE,mx+j*cell,my+i*cell,cell-S(0.05),cell-S(0.05))
        if i==j: solid(sq,PETROL)
        elif rnd.random()<0.5: solid(sq,TERRA)
        else: solid(sq,RGBColor(0xE0,0xD8,0xC6))
txt(s,mx,my-S(0.4),S(3),S(0.3),"matriz Q (6 RAMs)",size=13,color=NAVY,bold=True)
d=s_oval(s,S(7.3),S(3.1),S(0.12)); solid(d,PETROL)
txt(s,S(7.55),S(2.95),S(5),S(0.3),"diagonal: utilidade de cada RAM",size=12,color=NAVY)
d=s_oval(s,S(7.3),S(3.6),S(0.12)); solid(d,TERRA)
txt(s,S(7.55),S(3.45),S(5),S(0.3),"fora: redundância + orçamento",size=12,color=NAVY)
eq(s,"qubo",S(7.0),S(4.2),S(5.9),S(0.9),ha="l")
card(s,S(7.0),S(5.5),S(5.6),S(1.2),TERRA,RGBColor(0xEC,0xE6,0xD7),0.08,1.4)
txt(s,S(7.25),S(5.62),S(5.15),S(1.0),
 "expandindo a penalidade de cardinalidade, ela acopla todos os pares: o QUBO é denso, não esparso. É uma dureza real do método.",
 size=11.5,color=NAVY,italic=True,anchor=MID)
txt(s,mx,S(6.35),S(3.2),S(0.3),"w_r em {0,1}: manter (1) ou remover (0)",size=10.5,color=GRAY,italic=True)

# ------------------------------ 11 SPIN ------------------------------------
s=scaffold("02 · FORMULAÇÃO","FORMULAÇÃO",3,"Uma ponte para a física: o spin",11,"Spin")
paras(s,MX,S(1.7),S(11.9),S(1.1),[
 "Essa tabela não é nova: a física a estuda há um século. Um spin é uma setinha magnética, +1 (cima) ou -1 (baixo), a versão física de uma decisão binária. Manter é spin para cima; remover, para baixo. Dois spins que preferem concordar ou discordar: isso é acoplamento, a minha redundância."],
 size=14,color=NAVY)
o=s_oval(s,S(2.4),S(4.3),S(0.75)); solid(o,TERRA)
a=s.shapes.add_shape(MSO_SHAPE.UP_ARROW,S(2.2),S(3.75),S(0.4),S(1.1)); solid(a,WHITE)
txt(s,S(1.4),S(5.25),S(2.0),S(0.3),"spin ^  (+1)",size=14,color=NAVY,bold=True,align=C)
ar=s.shapes.add_shape(MSO_SHAPE.LEFT_RIGHT_ARROW,S(3.5),S(4.15),S(2.2),S(0.32)); solid(ar,FOREST)
txt(s,S(3.5),S(3.75),S(2.2),S(0.3),"acoplamento",size=12,color=FOREST,bold=True,align=C)
o=s_oval(s,S(6.6),S(4.3),S(0.75)); solid(o,PETROL)
a=s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW,S(6.4),S(3.75),S(0.4),S(1.1)); solid(a,WHITE)
txt(s,S(5.6),S(5.25),S(2.0),S(0.3),"spin v  (-1)",size=14,color=NAVY,bold=True,align=C)
card(s,S(8.4),S(3.6),S(4.3),S(2.6),PETROL,WHITE,0.06,1.4)
txt(s,S(8.65),S(3.75),S(3.8),S(0.3),"tradução",size=12.5,color=PETROL,bold=True)
eq(s,"spinmap",S(8.65),S(4.15),S(3.8),S(0.5),ha="l")
paras(s,S(8.65),S(4.9),S(3.8),S(1.2),[
 "utilidade  <->  campo local","redundância  <->  acoplamento"],size=12,color=NAVY,sa=8)

# ------------------------------ 12 ISING -----------------------------------
s=scaffold("02 · FORMULAÇÃO","FORMULAÇÃO",3,"O modelo de Ising",12,"Ising")
paras(s,MX,S(1.7),S(5.2),S(2.2),[
 "Muitos spins acoplados formam o modelo de Ising: como ímãs se assentam na menor energia. Cada spin tem uma tendência h_i (utilidade); cada par, um acoplamento J_ij (redundância). Minimizar a energia é resolver o QUBO."],
 size=14,color=NAVY)
# grade 5x5
gx,gy,st=S(0.95),S(4.0),S(0.58); rnd=random.Random(11)
cent=[]
for i in range(5):
    row=[]
    for j in range(5):
        row.append((gx+j*st,gy+i*st)); cent.append((i,j,gx+j*st,gy+i*st))
for i in range(5):
    for j in range(5):
        cx,cy=gx+j*st,gy+i*st
        if j<4: line(s,cx,cy,cx+st,cy,FAINT,1.2)
        if i<4: line(s,cx,cy,cx,cy+st,FAINT,1.2)
for i in range(5):
    for j in range(5):
        cx,cy=gx+j*st,gy+i*st; o=s_oval(s,cx,cy,S(0.16))
        solid(o,TERRA if rnd.random()<0.5 else PETROL,WHITE,1.0)
txt(s,gx-S(0.1),gy+5*st-S(0.32),S(3),S(0.3),"spins acoplados numa rede",size=10.5,color=GRAY,italic=True)
eq(s,"isingH",S(6.7),S(1.9),S(5.9),S(0.7),ha="l")
card(s,S(6.7),S(3.0),S(6.0),S(2.2),TERRA,WHITE,0.06,1.6)
txt(s,S(6.95),S(3.15),S(5.5),S(0.4),"Não é analogia, é igualdade",size=15,color=TERRA,bold=True)
eq(s,"sub",S(6.95),S(3.7),S(2.2),S(0.7),ha="l")
eq(s,"quad",S(9.6),S(3.7),S(2.8),S(0.6),ha="l")
txt(s,S(6.95),S(4.5),S(5.5),S(0.7),
 "essa substituição converte um no outro exatamente: os coeficientes de Q viram campos e acoplamentos do Ising.",
 size=11.5,color=NAVY,italic=True)

# ------------------------ 13 MECANICA QUANTICA -----------------------------
s=scaffold("03 · A FÍSICA E O QUÂNTICO","CONCEITO",2,"De onde vem tudo: a mecânica quântica",13,"Mecânica quântica")
paras(s,MX,S(1.75),S(6.0),S(3.2),[
 "Antes do computador quântico: de onde essa física surgiu. Em 1900, a física clássica não explicava por que um corpo quente brilha com certas cores, dava energia infinita. Planck supôs que a energia vem em pacotes discretos, os quanta.",
 [("A natureza, no fundo, escolhe entre estados discretos, e é uma otimizadora: todo sistema tende ao menor E.",{"italic":True,"color":GRAY})]],
 size=14,color=NAVY,sa=10)
# mini timeline
line(s,S(7.2),S(2.7),S(12.4),S(2.7),FAINT,2.0)
for x,yr,who in [(S(7.6),"1900","Planck"),(S(10.8),"1905","Einstein")]:
    o=s_oval(s,x,S(2.7),S(0.12)); solid(o,PETROL)
    txt(s,x-S(0.6),S(2.15),S(1.6),S(0.3),yr,size=13,color=NAVY,bold=True,align=C)
    txt(s,x-S(0.6),S(2.85),S(1.6),S(0.3),who,size=11,color=GRAY,align=C)
card(s,S(7.2),S(3.6),S(5.5),S(2.6),PETROL,WHITE,0.06,1.5)
txt(s,S(7.45),S(3.75),S(5),S(0.3),"o marco zero",size=12,color=PETROL,bold=True)
eq(s,"planck",S(8.6),S(4.2),S(2.6),S(0.8))
txt(s,S(7.45),S(5.15),S(5.0),S(0.9),
 "a energia de um pacote é proporcional à frequência; h é onde o discreto entra no mundo.",
 size=11.5,color=NAVY,italic=True)

# ---------------------- 14 COMPUTACAO QUANTICA -----------------------------
s=scaffold("03 · A FÍSICA E O QUÂNTICO","CONCEITO",2,"Computação quântica",14,"Computação quântica")
paras(s,MX,S(1.7),S(11.9),S(1.0),[
 "Achar o estado de menor energia de spins é o que um computador quântico faz bem, consequência de eu ter formulado o problema como Ising. Não é um requisito: hoje resolvo tudo no clássico. Um bit é uma moeda parada; um qubit é uma moeda girando: superposição."],
 size=14,color=NAVY)
txt(s,S(1.6),S(3.0),S(4.4),S(0.3),"computador clássico",size=13,color=NAVY,bold=True,align=C)
for i,v in enumerate(["0","1"]):
    c=card(s,S(1.7)+i*S(1.7),S(3.5),S(1.4),S(1.4),PETROL,WHITE,0.12,1.6)
    txt(s,S(1.7)+i*S(1.7),S(3.7),S(1.4),S(1.0),v,size=40,color=PETROL,bold=True,align=C,anchor=MID)
txt(s,S(1.6),S(5.15),S(4.4),S(0.3),"testa uma opção de cada vez",size=11,color=GRAY,italic=True,align=C)
txt(s,S(7.4),S(3.0),S(4.4),S(0.3),"computador quântico",size=13,color=NAVY,bold=True,align=C)
o=s_oval(s,S(9.6),S(4.2),S(0.85)); solid(o,TERRA)
txt(s,S(8.75),S(3.9),S(1.7),S(0.6),"0+1",size=26,color=WHITE,bold=True,align=C,anchor=MID)
txt(s,S(7.4),S(5.15),S(4.4),S(0.3),"explora muitas combinações de uma vez",size=11,color=GRAY,italic=True,align=C)
eq(s,"twoN",S(3.6),S(5.9),S(6.1),S(0.6))
txt(s,MX,S(6.6),S(11.9),S(0.4),"com 300 qubits, mais estados que átomos no universo observável",
    size=11.5,color=GRAY,italic=True,align=C)

# --------------------------- 15 INTERFERENCIA ------------------------------
s=scaffold("03 · A FÍSICA E O QUÂNTICO","CONCEITO",2,"Interferência",15,"Interferência")
paras(s,MX,S(1.7),S(11.9),S(1.1),[
 "Um mito a desfazer: o computador quântico não testa tudo e lê a resposta. Ele usa interferência, é montado para que os caminhos das respostas erradas se cancelem (cume contra vale) e os das certas se reforcem. Ele não busca mais rápido; faz a física apagar as soluções ruins."],
 size=14,color=NAVY)
def wave(cx,cy,amp,color,phase=0.0,w=2.2,n=80,width=S(4.0)):
    xs=np.linspace(0,1,n); ys=np.sin(xs*4*np.pi+phase)
    pts=[(cx+int(x*width),cy-int(y*amp)) for x,y in zip(xs,ys)]; polyline(s,pts,color,w)
# cancelamento
txt(s,S(1.2),S(3.1),S(4.0),S(0.3),"cancelamento",size=12.5,color=NAVY,bold=True,align=C)
wave(S(1.2),S(4.0),S(0.5),PETROL,0.0); wave(S(1.2),S(4.0),S(0.5),TERRA,np.pi)
line(s,S(1.2),S(5.1),S(5.2),S(5.1),NAVY,3.0)
txt(s,S(1.2),S(5.15),S(4.0),S(0.3),"resultado: plano",size=10.5,color=GRAY,italic=True,align=C)
# reforço
txt(s,S(7.3),S(3.1),S(4.0),S(0.3),"reforço",size=12.5,color=NAVY,bold=True,align=C)
wave(S(7.3),S(3.9),S(0.35),PETROL,0.0); wave(S(7.3),S(3.9),S(0.35),TERRA,0.0)
wave(S(7.3),S(5.1),S(0.7),NAVY,0.0,3.0)
txt(s,S(7.3),S(5.75),S(4.0),S(0.3),"resultado: amplificado",size=10.5,color=GRAY,italic=True,align=C)
eq(s,"prob",S(5.4),S(6.3),S(2.5),S(0.5))
txt(s,MX,S(6.85),S(11.9),S(0.3),
 "a probabilidade é o quadrado de uma amplitude que pode ser negativa: esse sinal permite o cancelamento",
 size=11,color=GRAY,italic=True,align=C)

# --------------------------- 16 TUNELAMENTO --------------------------------
s=scaffold("03 · A FÍSICA E O QUÂNTICO","FORMULAÇÃO",3,"Por que ajuda: tunelamento",16,"Tunelamento")
paras(s,MX,S(1.7),S(11.9),S(1.1),[
 "Fecha o círculo com a paisagem do começo. Para escapar de um vale raso, um método clássico precisa subir a barreira (o simulated annealing usa 'temperatura' para pular). Um sistema quântico pode tunelar: atravessar a barreira por baixo."],
 size=14,color=NAVY)
ox,oy=S(2.0),S(6.2); w,h=S(9.0),S(2.6)
xs=np.linspace(0,1,120)
ys=0.55-0.5*np.exp(-((xs-0.28)**2)/0.01)+0.9*np.exp(-((xs-0.5)**2)/0.006)-0.65*np.exp(-((xs-0.75)**2)/0.012)
ys=(ys-ys.min())/(ys.max()-ys.min())
pts=[(ox+int(x*w),oy-int(y*h)) for x,y in zip(xs,ys)]; polyline(s,pts,NAVY,2.6)
lb=pts[int(0.28*119)]; o=s_oval(s,lb[0],lb[1],S(0.11)); solid(o,GRAY)
# classico por cima
top=pts[int(0.5*119)]
line(s,lb[0],lb[1]-S(0.2),top[0],top[1]-S(0.35),TERRA,2.4,arrow=True)
line(s,top[0],top[1]-S(0.35),pts[int(0.75*119)][0],pts[int(0.75*119)][1]-S(0.2),TERRA,2.4,arrow=True)
txt(s,S(3.0),S(3.5),S(3.0),S(0.3),"clássico: sobe a barreira",size=11,color=TERRA,bold=True)
# quantico atravessa
qy=lb[1]+S(0.05)
line(s,lb[0],qy,pts[int(0.75*119)][0],qy,PETROL,2.6,dash="dash",arrow=True)
txt(s,S(2.3),S(6.15),S(4.3),S(0.3),"quântico: tunela pela barreira",size=11,color=PETROL,bold=True)
txt(s,MX,S(6.9),S(11.9),S(0.3),
 "hoje o annealing clássico já resolve isso; o quântico ataca a mesma estrutura de dificuldade, para quando amadurecer",
 size=11,color=GRAY,italic=True,align=C)

# ---------------------------- 17 HARDWARES ---------------------------------
s=scaffold("03 · A FÍSICA E O QUÂNTICO","FORMULAÇÃO",3,"Um modelo, vários hardwares",17,"Solvers")
paras(s,MX,S(1.7),S(11.9),S(1.0),[
 "Como meu problema é um QUBO, que é um Ising, não fico presa a um hardware. O valor de hoje é clássico e roda no hardware de bordo; sem reescrever nada, a mesma formulação já fica pronta para o quântico quando ele amadurecer, uma opção de futuro sem custo."],
 size=14,color=NAVY)
cards3=[("Simulated Annealing","imita o resfriamento de um metal para achar o mínimo","usado neste trabalho",TERRA,FOREST),
 ("Quantum Annealing","hardware quântico que relaxa até o estado de menor energia","compatível",PETROL,GRAY),
 ("QAOA","algoritmo para computador quântico de portas","compatível",FOREST,GRAY)]
for i,(tt,sub,tag,col,tagc) in enumerate(cards3):
    cx=S(0.9)+i*S(4.05); card(s,cx,S(3.1),S(3.7),S(3.0),col,WHITE,0.05,1.8)
    txt(s,cx,S(3.35),S(3.7),S(0.5),tt,size=16,color=NAVY,bold=True,align=C)
    txt(s,cx+S(0.3),S(4.1),S(3.1),S(1.0),sub,size=12,color=GRAY,align=C)
    b=card(s,cx+S(0.65),S(5.35),S(2.4),S(0.5),tagc,tagc if tag=="usado neste trabalho" else RGBColor(0xEC,0xE6,0xD7),0.3,1.2)
    txt(s,cx+S(0.65),S(5.42),S(2.4),S(0.36),tag,size=11,
        color=WHITE if tag=="usado neste trabalho" else GRAY,bold=True,align=C,anchor=MID)

# ----------------------------- 18 ENCODING ---------------------------------
s=scaffold("04 · O QUE JÁ TENHO","CONCEITO",2,"Como os dados entram: encoding",18,"Encoding")
paras(s,MX,S(1.7),S(11.9),S(1.1),[
 "Dados contínuos viram bits pelo thermometer encoding: cada feature é comparada a T limiares. Onde colocar os limiares (uniforme, gaussiano ou nos quantis dos dados) muda a qualidade da representação, sem mudar o tamanho do QUBO."],
 size=14,color=NAVY)
pic(s,f"{FIG}/thermo.png",MX,S(3.0),S(11.9),S(3.2))
txt(s,MX,S(6.35),S(11.9),S(0.35),
 "todos emitem T bits por feature: o QUBO tem o mesmo tamanho, muda só a informação capturada",
 size=11,color=GRAY,italic=True,align=C)

# ---------------------------- 19 RESULTADOS --------------------------------
s=scaffold("04 · O QUE JÁ TENHO","RESULTADOS",2,"Resultados até aqui",19,"Resultados")
txt(s,MX,S(1.7),S(11.9),S(0.5),
 "Falo do progresso, não de números finais: a pesquisa está amadurecendo.",
 size=14.5,color=NAVY,italic=True)
rows=[("Removo uma parte significativa das memórias mantendo a qualidade do reconhecimento praticamente intacta.",TERRA),
 ("A escolha inteligente de quais memórias manter supera consistentemente a remoção aleatória, em 8 de 9 casos.",PETROL),
 ("Resultados iniciais, mas promissores o suficiente para justificar as próximas etapas.",FOREST)]
for i,(tt,col) in enumerate(rows):
    cy=S(2.55)+i*S(1.05); d=s_oval(s,MX+S(0.18),cy+S(0.32),S(0.16)); solid(d,col)
    txt(s,MX+S(0.6),cy,S(6.6),S(0.95),tt,size=15.5,color=NAVY,anchor=MID,ls=1.1)
# ancora 8/9
card(s,S(8.5),S(2.5),S(4.1),S(3.0),PETROL,WHITE,0.06,1.8)
txt(s,S(8.5),S(2.75),S(4.1),S(1.4),"8 / 9",size=64,color=PETROL,bold=True,align=C,anchor=MID)
txt(s,S(8.75),S(4.25),S(3.6),S(1.0),
 "casos tabulares em que a seleção QUBO supera a remoção aleatória",
 size=13,color=NAVY,align=C)
txt(s,MX,S(6.4),S(11.9),S(0.5),
 "números, intervalos de confiança e baseline aleatório pareado por orçamento de RAMs no material de apoio.",
 size=11,color=GRAY,italic=True)

# ------------------- 20 COMPRESSAO DE MODELOS ------------------------------
s=scaffold("04 · O QUE JÁ TENHO","FORMULAÇÃO",3,"Compressão de modelos: o programa maior",20,"Compressão de modelos")
paras(s,MX,S(1.7),S(11.9),S(1.3),[
 [("Existe um campo estabelecido de compressão de modelos, motivado por embarcar inteligência em hardware limitado. A QUBO-WiSARD é, no fundo, um ",{}),
  ("pruning estruturado",{"bold":True,"color":TERRA}),
  (": em vez de remover por regra gulosa, formulo a remoção como otimização global (utilidade e redundância juntas).",{})]],
 size=14,color=NAVY)
comp=[("Pruning","remove componentes","QUBO-WiSARD faz isto, de forma principiada",TERRA),
 ("Quantization","reduz a precisão numérica","ortogonal e combinável",PETROL),
 ("Knowledge distillation","modelo pequeno imita um grande","a explorar",FOREST)]
for i,(tt,sub,tag,col) in enumerate(comp):
    cx=S(0.9)+i*S(4.05); card(s,cx,S(3.3),S(3.7),S(2.9),col,WHITE,0.05,1.8)
    txt(s,cx,S(3.55),S(3.7),S(0.5),tt,size=16,color=NAVY,bold=True,align=C)
    txt(s,cx+S(0.3),S(4.2),S(3.1),S(0.7),sub,size=12,color=GRAY,align=C)
    txt(s,cx+S(0.3),S(5.2),S(3.1),S(0.8),tag,size=12,color=col,bold=True,align=C)

# ----------------------------- 21 PANDION ----------------------------------
s=scaffold("04 · O QUE JÁ TENHO","APLICAÇÃO · IPqM",3,"Projeto Pandion",21,"Pandion")
paras(s,MX,S(1.7),S(5.6),S(2.6),[
 "No Pandion, o USV BlueBoat mapeia o fundo do mar em simulação ROS 2 / Gazebo. A qualidade da carta depende de saber, com precisão, onde o barco estava a cada eco de sonar, sob CPU e RAM de bordo limitadas. É exatamente a restrição que este trabalho ataca."],
 size=14,color=NAVY)
card(s,MX,S(4.4),S(5.6),S(2.3),TERRA,WHITE,0.05,1.6)
txt(s,MX+S(0.25),S(4.55),S(5.1),S(0.3),"A ponte com a tese",size=13.5,color=TERRA,bold=True)
paras(s,MX+S(0.25),S(5.0),S(5.1),S(1.6),[
 [("Localização melhor -> carta melhor. ",{"bold":True}),("O erro de pose propaga direto para o mapa.",{})],
 [("Modelos menores -> viável a bordo. ",{"bold":True}),("A mesma seleção sob orçamento escolhe o essencial na estimação de estado.",{})]],
 size=12,color=NAVY,sa=6)
pic(s,f"{FIG}/pandion.png",S(6.8),S(1.9),S(6.0),S(4.3))
txt(s,S(6.8),S(6.35),S(6.0),S(0.35),"seleção sob orçamento -> localização -> sondagem -> carta",
    size=11,color=TERRA,italic=True,align=C)

# --------------------------- 22 PUBLICACOES --------------------------------
s=scaffold("05 · FECHAMENTO","STATUS",2,"Publicações e status",22,"Publicações")
card(s,MX,S(1.75),S(5.7),S(2.3),TERRA,WHITE,0.05,1.6)
b=card(s,MX+S(0.25),S(1.95),S(2.4),S(0.5),TERRA,TERRA,0.3,1)
txt(s,MX+S(0.25),S(2.02),S(2.4),S(0.36),"EM PREPARAÇÃO",size=11,color=WHITE,bold=True,align=C,anchor=MID)
txt(s,MX+S(0.25),S(2.6),S(5.2),S(0.4),"Neurocomputing",size=18,color=NAVY,bold=True)
txt(s,MX+S(0.25),S(3.1),S(5.2),S(0.8),
 "Artigo completo (Elsevier). Revisão: baselines greedy e exato, estatística com 30 seeds, custo real em bytes.",
 size=11.5,color=GRAY)
card(s,S(6.9),S(1.75),S(5.7),S(2.3),FOREST,WHITE,0.05,1.6)
b=card(s,S(7.15),S(1.95),S(1.6),S(0.5),FOREST,FOREST,0.3,1)
txt(s,S(7.15),S(2.02),S(1.6),S(0.36),"ACEITO",size=11,color=WHITE,bold=True,align=C,anchor=MID)
txt(s,S(7.15),S(2.6),S(5.2),S(0.4),"CBCTQ 2026",size=18,color=NAVY,bold=True)
txt(s,S(7.15),S(3.1),S(5.2),S(0.8),
 "Congresso Brasileiro de Ciências e Tecnologias Quânticas, setembro em Niterói. Publicação nos Anais com DOI.",
 size=11.5,color=GRAY)
# timeline T1-T4
ty=S(5.2); line(s,S(1.2),ty,S(12.1),ty,FAINT,2.2)
tl=[("T1","Revisão","baselines, mais seeds, custo em bytes",TERRA),
 ("T2","Neurocomputing","submeter o artigo revisado",PETROL),
 ("T3","CBCTQ 2026","apresentar em setembro, Niterói",FOREST),
 ("T4","Tese","hardware quântico e comparações",NAVY)]
for i,(t1,t2,t3,col) in enumerate(tl):
    x=S(1.6)+i*S(3.5); o=s_oval(s,x,ty,S(0.13)); solid(o,col)
    txt(s,x-S(1.4),S(5.45),S(2.8),S(0.3),t1,size=13,color=col,bold=True,align=C)
    txt(s,x-S(1.4),S(5.75),S(2.8),S(0.3),t2,size=12,color=NAVY,bold=True,align=C)
    txt(s,x-S(1.4),S(6.05),S(2.8),S(0.6),t3,size=10.5,color=GRAY,align=C)

# ------------------------- 23 PROXIMOS PASSOS ------------------------------
s=scaffold("05 · FECHAMENTO","ROADMAP",2,"Próximos passos",23,"Próximos passos")
steps=[("Fechar a revisão com baselines fortes",TERRA),
 ("Submeter o artigo à Neurocomputing",PETROL),
 ("Apresentar no CBCTQ 2026 (setembro, Niterói)",FOREST),
 ("Testar as instâncias menores em hardware quântico real",TERRA),
 ("Explorar a combinação com quantization e pruning",PETROL),
 ("Consolidar a tese",FOREST)]
for i,(tt,col) in enumerate(steps):
    cx=S(0.9)+(i%2)*S(6.1); cy=S(2.1)+(i//2)*S(1.55)
    card(s,cx,cy,S(5.7),S(1.2),col,WHITE,0.08,1.5)
    d=s_oval(s,cx+S(0.5),cy+S(0.6),S(0.2)); solid(d,col)
    txt(s,cx+S(0.5)-S(0.2),cy+S(0.42),S(0.4),S(0.4),str(i+1),size=13,color=WHITE,bold=True,align=C,anchor=MID)
    txt(s,cx+S(0.95),cy+S(0.2),S(4.5),S(0.9),tt,size=13.5,color=NAVY,anchor=MID,ls=1.1)

# --------------------------- 24 ENCERRAMENTO -------------------------------
s=prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb=NAVY
txt(s,S(0.9),S(2.6),S(4),S(0.4),"OBRIGADA",size=14,color=ORANGE,bold=True)
txt(s,S(0.88),S(3.15),S(9),S(1.0),"Perguntas & discussão.",size=44,color=WHITE,bold=True)
txt(s,S(0.9),S(5.0),S(10),S(0.4),"Instituto de Pesquisas da Marinha  ·  PESC / COPPE - UFRJ",size=13,color=WHITE)
txt(s,S(0.9),S(5.6),S(10),S(0.4),"natasha@cos.ufrj.br   ·   natasha.wiki",size=13,color=LT)

# ---------------------------- NOTAS (FALAS) --------------------------------
NOTES = {
 1: "Bom dia. Sou a Natasha Costa da Fonseca, do Instituto de Pesquisas da Marinha e do PESC/COPPE-UFRJ. Este é meu seminário de doutorado sobre usar modelos quânticos e de compressão para rodar inteligência em hardware clássico e embarcado. O recado central, já de saída: o valor que entrego hoje roda em computador clássico, no hardware de bordo. O quântico entra como uma opção de futuro, sem custo, não como requisito.",
 2: "Este é o caminho da apresentação. Começo pelo problema: o que são redes neurais sem peso e por que o embarcado tem um gargalo de memória e latência. Depois formulo a seleção de memórias como um problema de otimização, o QUBO, e mostro que ele é um modelo de Ising. Faço então a ponte com a física, que é o que deixa a formulação pronta para vários hardwares. E fecho com os resultados e a aplicação aqui no IPqM, no projeto Pandion.",
 3: "Antes da minha rede, a intuição de uma rede neural comum. Ela é feita de neurônios ligados por conexões, e cada conexão tem um peso, que diz o quanto aquele sinal importa. Aprender é ajustar milhões desses pesos, o que é poderoso, mas custa muito dado e muito cálculo. Guardem essa palavra, peso: é justamente ela que a WiSARD vai dispensar.",
 4: "O ajuste dos pesos é feito por gradiente. A imagem é uma bolinha rolando ladeira abaixo, repetida milhares de vezes até o erro parar de cair. Peço que guardem essa paisagem de descer até o ponto mais baixo, porque ela volta lá na frente, quando eu falar de mínimos locais e de tunelamento.",
 5: "A WiSARD segue outro paradigma. Em vez de ajustar pesos, ela aprende escrevendo em memória: sem pesos, sem gradiente, treina em uma passada só e roda em hardware muito simples. Para quem programa, é quase uma hash table. À direita, no lugar dos neurônios, ela tem tabelas de memória, as RAMs. É isso que a torna atraente para embarcado.",
 6: "Como a imagem vira memória. A imagem vira bits, os bits são agrupados em tuplas, e cada tupla endereça uma posição de uma RAM. Reconhecer é só perguntar a cada RAM se aquele endereço já foi visto no treino e contar os votos. É barato porque não tem multiplicação de matriz, apenas consulta.",
 7: "Aqui está o gargalo que interessa à Marinha. Para reconhecer bem, a rede acumula centenas de RAMs, e cada uma ocupa memória e soma latência. Num drone, num USV ou num satélite, o computador de bordo é modesto. O custo cresce com o número de RAMs e vira o teto do que dá para embarcar. É esse teto que meu trabalho ataca.",
 8: "E a boa notícia: muitas dessas memórias são redundantes. Como as tuplas são sorteadas, várias RAMs olham regiões correlacionadas, repetem a mesma evidência e dobram o custo sem melhorar a decisão. Então a pergunta é: quais RAMs manter? O problema é que testar todos os subconjuntos é combinatório. Com 84 RAMs já são mais de dez elevado a vinte e cinco possibilidades: exaustão é inviável.",
 9: "Achar a melhor combinação entre tantas é um problema de otimização. Cada ponto da paisagem é uma escolha de RAMs e a altura é o custo. Eu quero o vale mais fundo, mas existem vales rasos, os mínimos locais, e selas onde é fácil parar cedo. Segurem essa paisagem; é a mesma do gradiente, e vai reaparecer.",
 10: "Aqui a seleção vira um QUBO. QUBO é escrever otimização binária como energia: uma recompensa para cada variável e uma penalidade entre pares. Cada variável é zero ou um, manter ou remover uma RAM. A diagonal da matriz é a utilidade de cada RAM; fora da diagonal estão a redundância e o orçamento. Um detalhe honesto: a penalidade de cardinalidade acopla todos os pares, então o QUBO é denso. É uma dureza real do método.",
 11: "Essa tabela não é nova; a física estuda isso há um século. Um spin é uma setinha magnética, mais um ou menos um, a versão física de uma decisão binária. Manter uma RAM é spin para cima, remover é para baixo. E dois spins que preferem concordar ou discordar são um acoplamento, que é exatamente a minha redundância. À direita, a tradução: utilidade vira campo local, redundância vira acoplamento.",
 12: "Muitos spins acoplados formam o modelo de Ising, como ímãs que se assentam na menor energia. Cada spin tem uma tendência, a utilidade, e cada par tem um acoplamento, a redundância. Minimizar a energia do Ising é exatamente resolver o meu QUBO. Faço questão de dizer: não é analogia, é igualdade. A substituição converte um no outro exatamente.",
 13: "Agora, de onde vem toda essa física. Em 1900, a física clássica não explicava por que um corpo quente brilha com certas cores; dava energia infinita. Planck supôs que a energia vem em pacotes discretos, os quanta. A lição que interessa aqui é mais geral: a natureza escolhe entre estados discretos e é, no fundo, uma otimizadora. Todo sistema tende ao menor E.",
 14: "Achar o estado de menor energia de um sistema de spins é justamente o que um computador quântico faz bem, e isso cai no meu colo porque formulei o problema como Ising. Mas quero ser clara: isso não é um requisito. Hoje eu resolvo tudo no clássico. A ideia de qubit e superposição entra apenas como contexto: um bit é uma moeda parada, um qubit é uma moeda girando, que explora muitas combinações de uma vez.",
 15: "Um mito que faço questão de desfazer: o computador quântico não testa tudo e lê a resposta. Ele usa interferência. É montado para que os caminhos das respostas erradas se cancelem e os das certas se reforcem. Ele não busca mais rápido; faz a física apagar as soluções ruins. Isso é possível porque a probabilidade é o quadrado de uma amplitude que pode ser negativa.",
 16: "Fechando o círculo com a paisagem do começo. Para escapar de um vale raso, um método clássico precisa subir a barreira; o simulated annealing usa temperatura para pular por cima. Um sistema quântico pode tunelar, atravessar a barreira por baixo. O ponto importante: hoje o annealing clássico já resolve isso muito bem. O quântico ataca a mesma estrutura de dificuldade e fica de reserva para quando amadurecer.",
 17: "E é isto que amarra tudo. Como meu problema é um QUBO, que é um Ising, eu não fico presa a um hardware. O valor de hoje é clássico e roda no hardware de bordo, com simulated annealing, que é o que uso neste trabalho. Sem reescrever nada, a mesma formulação já fica pronta para quantum annealing e para QAOA quando o hardware amadurecer. Vocês não apostam em quântico; ganham essa opção de graça.",
 18: "Um detalhe de como os dados entram. Dados contínuos viram bits pelo thermometer encoding: cada atributo é comparado a T limiares. Onde eu coloco esses limiares, de forma uniforme, gaussiana ou nos quantis dos próprios dados, muda a qualidade da representação. E muda isso sem mudar o tamanho do QUBO, o que é ótimo, porque melhoro o resultado sem aumentar o custo.",
 19: "Falo de progresso, não de números finais, porque a pesquisa está amadurecendo. Removo uma parte significativa das memórias mantendo a qualidade do reconhecimento praticamente intacta. E a escolha inteligente de quais memórias manter supera consistentemente a remoção aleatória, em 8 de 9 casos tabulares. São resultados iniciais, mas promissores o suficiente para justificar as próximas etapas. Os números e intervalos de confiança estão no material de apoio.",
 20: "Vale situar num programa maior. Existe um campo estabelecido de compressão de modelos, motivado justamente por embarcar inteligência em hardware limitado. A QUBO-WiSARD é, no fundo, um pruning estruturado: em vez de remover por uma regra gulosa, formulo a remoção como otimização global, juntando utilidade e redundância. É ortogonal a quantização e a destilação, então dá para combinar.",
 21: "Aqui é a ponte com o IPqM. No projeto Pandion, o USV BlueBoat mapeia o fundo do mar em simulação ROS 2 e Gazebo. A qualidade da carta batimétrica depende de saber com precisão onde o barco estava a cada eco de sonar, e isso sob CPU e RAM de bordo limitadas. Localização melhor dá carta melhor; modelos menores tornam isso viável a bordo. É exatamente a restrição que este trabalho ataca.",
 22: "Sobre publicações. Tenho um artigo completo em preparação para a Neurocomputing, da Elsevier, com a revisão incluindo baselines guloso e exato, estatística com 30 seeds e custo real em bytes. E tenho um trabalho aceito no CBCTQ 2026, o Congresso Brasileiro de Ciências e Tecnologias Quânticas, em setembro, em Niterói, com publicação nos anais e DOI.",
 23: "Os próximos passos, em ordem. Fechar a revisão com baselines fortes, submeter o artigo à Neurocomputing e apresentar no CBCTQ em setembro. Depois, testar as instâncias menores em hardware quântico real, explorar a combinação com quantização e pruning, e consolidar a tese.",
 24: "É isso. Obrigada pela atenção. Fico à disposição para perguntas e discussão. Meu contato está na tela.",
}
for i, sl in enumerate(prs.slides, start=1):
    sl.notes_slide.notes_text_frame.text = NOTES.get(i, "")

for _out in ("apresentacao.pptx", "QUBO-WiSARD.pptx"):
    prs.save(_out)
print("OK -> apresentacao.pptx (+ QUBO-WiSARD.pptx), notas em 24 slides")