"""Sparse, explicitly labelled views. The display selection never changes metrics."""

import base64
import io
import json
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from contourpy import contour_generator
from PIL import Image
from scipy import ndimage as ndi

PALETTE = ["#45ECD3", "#FFB74A", "#91AEFF", "#FF77AC"]
INK = "#102E44"
PAPER = "#F2F6F8"
NIGHT = "#0C1A29"
DEFAULT = ["heart", "lung_upper_lobe_left", "lung_upper_lobe_right"]
DISPLAY = {
    "lung_upper_lobe_left": "Left upper lobe",
    "lung_upper_lobe_right": "Right upper lobe",
    "lung_middle_lobe_right": "Right middle lobe",
    "lung_lower_lobe_left": "Left lower lobe",
    "lung_lower_lobe_right": "Right lower lobe",
    "kidney_left": "Left kidney",
    "kidney_right": "Right kidney",
    "autochthon_left": "Left autochthon",
    "autochthon_right": "Right autochthon",
}


def pretty(s):
    return DISPLAY.get(s, s.replace("_", " ").capitalize())


def savefig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        fig.savefig(tmp, format="png", dpi=158, facecolor=fig.get_facecolor())
        os.replace(tmp, path)
    finally:
        plt.close(fig)


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(value, encoding="utf-8")
    os.replace(tmp, path)


def point(mask):
    """Deepest interior point in the largest connected component, including thin masks."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return None
    ids, n = ndi.label(mask, np.ones((3, 3)))
    k = np.argmax(np.bincount(ids.ravel())[1:]) + 1
    distance = ndi.distance_transform_edt(np.pad(ids == k, 1))[1:-1, 1:-1]
    row, col = np.unravel_index(distance.argmax(), mask.shape)
    return int(col), int(row)


def positions(masks):
    if len(masks) > 4:
        raise ValueError("Use at most four structures per labelled panel")
    pts = [(k, point(m)) for k, m in enumerate(masks)]
    pts.sort(key=lambda item: item[1][0] if item[1] is not None else -1)
    out = []
    n = (len(pts) + 1) // 2
    for side, sub in enumerate([pts[:n], pts[n:]]):
        sub.sort(key=lambda item: item[1][1] if item[1] is not None else -1)
        yy = [0.50] if len(sub) == 1 else [0.29, 0.71]
        for (k, p), y in zip(sub, yy):
            out.append((k, p, side, y))
    return out


def trace(ax, mask, col, dashed=False, lw=1.4):
    if not mask.any():
        return
    h, w = mask.shape
    obj = ax.contour(
        np.arange(-1, w + 1),
        np.arange(-1, h + 1),
        np.pad(mask, 1),
        [0.5],
        colors=[col],
        linewidths=lw,
        linestyles="--" if dashed else "solid",
    )
    effects = [
        pe.Stroke(linewidth=lw + 1.6, foreground="#07111A", alpha=0.90),
        pe.Normal(),
    ]
    if hasattr(obj, "set_path_effects"):
        obj.set_path_effects(effects)
    else:
        for line in obj.collections:
            line.set_path_effects(effects)
    ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))


def focus_names(names, ok, requested, capacity=3):
    """Fill only the automatic selection. Never replace explicitly requested organs."""
    if not 1 <= capacity <= 4:
        raise ValueError("Set the panel size between one and four")
    if requested:
        bad = set(requested) - set(names[:-1])
        if bad:
            raise ValueError(f"Unknown anatomy {sorted(bad)}. Use manifest labels.")
        return list(dict.fromkeys(requested))
    return list(
        dict.fromkeys(
            n
            for n in DEFAULT + ["liver", "kidney_left", "spleen"] + names[:-1]
            if n in names[:-1] and ok[names.index(n)]
        )
    )[:capacity]


def labelled(
    fig,
    rect,
    back,
    masks,
    names,
    heading,
    aspect=1.0,
    palette=PALETTE,
    empty="No region",
):
    """Labels live on reserved rails outside the pixels. A ring identifies each target."""
    left, bottom, width, height = rect
    board = fig.add_axes(rect, facecolor=NIGHT)
    board.set(xticks=[], yticks=[])
    for s in board.spines.values():
        s.set_visible(False)
    board.text(
        0.028,
        0.954,
        heading,
        ha="left",
        va="top",
        color="white",
        size=12,
        weight="bold",
        transform=board.transAxes,
    )
    h, w = back.shape
    fw, fh = fig.get_size_inches()
    # Preserve physical aspect ratio on CT.
    iw = min(0.60, 0.79 * height * fh * w / (width * fw * h * aspect))
    ih = iw * width * fw * h * aspect / (w * height * fh)
    x0 = 0.5 - iw / 2
    y0 = 0.465 - ih / 2
    panel = fig.add_axes(
        [left + width * x0, bottom + height * y0, width * iw, height * ih]
    )
    panel.set_axis_off()
    panel.imshow(
        back, cmap="gray", vmin=0, vmax=1, interpolation="nearest", aspect="auto"
    )
    for k, m in enumerate(masks):
        trace(panel, m, palette[k], lw=1.35)
    for k, p, side, y in positions(masks):
        c = palette[k]
        x = 0.815 if side else 0.185
        t = 1 - y - 0.045
        if p is not None:
            u, v = p
            tx = (x - x0) / iw
            ty = (t - y0) / ih
            ann = panel.annotate(
                "",
                xy=(u, v),
                xycoords="data",
                xytext=(tx, ty),
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-", lw=1.35, color=c, shrinkB=4, shrinkA=0),
                annotation_clip=False,
            )
            ann.arrow_patch.set_path_effects(
                [pe.Stroke(linewidth=3, foreground="#071421"), pe.Normal()]
            )
            panel.plot(
                u,
                v,
                "o",
                ms=6.9,
                mec="#051B26",
                mew=2.9,
                mfc="none",
                clip_on=False,
                zorder=10,
            )
            panel.plot(
                u,
                v,
                "o",
                ms=6.9,
                mec=c,
                mew=1.6,
                mfc="#102234",
                clip_on=False,
                zorder=11,
            )
        tag = pretty(names[k])
        board.text(
            x + (0.012 if side else -0.012),
            t,
            textwrap.fill(tag, 13) + (("\n" + empty) if p is None else ""),
            transform=board.transAxes,
            ha="left" if side else "right",
            va="center",
            fontsize=9,
            color=c,
            weight="bold",
            linespacing=1.3,
        )
    return panel


def overview(
    path,
    back,
    gt,
    pred,
    names,
    title,
    note,
    threshold=0.5,
    source="Student",
    aspect=1.0,
    ct=False,
    preview=False,
):
    if len(names) > 4 or not names:
        raise ValueError("Choose between one and four structures")
    fig = plt.figure(figsize=(15.6, 8.6), facecolor=PAPER)
    fig.text(0.032, 0.944, title, color=INK, size=20, weight="bold")
    fig.text(0.032, 0.897, note, color="#415D70", size=11)
    labelled(fig, [0.03, 0.292, 0.465, 0.565], back, gt, names, "Reference", aspect)
    labelled(fig, [0.505, 0.292, 0.465, 0.565], back, pred, names, source, aspect)
    legend = [("Both", "#1BAFB2"), ("Missed", "#F0455E"), ("Extra", "#F49F1C")]
    fig.text(0.032, 0.211, "Agreement", size=13, color=INK, weight="bold")
    for q, (desc, col) in enumerate(legend):
        fig.text(0.033, 0.167 - 0.034 * q, "●", color=col, size=10)
        fig.text(0.047, 0.167 - 0.034 * q, desc, color=INK, size=10)
    for k, (g, p, name) in enumerate(zip(gt, pred, names)):
        cell = 0.82 / len(names)
        pos = 0.155 + k * cell
        ax = fig.add_axes([pos, 0.066, cell * 0.47, 0.192])
        ax.imshow(back, cmap="gray", vmin=0, vmax=1, aspect="equal")
        a = np.zeros((*back.shape, 4))
        a[g & p] = [0.07, 0.78, 0.79, 0.86]
        a[g & ~p] = [0.99, 0.19, 0.30, 0.93]
        a[p & ~g] = [1, 0.63, 0.08, 0.93]
        ax.imshow(a, interpolation="nearest")
        ax.set_axis_off()
        fig.text(
            pos + cell * 0.505,
            0.166,
            textwrap.fill(pretty(name), 15),
            color=INK,
            weight="bold",
            size=10,
            va="center",
        )
    message = (
        "Display reconstruction from the saved agreement panels. For illustration only. Quantitative measurements use original arrays."
        if preview
        else (
            "The CT teacher reads the volume. CT masks and 2D projection supports are evaluated separately."
            if ct
            else f"Independent support at {threshold:.2f}. Rings point inside the largest component. Every component remains visible."
        )
    )
    fig.text(0.032, 0.018, message, size=9, color="#475D70")
    savefig(fig, path)


def svg_shape(mask):
    if not mask.any():
        return None
    h, w = mask.shape
    gen = contour_generator(
        x=np.arange(w + 2) - 1, y=np.arange(h + 2) - 1, z=np.pad(mask.astype(float), 1)
    )
    parts = []
    for poly in gen.lines(0.5):
        x = (poly[:, 0] + 0.5) * 600 / w
        y = (poly[:, 1] + 0.5) * 600 / h
        parts.append("M" + " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y)) + "Z")
    u, v = point(mask)
    return dict(x=(u + 0.5) * 600 / w, y=(v + 0.5) * 600 / h, path="".join(parts))


def data_uri(image):
    if isinstance(image, (str, Path)):
        p = Path(image)
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    stream = io.BytesIO()
    Image.fromarray(np.uint8(255 * np.clip(image, 0, 1))).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def explorer(
    path,
    back,
    names,
    truth,
    pred,
    initial,
    title,
    caption,
    panels,
    groups=None,
    source="Student support",
):
    """Standalone, no server, no downloads and no hidden smoothing."""
    if back.shape[0] != back.shape[1]:
        raise ValueError("The DRR detector must be square")
    data = dict(
        source=source,
        title=title,
        caption=caption,
        back=data_uri(back),
        colors=PALETTE,
        initial=[names.index(s) for s in initial if s in names][:4],
        organs=[
            dict(
                key=n,
                name=pretty(n),
                group=(groups or {}).get(n, ""),
                ref=svg_shape(g),
                pred=svg_shape(p),
            )
            for n, g, p in zip(names, truth, pred)
        ],
        panels=[
            dict(name=name, image=data_uri(f))
            for name, f in panels
            if Path(f).is_file()
        ],
    )
    atomic_text(
        path,
        SHELL.replace(
            "___DATA___",
            json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"),
        ),
    )


SHELL = r"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PrototypeGraph • Inference review</title>
<style>
*{box-sizing:border-box}body{font:15px/1.5 system-ui,sans-serif;margin:0;color:#142e42;background:#f1f6f8}
main{max-width:1610px;margin:auto;padding:24px 3vw}header{display:flex;align-items:center;gap:14px;justify-content:space-between;flex-wrap:wrap}
h1{font-size:clamp(24px,2.1vw,36px);letter-spacing:-.04em;line-height:1.25;margin:3px 0}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:.14em;text-transform:uppercase;color:#11696c}
p{color:#476071;margin:8px 0 14px}nav,.bar{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
nav{border-bottom:1px solid #c9d6df;padding:4px 0 10px;margin-bottom:17px}
button,input,select{font:inherit;color:#183649;background:#fff;border:1px solid #c1d3dc;padding:7px 12px;border-radius:8px}
button{cursor:pointer;font-weight:600;font-size:14px}button:hover{border-color:#096b71}button.on{background:#0d5862;color:white;border-color:#0d5862}
#picker{flex:1;min-width:160px;max-width:300px}select{max-width:280px;height:42px;padding:0 10px}#chosen{display:flex;gap:6px;flex-wrap:wrap;min-height:42px;margin:10px 0 6px}
#chosen button{background:#102338;padding:5px 11px;font-size:13px;align-self:center}#note{font-size:13px;color:#37596a}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair>div{min-width:0;background:#0c1a29;color:white;border-radius:12px;overflow:hidden}
h2{font-weight:600;margin:14px 17px 0;font-size:17px}svg{width:100%;display:block}
#sheet{width:100%;height:auto;display:block;margin:0 auto;border-radius:8px}
#scroller{background:white;overflow:auto;max-height:79vh;border-radius:8px;border:1px solid #c3d6df;margin-top:12px}
#big:checked~#scroller img{width:auto;max-width:none}
#solo{display:flex;gap:5px;margin-left:auto}
body.printing main{padding:0}#imagePanel[hidden],#guide[hidden]{display:none}
@media(max-width:950px){.pair{grid-template-columns:1fr}main{padding:14px}#solo{margin:6px 0}}
@media print{nav,.bar,#big,label,button{display:none}#scroller{overflow:visible;max-height:none}.pair>div{print-color-adjust:exact}}
</style>
<main>
<header><div><div class="eyebrow">PrototypeGraph &nbsp; / &nbsp; Inference explorer</div><h1 id="title"></h1></div><button onclick="window.print()">Print view</button></header>
<p id="caption"></p><nav id="tabs"></nav>
<section id="guide"><div class="bar">
<input id="picker" type="search" aria-label="Filter names" placeholder="Search anatomy">
<select id="list" aria-label="Structure"></select><button id="add">Add</button><button id="focus">Isolate</button>
<div id="solo"><button id="prev">Previous</button><button id="next">Next</button><button id="reset">Reset</button></div>
</div>
<div id="chosen"></div>
<div class="pair"><div><h2>Reference</h2><svg viewBox="0 0 1040 640" id="ref" aria-label="Reference outlines"></svg></div><div><h2 id="predtitle">Student support</h2><svg viewBox="0 0 1040 640" id="pred" aria-label="Student outlines"></svg></div></div>
<p id="note" role="status"></p></section>
<section id="imagePanel" hidden><input id="big" type="checkbox"> <label for="big">Original resolution</label>
<div id="scroller"><img id="sheet" alt="Saved inference panel"></div></section></main>
<script>
const D=___DATA___;
const $=id=>document.getElementById(id);
const NS="http://www.w3.org/2000/svg";
const initial=D.initial.length?D.initial:[0];
let active=[...initial];
$('predtitle').textContent=D.source;$('title').textContent=D.title;$('caption').textContent=D.caption;
function node(parent,tag,attrs,text){
 const el=document.createElementNS(NS,tag);
 for(const k in attrs)el.setAttribute(k,attrs[k]);
 if(text!=null)el.textContent=text;
 parent.append(el);return el;
}
function button(parent,name,cb){let el=document.createElement("button");el.textContent=name;el.onclick=cb;parent.append(el);return el}
function plot(id){
 const svg=$(id);svg.replaceChildren();
 node(svg,"image",{x:220,y:14,width:600,height:600,href:D.back});
 const rows=active.map((i,k)=>({name:D.organs[i].name,shape:D.organs[i][id],color:D.colors[k]}));
 rows.sort((a,b)=>(a.shape?.x??-1)-(b.shape?.x??-1));
 rows.forEach(r=>{
  if(!r.shape)return;
  const g=node(svg,"g",{transform:"translate(220,14)"});
  node(g,"title",{},r.name);
  node(g,"path",{d:r.shape.path,fill:"none",stroke:"#051422","stroke-width":5});
  node(g,"path",{d:r.shape.path,fill:r.color,"fill-opacity":.055,"fill-rule":"evenodd",stroke:r.color,"stroke-width":2.7});
 });
 let n=Math.ceil(rows.length/2);
 [rows.slice(0,n),rows.slice(n)].forEach((half,side)=>{
  half.sort((a,b)=>(a.shape?.y??-1)-(b.shape?.y??-1));
  half.forEach((r,k)=>{
   let x=side?837:203,y=half.length===1?314:[178,450][k];
   if(r.shape){
    const u=r.shape.x+220,v=r.shape.y+14;
    for(const [w,c] of [[6,"#001420"],[2.6,r.color]])node(svg,"line",{x1:x,y1:y,x2:u,y2:v,stroke:c,"stroke-width":w});
    node(svg,"circle",{cx:u,cy:v,r:8,fill:"#0c1a29",stroke:r.color,"stroke-width":3.5});
   }
   let lines=[];
   for(let word of r.name.split(" ")){
    if(!lines.length||lines.at(-1).length+word.length>14)lines.push(word);
    else lines[lines.length-1]+=" "+word;
   }
   if(!r.shape)lines.push("No region");
   lines.forEach((word,j)=>node(svg,"text",{x:x+(side?9:-9),y:y+7+(j-(lines.length-1)/2)*27,fill:r.color,"text-anchor":side?"start":"end","font-size":word.length>15?17:22,"font-weight":650},word));
  })
 })
}
function paint(){
 $('chosen').replaceChildren();
 active.forEach((i,k)=>{
  const b=button($('chosen'),D.organs[i].name+"   ×",()=>{if(active.length>1){active.splice(k,1);paint()}else $('note').textContent="Select another structure before removing the last one."});
  b.style.color=D.colors[k];b.title="Remove this outline";
 });
 plot("ref");plot("pred");
 $('note').textContent="Choose up to four structures. Select Isolate to examine a small region. Each ring marks a point inside a region.";
}
function populate(){
 const q=$("picker").value.trim().toLowerCase().replaceAll("_"," ");
 $("list").replaceChildren();
 D.organs.forEach((r,i)=>{if((r.name+" "+r.group+" "+r.key.replaceAll("_"," ")).toLowerCase().includes(q))$("list").add(new Option(r.name,i))});
 for(const key of ["add","focus","prev","next"])$(key).disabled=!$("list").length;
}
$("picker").oninput=populate;
$("add").onclick=()=>{
 let i=+$("list").value;if(active.includes(i))return;
 if(active.length>=4){$("note").textContent="Four structures selected. Remove one tag or isolate a single structure.";return}
 active.push(i);paint();
};
$("focus").onclick=()=>{active=[+$("list").value];paint()};
function move(n){const l=$("list");l.selectedIndex=(l.selectedIndex+l.length+n)%l.length;$("focus").click()}
$("next").onclick=()=>move(1);$("prev").onclick=()=>move(-1);
$("reset").onclick=()=>{$("picker").value="";populate();active=[...initial];$("list").value=active[0];paint()};
function show(i){
 [...$("tabs").children].forEach((b,j)=>b.classList.toggle("on",j===i));
 $("guide").hidden=i!==0;$("imagePanel").hidden=i===0;
 if(i){const entry=D.panels[i-1];$("sheet").alt=entry.name;$("sheet").src=entry.image;$("scroller").scrollTo(0,0)}
}
["Outlines",...D.panels.map(d=>d.name)].forEach((s,j)=>button($("tabs"),s,()=>show(j)));
$("reset").click();show(0);
</script></html>"""


def ct_triptych(folder, ct, chosen, window, sid):
    """One labelled axial, coronal and sagittal cut, all chosen on the reference only."""
    ids = [
        ct.names.index(n)
        for n in chosen
        if n in ct.names and ct.names.index(n) in ct.box
    ][:4]
    if not ids:
        return
    center, width = window
    has = hasattr(ct, "prediction")
    fig = plt.figure(figsize=(16, 14.8 if has else 10.6), facecolor=PAPER)
    fig.text(
        0.035,
        0.958,
        f"{sid}    /    {ct.mode}    •    {pretty(ct.names[ids[0]])}",
        size=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.925,
        "Slices maximize the area of the first requested structure. Additional outlines are shown only where the reference intersects that slice.",
        size=10,
        color=INK,
    )
    for d, plane in enumerate(["Axial", "Coronal", "Sagittal"]):
        i = ct.peak[ids[0]][d]
        im, masks = ct.plane(d, i)
        vis = [j for j in ids if j in masks]
        ref = [masks[j][::-1] for j in vis]
        img = np.clip((im[::-1] - center) / width + 0.5, 0, 1)
        aspect = np.delete(ct.spacing, d)

        def tile(rect, arr, keys, title):
            labelled(
                fig,
                rect,
                img,
                arr,
                [ct.names[j] for j in keys],
                title,
                aspect[0] / aspect[1],
                palette=[PALETTE[ids.index(j)] for j in keys],
            )

        bottom = 0.05 + (2 - d) * 0.287
        if has:
            tile(
                [0.033, bottom, 0.46, 0.275],
                ref,
                vis,
                f"{plane}   {i}     /     Reference",
            )
            valid = [j for j in vis if j in ct.dice3d]
            arr = [ct.prediction.take(i, axis=d)[::-1] == j for j in valid]
            tile(
                [0.505, bottom, 0.46, 0.275],
                arr,
                valid,
                f"{plane}   {i}     /     Teacher   •   scorable labels",
            )
        else:
            # Use a single column of detailed slices without claiming prediction support.
            tile(
                [0.17, bottom, 0.66, 0.275],
                ref,
                vis,
                f"{plane}   {i}     /     Reference",
            )
    fig.text(
        0.035,
        0.02,
        "CT reference coordinates    •    Image right = patient right on axial and coronal cuts. Slice indices start at zero.",
        size=10,
        color=INK,
    )
    savefig(fig, folder / "ct_focus.png")


PANEL_FILES = [
    ("Source layers", "01_summary.png"),
    ("Prototypes", "02_prototypes.png"),
    ("VQGAN codes", "03_vqgan.png"),
    ("Diffusion", "04_diffusion.png"),
    ("Latent diffusion", "05_latent.png"),
    ("Frequency & uncertainty", "06_frequency_reliability.png"),
]


def make_guide(
    root,
    ct,
    view,
    model,
    window,
    sid,
    angle,
    requested,
    per_page,
    original=None,
    export_groups=False,
):
    from tqdm.auto import tqdm

    from .contour_metrics import mean
    from .multi_config import FAMILIES, csvout

    out = root / "guide"
    out.mkdir(exist_ok=True)
    available = (
        [j in ct.box for j in range(len(ct.names))] if view is None else view["valid"]
    )
    choice = focus_names(ct.names, available, requested, per_page)
    selected = [n for n in choice if available[ct.names.index(n)]]
    if not selected:
        selected = focus_names(ct.names, available, [], per_page)
        print("Requested anatomy unavailable. Displaying", selected)
    if not selected:
        return
    selected = selected[:per_page]
    ct_triptych(out, ct, selected, window, sid)
    if view is None:
        return
    keys = [n for n, v in zip(ct.names, view["valid"]) if v and n != "residual"]
    indices = [ct.names.index(n) for n in keys]
    x = np.log1p(np.maximum(view["x"], 0))
    x /= max(x.max(), 1e-8)
    source = {
        "refined": "Refined support",
        "student": "Student support",
        "cached": "Saved student support",
    }[model]
    title = f"{sid}    /    {angle:g}°    •    Projected structures"

    def sheet(dst, labels, heading):
        ii = [ct.names.index(n) for n in labels]
        overview(
            dst,
            x,
            view["gt"][ii],
            view["pred"][ii],
            labels,
            title,
            heading,
            source=source,
        )

    sheet(
        out / "focus.png",
        selected,
        f"{len(selected)} of {len(indices)} scorable structures    /    {model}    /    Every region is retained for scoring.",
    )
    family = {n: f for f, labels in FAMILIES.items() for n in labels}
    panels = []
    if original is not None:
        panels = [(name, original / f) for name, f in PANEL_FILES]
    panels.extend(
        [("CT slices", out / "ct_focus.png"), ("Shared rays", root / "03_pairs.png")]
    )
    explorer(
        out / "explorer.html",
        x,
        keys,
        view["gt"][indices],
        view["pred"][indices],
        selected,
        title,
        f"{len(keys)} scorable named structures. {source} at 0.50. Residual excluded. Select or isolate organs. The saved branch tabs show their original preview labels.",
        panels,
        family,
        source,
    )
    rows = []
    for group in sorted({family.get(n, "other") for n in keys}):
        items = [n for n in keys if family.get(n, "other") == group]
        for off in range(0, len(items), per_page):
            groupnames = items[off : off + per_page]
            dest = f"{group}_{1 + off // per_page:02d}.png"
            rows.append(dict(group=group, file=dest, labels=", ".join(groupnames)))
    csvout(out / "groups.csv", rows)
    if export_groups:
        for r in tqdm(rows, desc="Labelled groups", unit="page"):
            dest = out / "groups" / r["file"]
            if not dest.exists():
                sheet(
                    dest,
                    r["labels"].split(", "),
                    r["group"].title() + "   /   Independent organ support",
                )
    # Per-view diagnostic bins are descriptive only. No threshold is fitted on this view.
    metrics = []
    for r in view["rows"]:
        j = ct.names.index(r["label"])
        area = r["ref_pixels"]
        metrics.append(
            dict(
                **r,
                ct_status=ct.status[j],
                size_bin=(
                    "empty"
                    if area == 0
                    else "<100 px"
                    if area < 100
                    else "100–499 px"
                    if area < 500
                    else "500+ px"
                ),
                predicted_to_reference=r["pred_pixels"] / area if area else None,
            )
        )
    csvout(out / "audit_by_label.csv", metrics)
    bins = []
    for key in ["size_bin", "ct_status"]:
        for v in sorted({q[key] for q in metrics}):
            subset = [q for q in metrics if q[key] == v]
            stats = {
                k: mean([q[k] for q in subset])
                for k in (
                    "dice",
                    "precision",
                    "recall",
                    "boundary_f1_2px",
                    "hd95_px",
                    "predicted_to_reference",
                )
            }
            bins.append(dict(grouping=key, subset=v, n=len(subset), **stats))
    csvout(out / "audit_by_size.csv", bins)
