"""Write a self-contained linked explorer of a known branch display.

The two SVG panels share the exact BranchDisplay records.  Selection changes
only emphasis, never the represented tree or scale.  Drawing uses floats;
the inspection panel keeps rational numbers.  This is a scientific artifact,
not a Reeb extractor, stable row embedding, or general COT classification.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..branch_display import BranchDisplay


def write_explorer(display: BranchDisplay, output_path: str | Path) -> Path:
    """Write Japanese, network-free HTML with linked PD and branch barcode."""
    display.to_dict()  # Validate endpoint/parent data before making a view.
    order = display.depth_first_order()
    lookup = {branch.id: branch for branch in display.branches}

    def numeric(value):
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("explorer coordinates must fit finite floats") from error
        if not math.isfinite(number):
            raise ValueError("explorer coordinates must fit finite floats")
        return number

    records = []
    for branch in display.branches:
        if abs(branch.id) > 2**53 - 1:
            raise ValueError("branch IDs must fit exact JavaScript integers")
        parent = lookup.get(branch.parent_survivor)
        records.append({
            "id": branch.id,
            "birth": numeric(branch.birth),
            "death": None if branch.death is None else numeric(branch.death),
            "end": numeric(branch.display_end),
            "parent": branch.parent_survivor,
            "parentBirth": None if parent is None else numeric(parent.birth),
            "exact": {
                "birth": str(branch.birth),
                "death": None if branch.death is None else str(branch.death),
                "parentBirth": None if parent is None else str(parent.birth),
                "lifetime": None if branch.lifetime is None else str(branch.lifetime),
            },
        })
    data = {"branches": records, "order": order,
            "cap": numeric(display.boundary_height),
            "exactCap": str(display.boundary_height), "orientation": display.orientation}
    span = data["cap"] - min(branch["birth"] for branch in records)
    if not math.isfinite(span) or span <= 0:
        raise ValueError("display height span must fit a positive finite float")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # No user text is executed; escape script-closing and HTML-significant text.
    payload = (payload.replace("&", "\\u0026").replace("<", "\\u003c")
               .replace(">", "\\u003e").replace("\u2028", "\\u2028")
               .replace("\u2029", "\\u2029"))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_HTML.replace("__BRANCH_DATA__", payload), encoding="utf-8")
    return output_path


_HTML = r'''<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>複雑な流れ — 接続PD・barcode</title>
<style>
:root{color-scheme:light;--ink:#203247;--muted:#60738a;--line:#dfe7ef;--accent:#c65d16;--ancestor:#2261a6}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font-family:system-ui,"Hiragino Kaku Gothic ProN","Yu Gothic",sans-serif;line-height:1.65}
main{max-width:1600px;margin:auto;padding:24px}h1{font-size:clamp(22px,2.6vw,34px);line-height:1.35;margin:0 0 12px}h2{font-size:20px;margin:0 0 6px}p{margin:6px 0 14px}.muted{color:var(--muted)}
.lead{max-width:1150px}.toolbar{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:14px 18px;background:white;border:1px solid var(--line);border-radius:12px;margin:20px 0}
select,button{font:inherit;padding:8px 12px;border:1px solid #9eafc2;border-radius:7px;background:white;color:var(--ink)}select{max-width:100%}button{cursor:pointer}button:hover{background:#edf3f9}:focus-visible{outline:3px solid #2261a6;outline-offset:3px}
.panels{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;align-items:start}.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;min-width:0}.panel p{font-size:14px;min-height:48px}.plot{width:100%;display:block}.barcode-scroll{max-height:1000px;overflow-y:auto;overscroll-behavior:contain}.axis{stroke:#92a4b7;stroke-width:1}.grid{stroke:#e9eef3;stroke-width:1}.tick{fill:#61758b;font-size:12px}.axis-label{fill:#203247;font-size:16px}.branch{transition:opacity .12s}.has-selection .branch{opacity:.20}.has-selection .branch.related{opacity:.9}.has-selection .branch.selected{opacity:1}.point{stroke:white;stroke-width:1.1}.branch.selected .point{stroke:var(--accent);stroke-width:3}.branch.related:not(.selected) .point{stroke:var(--ancestor);stroke-width:2}.branch.selected .bar{stroke:var(--accent);stroke-width:3.6}.branch.related:not(.selected) .bar{stroke:var(--ancestor);stroke-width:2.6}.hit{stroke:transparent;stroke-width:9;cursor:pointer}.connector{stroke:#7c8fa4;stroke-width:.6;opacity:.22}.connector.related{stroke:var(--ancestor);stroke-width:1.7;opacity:.85}.connector.selected{stroke:var(--accent);stroke-width:2;opacity:1}.selected-ring{fill:none;stroke:var(--accent);stroke-width:2}.detail{margin-top:20px;background:white;border:1px solid var(--line);border-radius:12px;padding:20px}.detail dl{display:grid;grid-template-columns:140px minmax(0,1fr);margin:12px 0;gap:7px 18px}.detail dt{font-weight:600}.detail dd{margin:0;overflow-wrap:anywhere}.chain{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}.chain button{font-size:13px;padding:4px 8px}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px}.swatch{display:inline-block;width:18px;height:4px;margin:0 6px 3px 0;background:var(--accent)}.swatch.blue{background:var(--ancestor)}.colorbar{display:inline-block;width:120px;height:10px;background:linear-gradient(90deg,hsl(225 62% 48%),hsl(15 62% 48%));vertical-align:middle;margin:0 8px}.note{max-width:1200px;font-size:14px;margin-top:20px}a{color:#1c60a2}.summary{font-variant-numeric:tabular-nums}.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);border:0}
@media(max-width:850px){main{padding:14px}.panels{grid-template-columns:1fr}.panel{padding:12px}.detail dl{grid-template-columns:110px minmax(0,1fr)}}
</style>
</head>
<body><main>
<h1>複雑な流れを、寿命と接続から読む</h1>
<p class="lead">点またはバーを選ぶと、同じ枝と、その枝が順に合流する祖先を両図で強調します。すべての枝を表示したまま、接続を追うための試作です。</p>
<p id="summary" class="summary muted"></p>
<div class="toolbar">
 <label for="branch-select">調べる枝</label><select id="branch-select"></select>
 <button type="button" id="clear">強調を解除</button>
 <span class="legend"><span><i class="swatch"></i>選択した枝</span><span><i class="swatch blue"></i>合流先の祖先</span></span>
</div>
<div class="panels">
 <section class="panel"><h2>A　接続を参照できるPD</h2>
  <p>各有限点は普通のH₀ persistenceの (birth, death)。色は<strong>直接の合流先のbirth</strong>です。選択時の矢印は合流先を示します。</p>
  <svg id="pd" class="plot" viewBox="0 0 700 730" role="img" aria-label="有限枝のPD。点を選択すると合流先を強調します"></svg>
  <div class="legend"><span>親のbirth：小<span class="colorbar"></span>大</span><span id="parent-range"></span></div>
 </section>
 <section class="panel"><h2>B　接続付きbarcode</h2>
  <p>横軸はH、1行が1本の枝。右端から親バーへの縦線が合流です。行順は親子構造に沿った配置で、距離や物理位置を表しません。</p>
  <div class="barcode-scroll"><svg id="barcode" class="plot" role="img" aria-label="親への接続線を持つbarcode。バーを選択できます"></svg></div>
 </section>
</div>
<section class="detail" aria-labelledby="detail-title">
 <h2 id="detail-title">選択した枝</h2><p id="selection-message" aria-live="polite"></p>
 <dl id="detail-values"></dl><div id="chain" class="chain"></div>
</section>
<div class="note">
<p><strong>図の意味：</strong>deathは「この枝が独立した成分でなくなり、古い成分へ合流する高さ」です。渦が物理時間の途中で消える時刻ではありません。最も古い1本はdeath=∞で、barcodeでは領域境界のHまで描き、右向き矢印を付けています。</p>
<p><strong>保存情報と表示の違い：</strong>正確な (birth, death, 親のbirth) とessential枝・境界・向きは、今回の既知merge treeを通常の辺分割を除いて再構成するための情報です。画面の色だけに親情報を任せず、選択欄で正確な有理数を確認できます。COT文字は表示していません。</p>
<p><strong>研究上の範囲：</strong>PDのみでは接続を復元できません。この行順や親ラベルが入力摂動に安定とは主張しておらず、一般COT全型の完成したPCOT表示でもありません。選択による強調は数学的な縮約・閾値選択ではありません。</p>
<p><a href="complex_flow.png">対応する流れ場の図を開く</a> · このHTMLは外部ライブラリ・通信を使いません。</p>
</div>
</main>
<script id="branch-data" type="application/json">__BRANCH_DATA__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("branch-data").textContent);
const branches=data.branches, lookup=new Map(branches.map(b=>[b.id,b]));
const finite=branches.filter(b=>b.death!==null), root=branches.find(b=>b.death===null);
const lo=Math.min(...branches.map(b=>b.birth)), hi=data.cap, span=hi-lo;
const parentValues=finite.map(b=>b.parentBirth), parentLo=parentValues.length?Math.min(...parentValues):lo;
const parentHi=parentValues.length?Math.max(...parentValues):lo;
const ns="http://www.w3.org/2000/svg", pd=document.getElementById("pd"), barcode=document.getElementById("barcode");
const select=document.getElementById("branch-select");
const pdGroups=new Map(), barGroups=new Map(), barConnectors=new Map();
const rows=new Map(data.order.map((id,i)=>[id,i]));
const barHeight=Math.max(750,branches.length*7+125), rowGap=(barHeight-145)/Math.max(1,branches.length-1);
barcode.setAttribute("viewBox",`0 0 700 ${barHeight}`);
const px=x=>75+(x-lo)/span*560, py=y=>635-(y-lo)/span*540;
const bx=x=>80+(x-lo)/span*535, by=id=>105+rows.get(id)*rowGap;
function node(tag,attrs={},text=null){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));if(text!==null)e.textContent=text;return e;}
function add(parent,tag,attrs={},text=null){const e=node(tag,attrs,text);parent.appendChild(e);return e;}
function fmt(x){return Number(x.toPrecision(4)).toString();}
function color(b){if(b.parent===null)return "#475d72";const t=parentHi>parentLo?(b.parentBirth-parentLo)/(parentHi-parentLo):.5;return `hsl(${225-210*t} 62% 48%)`;}
function pathChain(id){const result=[],seen=new Set();while(id!==null){if(seen.has(id))throw Error("cyclic parent data");seen.add(id);result.push(id);id=lookup.get(id).parent;}return result;}
function titleOf(b){return `枝 ${b.id}：birth=${b.exact.birth}, death=${b.exact.death===null?"∞":b.exact.death}, 親のbirth=${b.exact.parentBirth===null?"なし":b.exact.parentBirth}`;}
function bind(group,id){group.setAttribute("tabindex","0");group.setAttribute("role","button");group.setAttribute("aria-label",titleOf(lookup.get(id)));group.addEventListener("click",()=>choose(id));group.addEventListener("keydown",event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();choose(id);}});}
const defs=add(pd,"defs");const arrow=add(defs,"marker",{id:"pd-arrow",viewBox:"0 0 10 10",refX:9,refY:5,markerWidth:6,markerHeight:6,orient:"auto-start-reverse"});add(arrow,"path",{d:"M 0 0 L 10 5 L 0 10 z",fill:"#2261a6"});
const bdefs=add(barcode,"defs");const barArrow=add(bdefs,"marker",{id:"bar-arrow",viewBox:"0 0 10 10",refX:9,refY:5,markerWidth:6,markerHeight:6,orient:"auto"});add(barArrow,"path",{d:"M 0 0 L 10 5 L 0 10 z",fill:"#475d72"});
for(let i=0;i<=5;i++){const h=lo+span*i/5;add(pd,"line",{x1:px(h),y1:py(lo),x2:px(h),y2:py(hi),class:"grid"});add(pd,"line",{x1:px(lo),y1:py(h),x2:px(hi),y2:py(h),class:"grid"});add(pd,"text",{x:px(h),y:659,"text-anchor":"middle",class:"tick"},fmt(h));add(pd,"text",{x:64,y:py(h)+4,"text-anchor":"end",class:"tick"},fmt(h));add(barcode,"line",{x1:bx(h),y1:90,x2:bx(h),y2:barHeight-35,class:"grid"});add(barcode,"text",{x:bx(h),y:72,"text-anchor":"middle",class:"tick"},fmt(h));}
add(pd,"line",{x1:px(lo),y1:py(lo),x2:px(hi),y2:py(hi),stroke:"#9eafbf","stroke-dasharray":"5 5"});add(pd,"text",{x:355,y:702,"text-anchor":"middle",class:"axis-label"},"birth  b");add(pd,"text",{x:22,y:365,"text-anchor":"middle",transform:"rotate(-90 22 365)",class:"axis-label"},"death  d");
add(pd,"text",{x:75,y:28,class:"tick"},"essential枝は∞の別段へ表示（有限点に含めない）");add(barcode,"text",{x:347,y:35,"text-anchor":"middle",class:"axis-label"},"H  /  birth → 合流高さ");add(barcode,"text",{x:30,y:75,class:"tick"},"枝");
const pdLinks=add(pd,"g",{"aria-hidden":"true"});
for(const b of branches){const g=add(pd,"g",{class:"branch","data-id":b.id});const y=b.death===null?55:py(b.death);add(g,"circle",{cx:px(b.birth),cy:y,r:b.death===null?5:4.7,fill:color(b),class:"point"});add(g,"title",{},titleOf(b));if(b.death===null)add(g,"text",{x:px(b.birth)+12,y:y+5,class:"tick"},"∞");bind(g,b.id);pdGroups.set(b.id,g);}
const barLines=add(barcode,"g",{"aria-hidden":"true"});
for(const b of branches){if(b.parent!==null){const e=add(barLines,"line",{x1:bx(b.death),y1:by(b.id),x2:bx(b.death),y2:by(b.parent),class:"connector"});barConnectors.set(b.id,e);}}
for(const id of data.order){const b=lookup.get(id),y=by(id),g=add(barcode,"g",{class:"branch","data-id":id});add(g,"text",{x:57,y:y+3,"text-anchor":"end",class:"tick","font-size":10},String(id));add(g,"line",{x1:bx(b.birth),y1:y,x2:bx(b.end),y2:y,stroke:color(b),"stroke-width":2,class:"bar"});add(g,"circle",{cx:bx(b.birth),cy:y,r:2,fill:color(b)});add(g,"line",{x1:bx(b.birth),y1:y,x2:bx(b.end),y2:y,class:"hit"});if(b.death===null){add(g,"line",{x1:bx(b.end)-2,y1:y,x2:bx(b.end)+24,y2:y,stroke:"#475d72","stroke-width":2,"marker-end":"url(#bar-arrow)"});add(g,"text",{x:bx(b.end)+31,y:y+4,class:"tick"},"∞");}else add(g,"circle",{cx:bx(b.death),cy:y,r:1.8,fill:color(b)});add(g,"title",{},titleOf(b));bind(g,id);barGroups.set(id,g);}
const empty=document.createElement("option");empty.value="";empty.textContent="すべてを同じ強さで表示";select.appendChild(empty);
for(const b of branches){const option=document.createElement("option");option.value=String(b.id);option.textContent=`枝 ${b.id} · b=${fmt(b.birth)} · d=${b.death===null?"∞":fmt(b.death)}`;select.appendChild(option);}
document.getElementById("summary").textContent=`${branches.length} 本の枝 · 有限PD ${finite.length} 点 · essential 1 本 · 境界 H=${data.exactCap} · COT文字は表示しない`;
document.getElementById("parent-range").textContent=`${fmt(parentLo)} → ${fmt(parentHi)}`;
function choose(id){const chain=id===null?[]:pathChain(id),members=new Set(chain);select.value=id===null?"":String(id);for(const panel of [pd,barcode])panel.classList.toggle("has-selection",id!==null);for(const b of branches){for(const group of [pdGroups.get(b.id),barGroups.get(b.id)]){group.classList.toggle("selected",b.id===id);group.classList.toggle("related",members.has(b.id));group.setAttribute("aria-pressed",String(b.id===id));}const edge=barConnectors.get(b.id);if(edge){edge.classList.toggle("selected",b.id===id);edge.classList.toggle("related",members.has(b.id));}}
pdLinks.replaceChildren();for(const childId of chain){const b=lookup.get(childId);if(b.parent===null)continue;const p=lookup.get(b.parent);add(pdLinks,"line",{x1:px(b.birth),y1:py(b.death),x2:px(p.birth),y2:p.death===null?55:py(p.death),stroke:childId===id?"#c65d16":"#2261a6","stroke-width":1.7,"stroke-opacity":.85,"marker-end":"url(#pd-arrow)"});}
const details=document.getElementById("detail-values"),chainDiv=document.getElementById("chain");details.replaceChildren();chainDiv.replaceChildren();const message=document.getElementById("selection-message");if(id===null){message.textContent="点・バー・選択欄から枝を選んでください。全データを表示しています。";return;}
const b=lookup.get(id);message.textContent=`枝 ${id} を選択中。青い枝 ${chain.length-1} 本は、直接の親からessential枝までの合流先です。`;
const entries=[["birth b",b.exact.birth],["death d",b.exact.death===null?"∞（境界で表示を打ち切る）":b.exact.death],["寿命 d−b",b.exact.lifetime===null?"∞":b.exact.lifetime],["親のbirth",b.exact.parentBirth===null?"なし：essential枝":b.exact.parentBirth],["有限枝の数値",b.death===null?`essential birth = ${b.exact.birth}`:`(${b.exact.birth}, ${b.exact.death}, ${b.exact.parentBirth})`]];
for(const [label,value] of entries){const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=label;dd.textContent=value;details.append(dt,dd);}chain.forEach((ancestor,index)=>{if(index){const span=document.createElement("span");span.textContent="→";chainDiv.appendChild(span);}const button=document.createElement("button");button.type="button";button.textContent=`枝 ${ancestor}${lookup.get(ancestor).death===null?" (essential)":""}`;button.addEventListener("click",()=>choose(ancestor));chainDiv.appendChild(button);});}
select.addEventListener("change",()=>choose(select.value===""?null:Number(select.value)));document.getElementById("clear").addEventListener("click",()=>choose(null));
let initial=branches[0].id;for(const b of branches){if(pathChain(b.id).length>pathChain(initial).length)initial=b.id;}choose(initial);
</script>
</body></html>
'''
