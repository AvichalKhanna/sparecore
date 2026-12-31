"""A live preview of an artifact while the model writes it: a page on 127.0.0.1 (opened once in the browser) that
asks for the artifact's state 4 times a second and draws it, slides as 16:9 cards, a document as a page. The state
is the call's JSON so far, closed off so it parses. SPARECORE_LIVE_PREVIEW=0 turns it off."""
import json, mimetypes, os, subprocess, threading, time, webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def close_json(s):
    """JSON cut anywhere, made whole: an open string closed, a dangling comma or colon dealt with, the open
    containers closed. None when it still does not parse (the last good state is kept then)."""
    stack, in_str, esc = [], False, False
    for c in s:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]" and stack:
            stack.pop()
    out = s
    if in_str:
        if esc:
            out = out[:-1]
        out += '"'
    out = out.rstrip()
    if out.endswith(","):
        out = out[:-1]
    elif out.endswith(":"):
        out += "null"
    for tail in ("".join(reversed(stack)),):
        try:
            return json.loads(out + tail)
        except ValueError:
            pass
    return None


def _path_done(args):
    """True once the "path" value's closing quote has come."""
    import re
    return re.search(r'"path"\s*:\s*"(?:[^"\\]|\\.)*"', args) is not None


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>SpareCore · artifact</title>
<style>
:root{--bg:#0b0d0c;--panel:#111513;--card:#151a17;--line:#222a26;--ink:#e7ece9;--mute:#87938c;--g:#22a06b;--g2:#2fd189;--acorn:#b57942}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Segoe UI",system-ui,sans-serif}
::selection{background:#22a06b55}
header{position:fixed;top:0;left:0;right:0;z-index:5;display:flex;align-items:center;gap:14px;padding:10px 20px;background:#0b0d0ce6;
 backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:8px;color:var(--mute);font-size:13px;letter-spacing:.02em}
.brand i{width:10px;height:10px;border-radius:2px;background:var(--g);box-shadow:0 0 12px #22a06b88}
.name{font-weight:600;font-size:15px;max-width:40vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;border:1px solid var(--line);color:var(--acorn);text-transform:uppercase;letter-spacing:.06em}
.status{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--mute)}
.status b{width:8px;height:8px;border-radius:50%;background:var(--g2);animation:pulse 1.1s ease-in-out infinite}
.done .status b{animation:none;background:var(--g)}
@keyframes pulse{50%{opacity:.2;transform:scale(.8)}}
.sp{flex:1}
.tabs{display:flex;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:2px}
.tabs button,.btn{all:unset;cursor:pointer;font-size:12.5px;padding:5px 12px;border-radius:6px;color:var(--mute)}
.tabs button.on{background:var(--card);color:var(--ink)}
.btn{border:1px solid var(--line)}.btn:hover,.tabs button:hover{color:var(--ink)}
main{max-width:1040px;margin:0 auto;padding:92px 24px 120px}
h1.t{font-size:28px;margin:4px 0 26px;font-weight:650;letter-spacing:-.01em}
.slide{position:relative;aspect-ratio:16/9;background:linear-gradient(160deg,#18201c,#121614 60%);border:1px solid var(--line);
 border-radius:14px;padding:5% 6%;margin:0 0 26px;overflow:hidden;animation:in .4s cubic-bezier(.2,.7,.2,1)}
.slide::after{content:"";position:absolute;inset:auto -20% -60% auto;width:60%;height:120%;background:radial-gradient(#22a06b14,transparent 70%)}
.slide .n{position:absolute;right:18px;top:14px;font-size:11px;color:var(--mute);border:1px solid var(--line);border-radius:99px;padding:1px 9px}
.slide h2{margin:0 0 4.5%;font-size:clamp(18px,3vw,32px);font-weight:650;padding-left:16px;border-left:4px solid var(--g)}
.slide ul{margin:0;padding-left:1.2em}.slide li{font-size:clamp(13px,1.8vw,19px);margin:.5em 0;color:#d6ddd9;animation:in .3s ease-out}
.slide li::marker{color:var(--g)}
.slide .notes{position:absolute;left:6%;right:6%;bottom:14px;color:var(--mute);font-size:12px;font-style:italic;border-top:1px solid var(--line);padding-top:8px}
.page{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:52px 64px;animation:in .4s ease-out}
.page h1{font-size:30px;border-bottom:2px solid var(--g);padding-bottom:8px}.page h1,.page h2,.page h3{margin:1.3em 0 .5em;font-weight:650}
.page h2{color:#cfe9dc}.page p{margin:.55em 0;color:#d6ddd9}.page li::marker{color:var(--g)}
code{background:#0b0d0c;border:1px solid var(--line);border-radius:5px;padding:1px 6px;font-family:Consolas,monospace;font-size:.9em;color:var(--g2)}
table{border-collapse:collapse;width:100%;background:var(--panel);border-radius:10px;overflow:hidden}
td,th{border-bottom:1px solid var(--line);padding:8px 12px;text-align:left}tr:first-child td{color:var(--acorn);font-weight:600}
pre.src{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px 0;font:13px/1.55 Consolas,monospace;overflow:auto;counter-reset:l}
pre.src span{display:block;padding:0 18px 0 64px;position:relative;white-space:pre-wrap}
pre.src span::before{counter-increment:l;content:counter(l);position:absolute;left:0;width:46px;text-align:right;color:#4b5650}
@keyframes in{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.caret h1.t::after,.caret .slide li:last-child::after,.caret .slide:not(:has(li)) h2::after,.caret .page>:last-child::after{content:"";display:inline-block;width:9px;height:1.05em;background:var(--g2);margin-left:4px;vertical-align:-3px;animation:pulse 1s infinite}
.done .caret *::after{display:none!important}
.empty{color:var(--mute);text-align:center;margin-top:20vh}
.toast{position:fixed;bottom:22px;left:50%;transform:translateX(-50%);background:var(--card);border:1px solid var(--line);padding:8px 14px;border-radius:8px;font-size:13px;opacity:0;transition:.25s}
.toast.on{opacity:1}
.menu{position:relative}.drop{position:absolute;right:0;top:34px;background:var(--card);border:1px solid var(--line);border-radius:10px;
 padding:5px;min-width:160px;display:none;box-shadow:0 10px 30px #000a}.drop.on{display:block}
.drop a{display:block;padding:7px 12px;border-radius:7px;font-size:13px;color:var(--ink);cursor:pointer}.drop a:hover{background:#ffffff0d}
.btn.off,.drop a.off{opacity:.35;pointer-events:none}
@media print{@page{size:landscape;margin:12mm}header,.follow,.toast,.empty{display:none!important}
 html,body{background:#fff;color:#111}main{padding:0;max-width:none}
 .slide{break-after:page;background:#fff;border:1px solid #ccc;box-shadow:none;animation:none;aspect-ratio:auto;height:180mm}
 .slide::after{display:none}.slide h2{color:#111}.slide li{color:#222}.slide .notes{color:#555}
 .page{background:#fff;border:none;padding:0;animation:none}.page p,.page h2{color:#111}h1.t{color:#111}
 .caret *::after{display:none!important}}
body.deck main{max-width:none;padding:72px 0 0;display:grid;grid-template-columns:210px 1fr;gap:0;height:100vh;box-sizing:border-box}
body.deck .follow{display:none!important}body.deck{overflow:hidden}
.rail{overflow-y:auto;padding:14px 12px 40px;border-right:1px solid var(--line);height:calc(100vh - 72px);box-sizing:border-box}
.th{display:flex;gap:8px;margin-bottom:12px;cursor:pointer;align-items:flex-start}
.th .num{color:#8a8f98;font-size:11px;width:16px;text-align:right;padding-top:2px}
.th .mini{flex:1;border-radius:4px;outline:2px solid transparent;transition:outline-color .15s}
.th.on .mini{outline-color:var(--g)}.th:hover .mini{outline-color:#ffffff40}.th.on:hover .mini{outline-color:var(--g)}
.th.new .mini{animation:pop .35s ease}
@keyframes pop{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.stagewrap{height:calc(100vh - 72px);overflow-y:auto;padding:28px 40px;box-sizing:border-box;display:flex;flex-direction:column;align-items:center}
.stage{width:min(100%,calc((100vh - 290px) * 16 / 9));min-width:420px}
.pslide{container-type:inline-size;aspect-ratio:16/9;background:#fff;border-radius:3px;position:relative;overflow:hidden;
 box-shadow:0 12px 40px #0009;font-family:Calibri,Carlito,'Segoe UI',Arial,sans-serif}
.pslide .in{position:absolute;inset:6cqw 4.5cqw 3.75cqw 4.5cqw;display:flex;flex-direction:column}
.pslide h3{margin:0 0 2.3cqw;font-size:3.125cqw;font-weight:700;color:#1F2937;line-height:1.15}
.pslide ul{margin:0;padding-left:1.9cqw;color:#374151;font-size:2.08cqw;line-height:1.25}
.pslide li{margin-bottom:.8cqw;padding-left:.4cqw}.pslide li.l1{margin-left:2.4cqw;font-size:1.9cqw}
.pslide .tx{color:#374151;font-size:1.88cqw;margin-top:.6cqw}
.pslide pre{background:#F3F4F6;color:#111827;font:1.35cqw/1.35 Consolas,monospace;padding:1cqw;margin:.6cqw 0 0;white-space:pre-wrap;overflow:hidden}
.pslide table{border-collapse:collapse;font-size:1.46cqw;color:#1F2937;margin-top:1cqw;width:100%}
.pslide td{border:.07cqw solid #9CA3AF;padding:.5cqw .8cqw}.pslide tr:first-child td{background:#E5E7EB;font-weight:700}
.pslide .img{position:absolute;right:4.5cqw;top:20cqw;width:35cqw;height:36cqw;border:.15cqw dashed #cbd5e1;color:#94a3b8;
 display:flex;align-items:center;justify-content:center;font-size:1.4cqw;border-radius:.6cqw}
.pslide.wimg .in{right:43cqw}
.pslide .writing{position:absolute;right:1.6cqw;bottom:1.2cqw;font-size:1.2cqw;color:#22a06b;font-family:'Segoe UI',sans-serif}
.pslide .writing::before{content:'';display:inline-block;width:.8cqw;height:.8cqw;border-radius:50%;background:#22a06b;margin-right:.6cqw;animation:blink 1s infinite}
@keyframes blink{50%{opacity:.25}}
.under{width:100%;display:flex;justify-content:space-between;align-items:center;margin:14px 0 8px;color:#8a8f98;font-size:13px}
.under .nav span{cursor:pointer;padding:4px 10px;border:1px solid var(--line);border-radius:7px;margin-left:6px;color:var(--ink)}
.notesbox{width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;color:#c9cdd3;font-size:14px;line-height:1.5;min-height:44px;box-sizing:border-box}
.notesbox b{color:#8a8f98;font-weight:600;font-size:11px;letter-spacing:.06em;text-transform:uppercase;display:block;margin-bottom:4px}
.deckonly{display:none}body.deck .deckonly{display:inline-block}
body.present header,body.present .rail,body.present .under,body.present .notesbox{display:none!important}
body.present main{display:block;padding:0}body.present .stagewrap{height:100vh;padding:0;justify-content:center;background:#000}
body.present .stage{width:min(100vw,calc(100vh * 16 / 9));min-width:0}body.present .pslide{border-radius:0;box-shadow:none}
.pslide .abar{width:6.75cqw;height:.6cqw;background:#22A06B;margin-bottom:1.5cqw}
.pslide .in{inset:3.75cqw 5.25cqw 6.5cqw 5.25cqw}
.pslide h3{font-family:'Segoe UI Semibold','Segoe UI',sans-serif;font-size:3.1cqw;color:#0F172A}
.pslide ul{font-family:'Segoe UI',sans-serif;font-size:1.98cqw;color:#334155;list-style:none;padding-left:0}
.pslide ul li{position:relative;padding-left:2.2cqw}.pslide ul li::before{content:'';position:absolute;left:0;top:.75cqw;width:.75cqw;height:.75cqw;background:#22A06B}
.pslide ul li.l1{color:#94A3B8}.pslide ul.two{columns:2;column-gap:3cqw}.pslide ul.small{font-size:1.67cqw}
.pslide .tx{border-left:.45cqw solid #22A06B;padding-left:1.5cqw;font-style:italic;font-size:1.77cqw}
.pslide pre{background:#0F172A;color:#E2E8F0;border-radius:.4cqw}
.pslide tr:first-child td{background:#0F172A;color:#fff}.pslide tr:nth-child(odd):not(:first-child) td{background:#F1F5F9}.pslide td{border-color:#E2E8F0}
.pslide.wimg .in{right:48cqw}
.pslide .pic,.pslide .chart{position:absolute;right:5.25cqw;top:11.25cqw;width:40cqw;bottom:7.5cqw;display:flex;align-items:center;justify-content:center}
.pslide .pic{background:#F8FAFC;border:.1cqw solid #E2E8F0;border-radius:.8cqw;padding:.6cqw}.pslide .pic img{max-width:100%;max-height:100%;object-fit:contain}
.pslide .chart svg{width:100%;height:100%}.pslide .chart.full{position:static;flex:1;width:100%;min-height:0}
.pslide .foot{position:absolute;left:0;right:0;bottom:0;height:3.75cqw;background:#F8FAFC;border-top:.1cqw solid #E2E8F0;display:flex;justify-content:space-between;
 align-items:center;padding:0 5.25cqw;font:1.1cqw 'Segoe UI',sans-serif;color:#94A3B8}
.pslide .stats{display:flex;gap:2.25cqw;margin:.5cqw 0 2cqw}.pslide .stat{flex:1;background:#F8FAFC;border:.1cqw solid #E2E8F0;border-radius:.9cqw;
 border-top:.55cqw solid var(--c);padding:1.6cqw 1.5cqw;min-height:12cqw;display:flex;flex-direction:column;justify-content:center}
.pslide .stat b{color:var(--c);font:700 4.4cqw/1.1 'Segoe UI Semibold','Segoe UI',sans-serif}.pslide .stat span{color:#334155;font-size:1.6cqw;margin-top:.8cqw}
.pslide .quote{position:relative;padding:2cqw 4cqw 0 7cqw}.pslide .quote span{position:absolute;left:0;top:-2cqw;font:700 10cqw/1 Georgia,serif;color:#22A06B}
.pslide .quote p{font:italic 3cqw/1.3 Georgia,serif;color:#0F172A;margin:0}.pslide .quote i{display:block;color:#94A3B8;font:1.7cqw 'Segoe UI',sans-serif;margin-top:1.5cqw}
.pslide.dark{background:#0F172A}.pslide.dark .cover{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.pslide.dark .veil.on{position:absolute;inset:0;background:#0F172AB8}
.pslide.dark .lbar{position:absolute;left:0;top:0;bottom:0;width:1.65cqw;background:#22A06B}
.pslide.dark .c1{position:absolute;right:-13cqw;top:-12cqw;width:45cqw;height:45cqw;border-radius:50%;background:#22A06B24}
.pslide.dark .c2{position:absolute;right:-9cqw;bottom:-7cqw;width:28.5cqw;height:28.5cqw;border-radius:50%;background:#86EFAC1a}
.pslide.dark .tbox{position:absolute;left:6.75cqw;right:22cqw;top:20cqw}.pslide.dark .tbox.title{top:17.6cqw}
.pslide.dark h1{color:#fff;font:700 5.5cqw/1.1 'Segoe UI Semibold','Segoe UI',sans-serif;margin:0}.pslide.dark .tbox.section h1,.pslide.dark .tbox.closing h1{font-size:4.75cqw}
.pslide.dark .num{color:#22A06B;font:700 3.5cqw 'Segoe UI Semibold',sans-serif;margin-bottom:1cqw}
.pslide.dark .rule{width:9cqw;height:.55cqw;background:#22A06B;margin:2.2cqw 0 1.5cqw}.pslide.dark p{color:#94A3B8;font:2.5cqw/1.35 'Segoe UI',sans-serif;margin:0}
@media print{body.deck main{display:block;padding:0;height:auto}body.deck .rail,body.deck .under,body.deck .notesbox,body.deck .stagewrap{display:none!important}
 body.deck .printdeck{display:block!important}.printdeck .pslide{break-after:page;box-shadow:none;border:1px solid #ccc;width:100%}}
.printdeck{display:none}
.follow{position:fixed;bottom:22px;right:24px;background:var(--g);color:#04130b;font-weight:600;font-size:13px;padding:8px 14px;
 border-radius:99px;cursor:pointer;box-shadow:0 6px 20px #0008;opacity:0;pointer-events:none;transform:translateY(8px);transition:.2s}
.follow.on{opacity:1;pointer-events:auto;transform:none}
</style></head><body>
<header><span class="brand"><i></i>SpareCore</span><span class="name" id="name">Waiting for an artifact</span><span class="badge" id="kind">·</span>
<span class="status"><b></b><span id="st">writing…</span></span><span class="sp"></span>
<span class="tabs"><button class="on" data-v="p">Preview</button><button data-v="s">Source</button></span>
<span class="btn" id="copy">Copy</span>
<span class="menu"><span class="btn" id="dl">Download \u25be</span><span class="drop" id="drop">
 <a id="d-file">Original file</a><a id="d-pdf">PDF</a><a id="d-md">Markdown</a></span></span>
<span class="btn deckonly" id="present2">Present \u25b6</span><span class="btn" id="share">Share</span><span class="btn" id="reveal">Show in folder</span></header>
<main id="m"><div class="empty">The model's next deck or document appears here as it is written.</div></main><div class="toast" id="toast"></div><div class="follow" id="follow">\u2193 Follow live</div>
<script>
const m=document.getElementById('m');let last='',view='p',cur={},follow=true;
// the page follows the writing only while the reader is at the bottom: scrolling up stops it, coming back (or
// the pill) starts it again
const atBottom=()=>window.innerHeight+window.scrollY>=document.body.scrollHeight-80;
let lastY=0;window.addEventListener('scroll',()=>{const y=window.scrollY;if(y<lastY-4)follow=false;else if(atBottom())follow=true;lastY=y;
 document.getElementById('follow').classList.toggle('on',!follow&&!(cur&&cur.done))},{passive:true});
window.addEventListener('wheel',e=>{if(e.deltaY<0)follow=false},{passive:true});
const KIND={pptx:'PowerPoint',docx:'Word',pdf:'PDF',md:'Markdown',xlsx:'Excel',csv:'CSV',odt:'Document',odp:'Slides',ods:'Sheet',rtf:'Document'};
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const inline=s=>esc(s).replace(/\\*\\*(.+?)\\*\\*/g,'<b>$1</b>').replace(/`(.+?)`/g,'<code>$1</code>');
function md(t){return String(t||'').split('\\n').map(l=>{const h=l.match(/^(#{1,3})\\s+(.*)/);
 if(h)return `<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`;if(/^\\s*[-*]\\s+/.test(l))return `<li>${inline(l.replace(/^\\s*[-*]\\s+/,''))}</li>`;
 return l.trim()?`<p>${inline(l)}</p>`:''}).join('')}
function toast(t){const e=document.getElementById('toast');e.textContent=t;e.classList.add('on');setTimeout(()=>e.classList.remove('on'),1400)}
function source(a){return a.content??a.text??a.markdown??a.body??JSON.stringify(a,null,2)}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x===b));view=b.dataset.v;m.innerHTML='';draw(cur)});
document.getElementById('copy').onclick=()=>navigator.clipboard.writeText(String(source(cur.args||{}))).then(()=>toast('Copied'));
const $=id=>document.getElementById(id);
$('dl').onclick=e=>{e.stopPropagation();$('drop').classList.toggle('on')};document.addEventListener('click',()=>$('drop').classList.remove('on'));
function save(name,blob){const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
function base(){return((cur.args||{}).path||'artifact').split(/[\\\\/]/).pop().replace(/\\.[^.]+$/,'')}
function asMarkdown(a){if(a.slides)return(a.title?`# ${a.title}\\n\\n`:'')+a.slides.map((s,i)=>{let b=s.bullets||s.points||[];if(typeof b=='string')b=b.split('\\n');
 return `## ${i+1}. ${s.title||''}\\n\\n`+(Array.isArray(b)?b:[b]).map(x=>`- ${typeof x=='string'?x.replace(/^\\s*[-*]\\s*/,''):(x&&x.text)||''}`).join('\\n')+(s.notes?`\\n\\n> ${s.notes}`:'')}).join('\\n\\n');
 return String(a.content??a.text??a.markdown??a.body??JSON.stringify(a,null,2))}
$('d-file').onclick=()=>{location.href='/file'};
$('d-pdf').onclick=()=>{if(view!=='p'){document.querySelector('.tabs button').click()}toast('Choose "Save as PDF" in the print window');setTimeout(()=>window.print(),300)};
$('d-md').onclick=()=>save(base()+'.md',new Blob([asMarkdown(cur.args||{})],{type:'text/markdown'}));
$('share').onclick=async()=>{try{const r=await fetch('/file');if(!r.ok)throw 0;const b=await r.blob();
 const f=new File([b],((cur.args||{}).path||'file').split(/[\\\\/]/).pop(),{type:b.type});
 if(navigator.canShare&&navigator.canShare({files:[f]})){await navigator.share({files:[f],title:f.name})}
 else{$('reveal').click();toast('Sharing is not offered here: the file is shown in its folder')}}catch(e){if(e&&e.name==='AbortError')return;toast('The file is not written yet')}};
$('present2').onclick=()=>present();
$('reveal').onclick=()=>fetch('/reveal').then(r=>toast(r.ok?'Shown in its folder':'The file is not written yet'));
document.getElementById('follow').onclick=()=>{follow=true;window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'})};
{const pe=$('name');if(pe){pe.style.cursor='pointer';pe.title='Click to copy the path';pe.onclick=()=>navigator.clipboard.writeText((cur.args||{}).path||'').then(()=>toast('Path copied'))}}
// a deck: drawn as the saved .pptx looks (white 16:9, its fonts, sizes and colours), a rail of thumbnails, the
// slide being written on the stage, its notes under it
let deckSel=-1,deckFollow=true,deckBuilt=false;
function bulletsOf(sl){let b=sl.bullets??sl.points??sl.items??[];
 if(typeof b=='string')b=b.split('\\n').map(x=>x.replace(/^\\s*(?:[-*\\u2022]|\\d+[.)])\\s+/,'').trim()).filter(Boolean);
 if(!Array.isArray(b))b=[b];return b.map(x=>typeof x=='string'?{text:x}:(x||{})).filter(x=>x.text!==undefined&&x.text!=='')}
const PAL=['#22A06B','#0EA5E9','#F59E0B','#8B5CF6','#EF4444','#14B8A6','#64748B'];
function kindOf(s,i,n){if(s.layout)return String(s.layout);
 const empty=!bulletsOf(s).length&&!s.code&&!s.table&&!s.image&&!s.chart&&!s.stats&&!s.quote;
 if(i===0)return'title';if(i===n-1&&/^(thank|thanks|questions|q ?& ?a|the end|contact)/i.test(String(s.title||'')))return'closing';
 if(empty&&!s.text)return'section';return'content'}
function asset(p){return p?(/^https?:/.test(p)?p:'/asset?p='+encodeURIComponent(p)):''}
function chartSvg(c){const kind=String(c.type||'bar').toLowerCase(),labels=(c.labels||[]).map(String);
 let ser=Array.isArray(c.series)&&c.series.length?c.series:[{name:c.title||'',values:c.values||[]}];
 ser=ser.map(x=>({name:String(x.name||''),v:(x.values||[]).map(Number).map(v=>isFinite(v)?v:0)}));
 const W=600,H=340;let g='';
 if(kind==='pie'||kind==='doughnut'){const v=ser[0].v,tot=v.reduce((a,b)=>a+Math.max(b,0),0)||1;let a0=-Math.PI/2;const cx=200,cy=170,r=140;
  v.forEach((x,k)=>{const a1=a0+Math.max(x,0)/tot*2*Math.PI,lg=a1-a0>Math.PI?1:0;
   g+=`<path d="M${cx},${cy} L${cx+r*Math.cos(a0)},${cy+r*Math.sin(a0)} A${r},${r} 0 ${lg} 1 ${cx+r*Math.cos(a1)},${cy+r*Math.sin(a1)} Z" fill="${PAL[k%7]}"/>`;a0=a1});
  if(kind==='doughnut')g+=`<circle cx="${cx}" cy="${cy}" r="${r*.55}" fill="#fff"/>`;
  labels.forEach((l,k)=>{g+=`<rect x="390" y="${60+k*30}" width="16" height="16" rx="3" fill="${PAL[k%7]}"/><text x="414" y="${73+k*30}" font-size="16" fill="#334155">${esc(l)}</text>`})}
 else{const all=ser.flatMap(x=>x.v),max=Math.max(1e-9,...all,0),L=50,B=300,T=30,R=580,n=Math.max(labels.length,1);
  for(let k=0;k<=4;k++){const y=B-(B-T)*k/4;g+=`<line x1="${L}" x2="${R}" y1="${y}" y2="${y}" stroke="#E2E8F0"/><text x="${L-6}" y="${y+4}" font-size="11" text-anchor="end" fill="#94A3B8">${+(max*k/4).toPrecision(3)}</text>`}
  const step=(R-L)/n;labels.forEach((l,k)=>{g+=`<text x="${L+step*(k+.5)}" y="${B+20}" font-size="13" text-anchor="middle" fill="#334155">${esc(l.slice(0,12))}</text>`});
  ser.forEach((x,si)=>{if(kind==='line'||kind==='area'){const pts=x.v.map((v,k)=>`${L+step*(k+.5)},${B-(B-T)*v/max}`).join(' ');
    if(kind==='area')g+=`<polygon points="${L+step*.5},${B} ${pts} ${L+step*(x.v.length-.5)},${B}" fill="${PAL[si%7]}" opacity=".25"/>`;
    g+=`<polyline points="${pts}" fill="none" stroke="${PAL[si%7]}" stroke-width="3"/>`}
   else{const bw=step*.7/ser.length;x.v.forEach((v,k)=>{const h=(B-T)*v/max;g+=`<rect x="${L+step*k+step*.15+bw*si}" y="${B-h}" width="${bw-2}" height="${h}" rx="2" fill="${PAL[si%7]}"/>`})}});
  if(ser.length>1)ser.forEach((x,si)=>{g+=`<rect x="${L+si*120}" y="6" width="12" height="12" fill="${PAL[si%7]}"/><text x="${L+16+si*120}" y="17" font-size="12" fill="#334155">${esc(x.name)}</text>`})}
 return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${c.title?`<text x="300" y="${kind==='pie'||kind==='doughnut'?20:24}" font-size="15" text-anchor="middle" font-weight="600" fill="#0F172A">${esc(c.title)}</text>`:''}${g}</svg>`}
function slideHtml(sl,writing,i,n,deck){sl=sl||{};i=i||0;n=n||1;const b=bulletsOf(sl),kind=kindOf(sl,i,n);
 const wr=writing?'<div class="writing">writing</div>':'';
 if(kind==='title'||kind==='closing'||kind==='section'){const cover=sl.background||(kind==='title'?sl.image:null);
  const sub=sl.text||sl.subtitle||(b[0]&&b[0].text)||'';
  return `<div class="pslide dark">${cover?`<img class="cover" src="${asset(cover)}">`:''}<div class="veil${cover?' on':''}"></div><div class="lbar"></div><div class="c1"></div><div class="c2"></div>
   <div class="tbox ${kind}">${kind==='section'?`<div class="num">${String(i+1).padStart(2,'0')}</div>`:''}<h1>${inline(String(sl.title||deck||''))}</h1><div class="rule"></div>${sub?`<p>${inline(String(sub))}</p>`:''}</div>${wr}</div>`}
 const side=sl.image||sl.chart;let h=`<div class="abar"></div>`+(sl.title?`<h3>${inline(String(sl.title))}</h3>`:'');
 const st=Array.isArray(sl.stats)?sl.stats.slice(0,4):[];
 if(st.length)h+=`<div class="stats">${st.map((x,k)=>`<div class="stat" style="--c:${PAL[k%7]}"><b>${esc(x.value??'')}</b><span>${esc(x.label??'')}</span></div>`).join('')}</div>`;
 if(sl.quote){const q=typeof sl.quote=='string'?{text:sl.quote}:sl.quote;h+=`<div class="quote"><span>\\u201C</span><p>${inline(String(q.text||''))}</p>${q.by?`<i>\\u2014 ${esc(q.by)}</i>`:''}</div>`}
 if(b.length){const two=b.length>6&&!side&&!sl.table&&!sl.code;h+=`<ul class="${two?'two':''}${b.length>9?' small':''}">`+b.map(x=>`<li class="${x.level?'l1':''}"${x.plain?' style="list-style:none"':''}>${inline(String(x.text))}</li>`).join('')+'</ul>'}
 if(sl.text)h+=`<div class="tx">${inline(String(sl.text))}</div>`;
 if(sl.code)h+=`<pre>${esc(String(sl.code))}</pre>`;
 if(Array.isArray(sl.table)&&sl.table.length)h+='<table>'+sl.table.map(r=>'<tr>'+(Array.isArray(r)?r:[r]).map(c=>`<td>${esc(c??'')}</td>`).join('')+'</tr>').join('')+'</table>';
 const full=sl.chart&&!b.length&&!sl.text;
 const right=sl.chart?`<div class="chart${full?' full':''}">${chartSvg(sl.chart)}</div>`:sl.image?`<div class="pic"><img src="${asset(sl.image)}"></div>`:'';
 return `<div class="pslide${side&&!full?' wimg':''}"><div class="in">${h}${full?right:''}</div>${full?'':right}<div class="foot"><span>${esc(deck||'')}</span><span>${i+1}</span></div>${wr}</div>`}
let railTouched=0;
function buildDeck(){m.innerHTML=`<div class="rail" id="rail"></div><div class="stagewrap"><div class="stage" id="stage"></div>
 <div class="under"><span id="cnt"></span><span class="nav"><span id="prev">\\u2190</span><span id="next">\\u2192</span><span id="present">Present \\u25b6</span></span></div>
 <div class="notesbox" id="notes"></div></div><div class="printdeck" id="printdeck"></div>`;
 {const r=$('rail');['wheel','touchmove','mousedown'].forEach(ev=>r.addEventListener(ev,()=>{railTouched=Date.now()},{passive:true}))}
 $('prev').onclick=()=>pick(deckSel-1);$('next').onclick=()=>pick(deckSel+1);$('present').onclick=present;deckBuilt=true}
function pick(i){const n=((cur.args||{}).slides||[]).length;if(!n)return;i=Math.max(0,Math.min(n-1,i));
 deckSel=i;deckFollow=(i===n-1)&&!cur.done;drawDeck(cur,true)}
function present(){document.body.classList.add('present');(document.documentElement.requestFullscreen||(()=>0)).call(document.documentElement)}
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)document.body.classList.remove('present')});
document.addEventListener('keydown',e=>{if(!document.body.classList.contains('deck'))return;
 if(['ArrowRight','ArrowDown','PageDown',' '].includes(e.key)){pick(deckSel+1);e.preventDefault()}
 else if(['ArrowLeft','ArrowUp','PageUp'].includes(e.key)){pick(deckSel-1);e.preventDefault()}
 else if(e.key==='Escape')document.body.classList.remove('present');else if(e.key==='f'||e.key==='F5')present()});
function drawDeck(s,force){const a=s.args||{},slides=(a.slides||[]).map(x=>x||{}),n=slides.length;
 if(!deckBuilt)buildDeck();
 if(deckFollow||deckSel<0||deckSel>=n)deckSel=Math.max(0,n-1);
 const rail=$('rail');
 slides.forEach((sl,i)=>{let t=rail.children[i];const html=slideHtml(sl,false,i,n,a.title||(slides[0]||{}).title);
  if(!t){t=document.createElement('div');t.className='th new';t.innerHTML=`<span class="num">${i+1}</span><div class="mini"></div>`;
   t.onclick=()=>pick(i);rail.appendChild(t)}
  const mini=t.querySelector('.mini');if(mini.dataset.h!==html){mini.dataset.h=html;mini.innerHTML=html}
  t.classList.toggle('on',i===deckSel)});
 while(rail.children.length>n)rail.lastChild.remove();
 const writing=!s.done&&deckSel===n-1,big=slideHtml(slides[deckSel]||{},writing,deckSel,n,a.title||(slides[0]||{}).title),st=$('stage');
 if(st.dataset.h!==big||force){st.dataset.h=big;st.innerHTML=n?big:slideHtml({title:a.title||'Writing the first slide\\u2026'},!s.done,0,1)}
 // the rail follows only when the slide shown or the count changed, inside the rail alone (scrollIntoView moved the
 // page too), and never in the 4 s after the reader scrolled it
 const on=rail.children[deckSel],key=deckSel+'/'+n;
 if(on&&(force||(deckFollow&&rail.dataset.k!==key))&&(force||Date.now()-railTouched>4000)){
  const top=on.offsetTop-rail.offsetTop,bot=top+on.offsetHeight;
  if(top<rail.scrollTop)rail.scrollTop=top-8;else if(bot>rail.scrollTop+rail.clientHeight)rail.scrollTop=bot-rail.clientHeight+8}
 rail.dataset.k=key;
 $('cnt').textContent=n?`Slide ${deckSel+1} of ${n}`+(s.done?'':' \\u00b7 writing'):'';
 const nt=(slides[deckSel]||{}).notes;$('notes').innerHTML=`<b>Speaker notes</b>${nt?esc(String(nt)):'<span style="opacity:.5">none</span>'}`;
 const pd=$('printdeck'),ph=slides.map((x,k)=>slideHtml(x,false,k,n,a.title||(slides[0]||{}).title)).join('');if(pd.dataset.h!==ph){pd.dataset.h=ph;pd.innerHTML=ph}}
// drawn only where it changed: a slide already there keeps its place, so its animation does not replay
function draw(s){cur=s;const a=s.args||{};document.body.classList.toggle('done',!!s.done);
 const file=(a.path||'').split(/[\\\\/]/).pop();document.getElementById('name').textContent=file||'New artifact';
 const ext=(file.split('.').pop()||'').toLowerCase();document.getElementById('kind').textContent=KIND[ext]||ext||'·';
 document.getElementById('st').textContent=s.done?'saved':'writing…';
 ['d-file','share','reveal'].forEach(id=>document.getElementById(id).classList.toggle('off',!s.done));
 const isDeck=view==='p'&&(Array.isArray(a.slides)||['pptx','odp','ppt'].includes(ext));
 if(isDeck!==document.body.classList.contains('deck')){m.innerHTML='';deckBuilt=false;document.body.classList.toggle('deck',isDeck)}
 if(isDeck){drawDeck(s);return}
 let want=[];
 if(view==='s'){want.push(['src','<pre class="src">'+String(source(a)).split('\\n').map(l=>`<span>${esc(l)||' '}</span>`).join('')+'</pre>'])}
 else{if(a.title)want.push(['t',`<h1 class="t">${esc(a.title)}</h1>`]);
 (a.slides||[]).forEach((sl,i)=>{sl=sl||{};let b=sl.bullets||sl.points||sl.items||[];if(typeof b=='string')b=b.split('\\n').map(x=>x.replace(/^\\s*[-*\\u2022]\\s*/,'')).filter(Boolean);
  b=(Array.isArray(b)?b:[b]).map(x=>`<li>${inline(typeof x=='string'?x:(x&&x.text)||JSON.stringify(x))}</li>`).join('');
  want.push(['s'+i,`<div class="slide"><span class="n">${i+1}</span><h2>${esc(sl.title||'')}</h2><ul>${b}</ul>${sl.body?md(sl.body):''}${sl.notes?`<div class="notes">${esc(sl.notes)}</div>`:''}</div>`])});
 const doc=a.content??a.text??a.markdown??a.body;if(typeof doc=='string')want.push(['d',`<div class="page">${md(doc)}</div>`]);
 const rows=a.rows||a.data;if(Array.isArray(rows)&&!a.slides)want.push(['r','<table>'+rows.map(r=>'<tr>'+(Array.isArray(r)?r:Object.values(r||{})).map(c=>`<td>${esc(c)}</td>`).join('')+'</tr>').join('')+'</table>'])}
 if(!want.length){return}
 const empty=m.querySelector('.empty');if(empty)empty.remove();
 want.forEach(([k,h],i)=>{let el=m.querySelector(`[data-k="${k}"]`);
  if(!el){el=document.createElement('div');el.dataset.k=k;m.appendChild(el);}
  if(el.dataset.h!==h){const old=el.firstElementChild;el.dataset.h=h;
   if(old&&old.className===(h.match(/class="(\\w+)"/)||[])[1]){const t=document.createElement('div');t.innerHTML=h;old.innerHTML=t.firstElementChild.innerHTML;}else el.innerHTML=h;}
  el.classList.toggle('caret',!s.done&&i===want.length-1)});
 [...m.children].forEach(el=>{if(el.dataset.k&&!want.some(w=>w[0]===el.dataset.k))el.remove()});
 if(!s.done&&follow)window.scrollTo({top:document.body.scrollHeight});
 document.getElementById('follow').classList.toggle('on',!s.done&&!follow)}
async function tick(){try{const r=await fetch('/state');const t=await r.text();if(t!==last){last=t;const s=JSON.parse(t);
 if(s.seq!==window.seq){window.seq=s.seq;m.innerHTML='';deckBuilt=false;deckSel=-1;deckFollow=true}draw(s)}}catch(e){}setTimeout(tick,200)}tick();
</script></body></html>"""


# shown in the browser: what one looks at. Code, data and archives are not (their call shows in the terminal)
VIEW = {"pptx", "docx", "pdf", "md", "xlsx", "csv", "odt", "odp", "ods", "rtf"}


RESULT_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Result {n} \u00b7 SpareCore</title><style>
body{margin:0;background:#0b0d10;color:#e6e8eb;font:14px/1.55 'Segoe UI',sans-serif}
header{position:sticky;top:0;background:#0b0d10ee;backdrop-filter:blur(8px);border-bottom:1px solid #1f242b;padding:14px 28px;display:flex;gap:12px;align-items:center}
header b{color:#22a06b}header span{color:#8a8f98}main{padding:20px 28px 60px;max-width:1100px}
pre{white-space:pre-wrap;word-wrap:break-word;font:13px/1.6 Consolas,monospace;background:#12151a;border:1px solid #1f242b;border-radius:12px;padding:18px 20px;margin:0}
</style></head><body><header><b>\u25a0 SpareCore</b><span>result {n}</span><span style="color:#e6e8eb">{title}</span></header>
<main><pre>{body}</pre></main></body></html>"""


class Preview:
    def __init__(self):
        self.state = {"seq": 0, "args": {}, "done": False}
        self.lock, self.opened, self.active = threading.Lock(), False, False
        self.last_poll = 0.0   # when the page last asked for the state: an open tab asks 5 times a second
        self.results = []   # the chat's tool results (shared with its state), for their links
        me = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/result/"):
                    # a tool result in full (its "click to expand" link in the terminal)
                    import html as _html
                    try:
                        k = int(self.path.split("/")[2])
                        name, what, text = me.results[k - 1]
                    except (ValueError, IndexError, TypeError):
                        self.send_response(404)
                        self.end_headers()
                        return
                    page = (RESULT_PAGE.replace("{title}", _html.escape(f"{name}({what})"))
                            .replace("{n}", str(k)).replace("{body}", _html.escape(text or "(empty)"))).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                    return
                if self.path.startswith("/asset?p="):
                    from urllib.parse import unquote
                    want = unquote(self.path[len("/asset?p="):])
                    with me.lock:
                        named = {str(x.get(k)) for x in (me.state.get("args", {}).get("slides") or []) if isinstance(x, dict)
                                 for k in ("image", "background") if x.get(k)}
                    f = Path(want)
                    if want not in named or f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg") or not f.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    data = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path.startswith("/file") or self.path.startswith("/reveal"):
                    # only the artifact this page shows, and only once it is written
                    with me.lock:
                        path = me.state.get("args", {}).get("path") if me.state.get("done") else None
                    f = Path(os.path.expandvars(os.path.expanduser(path))) if isinstance(path, str) else None
                    if not f or not f.is_file():
                        self.send_response(404)
                        self.end_headers()
                        return
                    if self.path.startswith("/reveal"):
                        if os.name == "nt":
                            subprocess.Popen(["explorer.exe", "/select,", str(f.resolve())])
                        self.send_response(204)
                        self.end_headers()
                        return
                    data = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                    self.send_header("Content-Disposition", f'attachment; filename="{f.name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path.startswith("/state"):
                    me.last_poll = time.time()
                    with me.lock:
                        body = json.dumps(me.state).encode()
                    kind = "application/json"
                else:
                    body, kind = PAGE.encode(), "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def update(self, args):
        if not self.active:   # a new artifact: nothing decided until its path is known
            self.active, self.show = True, None
        whole = close_json(args)
        if not isinstance(whole, dict):
            return
        if self.show is None:
            path = whole.get("path")
            if isinstance(path, str) and not ('"path"' in args and not _path_done(args)):
                ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
                self.show = ext in VIEW
            elif isinstance(whole.get("slides"), list) or isinstance(whole.get("content"), str):
                self.show = True   # slides or a document before its path: shown from the first line, not at the end
            else:
                return   # nothing yet that says what it is
            if not self.show:
                return
            with self.lock:   # the page starts over
                self.state = {"seq": self.state["seq"] + 1, "args": {}, "done": False}
            # a tab for every new artifact unless one is open (it asked for the state in the last 3 seconds):
            # a closed tab no longer means the next deck never shows
            if time.time() - self.last_poll > 3:
                self.opened = True
                threading.Thread(target=webbrowser.open, args=(self.url,), daemon=True).start()
        if self.show:
            with self.lock:
                self.state["args"] = whole

    def done(self):
        if self.active and self.show:
            with self.lock:
                self.state["done"] = True
        self.active = False

    def close(self):
        try:
            self.srv.shutdown()
        except Exception:
            pass
