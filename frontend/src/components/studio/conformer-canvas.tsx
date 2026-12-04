"use client";
import { useEffect, useRef, useState } from "react";
import { createViewer, SurfaceType } from "3dmol";
import type { AtomSpec, GLViewer, AtomStyleSpec } from "3dmol";
import type { ExplanationResponse } from "@/lib/api";

const colors: Record<string,string> = { C:"#999eac", H:"#f0eef5", O:"#ef5261", N:"#467bec", S:"#efcf4a", P:"#f28b39", Cl:"#5bbf70", F:"#a2d871", Br:"#ad6051", I:"#9974d6" };
const modes = ["Ball & stick","Space filling","Sticks","Surface"] as const;
type Scores = ExplanationResponse["atom_attributions_json"];
export default function ConformerCanvas({sdf,scores}:{sdf:string;scores?:Scores}) {
  const host=useRef<HTMLDivElement>(null);
  const viewer=useRef<GLViewer|null>(null);
  const [mode,setMode]=useState<typeof modes[number]>("Ball & stick");
  const [hydrogen,setHydrogen]=useState(false),[spin,setSpin]=useState(false);
  const [info,setInfo]=useState("Drag to rotate · Ctrl-drag to pan · pinch to zoom");
  const [picked,setPicked]=useState(-1),[elements,setElements]=useState<string[]>([]);
  const [failed,setFailed]=useState(false);
  useEffect(()=>{
    const el=host.current!;
    let v:GLViewer;
    try {
      const probe=document.createElement("canvas");
      const gl=probe.getContext("webgl2")||probe.getContext("webgl")||probe.getContext("experimental-webgl");
      if(!gl){throw new Error("WebGL context unavailable");}
      v=createViewer(el,{backgroundColor:"#0b0d18",antialias:true});
    }
    catch {
      // Synchronize the fallback with failure to acquire the external GL context.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      setFailed(true);return;
    }
    viewer.current=v;
    // Leave wheel scrolling to the page. Zoom buttons and pinch still work.
    const passWheel=(e:WheelEvent)=>e.stopPropagation();
    el.addEventListener("wheel",passWheel,{capture:true,passive:true});
    return ()=>{el.removeEventListener("wheel",passWheel,true);v.destroy();viewer.current=null;};
  },[]);
  useEffect(()=>{
    const v=viewer.current;
    if(!v) return;
    v.removeAllModels();
    const model=v.addModel(sdf,"sdf",{keepH:true});
    const atoms=model.selectedAtoms({});
    setElements(atoms.map(a=>a.elem??"?"));setPicked(-1);
    const describe=(a:AtomSpec)=>{
      const bonds=(a.bonds??[]).map((neighbor,i)=>`${atoms[neighbor]?.elem}${neighbor+1} (${a.bondOrder?.[i]??1})`).join(", ");
      setInfo(`${a.elem} · atom ${(a.index??0)+1} · bonds: ${bonds||"none"}`);
    };
    v.setClickable({},true,(a:AtomSpec)=>{setPicked(a.index??-1);describe(a);});
    v.setHoverable({},true,describe,()=>{});
    v.zoomTo();v.rotate(12,"x");v.zoom(1.18);v.render();
  },[sdf]);
  useEffect(()=>{
    const v=viewer.current;
    if(!v) return;
    const atoms=v.getModel().selectedAtoms({});
    const valid=scores?.length && scores.every((a,i)=>a.atom_idx===i && a.symbol===atoms[i]?.elem && Number.isFinite(a.normalized_importance));
    const colorfunc=(atom:AtomSpec)=>{
      if(atom.index===picked) return "#67e8f9";
      const value=valid?scores?.[atom.index??-1]?.normalized_importance:undefined;
      if(value!==undefined) {
        const base=[79,80,96],end=value<0?[94,207,231]:[229,155,239];
        return (base.map((x,i)=>Math.round(x+(end[i]-x)*Math.abs(value))) as number[]).reduce((n,x)=>n*256+x,0);
      }
      return colors[atom.elem??""]??"#c0a5b1";
    };
    const style:AtomStyleSpec=mode==="Space filling"?{sphere:{colorfunc}}:mode==="Sticks"?{stick:{radius:.17,colorfunc}}:
      {sphere:{scale:.26,colorfunc},stick:{radius:.105,colorfunc}};
    v.removeAllSurfaces();v.setStyle({},{});
    const selection=hydrogen?{}:{not:{elem:"H"}};
    v.setStyle(selection,style);
    if(mode==="Surface") void v.addSurface(SurfaceType.VDW,{opacity:.43,color:"#bcc6e8"},selection).catch(()=>setInfo("Surface could not be calculated."));
    v.render();
  },[sdf,mode,hydrogen,picked,scores]);
  useEffect(()=>{
    const v=viewer.current;
    const sync=()=>v?.spin(spin&&!document.hidden?"y":false,.45,true);
    sync();document.addEventListener("visibilitychange",sync);
    return ()=>{v?.spin(false);document.removeEventListener("visibilitychange",sync);};
  },[spin]);
  const duration=()=>matchMedia("(prefers-reduced-motion:reduce)").matches?0:320;
  return <div>
    <div ref={host} className="conformer-canvas" aria-label="Interactive computational conformer" tabIndex={0}
      onKeyDown={e=>{
        if(!["ArrowLeft","ArrowRight","ArrowDown","ArrowUp","+","-"].includes(e.key))return;
        e.preventDefault();
        if(e.key==="+"||e.key==="-")viewer.current?.zoom(e.key==="+"?1.2:.83,duration());
        else if(e.shiftKey)viewer.current?.translate(e.key==="ArrowLeft"?-12:e.key==="ArrowRight"?12:0,e.key==="ArrowUp"?-12:e.key==="ArrowDown"?12:0,duration());
        else viewer.current?.rotate(e.key==="ArrowLeft"||e.key==="ArrowUp"?-12:12,e.key==="ArrowUp"||e.key==="ArrowDown"?"x":"y",duration());
      }}>{failed&&<div className="p-4 text-[12px] text-ink-soft space-y-1"><p className="font-medium text-ink">3D WebGL renderer unavailable in this browser.</p><p>Calculated physicochemical descriptors and SDF download remain available below.</p></div>}</div>
    <div className="viewer-tools">
      <select aria-label="Representation" value={mode} onChange={e=>setMode(e.target.value as typeof mode)}>{modes.map(m=><option key={m}>{m}</option>)}</select>
      <button onClick={()=>viewer.current?.zoom(1.25,duration())} aria-label="Zoom in">＋</button><button onClick={()=>viewer.current?.zoom(.8,duration())} aria-label="Zoom out">−</button>
      <button onClick={()=>{viewer.current?.setView([0,0,0,0,0,0,0,1]);viewer.current?.zoomTo({},duration());}}>Reset</button>
      <button aria-pressed={hydrogen} onClick={()=>setHydrogen(!hydrogen)}>H atoms</button>
      <button aria-pressed={spin} onClick={()=>setSpin(!spin)}>Rotate</button>
      <select aria-label="Inspect atom" value={picked} onChange={e=>{const i=Number(e.target.value);setPicked(i);const a=viewer.current?.getModel().selectedAtoms({index:i})[0];setInfo(a?`${a.elem} · atom ${i+1} · bond orders: ${a.bondOrder?.join(", ")||"none"}`:"Select an atom to inspect its bonds.");}}>
        <option value={-1}>Inspect atom</option>{elements.map((el,i)=>(hydrogen||el!=="H")&&<option key={i} value={i}>{el} · {i+1}</option>)}
      </select>
    </div><p className="viewer-note">{info}</p>
  </div>;
}
