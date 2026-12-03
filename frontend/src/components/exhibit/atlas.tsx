"use client";
import Link from "next/link";
import dynamic from "next/dynamic";
import { ArrowDown, ArrowRight, ArrowUpRight, BookOpen, Orbit } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { BrandLockup } from "@/components/brand-logo";
import { chapters } from "./chapters";
import type { ExhibitState } from "./scene";

const Scene=dynamic(()=>import("./scene"),{ssr:false});
const researchLinks=[["Optimization","/optimization"],["Knowledge graph","/knowledge-graph"],["Agents","/agents"],["Active learning","/advanced"]];
function Actions({last=false}:{last?:boolean}){
  return <div className="atlas-actions"><Link className="btn-primary" href="/analysis">{last?"Launch PharmaIntelligence Studio":"Launch Research Studio"} <ArrowUpRight size={16}/></Link>
    <a className="atlas-text-link" href={last?"#research":"#technology"}>{last?"Explore Research Capabilities":"Explore the Technology"} <ArrowRight size={15}/></a></div>;
}
function Reader(){
  return <div className="reader">{chapters.map((c,i)=><section key={c.id} id={c.id}>
    <p className="folio">{String(i).padStart(2,"0")} / {c.section}</p>
    <h2>{c.title} <em>{c.italic}</em></h2><p>{c.text}</p>
    <dl>{c.notes.map(([term,definition])=><div key={term}><dt>{term}</dt><dd>{definition}</dd></div>)}</dl>
    {i===8 && <Tools/>}{(i===0||i===9)&&<Actions last={i===9}/>}
  </section>)}</div>;
}
function Tools(){return <div className="research-links">{researchLinks.map(([name,href])=><Link key={href} href={href}>{name} ↗</Link>)}</div>;}
export function Atlas(){
  const story=useRef<HTMLDivElement>(null), optics=useRef<HTMLDivElement>(null), lines=useRef<(SVGLineElement|null)[]>([]);
  const control=useRef<ExhibitState>({progress:0,selected:-1,cursorX:0,cursorY:0,dragX:0,dragY:0});
  const drag=useRef<{x:number;y:number}|null>(null);
  const [active,setActive]=useState(0), [choice,setChoice]=useState<{chapter:number;index:number}|null>(null);
  const [routed,setRouted]=useState(0);
  const [capable,setCapable]=useState(false), [read,setRead]=useState(false),[failed,setFailed]=useState(false);
  const fail=useCallback(()=>setFailed(true),[]);
  const [visible,setVisible]=useState(true);
  const cinematic=capable&&!read&&!failed;
  const chapter=chapters[active];
  const selected=choice?.chapter===active?choice.index:-1;
  const highlight=selected>=0?selected:routed;
  useEffect(()=>{
    const query=matchMedia("(prefers-reduced-motion: reduce), (max-height: 600px)");
    const check=()=>setCapable(!query.matches && typeof WebGL2RenderingContext!=="undefined");
    check(); query.addEventListener("change",check);
    return ()=>query.removeEventListener("change",check);
  },[]);
  useLayoutEffect(()=>{
    if(!cinematic||!story.current) return;
    gsap.registerPlugin(ScrollTrigger);
    const state=control.current;
    let previous=-1, previousExpert=-1;
    const ctx=gsap.context(()=>{
      const timeline=gsap.timeline({scrollTrigger:{trigger:story.current,start:"top top",end:"bottom bottom",scrub:.28,invalidateOnRefresh:true}});
      timeline.fromTo(state,{progress:0},{progress:9,duration:9,ease:"none",onUpdate:()=>{
        const next=Math.round(state.progress);
        if(next!==previous){previous=next;setActive(next);}
        const expert=Math.max(0,Math.min(5,Math.floor((state.progress-3.5)*6)));
        if(next===4&&expert!==previousExpert){previousExpert=expert;setRouted(expert);}
      }});
    },story);
    const hash=decodeURI(location.hash.slice(1));
    if(chapters.some(c=>c.id===hash)) document.getElementById(hash)?.scrollIntoView({behavior:"instant"});
    return ()=>{ctx.revert(); gsap.killTweensOf(state);};
  },[cinematic]);
  useEffect(()=>{control.current.selected=active===4?highlight:selected;},[highlight,selected,active]);
  useEffect(()=>{
    const el=optics.current;
    if(!el) return;
    const observer=new IntersectionObserver(([entry])=>setVisible(entry.isIntersecting));
    observer.observe(el);
    return ()=>observer.disconnect();
  },[cinematic]);
  useLayoutEffect(()=>{
    const el=optics.current;
    if(!el) return;
    const sync=()=>{
      const bounds=el.getBoundingClientRect();
      el.querySelectorAll(".annotation").forEach((label,i)=>{
        const rect=label.getBoundingClientRect();
        lines.current[i]?.setAttribute("x1",String(((i%2?rect.left:rect.right)-bounds.left)*100/bounds.width));
      });
    };
    const observer=new ResizeObserver(sync);
    observer.observe(el); el.querySelectorAll(".annotation").forEach(label=>observer.observe(label));
    return ()=>observer.disconnect();
  },[active,cinematic]);
  const select=useCallback((index:number)=>setChoice({chapter:active,index}),[active]);
  const release=()=>{
    drag.current=null;
    gsap.to(control.current,{dragX:0,dragY:0,duration:.9,ease:"power2.out",overwrite:"auto"});
  };
  const page=String(active).padStart(2,"0");
  return <main id="main" className="atlas">
    <header className="atlas-nav"><Link href="/" aria-label="PharmaIntelligence home"><BrandLockup/></Link>
      <div className="nav-tools">{capable&&!failed&&<button onClick={()=>{setRead(v=>!v);window.scrollTo({top:0,behavior:"instant"});}} aria-label={read?"Switch to cinematic view":"Switch to reading view"} title={read?"Cinematic view":"Reading view"}>{read?<Orbit size={17}/>:<BookOpen size={17}/>}</button>}
      <Link href="/analysis">Launch Studio <ArrowUpRight size={15}/></Link></div>
    </header>
    {cinematic?<div ref={story} className="atlas-track">
      <div className="atlas-stage" data-chapter={active}>
        <div className="atlas-meta folio"><span><i/> BioFusion-MoE</span><span>Architecture atlas / <b>{page}</b></span></div>
        <div className="optics" ref={optics} onPointerMove={event=>{
          const rect=event.currentTarget.getBoundingClientRect(),s=control.current;
          s.cursorX=(event.clientX-rect.left)/rect.width*2-1;s.cursorY=(event.clientY-rect.top)/rect.height*2-1;
          if(drag.current){
            s.dragX=(event.clientX-drag.current.x)*.009; s.dragY=(event.clientY-drag.current.y)*.007;
          }
        }} onPointerDown={event=>{
          if((event.target as HTMLElement).tagName!=="CANVAS") return;
          gsap.killTweensOf(control.current,"dragX,dragY");drag.current={x:event.clientX,y:event.clientY};
          (event.target as HTMLElement).setPointerCapture(event.pointerId);
        }} onPointerUp={release} onPointerCancel={release} onPointerLeave={()=>{
          control.current.cursorX=0; control.current.cursorY=0;
        }}>
          <div className="stage-grid" aria-hidden="true"/>
          <div className="lens"><Scene visible={visible} control={control} lines={lines} onNode={select} onFailure={fail}/></div>
          <svg className="leaders" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">{chapter.notes.map(([name],i)=>{
            const y=(Math.floor(i/2)+1)*100/(Math.ceil(chapter.notes.length/2)+1);
            return <line key={name} ref={el=>{lines.current[i]=el;}} x1={i%2?77:23} y1={y} x2="50" y2="50" vectorEffect="non-scaling-stroke"/>;
          })}</svg>
          <div className="annotations" aria-label="Scientific annotations">{chapter.notes.map(([name],i)=><button key={name} className="annotation"
            aria-pressed={selected===i} data-lit={active===4&&highlight===i}
            style={{[i%2?"right":"left"]:"4%",top:`${(Math.floor(i/2)+1)*100/(Math.ceil(chapter.notes.length/2)+1)}%`}}
            onFocus={()=>select(i)} onMouseEnter={()=>select(i)} onClick={()=>select(i)}>
            <small>{String(i+1).padStart(2,"0")}</small> {name}
          </button>)}</div>
        </div>
        <section className="atlas-caption" key={active} aria-label={chapter.section}>
          <div><p className="folio"><span className="signal"/> {page} / {chapter.section}</p>
          {active===0?<h1>{chapter.title}<em>{chapter.italic}</em></h1>:<h2>{chapter.title}<em>{chapter.italic}</em></h2>}
          {(active===0||active===9)&&<Actions last={active===9}/>}
          {active===8&&<Tools/>}</div>
          <div className="caption-note"><p className="folio">{selected>=0?chapter.notes[selected][0]:"Field note"}</p>
          <p>{selected>=0?chapter.notes[selected][1]:chapter.text}</p>
          <small>Conceptual illustration · not inference data</small></div>
        </section>
        <div className="atlas-index"><a href={active===9?"#credits":`#${chapters[active+1].id}`}><ArrowDown size={14}/> Scroll to explore</a>
        <nav aria-label="Chapter index">{chapters.map((c,i)=><a key={c.id} href={`#${c.id}`} aria-current={active===i?"step":undefined} aria-label={c.section} title={c.section}/>)}</nav><span>{page} / 09</span></div>
      </div>
      {chapters.map((c,i)=><div className="atlas-marker" id={c.id} key={c.id} style={{top:`${i*10}%`}}/>)}
    </div>:<Reader/>}
    <footer id="credits" className="atlas-footer"><BrandLockup/><p>Computational research screening only. Not for clinical diagnosis, prescribing, regulatory decisions or replacement of laboratory experiments.</p><Link href="/analysis">Enter the studio ↗</Link></footer>
  </main>;
}
