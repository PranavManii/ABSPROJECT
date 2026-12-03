"use client";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Environment, Lightformer } from "@react-three/drei";
import { Component, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ReactNode, RefObject } from "react";
import * as T from "three";
import { createSpecimen,type Quality } from "./specimen";

export interface ExhibitState {
  progress:number; selected:number; cursorX:number; cursorY:number; dragX:number; dragY:number;
}
interface SceneProps {
  visible:boolean;
  control:RefObject<ExhibitState>;
  lines:RefObject<(SVGLineElement|null)[]>;
  onNode:(index:number)=>void;
  onFailure:()=>void;
}
function Instrument({control,lines,onNode,onFailure,mobile}:SceneProps & {mobile:boolean}){
  const host=useRef<T.Group>(null);
  const model=useRef<ReturnType<typeof createSpecimen>|null>(null);
  const gl=useThree(s=>s.gl);
  const setDpr=useThree(s=>s.setDpr);
  const performance=useRef({elapsed:0,frames:0,good:0,tier:mobile?0:1,framesSeen:0});
  const scratch=useMemo(()=>({point:new T.Vector3(),rotation:new T.Quaternion(),euler:new T.Euler()}),[]);
  useLayoutEffect(()=>{
    const parent=host.current!;
    const m=createSpecimen(mobile);
    model.current=m; parent.add(m.root);
    return ()=>{parent.remove(m.root); m.dispose(); model.current=null;};
  },[mobile]);
  useEffect(()=>{
    const canvas=gl.domElement;
    canvas.addEventListener("webglcontextlost",onFailure);
    return ()=>canvas.removeEventListener("webglcontextlost",onFailure);
  },[gl,onFailure]);
  useFrame(({camera,clock,size,gl},dt)=>{
    const m=model.current;
    if(!m) return;
    const s=control.current, p=s.progress;
    const perf=performance.current;
    const tiers:Quality[]=["Low","Balanced","High"];
    perf.elapsed+=dt;perf.frames++;perf.framesSeen++;
    if(perf.elapsed>1.6){
      const ms=perf.elapsed*1000/perf.frames;
      gl.domElement.dataset.renderStats=JSON.stringify({quality:tiers[perf.tier],frameMs:+ms.toFixed(1),
        calls:gl.info.render.calls,triangles:gl.info.render.triangles,geometries:gl.info.memory.geometries,textures:gl.info.memory.textures});
      perf.good=ms<18.5?perf.good+1:0;
      const next=ms>26?Math.max(0,perf.tier-1):perf.good>=3?Math.min(mobile?1:2,perf.tier+1):perf.tier;
      if(next!==perf.tier){perf.tier=next;perf.good=0;setDpr(Math.min(devicePixelRatio,[.8,1.15,1.65][next]));}
      perf.elapsed=0;perf.frames=0;
    }
    gl.info.reset();
    m.setQuality(tiers[perf.tier],gl.getPixelRatio());
    m.update(p,clock.elapsedTime,s.selected);
    const rot=scratch.euler.set(.14+.22*Math.sin(p*.9)+s.cursorY*.09+s.dragY,
      .28*Math.sin(clock.elapsedTime*.19)+.52*Math.sin(p*.82)+s.cursorX*.14+s.dragX,.15+.12*Math.sin(p*1.4));
    m.root.quaternion.slerp(scratch.rotation.setFromEuler(rot),1-Math.exp(-9*dt));
    const wide=size.width/size.height;
    camera.position.set(.21*Math.sin(p*.62),.15*Math.cos(p*.83),
      (4.98+.20*Math.cos(p*.7)+.35*Math.max(0,p-8))/Math.min(1,wide/1.35));
    camera.lookAt(0,0,0); camera.updateMatrixWorld(); m.root.updateMatrixWorld();
    gl.toneMappingExposure=1.03+.12*Math.sin(p*.78);
    lines.current.forEach((line,i)=>{
      if(!line) return;
      const chapter=Math.round(p);
      const node=chapter===6?i:[0,2,4,7,8].includes(chapter)?i+1:0;
      const point=scratch.point.set(0,0,0);
      if(node===0 && chapter!==6) point.set(i%2===0?-.66:.66,.45-Math.floor(i/2)*.6,.35);
      if(chapter===5){
        point.set(i?.63:-1.15,.22,i?-.05:.34);
        m.membrane.localToWorld(point);
      }else{
        m.nodes[node].group.localToWorld(point);
      }
      point.project(camera);
      line.setAttribute("x2",String((point.x+1)*50));
      line.setAttribute("y2",String((1-point.y)*50));
    });
  });
  return <group ref={host} onClick={event=>{
    if(Math.round(control.current.progress)!==4 || event.delta>4 || !model.current) return;
    const index=model.current.nodes.findIndex(n=>event.object.parent===n.group);
    if(index>0) onNode(index-1);
  }}/>;
}
class RenderGuard extends Component<{children:ReactNode;onFailure:()=>void},{failed:boolean}> {
  state={failed:false};
  static getDerivedStateFromError(){return {failed:true};}
  componentDidCatch(){this.props.onFailure();}
  render(){return this.state.failed?null:this.props.children;}
}
export default function Scene(props:SceneProps){
  const [mobile]=useState(()=>matchMedia("(max-width: 760px)").matches);
  const [awake,setAwake]=useState(()=>!document.hidden);
  useEffect(()=>{const sync=()=>setAwake(!document.hidden);document.addEventListener("visibilitychange",sync);return ()=>document.removeEventListener("visibilitychange",sync);},[]);
  return <RenderGuard onFailure={props.onFailure}><Canvas frameloop={props.visible&&awake?"always":"never"} camera={{fov:37,near:.1,far:40}}
    dpr={Math.min(devicePixelRatio,mobile?.8:1.15)} onCreated={({gl})=>{gl.info.autoReset=false;}} gl={{alpha:true,antialias:!mobile,powerPreference:"high-performance",toneMapping:T.ACESFilmicToneMapping}}
    fallback={<span>Interactive rendering unavailable.</span>}>
    <ambientLight intensity={.38}/>
    <directionalLight position={[-2,3,4]} intensity={2.1} color="#dde5ff"/>
    <pointLight position={[1,1,-1]} intensity={7} color="#ae83ed"/>
    <directionalLight position={[3,-1,2]} intensity={.8} color="#95dbe3"/>
    <Environment resolution={mobile?64:128} frames={1}>
      <Lightformer intensity={3} color="#dde5ff" position={[0,2,-3]} scale={[5,.4,1]}/>
      <Lightformer intensity={6} color="#e4dcea" position={[-3,2,1]} rotation-y={Math.PI/2} scale={[1.5,5,1]}/>
      <Lightformer intensity={4} color="#67e8f9" position={[4,-1,0]} rotation-y={-Math.PI/2} scale={[.55,3,1]}/>
      <Lightformer intensity={3} color="#e8a4ff" position={[0,-4,0]} rotation-x={-Math.PI/2} scale={[4,2,1]}/>
    </Environment>
    <Instrument {...props} mobile={mobile}/>
  </Canvas></RenderGuard>;
}
