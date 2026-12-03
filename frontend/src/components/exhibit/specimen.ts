import * as T from "three";
import {chamberGeometry, neuralTracts, opticalMaterial} from "./optics";
import {membraneCutaway} from "./membrane";

export type Quality="High"|"Balanced"|"Low";
const TAU=2*Math.PI;
const colors=["#a993ec","#c3b8ef","#9386df","#9dcddd","#c6a5df","#afa5d0","#9a9dbb"];
function pose(chapter:number,n:number){
  const a=(n-1)*TAU/6+.21,theta=(n-1)*TAU/4+.65;
  const position=new T.Vector3();
  let scale=1, tilt=0, yaw=0, roll=0;
  const place=(r:number,angle:number,s:number)=>{
    position.set(Math.cos(angle)*r,Math.sin(angle)*r*.65,.21*Math.sin(angle*2));scale=s;
  };
  if(chapter===2||chapter===3){
    const fused=chapter===3;
    if(n===0) scale=fused?.58:.18;
    else if(n<=4){place(fused?.62:1.23,theta,fused?.71:.61);roll=theta+.85;yaw=.42*Math.sin(theta);}
    else scale=.01;
  }else if(chapter===4||chapter===8){
    if(n===0)scale=.76;
    else {place(1.5,a,chapter===4?.31:.27+.08*(n%3));roll=a+.62;yaw=.5*Math.sin(a);}
  }else if(chapter===5){
    position.set(.31*Math.cos(a),.62-.17*n,.25*Math.sin(a));scale=n===0?.28:.09;
  }else if(chapter===6){
    position.set((Math.min(n,2)-1)*1.16,.13*Math.sin(n*2),.10*Math.cos(n));scale=n<3?.65:.005;
    roll=.3*n;yaw=.2*n;
  }else{
    // In the assembled state, four overlapping valves encircle an aperture.
    // Their changing normal directions produce reflections even in silhouette.
    const k=n===0?0:n-1;
    scale=[1.12,.95,.78,.70,.57,.24,.21][n]*(chapter===1?1.09:1);
    roll=[-.35,1.16,2.7,-1.47,.48,2.1,.45][n];tilt=.13+.42*Math.sin(k*1.73);
    yaw=[-.33,.55,-.84,.69,-.38,.55,-.75][n];
    position.set(.12*Math.cos(k*1.7),-.06*k+.12,.18-.10*n);
    if(chapter===7){position.z+=.18*n;roll+=.31*n;position.x+=.1*(n-3);}
  }
  return {position,scale,rot:new T.Quaternion().setFromEuler(new T.Euler(tilt,yaw,roll))};
}

export function createSpecimen(mobile:boolean){
  const root=new T.Group(),flow=neuralTracts(mobile);
  const nodes=colors.map((tint,i)=>{
    const group=new T.Group(),glass=opticalMaterial(tint);
    const full=chamberGeometry(i,mobile?50:78,mobile?16:24);
    const coarse=chamberGeometry(i,34,12);
    const shell=new T.Mesh(full,glass);
    const lining=new T.Mesh(coarse,new T.MeshPhysicalMaterial({color:i%2?"#70578f":"#493e85",
      metalness:.57,roughness:.24,clearcoat:1,iridescence:.5,emissive:tint,emissiveIntensity:.06}));
    lining.scale.set(.91,.89,.62);lining.position.z=-.035;
    group.add(shell,lining,flow.fibres[i]);root.add(group);
    return {group,glass,shell,lining,full,coarse};
  });
  const frames=Array.from({length:10},(_,c)=>nodes.map((_,n)=>pose(c,n)));
  root.add(flow.points);
  const membrane=membraneCutaway(mobile);root.add(membrane);
  const links=new T.BufferGeometry(), length=42,lanes=3,edges=6;
  const coords=new Float32Array(edges*lanes*(length-1)*6),phase=new Float32Array(coords.length/3);
  links.setAttribute("position",new T.BufferAttribute(coords,3).setUsage(T.DynamicDrawUsage));
  for(let i=0;i<phase.length;i++)phase[i]=(Math.floor(i/2)%(length-1)+i%2)/(length-1);
  links.setAttribute("phase",new T.BufferAttribute(phase,1));
  const edgeId=phase.map((_,i)=>Math.floor(i/(lanes*(length-1)*2)));
  links.setAttribute("edgeId",new T.BufferAttribute(edgeId,1));
  const light=new T.ShaderMaterial({transparent:true,depthWrite:false,blending:T.AdditiveBlending,
    uniforms:{time:flow.time,alpha:{value:0},selected:{value:-1}},
    vertexShader:`attribute float phase,edgeId;varying float u,id;void main(){u=phase;id=edgeId;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`uniform float time,alpha,selected;varying float u,id;void main(){float k=pow(.5+.5*cos(u*26.-time*2.),9.);float gain=abs(selected-id)<.1?1.8:1.;gl_FragColor=vec4(mix(vec3(.43,.42,.73),vec3(.81,.91,1.),k)*gain,alpha*(.31+.66*k));}`});
  const wires=new T.LineSegments(links,light);wires.frustumCulled=false;root.add(wires);
  const arcs=new T.Group();root.add(arcs);
  for(let k=0;k<3;k++){
    const pts=Array.from({length:128},(_,j)=>{
      const a=j/128*TAU;return new T.Vector3(1.2*Math.cos(a),.9*Math.sin(a),.32*Math.sin(2*a+k));
    });
    const arc=new T.LineLoop(new T.BufferGeometry().setFromPoints(pts),new T.LineBasicMaterial({color:k===1?"#e8a4ff":"#a6c8ed",transparent:true,opacity:.32}));
    arc.rotation.set(k*.32,k*.48,.3*k);arcs.add(arc);
  }
  let quality:Quality|undefined;
  function setQuality(next:Quality,dpr:number){
    flow.pixel.value=dpr;
    if(quality===next)return;
    quality=next;
    flow.setBudget(next==="High"?42000:next==="Balanced"?18000:4500);
    nodes.forEach(n=>{
      n.shell.geometry=next==="Low"?n.coarse:n.full;
      n.glass.transmission=next==="Low"?0:next==="Balanced"?.36:.72;
      n.glass.dispersion=next==="High"?.065:0;n.glass.needsUpdate=true;
    });
  }
  const v=new T.Vector3();
  function update(p:number,time:number,selected:number){
    const a=Math.floor(p),b=Math.min(9,a+1),t=T.MathUtils.smoothstep(p-a,0,1);
    const weight=(c:number)=>T.MathUtils.smoothstep(1-Math.abs(p-c),0,1);
    flow.time.value=time+p*1.4;
    nodes.forEach(({group,glass,lining},i)=>{
      const start=frames[a][i],end=frames[b][i];
      group.position.lerpVectors(start.position,end.position,t);
      group.position.y+=weight(5)*.17*Math.sin(time*.67+i);
      group.quaternion.slerpQuaternions(start.rot,end.rot,t);
      group.scale.setScalar(T.MathUtils.lerp(start.scale,end.scale,t)*(1+.008*Math.sin(time*.6)));
      group.visible=group.scale.x>.018;
      group.updateMatrix();flow.matrices[i].copy(group.matrix);
      glass.opacity=(quality==="Low"?.47:.78)-.33*weight(7);
      lining.material.emissiveIntensity=.055+(selected===i-1?.29*weight(4):0);
    });
    membrane.visible=Math.abs(5-p)<.99;membrane.scale.setScalar(weight(5));
    arcs.visible=Math.abs(7-p)<.99;arcs.scale.setScalar(weight(7));
    light.uniforms.alpha.value=Math.min(1,weight(2)*.6+weight(3)+weight(4)+weight(6)+weight(8)*.75);
    light.uniforms.selected.value=Math.abs(p-4)<.55?selected:-1;
    wires.visible=light.uniforms.alpha.value>.01;
    if(wires.visible){
      let index=0;
      for(let edge=0;edge<edges;edge++)for(let l=0;l<lanes;l++){
        const from=nodes[0].group.position,to=nodes[edge+1].group.position;
        for(let j=0;j<length-1;j++)for(let k=0;k<2;k++){
          const u=(j+k)/(length-1),bend=Math.sin(Math.PI*u)*(.26+.04*l);
          v.lerpVectors(from,to,u);
          if(edge===1)v.addScaledVector(nodes[1].group.position,weight(6)*(1-u)).addScaledVector(from,-weight(6)*(1-u));
          v.x+=bend*Math.cos(edge+u*4);v.y+=bend*Math.sin(edge+u*4);v.z+=bend;
          coords[index++]=v.x;coords[index++]=v.y;coords[index++]=v.z;
        }
      }
      links.attributes.position.needsUpdate=true;
    }
  }
  function dispose(){
    const resources=new Set<T.BufferGeometry|T.Material|T.Texture>([flow.map]);
    nodes.forEach(n=>{resources.add(n.full);resources.add(n.coarse);});
    root.traverse(o=>{
      if(o instanceof T.Mesh||o instanceof T.Line||o instanceof T.Points){
        resources.add(o.geometry);resources.add(o.material);
        if(o instanceof T.InstancedMesh)o.dispose();
      }
    });
    resources.forEach(r=>r.dispose());
  }
  return {root,nodes,membrane,update,setQuality,dispose};
}
