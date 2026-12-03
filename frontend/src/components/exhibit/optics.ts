import * as T from "three";

const TAU=Math.PI*2;
const signedPow=(x:number,p:number)=>Math.sign(x)*Math.pow(Math.abs(x),p);

/** A swept optical lamina with a beveled lenticular section. Its spine winds
 * around an open aperture; neither the core nor its chambers start as spheres. */
export function lamina(t:number,u:number,family:number,depth=1){
  const phase=family*.19;
  const theta=-2.35+t*(5.12+.13*Math.cos(phase))+.18*Math.sin(t*TAU+phase);
  const broad=Math.pow(Math.max(0,Math.sin(Math.PI*t)),.64);
  const radius=.49+.26*t+.105*Math.sin(2*theta+.4);
  const sweep=.24*Math.sin(theta*1.2+.5)+.16*(t-.5);
  const roll=.48*Math.sin(theta+phase)+.65*t;
  const a=TAU*u, ridge=.015*Math.cos(6*a)*broad;
  const lateral=(.018+.34*broad)*signedPow(Math.cos(a),.83)*depth;
  // Two optically polished, oblique cut faces cross the curved back.
  const crown=Math.min(signedPow(Math.sin(a),.74),.76+.13*Math.sin(theta)+.18*Math.cos(a),
    .83-.26*Math.cos(a+phase));
  const normal=(.012+.25*broad)*crown*depth+ridge;
  const radial=radius+lateral*Math.cos(roll)-normal*Math.sin(roll);
  return new T.Vector3(1.12*radial*Math.cos(theta)+.12*Math.sin(theta*2),
    1.08*radial*Math.sin(theta),sweep+lateral*Math.sin(roll)+normal*Math.cos(roll));
}

export function chamberGeometry(family:number,segments:number,sides:number){
  const positions:number[]=[],indices:number[]=[];
  for(let j=0;j<=segments;j++)for(let k=0;k<sides;k++){
    const p=lamina(j/segments,k/sides,family);
    positions.push(p.x,p.y,p.z);
    if(j===segments) continue;
    const a=j*sides+k,b=j*sides+(k+1)%sides,c=a+sides,d=b+sides;
    indices.push(a,c,b,b,c,d);
  }
  for(let k=1;k<sides-1;k++) {
    const end=segments*sides;indices.push(0,k,k+1,end,end+k+1,end+k);
  }
  const g=new T.BufferGeometry();
  g.setAttribute("position",new T.Float32BufferAttribute(positions,3));g.setIndex(indices);g.computeVertexNormals();
  return g;
}

export function opticalMaterial(color:string){
  return new T.MeshPhysicalMaterial({color,ior:1.49,roughness:.135,metalness:.08,
    clearcoat:1,clearcoatRoughness:.09,iridescence:.28,iridescenceIOR:1.32,
    thickness:.55,attenuationColor:new T.Color("#9581ce"),attenuationDistance:1.8,
    transmission:.67,dispersion:.075,transparent:true,opacity:.78,depthWrite:false,side:T.DoubleSide});
}

// A sampled spline atlas is shared by the fibre geometry and point shader.
// Each row is a distinct vessel. Changing density never re-seeds its paths.
export function neuralTracts(mobile:boolean){
  const nodes=7, vessels=36, steps=64,rows=nodes*vessels;
  const samples=new Float32Array(steps*rows*4);
  const lines=Array.from({length:nodes},()=>({positions:[] as number[],phases:[] as number[]}));
  for(let n=0;n<nodes;n++)for(let b=0;b<vessels;b++){
    const row=n*vessels+b, data=lines[n],bundle=Math.floor(b/6),lane=b%6;
    const controls=Array.from({length:13},(_,j)=>{
      const t=.025+.95*j/12;
      const branch=.095*Math.sin((t*1.5+bundle*.16)*Math.PI)*Math.sin(t*Math.PI);
      // Sequence: transverse stacked bands. Graph: splitting bundles.
      // Spatial: paired helices. Descriptor: parallel longitudinal lanes.
      if(n===1)return lamina(.08+.84*b/36+.021*Math.sin(t*TAU),t,n,.93);
      const winding=n===3?.74*t:n===2?branch*2:n===4?0:branch;
      const u=bundle/6+lane*.013+winding+.045*Math.sin(t*Math.PI*(1+n%4)+n);
      return lamina(t,u,n,bundle%3===0?.54:.965);
    });
    const path=new T.CatmullRomCurve3(controls);
    for(let j=0;j<steps;j++){
      const t=j/(steps-1),point=path.getPoint(t),i=(row*steps+j)*4;
      samples.set([point.x,point.y,point.z,1],i);
      // A thin ribbon instead of implementation-dependent WebGL line widths.
      const tangent=path.getTangent(t),side=tangent.cross(new T.Vector3(.1,.3,1)).normalize().multiplyScalar(b%6===0?.0028:.0012);
      for(const sign of [-1,1]){
        data.positions.push(point.x+sign*side.x,point.y+sign*side.y,point.z+sign*side.z);
        data.phases.push(t+b*.13);
      }
    }
  }
  const time={value:0};
  const trace=new T.ShaderMaterial({transparent:true,depthWrite:false,side:T.DoubleSide,blending:T.AdditiveBlending,uniforms:{time},
    vertexShader:`attribute float phase;varying float v;void main(){v=phase;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`uniform float time;varying float v;void main(){float p=pow(.5+.5*cos(15.*v-time*1.5),10.);gl_FragColor=vec4(mix(vec3(.45,.38,.78),vec3(.89,.84,1.),p),.28+.68*p);}`});
  const fibres=lines.map(({positions,phases})=>{
    const indices:number[]=[];
    for(let b=0;b<vessels;b++)for(let j=0;j<steps-1;j++){const i=(b*steps+j)*2;indices.push(i,i+1,i+2,i+1,i+3,i+2);}
    const g=new T.BufferGeometry();g.setAttribute("position",new T.Float32BufferAttribute(positions,3));
    g.setAttribute("phase",new T.Float32BufferAttribute(phases,1));g.setIndex(indices);
    return new T.Mesh(g,trace);
  });
  const map=new T.DataTexture(samples,steps,rows,T.RGBAFormat,T.FloatType);map.needsUpdate=true;
  const budget=mobile?8000:42000, seed=new Float32Array(budget*3);
  for(let i=0;i<budget;i++)seed.set([(i*137)%rows,(i*.618033989)%1,(i*.41421356)%1],i*3);
  const g=new T.BufferGeometry();g.setAttribute("position",new T.BufferAttribute(seed,3));
  const matrices=Array.from({length:nodes},()=>new T.Matrix4());
  const shader=new T.ShaderMaterial({transparent:true,depthWrite:false,blending:T.AdditiveBlending,
    uniforms:{field:{value:map},pose:{value:matrices},time,pixel:{value:1}},
    vertexShader:`uniform sampler2D field;uniform mat4 pose[7];uniform float time,pixel;varying float tint,depth;
      void main(){float row=position.x;int n=int(row/36.);float v=(row+.5)/252.;
        float u=fract(position.y+time*(.025+mod(row,5.)*.002))*63.;
        vec3 a=texture2D(field,vec2((floor(u)+.5)/64.,v)).xyz;
        vec3 b=texture2D(field,vec2((min(63.,floor(u)+1.)+.5)/64.,v)).xyz;
        vec3 p=mix(a,b,fract(u));p.z+=.012*sin(u*.2+position.z*23.);
        vec4 eye=modelViewMatrix*pose[n]*vec4(p,1.);
        tint=position.z;depth=clamp(4./-eye.z,.45,1.2);
        gl_PointSize=clamp((.65+pow(tint,6.)*2.4)*pixel*depth*length(pose[n][0].xyz),.6,4.5);
        gl_Position=projectionMatrix*eye;}`,
    fragmentShader:`varying float tint,depth;void main(){float d=length(gl_PointCoord-.5)*2.;if(d>1.)discard;
        vec3 c=mix(vec3(.29,.35,.68),vec3(.86,.77,.97),tint);
        gl_FragColor=vec4(c,(1.-d*d)*(.12+.5*pow(tint,3.))*depth);}`});
  const points=new T.Points(g,shader);points.frustumCulled=false;points.renderOrder=5;
  return {points,matrices,fibres,time,map,pixel:shader.uniforms.pixel,setBudget:(n:number)=>g.setDrawRange(0,Math.min(n,budget))};
}
