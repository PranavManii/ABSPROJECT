import * as T from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

/** Clipped section through a corrugated bilayer. Annular exclusions leave
 * room for bundles of membrane-spanning helices, rather than overlaying them. */
export function membraneCutaway(mobile:boolean){
  const root=new T.Group(), heads:T.Matrix4[]=[],chains:T.Matrix4[]=[];
  const spacing=mobile?.15:.105;
  const centers=[[-.74,.1],[.63,-.05]];
  const pose=new T.Object3D();
  for(let r=0;r<Math.ceil(1.6/spacing);r++)for(let c=0;c<Math.ceil(3.6/spacing);c++){
    const x=-1.8+(c+(r%2)*.5)*spacing,z=-.8+r*spacing;
    if(x*x/3.2+z*z/.65>1||centers.some(([a,b])=>Math.hypot(x-a,z-b)<.22)) continue;
    const height=.18*Math.sin(x*1.8+z*.8)+.10*Math.cos(z*3.1-x);
    for(const side of [-1,1]){
      pose.position.set(x,height+side*.25,z);
      pose.scale.set(spacing*.49,spacing*.40,spacing*.47);
      pose.rotation.set(.13*x,0,.24*Math.cos(x*1.8));
      pose.updateMatrix();heads.push(pose.matrix.clone());
      for(const fork of [-1,1]){
        pose.position.set(x+fork*spacing*.16,height,z);
        pose.rotation.set(side<0?Math.PI:0,.2*x+fork*.4,fork*.08);
        pose.scale.setScalar(1);pose.updateMatrix();chains.push(pose.matrix.clone());
      }
    }
  }
  function batch(geometry:T.BufferGeometry,mat:T.Material,poses:T.Matrix4[]){
    const mesh=new T.InstancedMesh(geometry,mat,poses.length);poses.forEach((m,i)=>mesh.setMatrixAt(i,m));root.add(mesh);
  }
  batch(new T.SphereGeometry(1,8,5),new T.MeshPhysicalMaterial({color:"#ab9abd",metalness:.16,roughness:.3,clearcoat:.6}),heads);
  const tail=new T.CatmullRomCurve3([[0,.23,0],[.006,.16,.006],[-.013,.11,.016],[.005,.045,.024],[.012,.018,.018]].map(([x,y,z])=>new T.Vector3(x,y,z)));
  batch(new T.TubeGeometry(tail,5,.013,4,false),new T.MeshStandardMaterial({color:"#746b9c",roughness:.42}),chains);
  const helices:T.BufferGeometry[]=[];
  for(const [x,z] of centers) for(let j=0;j<6;j++){
    const angle=j*Math.PI/3;
    const knots=Array.from({length:90},(_,i)=>{
      const t=i/89,a=t*Math.PI*9,flare=.13+.06*Math.pow(Math.abs(t*2-1),2);
      return new T.Vector3(x+Math.cos(angle)*flare+.049*Math.cos(a),t*.82-.41+.15*Math.sin(x*2),z+Math.sin(angle)*flare+.049*Math.sin(a));
    });
    helices.push(new T.TubeGeometry(new T.CatmullRomCurve3(knots),80,.034,6,false));
  }
  const merged=mergeGeometries(helices);
  root.add(new T.Mesh(merged,new T.MeshPhysicalMaterial({color:"#d79fa9",metalness:.2,roughness:.29,clearcoat:.65})));
  helices.forEach(g=>g.dispose());
  root.rotation.set(.48,-.2,-.05);
  return root;
}
