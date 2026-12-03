"use client";
import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Expand, Box } from "lucide-react";
import { explainabilityApi,moleculesApi,type PredictionResponse } from "@/lib/api";
import { useWorkspace } from "@/lib/auth-context";
const Canvas=dynamic(()=>import("./conformer-canvas"),{ssr:false,loading:()=> <p className="conformer-canvas p-5">Preparing renderer…</p>});
const properties=[
  ["MolWt","Weight","Da","Molecular weight"],["MolLogP","LogP","","Octanol–water partition coefficient"],
  ["TPSA","Polar area","Å²","Topological polar surface area"],["FormalCharge","Charge","e","Net formal charge"],
  ["NumHDonors","H donors","","Hydrogen bond donors"],["NumHAcceptors","H acceptors","","Hydrogen bond acceptors"],
  ["NumRotatableBonds","Rotors","","Rotatable bonds"],["QED","QED","","Quantitative estimate of drug-likeness"],
];
export function StructurePane({smiles,name,count=3,prediction,standardized}:{smiles:string;name:string;count?:number;prediction?:PredictionResponse|null;standardized?:string}){
  const {user}=useWorkspace();
  const [settled,setSettled]=useState(smiles);
  useEffect(()=>{const timer=setTimeout(()=>setSettled(smiles),550);return ()=>clearTimeout(timer);},[smiles]);
  const ready=settled===smiles && !!smiles.trim();
  const preview=useQuery({queryKey:["structure-preview",user?.id,settled.trim(),count],queryFn:({signal})=>moleculesApi.preview(settled.trim(),count,signal),enabled:ready&&!!user,staleTime:300000,retry:false});
  const data=ready?preview.data:undefined;
  const [index,setIndex]=useState(0),[mapping,setMapping]=useState(false);
  const root=useRef<HTMLElement>(null);
  const explanations=useQuery({queryKey:["viewer-attribution",prediction?.id],enabled:!!prediction&&!!data&&mapping&&data.standardized_smiles===standardized,staleTime:Infinity,retry:false,
    queryFn:()=>explainabilityApi.explain({project_id:prediction!.project_id,model_id:prediction!.model_id,molecule_id:prediction!.molecule_id,prediction_id:prediction!.id,target:"hia_prob",include_shap:false,include_counterfactuals:false})});
  const conf=data?.conformers[index]??data?.conformers[0];
  const sdf=conf?.sdf_block;
  return <section ref={root} className="structure-pane panel" aria-label="Molecular structure inspector">
    <header><div><p className="folio text-brand"><Box size={12}/> Structure inspector</p><h2>{name||data?.molecular_formula||"Custom compound"}</h2></div>
      <button aria-label="Toggle viewer fullscreen" onClick={()=>{if(document.fullscreenElement)void document.exitFullscreen();else void root.current?.requestFullscreen?.();}}><Expand size={16}/></button>
    </header>
    {sdf?<Canvas sdf={sdf} scores={mapping&&data?.standardized_smiles===standardized?explanations.data?.atom_attributions_json:undefined}/>:
      <div className="structure-state" role="status">{!smiles.trim()?"Enter a molecule to inspect its geometry.":ready&&preview.error?<><b>Structure unavailable</b><span>{preview.error.message}</span><button onClick={()=>void preview.refetch()}>Retry preview</button></>:data?"No 3D conformer available. Calculated properties are shown below.":"Preparing the conformer ensemble…"}</div>}
    {data&&<div className="structure-detail">
      <div className="viewer-tools">{sdf&&<>
        <select aria-label="Conformer" value={data.conformers.indexOf(conf!)} onChange={e=>setIndex(Number(e.target.value))}>{data.conformers.map((c,i)=><option key={i} value={i}>Conformer {i+1} / {data.conformers.length}</option>)}</select>
        <a href={`data:chemical/x-mdl-sdfile;charset=utf-8,${encodeURIComponent(sdf+"\n$$$$\n")}`} download={`${name||"compound"}-${(conf?.rank??0)+1}.sdf`}>Download SDF ↓</a></>}
        {prediction&&data.standardized_smiles===standardized&&<button aria-pressed={mapping} onClick={()=>setMapping(!mapping)}>HIA attribution</button>}
      </div>
      {mapping&&prediction&&<p className="viewer-note">{explanations.isFetching?"Computing atom attributions…":explanations.error?explanations.error.message:"Normalized HIA contribution: cyan negative · gray zero · rose positive."}</p>}
      <p className="viewer-note">RDKit ETKDGv3 · computational geometry in vacuum, not an experimental structure.</p>
      <div className="structure-formula"><strong>{data.molecular_formula}</strong><span>Standardized compound</span></div>
      <dl>{properties.map(([key,label,unit,tip])=><div key={key} title={tip}><dt>{label}</dt><dd>{data.descriptors[key]?.toLocaleString(undefined,{maximumFractionDigits:2})??"—"} {unit}</dd></div>)}</dl>
    </div>}
  </section>;
}
