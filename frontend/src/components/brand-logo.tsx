export function BrandMark({className="size-8"}:{className?:string}){
  return <svg className={className} viewBox="0 0 36 36" aria-hidden="true" fill="none">
    <path d="m18 2 14 8v16l-14 8-14-8V10Z" fill="#211a37" stroke="#a692d1"/>
    <path d="m10 22 8-15 8 15-8 6z" stroke="#d6c5ff" strokeWidth="1.5"/>
    <path d="m10 22 8-5 8 5m-8-15v21" stroke="#ad8aff" strokeWidth="1.2"/>
  </svg>;
}
export function BrandLockup(){
  return <span className="inline-flex items-center gap-2 text-sm font-semibold tracking-tight"><BrandMark/>PharmaIntelligence</span>;
}
