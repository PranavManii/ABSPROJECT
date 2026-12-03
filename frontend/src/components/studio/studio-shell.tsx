"use client";

import React, { useEffect, useRef,useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  History,
  Home,
  LineChart,
  Menu,
  MessageSquare,
  Settings2,
  Search,
  Sparkles,
  WifiOff,
  X,
} from "lucide-react";
import { BrandMark } from "@/components/brand-logo";
import { useWorkspace } from "@/lib/auth-context";
import { cn } from "@/lib/utils";

const NAV_GROUPS = [
  {
    label: "Research",
    items: [
      { href: "/analysis", label: "Molecular Analysis", icon: Sparkles },
      { href: "/predictions", label: "Prediction Results", icon: LineChart },
      { href: "/optimization", label: "Optimization", icon: FlaskConical },
    ],
  },
  {
    label:"Intelligence",
    items:[
      { href: "/assistant", label: "Research Assistant", icon: MessageSquare },
    ],
  },
  {
    label: "Workspace",
    items: [
      { href: "/history", label: "Analysis History", icon: History },
      { href: "/advanced", label: "Advanced Research", icon: Activity },
      { href: "/settings", label: "Settings", icon: Settings2 },
    ],
  },
];

const TITLES: Record<string, string> = {
  "/analysis": "Molecular Analysis",
  "/predictions": "Prediction Results",
  "/optimization": "Molecular Optimization",
  "/assistant": "Research Assistant",
  "/history": "Analysis History",
  "/advanced": "Advanced Research",
  "/settings": "Settings",
};

function SidebarContent({
  collapsed,
  onNavigate,
}: {
  collapsed: boolean;
  onNavigate?: () => void;
}) {
  const pathname = usePathname();

  return (
    <div className="flex h-full flex-col">
      <div
        className={cn(
          "flex h-16 shrink-0 items-center gap-2.5 border-b border-border px-4",
          collapsed && "justify-center px-2",
        )}
      >
        <Link href="/" className="flex items-center gap-2.5" aria-label="PharmaIntelligence home">
          <BrandMark className="size-8 shrink-0" />
          {!collapsed && (
            <span className="text-[13.5px] font-semibold tracking-[-0.02em] text-ink">
              Pharma<span className="text-ink-soft">Intelligence</span>
            </span>
          )}
        </Link>
      </div>

      <nav className="flex-1 overflow-y-auto px-2.5 py-4 no-scrollbar" aria-label="Workspace">
        {NAV_GROUPS.map((group) => (
          <div key={group.label} className="mb-5">
            {!collapsed && (
              <p className="mb-1.5 px-2.5 text-[12px] font-semibold uppercase tracking-[0.16em] text-ink-faint">
                {group.label}
              </p>
            )}
            <ul className="space-y-0.5">
              {group.items.map((item) => {
                const active =
                  pathname === item.href || pathname.startsWith(`${item.href}/`);
                return (
                  <li key={item.href}>
                    <Link
                      href={item.href}
                      aria-label={item.label}
                      onClick={onNavigate}
                      title={collapsed ? item.label : undefined}
                      aria-current={active ? "page" : undefined}
                      className={cn(
                        "group relative flex items-center gap-2.5 rounded-xl px-2.5 py-2 text-[12.5px] font-medium transition-colors",
                        collapsed && "justify-center px-0",
                        active
                          ? "bg-brand/[0.08] text-brand"
                          : "text-ink-soft hover:bg-muted hover:text-ink",
                      )}
                    >
                      {active && !collapsed && (
                        <span className="absolute left-0 top-1/2 h-4 w-[2px] -translate-y-1/2 rounded-r-full bg-brand" />
                      )}
                      <item.icon className="size-4 shrink-0" />
                      {!collapsed && <span className="truncate">{item.label}</span>}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <div className={cn("border-t border-border p-3", collapsed && "px-2")}>
        <Link
          href="/"
          aria-label="Return to architecture atlas"
          className={cn(
            "flex items-center gap-2 rounded-xl px-2.5 py-2 text-[12px] font-medium text-ink-soft transition-colors hover:bg-muted hover:text-ink",
            collapsed && "justify-center px-0",
          )}
        >
          <Home className="size-3.5 shrink-0" />
          {!collapsed && (
            <>
              Architecture atlas
              <ArrowUpRight className="ml-auto size-3.5" />
            </>
          )}
        </Link>
      </div>
    </div>
  );
}

export function StudioShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const {
    models,
    activeModelId,
    connectionError,
    retryConnection,
  } = useWorkspace();

  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const palette=useRef<HTMLDialogElement>(null), drawer=useRef<HTMLDialogElement>(null);
  const [search,setSearch]=useState("");
  useEffect(()=>{
    const handle=(e:KeyboardEvent)=>{if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="k"){e.preventDefault();setSearch("");palette.current?.showModal();}};
    window.addEventListener("keydown",handle);return ()=>window.removeEventListener("keydown",handle);
  },[]);
  useEffect(()=>{if(mobileOpen)drawer.current?.showModal();},[mobileOpen]);

  useEffect(() => {
    const saved = localStorage.getItem("pi_sidebar_collapsed");
    // Restoring a persisted UI preference after mount avoids an SSR hydration mismatch.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (saved === "1") setCollapsed(true);
  }, []);

  const toggleCollapsed = () => {
    setCollapsed((value) => {
      localStorage.setItem("pi_sidebar_collapsed", value ? "0" : "1");
      return !value;
    });
  };

  const activeModel = models.find((m) => m.id === activeModelId);
  const title = TITLES[pathname] ?? "Research Studio";

  return (
    <div
      className="studio-frame"
      style={{ ["--sb-w" as string]: collapsed ? "58px" : "204px" }}
    >
      {/* Desktop sidebar */}
      <aside
        className="lab-rail fixed z-40 hidden transition-[width] duration-300 lg:block"
        style={{ width: "var(--sb-w)" }}
      >
        <SidebarContent collapsed={collapsed} />
        <button
          type="button"
          onClick={toggleCollapsed}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className="absolute -right-3 top-20 z-10 flex size-6 items-center justify-center rounded-full border border-border bg-surface text-ink-soft shadow-sm transition-colors hover:text-ink"
        >
          {collapsed ? <ChevronRight className="size-3.5" /> : <ChevronLeft className="size-3.5" />}
        </button>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <dialog ref={drawer} aria-label="Studio navigation" onClose={()=>setMobileOpen(false)} className="lab-drawer">
          <button
            type="button"
            className="absolute inset-0 bg-black/25 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
            aria-label="Close menu"
          />
          <div className="absolute inset-y-0 left-0 w-[270px] border-r border-border bg-card shadow-2xl">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 z-10 flex size-8 items-center justify-center rounded-full bg-muted text-ink-soft"
              aria-label="Close menu"
            >
              <X className="size-4" />
            </button>
            <SidebarContent collapsed={false} onNavigate={() => setMobileOpen(false)} />
          </div>
        </dialog>
      )}
      <dialog ref={palette} className="lab-palette" aria-label="Search studio tools">
        <header className="flex items-center gap-2"><Search size={16}/><input autoFocus placeholder="Find a research tool…" aria-label="Find a research tool" value={search} onChange={e=>setSearch(e.target.value)}/><button onClick={()=>palette.current?.close()} aria-label="Close search"><X size={16}/></button></header>
        <nav>{NAV_GROUPS.flatMap(g=>g.items).filter(item=>item.label.toLowerCase().includes(search.toLowerCase())).map(item=><Link key={item.href} href={item.href} onClick={()=>palette.current?.close()}><item.icon size={15}/>{item.label}</Link>)}</nav>
      </dialog>

      <div className="lab-shell transition-[padding] duration-300">
        {/* Top bar */}
        <header className="lab-command sticky z-30">
          <div className="flex min-h-12 items-center gap-2 px-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="flex size-9 items-center justify-center rounded-xl border border-border bg-surface text-ink-soft lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="size-4" />
            </button>

            <div className="min-w-0">
              <p className="truncate text-[13px] font-semibold tracking-[-0.01em] text-ink">
                {title}
              </p>
              <p className="hidden text-[12px] text-ink-faint sm:block">
                Research Studio
              </p>
            </div>

            <div className="ml-auto flex items-center gap-2">
              <button className="hidden sm:inline-flex text-ink-soft p-2" aria-label="Search studio tools" title="Find a tool (⌘/Ctrl K)" onClick={()=>{setSearch("");palette.current?.showModal();}}><Search size={15}/></button>
            </div>
          </div>
        </header>

        <main id="main" className="mx-auto w-full max-w-[1540px] px-4 py-5 sm:px-6">
          {connectionError && (
            <div className="mb-5 flex flex-col gap-3 rounded-2xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-[12.5px] text-amber-300 sm:flex-row sm:items-center sm:justify-between">
              <span className="flex items-start gap-2">
                <WifiOff className="mt-0.5 size-4 shrink-0" />
                {connectionError}
              </span>
              <button
                type="button"
                onClick={retryConnection}
                className="shrink-0 rounded-lg border border-amber-400/30 bg-surface px-2.5 py-1.5 text-[12px] font-medium transition-colors hover:bg-surface"
              >
                Retry connection
              </button>
            </div>
          )}
          <div key={pathname} className="lab-sheet">{children}</div>
        </main>

        <footer className="mx-auto flex w-full max-w-[1240px] flex-col gap-2 border-t border-border px-4 py-5 text-[12px] text-ink-faint sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <p>
            Computational research screening platform — not for clinical
            diagnosis or replacement of laboratory experiments.
          </p>
          <p className="flex items-center gap-2">
            {activeModel ? `${activeModel.name} v${activeModel.version} · ${activeModel.stage}` : "No active model"}
          </p>
        </footer>
      </div>
    </div>
  );
}
