import { useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, Pause, Play, Zap } from 'lucide-react';
import { PcbViewer3D, type DcBoardData, type PcbDesignData } from './PcbViewer3D';
import { ArchitectureDiagram } from './ArchitectureDiagram';

interface PcbGeneration {
  gen: number;
  iteration: number;
  trace_count: number;
  label: string;
  title: string;
  change: string;
  passed: boolean;
  score: number;
  reason: string;
  glb_url: string;
  svg_url: string;
  board_mm: string;
  efficiency_pct: number;
  loss_w: number;
  saved_w_per_board: number;
  l_par_nh: number;
  ripple_mv: number;
  v_sw_peak_v: number;
  transient_drop_mv: number;
  drc_violations: number;
  design: PcbDesignData;
}

interface EvolutionResponse {
  spec: {
    name: string;
    vin_v: number;
    vout_v: number;
    i_load_a: number;
    p_out_w: number;
  };
  dc_board: DcBoardData | null;
  generations: PcbGeneration[];
}

const FLEET_UNITS = 10_000;
const KWH_RATE = 0.15;
const HOURS_PER_YEAR = 8760;

/** Smoothly interpolates numeric readouts with ease-out so evolution deltas feel alive. */
function useAnimatedNumber(target: number, durationMs = 420): number {
  const [display, setDisplay] = useState(target);
  const fromRef = useRef(target);
  const rafRef = useRef(0);

  useEffect(() => {
    const start = performance.now();
    const from = fromRef.current;
    const diff = target - from;
    if (Math.abs(diff) < 1e-4) {
      setDisplay(target);
      fromRef.current = target;
      return;
    }

    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - p, 3);
      const val = from + diff * eased;
      setDisplay(val);
      fromRef.current = val;
      if (p < 1) rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [target, durationMs]);

  return display;
}

function Stat({
  label,
  value,
  sub,
  tone = 'ink',
}: {
  label: string;
  value: string;
  sub: string;
  tone?: 'ink' | 'pass' | 'fail';
}) {
  const color =
    tone === 'pass' ? 'text-pass' : tone === 'fail' ? 'text-fail' : 'text-ink';
  return (
    <div className="py-1">
      <div className="text-[11px] uppercase tracking-wider text-muted font-medium">{label}</div>
      <div className={`font-mono-tech text-2xl font-semibold mt-0.5 tabular-nums ${color}`}>{value}</div>
      <div className="text-[11px] text-muted mt-0.5 font-mono-tech">{sub}</div>
    </div>
  );
}

export default function App() {
  const [data, setData] = useState<EvolutionResponse | null>(null);
  const [tab, setTab] = useState<'pcb' | 'arch'>('pcb');
  const [viewMode, setViewMode] = useState<'3d' | '2d'>('3d');
  const [genIdx, setGenIdx] = useState(0);
  const [playing, setPlaying] = useState(true); // Continuous loop on load

  useEffect(() => {
    fetch('/api/pcb/evolution')
      .then((r) => r.json())
      .then((json: EvolutionResponse) => setData(json));
  }, []);

  useEffect(() => {
    if (!playing || !data || tab !== 'pcb') return;
    const timer = setInterval(() => {
      setGenIdx((prev) => (prev >= data.generations.length - 1 ? 0 : prev + 1));
    }, 360);
    return () => clearInterval(timer);
  }, [playing, data, tab]);

  // Frictionless keyboard navigation (Left / Right arrows)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!data || tab !== 'pcb') return;
      if (e.key === 'ArrowRight') {
        setPlaying(false);
        setGenIdx((i) => Math.min(data.generations.length - 1, i + 1));
      } else if (e.key === 'ArrowLeft') {
        setPlaying(false);
        setGenIdx((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [data, tab]);

  const cur = data?.generations[genIdx] ?? data?.generations[0];
  const gen0 = data?.generations[0];

  const targetKwh = cur ? (cur.saved_w_per_board * FLEET_UNITS * HOURS_PER_YEAR) / 1000 : 0;
  const targetDollars = targetKwh * KWH_RATE;
  const animEff = useAnimatedNumber(cur?.efficiency_pct ?? 0);
  const animLoss = useAnimatedNumber(cur?.loss_w ?? 0);
  const animKwh = useAnimatedNumber(targetKwh);
  const animDollars = useAnimatedNumber(targetDollars);

  if (!data || !cur || !gen0) {
    return (
      <div className="min-h-screen flex items-center justify-center text-xs text-muted font-mono-tech">
        Loading PowerPCB evolution…
      </div>
    );
  }

  const lossReductionPct =
    gen0.loss_w > 0 ? Math.max(0, ((gen0.loss_w - cur.loss_w) / gen0.loss_w) * 100) : 0;

  return (
    <div className="min-h-screen lg:h-screen flex flex-col text-ink">
      {/* Header */}
      <header className="h-12 shrink-0 bg-panel border-b border-line px-5 flex items-center justify-between gap-4">
        <div className="flex items-center gap-6 h-full">
          <div className="flex items-baseline gap-2.5">
            <span className="font-display font-semibold text-sm tracking-tight">evolft · PowerPCB</span>
            <span className="font-mono-tech text-[11px] text-muted hidden md:inline">
              {data.spec.vin_v}V→{data.spec.vout_v}V · {data.spec.i_load_a}A
            </span>
          </div>

          <nav className="flex items-center gap-4 h-full">
            {(
              [
                ['pcb', '3D PCB Evolution'],
                ['arch', 'Architecture'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`h-full text-xs border-b-2 cursor-pointer transition-[border-color,color] duration-[160ms] ease-[cubic-bezier(0.23,1,0.32,1)] ${
                  tab === id
                    ? 'border-ink text-ink font-semibold'
                    : 'border-transparent text-muted hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => {
              setTab('pcb');
              setPlaying((p) => !p);
            }}
            className="px-3 py-1.5 rounded-[2px] bg-ink hover:opacity-90 text-white text-xs font-medium flex items-center gap-1.5 cursor-pointer transition-[transform,opacity] duration-[160ms] ease-[cubic-bezier(0.23,1,0.32,1)] active:scale-[0.97]"
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {playing ? 'Pause Loop' : 'Auto-Evolve'}
          </button>
        </div>
      </header>

      {tab === 'arch' ? (
        <main className="flex-1 p-6 overflow-y-auto">
          <ArchitectureDiagram />
        </main>
      ) : (
        <main className="flex-1 lg:min-h-0 grid grid-cols-1 lg:grid-cols-[62%_38%]">
          {/* Left: Floating 3D PCB + Frictionless 240-Iter Scrubber */}
          <section className="p-4 flex flex-col gap-2 min-h-[540px] lg:min-h-0">
            <div className="flex items-center justify-between gap-2 flex-wrap shrink-0">
              <div className="flex flex-wrap gap-1">
                {[0, 5, 10, 15, data.generations.length - 1].map((idx) => {
                  const g = data.generations[idx];
                  if (!g) return null;
                  return (
                    <button
                      key={g.iteration}
                      onClick={() => {
                        setPlaying(false);
                        setGenIdx(idx);
                      }}
                      className={`px-2 py-1 rounded-[2px] text-[11px] font-mono-tech border cursor-pointer transition-[transform,background-color,border-color] duration-[160ms] ease-[cubic-bezier(0.23,1,0.32,1)] active:scale-[0.97] ${
                        idx === genIdx
                          ? 'bg-ink text-white border-ink'
                          : 'bg-panel text-muted border-line hover:text-ink'
                      }`}
                    >
                      Iter {g.iteration}
                    </button>
                  );
                })}
              </div>

              <div className="flex bg-panel p-0.5 rounded-[2px] border border-line">
                {(['3d', '2d'] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setViewMode(m)}
                    className={`px-2 py-1 rounded-[2px] text-[11px] font-mono-tech cursor-pointer transition-[background-color,color] duration-[150ms] ease-[cubic-bezier(0.23,1,0.32,1)] ${
                      viewMode === m ? 'bg-ink text-white' : 'text-muted hover:text-ink'
                    }`}
                  >
                    {m === '3d' ? '3D PCB' : '2D CAD'}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex-1 min-h-0 flex flex-col">
              {viewMode === '3d' ? (
                <PcbViewer3D
                  glbUrl={cur.glb_url}
                  dcBoard={data.dc_board}
                  passed={cur.passed}
                  lossW={cur.loss_w}
                  iteration={cur.iteration}
                  traceCount={cur.trace_count}
                />
              ) : (
                <div className="flex-1 bg-panel border border-line rounded-[2px] p-4 flex items-center justify-center min-h-[420px]">
                  <img src={cur.svg_url} alt={cur.title} className="w-full max-h-[450px] object-contain" />
                </div>
              )}
            </div>

            {/* Frictionless 240-Iteration Scrubber */}
            <div className="flex items-center gap-3 pt-1 shrink-0">
              <span className="font-mono-tech text-[11px] text-muted">ITER 1</span>
              <input
                type="range"
                min={0}
                max={data.generations.length - 1}
                step={1}
                value={genIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setGenIdx(Number(e.target.value));
                }}
                aria-label="Iteration scrubber"
                className="flex-1 accent-ink h-1 cursor-pointer"
              />
              <span className="font-mono-tech text-[11px] text-ink font-medium">
                ITER {cur.iteration} / 240
              </span>
            </div>
          </section>

          {/* Right: Flat Utilitarian Summary Panel */}
          <section className="bg-panel border-t lg:border-t-0 lg:border-l border-line p-5 flex flex-col gap-4 lg:overflow-y-auto">
            {/* Header & Verdict */}
            <div className="flex items-start justify-between gap-4 pb-4 border-b border-line">
              <div className="space-y-1">
                <div className="font-mono-tech text-xs text-muted">
                  {cur.label} · {cur.board_mm}
                </div>
                <h1 className="font-display text-2xl font-semibold text-ink">{cur.title}</h1>
                <p className="text-xs text-muted">{cur.change}</p>
              </div>
              <span
                className={`px-2.5 py-1 rounded-[2px] border text-xs font-mono-tech font-medium flex items-center gap-1.5 shrink-0 ${
                  cur.passed
                    ? 'border-pass/50 text-pass bg-pass/10'
                    : 'border-fail/50 text-fail bg-fail/10'
                }`}
              >
                {cur.passed ? <CheckCircle2 className="w-3.5 h-3.5" /> : <AlertCircle className="w-3.5 h-3.5" />}
                {cur.passed ? `PASS · ${cur.score.toFixed(2)}` : `FAIL · ${cur.reason}`}
              </span>
            </div>

            {/* Electricity & Cost Optimization */}
            <div className="pb-4 border-b border-line space-y-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5" />
                Electricity &amp; Cost Savings ({FLEET_UNITS.toLocaleString()} units · 24/7 @ $0.15/kWh)
              </div>

              <div className="grid grid-cols-2 gap-x-6 gap-y-4">
                <Stat
                  label="Efficiency"
                  value={`${animEff.toFixed(2)}%`}
                  sub={`Gen 0: ${gen0.efficiency_pct}% → ${cur.efficiency_pct}%`}
                  tone={cur.efficiency_pct > gen0.efficiency_pct ? 'pass' : 'ink'}
                />
                <Stat
                  label="Wasted Heat / Board"
                  value={`${animLoss.toFixed(2)} W`}
                  sub={
                    lossReductionPct > 0
                      ? `${gen0.loss_w.toFixed(2)}W → ${cur.loss_w.toFixed(2)}W (-${lossReductionPct.toFixed(0)}%)`
                      : `Baseline: ${gen0.loss_w.toFixed(2)}W`
                  }
                />
                <Stat
                  label="Electricity Saved / Yr"
                  value={`${Math.round(animKwh).toLocaleString()} kWh`}
                  sub={`${cur.saved_w_per_board.toFixed(2)} W saved per board`}
                  tone={cur.saved_w_per_board > 0 ? 'pass' : 'ink'}
                />
                <Stat
                  label="Annual Cost Saved"
                  value={`$${Math.round(animDollars).toLocaleString()} / yr`}
                  sub="Direct power (excludes cooling)"
                  tone={cur.saved_w_per_board > 0 ? 'pass' : 'ink'}
                />
              </div>
            </div>

            {/* Physics & Layout Verification */}
            <div className="space-y-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                Physics &amp; Layout Verification
              </div>
              <div className="grid grid-cols-4 gap-4">
                <Stat
                  label="Hot-Loop L"
                  value={`${cur.l_par_nh} nH`}
                  sub={`Gen 0: ${gen0.l_par_nh}nH`}
                />
                <Stat
                  label="Ripple"
                  value={`${cur.ripple_mv} mV`}
                  sub={`Gen 0: ${gen0.ripple_mv}mV`}
                />
                <Stat
                  label="Switch Peak"
                  value={`${cur.v_sw_peak_v} V`}
                  sub={`Gen 0: ${gen0.v_sw_peak_v}V`}
                />
                <Stat
                  label="DRC Errors"
                  value={`${cur.drc_violations}`}
                  sub={cur.drc_violations === 0 ? 'Clean DRC' : 'Spec violation'}
                  tone={cur.drc_violations > 0 ? 'fail' : 'pass'}
                />
              </div>
            </div>
          </section>
        </main>
      )}
    </div>
  );
}
