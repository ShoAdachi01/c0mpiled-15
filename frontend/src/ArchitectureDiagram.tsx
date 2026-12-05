import React, { useEffect, useState } from 'react';
import { Pause, Play } from 'lucide-react';

interface Stage {
  id: number;
  label: string;
  detail: string;
  nodes: string[];
  pathId: string;
}

const STAGES: Stage[] = [
  {
    id: 0,
    label: '1. Seed & Bottleneck Intake',
    detail: 'PowerSpec seeds + recent failure bottlenecks feed the exploration queue (20% replay).',
    nodes: ['seeds', 'holdout', 'pool'],
    pathId: 'flow-a-b',
  },
  {
    id: 1,
    label: '2. Frontier + Local Exploration',
    detail: 'Frontier retries on DRC/Sim feedback while Local Champion samples K candidate PCBs.',
    nodes: ['advisor', 'frontier', 'local'],
    pathId: 'flow-b-buf',
  },
  {
    id: 2,
    label: '3. Persistent SFT + GRPO Buffer',
    detail: 'GRPO collects pass/fail rollout groups; SFT collects Frontier wins (>= 0.15 margin).',
    nodes: ['buffer'],
    pathId: 'flow-buf-c',
  },
  {
    id: 3,
    label: '4. SFT Bridge + GRPO Fine-Tune',
    detail: 'Pool threshold triggers SFT bridge followed by GRPO LoRA weight update.',
    nodes: ['trainer', 'gen0', 'gen1', 'gen2', 'gen3', 'gen4'],
    pathId: 'flow-c-d',
  },
  {
    id: 4,
    label: '5. Geometry DRC & SPICE Sim',
    detail: 'Stage 1 checks board bounds/L_par; Stage 2 simulates ripple, Vsw_pk, and efficiency.',
    nodes: ['drc', 'sim'],
    pathId: 'flow-d-gate',
  },
  {
    id: 5,
    label: '6. Tier 1 Gate & LoRA Soup',
    detail: 'Tests α ∈ {1.0, 0.5, 0.25} on holdout; promotes Champion or rolls back & feeds next cycle.',
    nodes: ['tier1', 'tier2', 'soup', 'ledger', 'output'],
    pathId: 'flow-feedback',
  },
];

export const ArchitectureDiagram: React.FC = () => {
  const [stageIdx, setStageIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [cycle, setCycle] = useState(1);

  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => {
      setStageIdx((prev) => {
        if (prev >= STAGES.length - 1) {
          setCycle((c) => c + 1);
          return 0;
        }
        return prev + 1;
      });
    }, 1500);
    return () => clearInterval(t);
  }, [playing]);

  const active = STAGES[stageIdx];
  const isActiveNode = (key: string) => active.nodes.includes(key);

  const nodeStyle = (key: string): React.CSSProperties => {
    const on = isActiveNode(key);
    return {
      transition: 'opacity 220ms cubic-bezier(0.23, 1, 0.32, 1), filter 220ms cubic-bezier(0.23, 1, 0.32, 1)',
      opacity: on ? 1 : 0.2,
      filter: on ? 'drop-shadow(0 2px 6px rgba(47, 156, 138, 0.28))' : 'grayscale(40%)',
    };
  };

  return (
    <div className="bg-panel border border-line rounded-[2px] p-4 max-w-6xl mx-auto space-y-3">
      <style>{`
        @keyframes flowDash {
          to { stroke-dashoffset: -28; }
        }
        .flow-active {
          stroke: #2f9c8a;
          stroke-width: 2.2;
          stroke-dasharray: 8 6;
          animation: flowDash 0.85s linear infinite;
        }
        @media (prefers-reduced-motion: reduce) {
          .flow-active {
            animation: none;
          }
        }
      `}</style>

      {/* Live Loop Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-line">
        <div className="flex items-center gap-2.5">
          <button
            onClick={() => setPlaying((p) => !p)}
            className="px-2.5 py-1 rounded-[2px] bg-ink text-white text-xs font-medium flex items-center gap-1.5 cursor-pointer transition-[transform,opacity] duration-[160ms] ease-[cubic-bezier(0.23,1,0.32,1)] active:scale-[0.97]"
          >
            {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <span className="font-mono-tech text-[11px] px-2 py-0.5 rounded-[2px] border border-[#2f9c8a]/50 text-[#1f7567] bg-[#2f9c8a]/10">
            CYCLE #{cycle} · {active.label.toUpperCase()}
          </span>
        </div>

        <div className="flex flex-wrap gap-1">
          {STAGES.map((s) => (
            <button
              key={s.id}
              onClick={() => {
                setPlaying(false);
                setStageIdx(s.id);
              }}
              className={`px-2 py-1 rounded-[2px] text-[11px] font-mono-tech border cursor-pointer transition-[transform,background-color,border-color] duration-[160ms] ease-[cubic-bezier(0.23,1,0.32,1)] active:scale-[0.97] ${
                s.id === stageIdx ? 'bg-ink text-white border-ink' : 'bg-canvas text-muted border-line hover:text-ink'
              }`}
            >
              {s.id + 1}
            </button>
          ))}
        </div>
      </div>

      <div className="text-xs text-muted font-mono-tech">{active.detail}</div>

      {/* Publication-grade Figure 1 SVG */}
      <div className="bg-white border border-line rounded-[2px] p-3">
        <svg viewBox="0 0 1120 650" className="w-full h-auto select-none" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker
              id="arrow"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#1f2937" />
            </marker>
            <marker
              id="arrow-active"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#2f9c8a" />
            </marker>
          </defs>

          {/* (a) Spec & Seed Intake */}
          <rect x="16" y="24" width="210" height="430" rx="4" fill="none" stroke="#6b7280" strokeDasharray="5 4" />
          <text x="16" y="16" fontSize="13" fontWeight="700" fill="#111827">
            (a) Spec &amp; Seed Intake
          </text>

          <g style={nodeStyle('seeds')}>
            <rect
              x="36"
              y="42"
              width="170"
              height="58"
              rx="6"
              fill="#dbeafe"
              stroke={isActiveNode('seeds') ? '#2f9c8a' : '#60a5fa'}
              strokeWidth={isActiveNode('seeds') ? 2.2 : 1}
            />
            <text x="121" y="67" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              PowerSpec Seeds
            </text>
            <text x="121" y="84" textAnchor="middle" fontSize="10" fill="#374151">
              L1 / L2 / L3 DC-DC specs
            </text>
          </g>

          <g style={nodeStyle('holdout')}>
            <rect
              x="36"
              y="130"
              width="170"
              height="56"
              rx="6"
              fill="#ffffff"
              stroke={isActiveNode('holdout') ? '#2f9c8a' : '#374151'}
              strokeWidth={isActiveNode('holdout') ? 2.2 : 1}
            />
            <text x="121" y="154" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Holdout Anchors
            </text>
            <text x="121" y="170" textAnchor="middle" fontSize="10" fill="#374151">
              non-regression benchmarks
            </text>
          </g>

          <g style={nodeStyle('advisor')}>
            <rect
              x="36"
              y="218"
              width="170"
              height="62"
              rx="6"
              fill="#dbeafe"
              stroke={isActiveNode('advisor') ? '#2f9c8a' : '#60a5fa'}
              strokeWidth={isActiveNode('advisor') ? 2.2 : 1}
            />
            <text x="121" y="244" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Frontier Advisor
            </text>
            <text x="121" y="261" textAnchor="middle" fontSize="10" fill="#374151">
              novel problem + retry loop
            </text>
          </g>

          <g style={nodeStyle('pool')}>
            <rect
              x="36"
              y="314"
              width="170"
              height="72"
              rx="6"
              fill="#fef3c7"
              stroke={isActiveNode('pool') ? '#2f9c8a' : '#f59e0b'}
              strokeWidth={isActiveNode('pool') ? 2.2 : 1}
            />
            <text x="121" y="342" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Failure &amp; Seed Pool
            </text>
            <text x="121" y="359" textAnchor="middle" fontSize="10" fill="#374151">
              replay · recent bottlenecks
            </text>
            <text x="121" y="373" textAnchor="middle" fontSize="10" fill="#374151">
              20% replay ratio
            </text>
          </g>

          <line x1="121" y1="100" x2="121" y2="126" stroke="#1f2937" strokeWidth="1.2" markerEnd="url(#arrow)" />
          <line x1="121" y1="186" x2="121" y2="214" stroke="#1f2937" strokeWidth="1.2" markerEnd="url(#arrow)" />
          <line x1="121" y1="280" x2="121" y2="310" stroke="#1f2937" strokeWidth="1.2" markerEnd="url(#arrow)" />

          {/* (b) Exploration & Persistent Buffer */}
          <rect x="252" y="24" width="585" height="145" rx="4" fill="none" stroke="#6b7280" strokeDasharray="5 4" />
          <text x="252" y="16" fontSize="13" fontWeight="700" fill="#111827">
            (b) Exploration &amp; Persistent Buffer
          </text>

          <g style={nodeStyle('frontier')}>
            <rect
              x="272"
              y="48"
              width="145"
              height="60"
              rx="6"
              fill="#dbeafe"
              stroke={isActiveNode('frontier') ? '#2f9c8a' : '#60a5fa'}
              strokeWidth={isActiveNode('frontier') ? 2.2 : 1}
            />
            <text x="344" y="73" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Frontier Rollout
            </text>
            <text x="344" y="90" textAnchor="middle" fontSize="10" fill="#374151">
              retries on DRC / sim fail
            </text>
          </g>

          <g style={nodeStyle('local')}>
            <rect
              x="442"
              y="48"
              width="155"
              height="60"
              rx="6"
              fill="#dcfce7"
              stroke={isActiveNode('local') ? '#2f9c8a' : '#4ade80'}
              strokeWidth={isActiveNode('local') ? 2.2 : 1}
            />
            <text x="519" y="73" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Local Champion
            </text>
            <text x="519" y="90" textAnchor="middle" fontSize="10" fill="#374151">
              samples K candidate PCBs
            </text>
          </g>

          <g style={nodeStyle('buffer')}>
            <rect
              x="624"
              y="42"
              width="195"
              height="106"
              rx="6"
              fill="#ede9fe"
              stroke={isActiveNode('buffer') ? '#2f9c8a' : '#a78bfa'}
              strokeWidth={isActiveNode('buffer') ? 2.2 : 1}
            />
            <text x="721" y="68" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              SFT + GRPO Buffer
            </text>
            <text x="721" y="88" textAnchor="middle" fontSize="10" fill="#374151">
              SFT: Frontier beats Local
            </text>
            <text x="721" y="104" textAnchor="middle" fontSize="10" fill="#374151">
              GRPO: pass/fail groups
            </text>
            <text x="721" y="122" textAnchor="middle" fontSize="10" fill="#6d28d9" fontWeight="600">
              triggers FT at threshold
            </text>
          </g>

          {/* Animated flow paths */}
          <path
            d="M 206 70 L 268 70"
            fill="none"
            className={active.pathId === 'flow-a-b' ? 'flow-active' : ''}
            stroke="#1f2937"
            strokeWidth="1.2"
            markerEnd={active.pathId === 'flow-a-b' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />
          <path
            d="M 206 350 L 238 350 L 238 90 L 268 90"
            fill="none"
            className={active.pathId === 'flow-a-b' ? 'flow-active' : ''}
            stroke="#1f2937"
            strokeWidth="1.2"
            markerEnd={active.pathId === 'flow-a-b' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />
          <path
            d="M 417 78 L 438 78"
            fill="none"
            className={active.pathId === 'flow-b-buf' ? 'flow-active' : ''}
            stroke="#1f2937"
            strokeWidth="1.2"
            markerEnd={active.pathId === 'flow-b-buf' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />
          <path
            d="M 597 78 L 620 78"
            fill="none"
            className={active.pathId === 'flow-b-buf' ? 'flow-active' : ''}
            stroke="#1f2937"
            strokeWidth="1.2"
            markerEnd={active.pathId === 'flow-b-buf' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />

          {/* (c) Continuous Fine-Tuning & Evolution */}
          <rect x="252" y="190" width="585" height="264" rx="4" fill="none" stroke="#6b7280" strokeDasharray="5 4" />
          <text x="252" y="182" fontSize="13" fontWeight="700" fill="#111827">
            (c) Continuous Fine-Tuning &amp; Evolution
          </text>

          <g style={nodeStyle('trainer')}>
            <rect
              x="380"
              y="206"
              width="210"
              height="44"
              rx="6"
              fill="#ffffff"
              stroke={isActiveNode('trainer') ? '#2f9c8a' : '#374151'}
              strokeWidth={isActiveNode('trainer') ? 2.2 : 1}
            />
            <text x="485" y="226" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Trainer Orchestrator
            </text>
            <text x="485" y="241" textAnchor="middle" fontSize="10" fill="#374151">
              SFT bridge · GRPO / DPO
            </text>
          </g>

          <path
            d="M 721 148 L 721 228 L 594 228"
            fill="none"
            className={active.pathId === 'flow-buf-c' ? 'flow-active' : ''}
            stroke="#1f2937"
            strokeWidth="1.2"
            markerEnd={active.pathId === 'flow-buf-c' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />

          {[
            { k: 'gen0', x: 272, t: 'Gen 0 · Naive', s: '89.7% eff · FAIL', bg: '#fee2e2', bd: '#f87171' },
            { k: 'gen1', x: 382, t: 'Gen 1 · DRC', s: 'bounds & traces', bg: '#fef3c7', bd: '#fbbf24' },
            { k: 'gen2', x: 492, t: 'Gen 2 · Snub', s: 'MLCC + RC damp', bg: '#dbeafe', bd: '#60a5fa' },
            { k: 'gen3', x: 602, t: 'Gen 3 · Loop', s: 'low L_par & RDS', bg: '#dbeafe', bd: '#60a5fa' },
            { k: 'gen4', x: 712, t: 'Gen 4 · Win', s: '96.1% eff · PASS', bg: '#dcfce7', bd: '#4ade80' },
          ].map((g, i) => (
            <g key={g.t} style={nodeStyle(g.k)}>
              <rect
                x={g.x}
                y="282"
                width="96"
                height="58"
                rx="5"
                fill={g.bg}
                stroke={isActiveNode(g.k) ? '#2f9c8a' : g.bd}
                strokeWidth={isActiveNode(g.k) ? 2.2 : 1}
              />
              <text x={g.x + 48} y="307" textAnchor="middle" fontSize="11" fontWeight="700" fill="#111827">
                {g.t}
              </text>
              <text x={g.x + 48} y="324" textAnchor="middle" fontSize="9.5" fill="#374151">
                {g.s}
              </text>
              {i < 4 && (
                <line
                  x1={g.x + 96}
                  y1="311"
                  x2={g.x + 110}
                  y2="311"
                  stroke="#1f2937"
                  strokeWidth="1.2"
                  markerEnd="url(#arrow)"
                />
              )}
            </g>
          ))}

          <g style={nodeStyle('soup')}>
            <rect
              x="272"
              y="370"
              width="250"
              height="62"
              rx="6"
              fill="#ede9fe"
              stroke={isActiveNode('soup') ? '#2f9c8a' : '#a78bfa'}
              strokeWidth={isActiveNode('soup') ? 2.2 : 1}
            />
            <text x="397" y="395" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              LoRA Soup Interpolation
            </text>
            <text x="397" y="412" textAnchor="middle" fontSize="10" fill="#374151">
              α ∈ &#123;1.0, 0.5, 0.25&#125; Challenger + Champion
            </text>
          </g>

          <g style={nodeStyle('soup')}>
            <rect
              x="548"
              y="370"
              width="260"
              height="62"
              rx="6"
              fill="#fee2e2"
              stroke={isActiveNode('soup') ? '#ff6a2b' : '#f87171'}
              strokeWidth={isActiveNode('soup') ? 2.2 : 1}
            />
            <text x="678" y="395" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
              Regression &amp; Rollback Guard
            </text>
            <text x="678" y="412" textAnchor="middle" fontSize="10" fill="#374151">
              restores previous Champion if Tier 1 fails
            </text>
          </g>

          <line x1="485" y1="250" x2="485" y2="278" stroke="#1f2937" strokeWidth="1.2" markerEnd="url(#arrow)" />
          <line x1="522" y1="401" x2="544" y2="401" stroke="#1f2937" strokeWidth="1.2" markerEnd="url(#arrow)" />

          {/* (d) Verification Cascade */}
          <rect x="864" y="24" width="238" height="430" rx="4" fill="none" stroke="#6b7280" strokeDasharray="5 4" />
          <text x="864" y="16" fontSize="13" fontWeight="700" fill="#111827">
            (d) Verification Cascade
          </text>

          {[
            {
              k: 'drc',
              y: 42,
              t: 'Stage 1 · Geometry & DRC',
              s: 'bounds, clearance, L_par',
              bg: '#dbeafe',
              bd: '#60a5fa',
            },
            {
              k: 'sim',
              y: 112,
              t: 'Stage 2 · Circuit Sim',
              s: 'ngspice / ODE transient',
              bg: '#dbeafe',
              bd: '#60a5fa',
            },
            {
              k: 'tier1',
              y: 182,
              t: 'Tier 1 · Holdout Gate',
              s: 'improvement + 0 regressions',
              bg: '#dcfce7',
              bd: '#4ade80',
            },
            {
              k: 'tier2',
              y: 252,
              t: 'Tier 2 · Generalization',
              s: 'periodic audit score',
              bg: '#dcfce7',
              bd: '#4ade80',
            },
            {
              k: 'ledger',
              y: 322,
              t: 'Ledger & Adapters',
              s: 'state.json · ledger.jsonl',
              bg: '#fef3c7',
              bd: '#f59e0b',
            },
            {
              k: 'output',
              y: 386,
              t: 'PCB Layout Output',
              s: 'SVG · .kicad_pcb',
              bg: '#ffedd5',
              bd: '#fb923c',
            },
          ].map((box, idx) => (
            <g key={box.t} style={nodeStyle(box.k)}>
              <rect
                x="884"
                y={box.y}
                width="198"
                height="52"
                rx="6"
                fill={box.bg}
                stroke={isActiveNode(box.k) ? '#2f9c8a' : box.bd}
                strokeWidth={isActiveNode(box.k) ? 2.2 : 1}
              />
              <text x="983" y={box.y + 22} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#111827">
                {box.t}
              </text>
              <text x="983" y={box.y + 38} textAnchor="middle" fontSize="10" fill="#374151">
                {box.s}
              </text>
              {idx < 5 && (
                <line
                  x1="983"
                  y1={box.y + 52}
                  x2="983"
                  y2={box.y + 68}
                  stroke="#1f2937"
                  strokeWidth="1.2"
                  markerEnd="url(#arrow)"
                />
              )}
            </g>
          ))}

          <path
            d="M 808 311 L 848 311 L 848 68 L 880 68"
            fill="none"
            className={active.pathId === 'flow-c-d' ? 'flow-active' : ''}
            stroke="#1f2937"
            strokeWidth="1.2"
            markerEnd={active.pathId === 'flow-c-d' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />

          {/* (e) Compute & Persistence Layer */}
          <rect x="16" y="492" width="1086" height="106" rx="4" fill="none" stroke="#6b7280" strokeDasharray="5 4" />
          <text x="16" y="484" fontSize="13" fontWeight="700" fill="#111827">
            (e) Compute &amp; Persistence Layer
          </text>

          {[
            { x: 34, t: 'Bottleneck Diagnosis', s: 'ripple · drop · Vsw_pk', bg: '#fee2e2', bd: '#f87171' },
            { x: 248, t: 'Self-Correction Loop', s: 'verify() feedback retries', bg: '#ede9fe', bd: '#a78bfa' },
            { x: 462, t: 'Electricity Optimizer', s: 'loss (W) -> kWh & $/yr', bg: '#dcfce7', bd: '#4ade80' },
            { x: 676, t: 'Artifact Studio', s: 'SVG · KiCad', bg: '#fef3c7', bd: '#f59e0b' },
            { x: 890, t: 'Colab / Modal GPU', s: 'QLoRA · A100 runner', bg: '#dbeafe', bd: '#60a5fa' },
          ].map((m) => (
            <g key={m.t}>
              <rect x={m.x} y="512" width="194" height="70" rx="6" fill={m.bg} stroke={m.bd} />
              <text x={m.x + 97} y="542" textAnchor="middle" fontSize="12" fontWeight="700" fill="#111827">
                {m.t}
              </text>
              <text x={m.x + 97} y="560" textAnchor="middle" fontSize="10" fill="#374151">
                {m.s}
              </text>
            </g>
          ))}

          {/* Feedback loop arrow */}
          <path
            d="M 560 492 L 560 458"
            fill="none"
            className={active.pathId === 'flow-feedback' ? 'flow-active' : ''}
            stroke="#6b7280"
            strokeWidth="1.2"
            strokeDasharray="4 3"
            markerEnd={active.pathId === 'flow-feedback' ? 'url(#arrow-active)' : 'url(#arrow)'}
          />

          <text x="16" y="622" fontSize="11.5" fontWeight="700" fill="#111827">
            Figure 1. evolft × PowerPCB — Continuous Post-Training &amp; Physics-Verified PCB Optimization.
          </text>
          <text x="16" y="639" fontSize="10.5" fill="#4b5563">
            Seed specs (a) and Frontier/Local exploration (b) feed SFT+GRPO fine-tuning and LoRA Soup (c), gated by DRC
            &amp; SPICE/ODE verification (d) to cut power loss and cost.
          </text>
        </svg>
      </div>
    </div>
  );
};
