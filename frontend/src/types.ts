export type TargetProfile = 'vla_policy' | 'offline_rl' | 'world_model';
export type CheckStatus = 'PASS' | 'FAIL' | 'UNSURE';
export type VerdictStatus = 'APPROVE' | 'REJECT' | 'UNSURE' | 'PENDING';

export interface CheckItem {
  id: string;
  question: string;
  expected: 'yes' | 'no';
  category: 'signal' | 'goal' | 'process' | 'safety';
}

export interface TaskSpec {
  id: string;
  name: string;
  description: string;
  robot_type: string;
  target_profile: TargetProfile;
  version: number;
  checks: CheckItem[];
  changelog: string[];
}

export interface SignalMetrics {
  duration_sec: number;
  fps: number;
  resolution: string;
  blur_score: number;
  min_brightness: number;
  static_ratio: number;
  occlusion_ratio: number;
  passed_signal_gate: boolean;
  signal_flags: string[];
}

export interface CheckResult {
  check_id: string;
  question: string;
  status: CheckStatus;
  frame_index: number | null;
  timestamp_sec: number | null;
  reason: string;
}

export interface EpisodeRecord {
  episode_id: string;
  filename: string;
  source: string;
  video_url: string;
  keyframes: string[];
  keyframe_timestamps: number[];
  signal: SignalMetrics;
  verdict: VerdictStatus;
  score: number;
  summary: string;
  check_results: CheckResult[];
  model_used: string;
  spec_version: number;
  is_golden: boolean;
  human_override: VerdictStatus | null;
  override_note: string | null;
}

export interface DeploymentSkill {
  id: string;
  name: string;
  robot_type: string;
  policy_version: string;
  endpoint_status: 'READY' | 'NEEDS_TUNING' | 'DEGRADED';
  spec_id: string;
  rollout_count: number;
  pass_count: number;
  last_verdict: VerdictStatus | null;
  last_reason: string;
  recent_rollouts: Array<{
    timestamp: string;
    label: string;
    verdict: VerdictStatus;
    score: number;
    summary: string;
    model_used: string;
    spec_version: number;
    failed_checks: string[];
    failures?: CheckResult[]; // absent on entries from pre-refactor backends
  }>;
}

export interface BatchStats {
  total: number;
  approved: number;
  rejected: number;
  unsure: number;
  pending: number;
  pass_rate: number;
  failure_reasons: Record<string, number>;
}

export interface AppStateResponse {
  gemini_configured: boolean;
  model: string;
  spec: TaskSpec;
  episodes: EpisodeRecord[];
  deployments: DeploymentSkill[];
  stats: BatchStats;
}
