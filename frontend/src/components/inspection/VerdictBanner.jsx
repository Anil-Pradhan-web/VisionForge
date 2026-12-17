import React, { useState } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  FileDown,
  Scale,
  Bot,
  CheckCircle2,
  AlertOctagon,
  ListChecks,
  Activity,
  Cpu,
  FileText,
  HelpCircle,
  Loader2,
} from 'lucide-react';
import { Button } from '../common/Button';
import { StatusChip } from '../common/StatusChip';
import MarkdownText from './MarkdownText';
import { reportsAPI } from '../../services/api';
import { useToast } from '../../context/ToastContext';

export const VerdictBanner = ({
  inspectionId,
  reportId,
  verdict,
  policyAction,
  confidence,
  fraudProbability,
  fraudCategory,
  rootCause,
  recommendations = [],
  detectedIssues = [],
  reviewStatus,
  reviewerNotes,
  onOpenReview,
}) => {
  const rawAction =
    typeof policyAction === 'object' && policyAction !== null
      ? policyAction.policy_action || policyAction.action || policyAction.value || JSON.stringify(policyAction)
      : policyAction;
  const upperAction = String(rawAction || verdict || 'PENDING').toUpperCase();
  const isAccept = ['ACCEPT', 'GENUINE', 'PASS'].includes(upperAction);
  const isQuarantine = ['QUARANTINE', 'FRAUD', 'REJECT'].includes(upperAction);

  let bannerTheme = 'border-hud-border bg-hud-surface';
  let Icon = AlertTriangle;

  if (isAccept) {
    bannerTheme =
      'border-emerald-500/50 bg-gradient-to-r from-emerald-950/60 via-hud-surface to-emerald-950/40';
    Icon = ShieldCheck;
  } else if (isQuarantine) {
    bannerTheme =
      'border-rose-500/60 bg-gradient-to-r from-rose-950/70 via-hud-surface to-rose-950/50';
    Icon = ShieldAlert;
  } else {
    bannerTheme =
      'border-amber-500/60 bg-gradient-to-r from-amber-950/60 via-hud-surface to-amber-950/40';
    Icon = AlertTriangle;
  }

  const numericConfidence =
    confidence != null && Number.isFinite(Number(confidence)) ? Number(confidence) : null;
  const numericFraudProb =
    fraudProbability != null && Number.isFinite(Number(fraudProbability))
      ? Number(fraudProbability)
      : null;

  const confidencePct = numericConfidence != null ? Math.max(0, Math.min(100, numericConfidence * 100)) : null;
  const fraudPct = numericFraudProb != null ? Math.max(0, Math.min(100, numericFraudProb * 100)) : null;

  const confidenceDisplay = confidencePct != null ? `${confidencePct.toFixed(1)}%` : 'N/A';
  const fraudDisplay = fraudPct != null ? `${fraudPct.toFixed(1)}%` : 'N/A';

  const toast = useToast();
  const [downloadingPdf, setDownloadingPdf] = useState(false);

  const displayRootCause =
    typeof rootCause === 'object' && rootCause !== null
      ? rootCause.explanation || rootCause.root_cause || rootCause.detail || JSON.stringify(rootCause)
      : rootCause;

  const displayCategory =
    typeof fraudCategory === 'object' && fraudCategory !== null
      ? fraudCategory.category || JSON.stringify(fraudCategory)
      : fraudCategory || (isAccept ? 'CLEAN_SPECIFICATION' : isQuarantine ? 'HARDWARE_ANOMALY' : 'UNVERIFIED_SAMPLE');

  const displayReviewStatus =
    typeof reviewStatus === 'object' && reviewStatus !== null
      ? reviewStatus.status || reviewStatus.decision || JSON.stringify(reviewStatus)
      : reviewStatus;

  const displayReviewerNotes =
    typeof reviewerNotes === 'object' && reviewerNotes !== null
      ? reviewerNotes.notes || reviewerNotes.comment || JSON.stringify(reviewerNotes)
      : reviewerNotes;

  const handleDownloadPdf = async () => {
    const id = reportId || inspectionId;
    if (!id) {
      toast?.error?.('No inspection report ID available for download');
      return;
    }
    setDownloadingPdf(true);
    try {
      await reportsAPI.downloadPdf(id, `inspection-report-${String(id).slice(0, 8)}.pdf`);
      toast?.success?.('PDF audit report downloaded successfully');
    } catch (err) {
      console.error('Failed to download PDF report:', err);
      toast?.error?.('Failed to download PDF report');
    } finally {
      setDownloadingPdf(false);
    }
  };

  const formattedCategory = displayCategory
    .replace(/_/g, ' ')
    .toUpperCase();

  return (
    <div className={`p-4 sm:p-6 lg:p-7 rounded-3xl border backdrop-blur-xl shadow-2xl space-y-5 sm:space-y-6 ${bannerTheme}`}>
      {/* Top Banner Row: Verdict Title & Metrics */}
      <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4 sm:gap-6 pb-5 sm:pb-6 border-b border-hud-border/70">
        {/* Left Side: Verdict & Category */}
        <div className="space-y-3 flex-1">
          <div className="flex flex-wrap items-center gap-3">
            <div
              className={`p-2.5 sm:p-3 rounded-2xl border shadow-inner shrink-0 ${
                isAccept
                  ? 'bg-emerald-950/80 border-emerald-500/50 text-emerald-400'
                  : isQuarantine
                  ? 'bg-rose-950/80 border-rose-500/50 text-rose-400 animate-pulse'
                  : 'bg-amber-950/80 border-amber-500/50 text-amber-400'
              }`}
            >
              <Icon className="w-6 h-6 sm:w-7 sm:h-7" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-xs font-mono font-bold text-slate-400 uppercase tracking-wider">
                  Automated Decision Engine:
                </span>
                <StatusChip status={rawAction || verdict} size="md" />
              </div>
              <h2 className="text-xl sm:text-2xl lg:text-3xl font-black text-white tracking-tight font-telemetry mt-0.5">
                {upperAction === 'ACCEPT'
                  ? 'Hardware Validated: Accept for Production'
                  : upperAction === 'QUARANTINE'
                  ? 'Critical Anomaly: Quarantine Immediately'
                  : 'Action Required: Verification / Retake Required'}
              </h2>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs font-mono text-slate-400">Classification:</span>
            <span
              className={`px-3 py-1 rounded-xl text-xs font-mono font-bold border ${
                isAccept
                  ? 'bg-emerald-950/60 border-emerald-500/40 text-emerald-300'
                  : isQuarantine
                  ? 'bg-rose-950/60 border-rose-500/40 text-rose-300'
                  : 'bg-amber-950/60 border-amber-500/40 text-amber-300'
              }`}
            >
              {formattedCategory}
            </span>
          </div>
        </div>

        {/* Right Side: High-Resolution Gauge Badges & Action CTAs */}
        <div className="flex flex-wrap sm:flex-nowrap lg:flex-row items-center gap-3 sm:gap-4 shrink-0 w-full lg:w-auto">
          {/* Fraud Risk Score */}
          <div className="p-3.5 sm:p-4 rounded-2xl bg-hud-card/90 border border-hud-border text-center flex-1 sm:w-36 lg:w-40">
            <div className="flex items-center justify-center gap-1 text-[11px] font-mono uppercase text-slate-400">
              <Activity className="w-3.5 h-3.5 text-rose-400" />
              <span>Fraud Risk</span>
            </div>
            <div
              className={`text-2xl sm:text-3xl font-black font-telemetry mt-1 ${
                fraudPct == null
                  ? 'text-slate-400'
                  : fraudPct > 60
                  ? 'text-rose-400'
                  : fraudPct > 25
                  ? 'text-amber-400'
                  : 'text-emerald-400'
              }`}
            >
              {fraudDisplay}
            </div>
            <div className="w-full bg-slate-800 rounded-full h-1.5 mt-2 overflow-hidden">
              <div
                className={`h-full rounded-full ${
                  fraudPct == null
                    ? 'bg-slate-600'
                    : fraudPct > 60
                    ? 'bg-rose-500'
                    : fraudPct > 25
                    ? 'bg-amber-400'
                    : 'bg-emerald-400'
                }`}
                style={{ width: `${fraudPct != null ? Math.max(5, fraudPct) : 0}%` }}
              />
            </div>
          </div>

          {/* AI Confidence */}
          <div className="p-3.5 sm:p-4 rounded-2xl bg-hud-card/90 border border-hud-border text-center flex-1 sm:w-36 lg:w-40">
            <div className="flex items-center justify-center gap-1 text-[11px] font-mono uppercase text-slate-400">
              <Bot className="w-3.5 h-3.5 text-cyan-400" />
              <span>Confidence</span>
            </div>
            <div className="text-2xl sm:text-3xl font-black text-white font-telemetry mt-1">
              {confidenceDisplay}
            </div>
            <div className="w-full bg-slate-800 rounded-full h-1.5 mt-2 overflow-hidden">
              <div
                className="h-full rounded-full bg-cyan-400"
                style={{ width: `${confidencePct ?? 0}%` }}
              />
            </div>
          </div>

          {/* Actions */}
          <div className="flex flex-col gap-2 w-full sm:w-auto">
            <Button
              variant="secondary"
              size="sm"
              icon={FileDown}
              loading={downloadingPdf}
              onClick={handleDownloadPdf}
              className="w-full whitespace-nowrap"
            >
              {downloadingPdf ? 'Generating PDF...' : 'Download PDF Report'}
            </Button>

            <Button
              variant="primary"
              size="sm"
              icon={Scale}
              onClick={onOpenReview}
              className="w-full whitespace-nowrap"
            >
              Audit / Override
            </Button>
          </div>
        </div>
      </div>

      {/* AI Forensic Root-Cause Analysis Card */}
      <div className="p-4 sm:p-5 rounded-2xl bg-hud-bg/90 border border-hud-border space-y-4">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-1.5 sm:gap-2 border-b border-hud-border/60 pb-3">
          <div className="flex items-center gap-2 text-sm font-mono font-bold text-cyan-400">
            <Bot className="w-5 h-5 text-cyan-400 shrink-0" />
            <span>AI Lead Forensic Quality Inspector Analysis (Stage 07)</span>
          </div>
          <span className="text-[11px] font-mono text-slate-400">
            LLM Synthesis & Multi-Agent Max-Pooling
          </span>
        </div>

        {/* Detailed Root Cause Narrative */}
        <div className="space-y-2.5">
          <span className="text-[11px] font-mono uppercase text-slate-400 font-bold">
            Technical Justification & Root Cause:
          </span>
          <div className="bg-hud-card/60 p-4 sm:p-5 rounded-xl border border-hud-border/80 overflow-x-auto">
            <MarkdownText
              text={
                displayRootCause ||
                'All inspected regions strictly match the golden engineering specification. Component counts, serial markings, and surface textures conform to certified industrial tolerances.'
              }
            />
          </div>
        </div>

        {/* Discrete Detected Issues Badges */}
        {Array.isArray(detectedIssues) && detectedIssues.length > 0 && (() => {
          const issueCounts = new Map();
          detectedIssues.forEach((issue) => {
            const text = (typeof issue === 'object' ? JSON.stringify(issue) : String(issue)).trim();
            if (!text) return;
            issueCounts.set(text, (issueCounts.get(text) || 0) + 1);
          });

          return (
            <div className="space-y-2 pt-1">
              <span className="text-[11px] font-mono uppercase text-rose-400 font-bold flex items-center gap-1.5">
                <AlertOctagon className="w-4 h-4" />
                <span>Discrete Anomalies Flagged ({detectedIssues.length}):</span>
              </span>
              <div className="flex flex-wrap gap-2">
                {Array.from(issueCounts.entries()).map(([text, count], idx) => (
                  <span
                    key={idx}
                    className="px-3 py-1.5 rounded-xl bg-rose-950/60 border border-rose-500/40 text-rose-200 text-xs font-mono flex items-center gap-2"
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-rose-400 shrink-0" />
                    <span>{text}</span>
                    {count > 1 && (
                      <span className="px-1.5 py-0.5 rounded-full bg-rose-900/90 border border-rose-400/50 text-rose-300 font-bold text-[10px]">
                        ×{count}
                      </span>
                    )}
                  </span>
                ))}
              </div>
            </div>
          );
        })()}

        {/* Recommendations */}
        {Array.isArray(recommendations) && recommendations.length > 0 && (
          <div className="space-y-2 pt-1">
            <span className="text-[11px] font-mono uppercase text-cyan-400 font-bold flex items-center gap-1.5">
              <ListChecks className="w-4 h-4" />
              <span>Recommended Engineering Protocol:</span>
            </span>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {recommendations.map((rec, idx) => (
                <div
                  key={idx}
                  className="p-3 rounded-xl bg-hud-surface/80 border border-hud-border text-xs font-mono text-slate-200 flex items-start gap-2"
                >
                  <CheckCircle2 className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
                  <div className="flex-1">
                    <MarkdownText text={typeof rec === 'object' ? JSON.stringify(rec) : String(rec)} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Human Review Status (if completed) */}
        {displayReviewStatus && String(displayReviewStatus).toUpperCase() !== 'PENDING' && (
          <div className="p-3.5 rounded-xl bg-slate-900/90 border border-cyan-500/40 text-xs font-mono flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="text-slate-400">Quality Lead Review Decision:</span>
              <strong className="text-cyan-300 uppercase px-2 py-0.5 rounded bg-cyan-950/80 border border-cyan-500/50">
                {String(displayReviewStatus)}
              </strong>
            </div>
            {displayReviewerNotes && (
              <div className="text-slate-300 flex-1 sm:text-right">
                <MarkdownText text={`*Inspector Notes:* ${String(displayReviewerNotes)}`} />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

