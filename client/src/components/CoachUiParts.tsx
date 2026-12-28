import React, { useEffect, useRef, useState } from 'react';
import { HelpCircle, Sparkles } from 'lucide-react';
import { Combo, HandPartition } from '@shared/types';
import {
  ClientModelInfo,
  getModelDisplayName,
  getModelVersionBadge,
} from '../lib/staticEngine';
import { summarizePostMoveRestructure } from '../lib/coachHelpers';

interface CoachMetricsTooltipProps {
  teamLabel?: 'N/S' | 'E/W';
  align?: 'left' | 'right';
  compact?: boolean;
}

export const CoachMetricsTooltip: React.FC<CoachMetricsTooltipProps> = ({
  teamLabel = 'N/S',
  align = 'right',
  compact = false,
}) => {
  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  const open = hovered || pinned;

  useEffect(() => {
    if (!pinned) return;
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setPinned(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPinned(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [pinned]);

  return (
    <div
      ref={rootRef}
      className="relative inline-flex items-center"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          setPinned((v) => !v);
        }}
        aria-label="Explain % W and lv coach metrics"
        aria-expanded={open}
        className={[
          'inline-flex items-center gap-1 rounded-full border transition font-mono',
          compact ? 'px-1.5 py-0.5 text-[10px]' : 'px-2 py-0.5 text-[10px]',
          open
            ? 'bg-cyan-500/25 border-cyan-400/60 text-cyan-100'
            : 'bg-white/5 border-white/15 text-stone-300 hover:border-cyan-400/45 hover:text-cyan-200',
        ].join(' ')}
      >
        <HelpCircle className="w-3 h-3 shrink-0" />
        <span>% W / lv</span>
      </button>

      {open && (
        <div
          role="tooltip"
          className={[
            'absolute top-full mt-2 z-50 w-72 rounded-xl border border-cyan-400/55 bg-[#041d15] ring-1 ring-black/70 p-3 shadow-2xl shadow-black/85 text-left normal-case tracking-normal font-normal space-y-2',
            align === 'right' ? 'right-0' : 'left-0',
          ].join(' ')}
        >
          <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-1.5">
            <span className="text-[10px] font-bold uppercase tracking-wider text-cyan-300 whitespace-nowrap">
              Coach Metrics (Pagat)
            </span>
            {pinned && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setPinned(false);
                  setHovered(false);
                }}
                aria-label="Close coach metrics tooltip"
                className="text-[11px] leading-none px-1.5 py-0.5 rounded bg-white/10 hover:bg-white/20 text-stone-300 hover:text-white transition"
              >
                ×
              </button>
            )}
          </div>
          <div className="space-y-1.5 text-[11px] leading-relaxed text-stone-200">
            <div>
              <span className="font-mono font-bold text-emerald-300">% W</span>
              <span className="text-stone-400"> — </span>
              Your <strong className="text-white">team&rsquo;s ({teamLabel})</strong> estimated win
              probability for the current hand.
            </div>
            <div>
              <span className="font-mono font-bold text-amber-300">lv</span>
              <span className="text-stone-400"> — </span>
              Your <strong className="text-white">team&rsquo;s expected net level gain</strong> on
              Pagat&rsquo;s <span className="font-mono text-amber-200">[-4, +4]</span> scale:
              <div className="mt-1 grid grid-cols-3 gap-1 font-mono text-[10px] text-center">
                <span className="rounded bg-amber-400/15 border border-amber-400/30 text-amber-200 py-0.5">
                  +4 · 1–2
                </span>
                <span className="rounded bg-emerald-500/15 border border-emerald-400/30 text-emerald-200 py-0.5">
                  +2 · 1–3
                </span>
                <span className="rounded bg-teal-500/15 border border-teal-400/30 text-teal-200 py-0.5">
                  +1 · 1–4
                </span>
              </div>
              <div className="mt-1 text-[10px] text-stone-400">
                Negative <span className="font-mono text-rose-300">lv</span> = opponents advance.
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

interface ModelVersionPillProps {
  modelInfo: ClientModelInfo | null;
  fallbackArchitecture?: string;
  showName?: boolean;
}

export const ModelVersionPill: React.FC<ModelVersionPillProps> = ({
  modelInfo,
  fallbackArchitecture,
  showName = false,
}) => {
  const versionBadge = getModelVersionBadge(modelInfo, fallbackArchitecture);
  const displayName = getModelDisplayName(modelInfo, fallbackArchitecture);
  const title = modelInfo
    ? `${displayName} (${versionBadge}) · ${modelInfo.architecture} · ${modelInfo.trainedEpisodes.toLocaleString()} self-play hands`
    : fallbackArchitecture || `${displayName} (${versionBadge})`;

  return (
    <span
      title={title}
      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-cyan-500/15 border border-cyan-400/35 font-mono text-[10px] font-semibold normal-case tracking-normal text-cyan-200 shrink-0"
    >
      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
      {showName ? `${displayName} ${versionBadge}` : versionBadge}
    </span>
  );
};

interface PostMoveRestructurePreviewProps {
  before: HandPartition;
  after: HandPartition;
  playedCombo: Combo;
  variant?: 'compact' | 'detailed';
}

export const PostMoveRestructurePreview: React.FC<PostMoveRestructurePreviewProps> = ({
  before,
  after,
  playedCombo,
  variant = 'compact',
}) => {
  const summary = summarizePostMoveRestructure(before, after, playedCombo);

  if (summary.isFinish) {
    return (
      <div
        className={
          variant === 'detailed'
            ? 'rounded-xl bg-emerald-500/10 border border-emerald-400/35 px-3 py-2 text-[11px] text-emerald-200 font-semibold'
            : 'mt-1.5 pt-1.5 border-t border-white/10 text-[10px] text-emerald-300 font-semibold'
        }
      >
        After play: Empties hand (0 turns left)
      </div>
    );
  }

  const maxChips = variant === 'detailed' ? 10 : 6;
  const visibleChips = summary.chips.slice(0, maxChips);
  const hiddenCount = summary.chips.length - visibleChips.length;
  const turnLabel = `${summary.turnsAfter} ${summary.turnsAfter === 1 ? 'turn' : 'turns'}`;

  if (variant === 'detailed') {
    return (
      <div className="rounded-xl bg-jade-950/80 border border-white/10 p-3 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-1.5 font-semibold text-stone-200">
            <span>After play ({turnLabel})</span>
            {summary.regroupsCount > 0 && (
              <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-full bg-emerald-500/20 border border-emerald-400/40 text-[10px] font-bold text-emerald-200">
                <Sparkles className="w-2.5 h-2.5" />
                Regroups {summary.regroupsCount}
              </span>
            )}
          </div>
          <span className="font-mono text-[10px] text-stone-400">
            {summary.turnsDelta === 0
              ? `Holds ${summary.turnsAfter}t`
              : summary.turnsDelta < 0
              ? `${summary.turnsDelta}t`
              : `+${summary.turnsDelta}t`}
            {summary.bombsAfter > 0
              ? ` · ${summary.bombsAfter} bomb${summary.bombsAfter === 1 ? '' : 's'}`
              : ''}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {visibleChips.map((chip, i) => (
            <span
              key={i}
              title={
                chip.isNewRegroup
                  ? `Newly regrouped: ${chip.fullLabel}`
                  : chip.isBomb
                  ? `Preserved bomb: ${chip.fullLabel}`
                  : chip.fullLabel
              }
              className={[
                'inline-flex items-center gap-0.5 px-2 py-0.5 rounded-md border font-mono text-[10px] font-semibold',
                chip.isBomb
                  ? 'bg-amber-500/15 border-amber-400/45 text-amber-200'
                  : chip.isNewRegroup
                  ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                  : 'bg-white/5 border-white/10 text-stone-200',
              ].join(' ')}
            >
              {chip.isNewRegroup && <span className="text-emerald-300 font-black">+</span>}
              {chip.label}
            </span>
          ))}
          {hiddenCount > 0 && (
            <span className="text-[10px] font-mono text-stone-400">+{hiddenCount} more</span>
          )}
          {summary.singlesSummary && (
            <span className="px-2 py-0.5 rounded-md bg-black/25 border border-white/10 font-mono text-[10px] text-stone-400">
              {summary.singlesSummary}
            </span>
          )}
        </div>
      </div>
    );
  }

  // Compact secondary line for ML Strategy Coach / ranked candidate cards
  return (
    <div className="mt-1.5 pt-1.5 border-t border-white/10 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[10px] leading-snug">
      <span className="text-stone-400 font-medium shrink-0">
        After play (<span className="font-mono text-stone-200">{turnLabel}</span>
        {summary.regroupsCount > 0 && (
          <span className="text-emerald-300 font-semibold"> · regroups</span>
        )}
        ):
      </span>
      {visibleChips.map((chip, i) => (
        <span
          key={i}
          title={
            chip.isNewRegroup
              ? `Newly regrouped: ${chip.fullLabel}`
              : chip.isBomb
              ? `Preserved bomb: ${chip.fullLabel}`
              : chip.fullLabel
          }
          className={[
            'inline-flex items-center gap-0.5 px-1.5 py-px rounded border font-mono text-[10px]',
            chip.isBomb
              ? 'bg-amber-500/15 border-amber-400/40 text-amber-200 font-semibold'
              : chip.isNewRegroup
              ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200 font-semibold'
              : 'bg-white/5 border-white/10 text-stone-300',
          ].join(' ')}
        >
          {chip.isNewRegroup && <span className="text-emerald-300 font-bold">+</span>}
          {chip.label}
        </span>
      ))}
      {hiddenCount > 0 && <span className="font-mono text-stone-400">+{hiddenCount}</span>}
      {summary.singlesSummary && (
        <span className="font-mono text-stone-400">· {summary.singlesSummary}</span>
      )}
    </div>
  );
};
