import React from 'react';
import { Card, LevelRank } from '@shared/types';
import { isWildCard, RANK_NAMES, SUIT_SYMBOLS } from '@shared/rules';

interface PlayingCardProps {
  card: Card;
  level: LevelRank;
  selected?: boolean;
  highlighted?: boolean;
  disabled?: boolean;
  size?: 'xs' | 'sm' | 'md' | 'lg';
  /** 'tile' = normal card; 'fan' = horizontal overlap; 'stack' = authentic Guan Dan vertical rank column */
  layout?: 'tile' | 'fan' | 'stack';
  overlap?: boolean;
  overlapPx?: number;
  stackIndex?: number;
  onClick?: () => void;
}

const SIZE_CLASSES: Record<NonNullable<PlayingCardProps['size']>, string> = {
  xs: 'w-10 h-14 text-[11px] rounded-md',
  sm: 'w-12 h-[70px] text-xs rounded-lg',
  md: 'w-[58px] h-[84px] text-sm rounded-lg',
  lg: 'w-[72px] h-[102px] text-base rounded-xl',
};

export const PlayingCard: React.FC<PlayingCardProps> = ({
  card,
  level,
  selected = false,
  highlighted = false,
  disabled = false,
  size = 'md',
  layout = 'tile',
  overlap = false,
  overlapPx,
  stackIndex = 0,
  onClick,
}) => {
  const wild = isWildCard(card, level);
  const isLevel = card.rank === level;
  const isRJ = card.rank === 16;
  const isBJ = card.rank === 15;
  const isRed = card.suit === 'H' || card.suit === 'D' || isRJ;

  const rankLabel = isRJ ? 'RJ' : isBJ ? 'BJ' : RANK_NAMES[card.rank];
  const suitSym = isRJ || isBJ ? '★' : SUIT_SYMBOLS[card.suit];

  const baseStyle: React.CSSProperties = {};
  if (layout === 'stack' && stackIndex > 0) {
    // Expose 30px of the card header above so rank, suit, and WILD/LV tag are 100% readable!
    baseStyle.marginTop = '-64px';
  } else if (overlap) {
    const px =
      overlapPx !== undefined
        ? overlapPx
        : size === 'lg'
        ? 24
        : size === 'md'
        ? 18
        : 12;
    baseStyle.marginLeft = `-${px}px`;
  }

  const surfaceClass = wild
    ? 'bg-gradient-to-br from-[#fff8e1] via-[#ffefba] to-[#f8db8c] border-amber-500 card-wild-glow'
    : isRJ
    ? 'bg-gradient-to-br from-[#fff5f5] via-[#ffe6e6] to-[#ffd4d4] border-rose-400 card-shadow'
    : isBJ
    ? 'bg-gradient-to-br from-[#f8f9fb] via-[#eceff5] to-[#dde3ee] border-slate-400 card-shadow'
    : isLevel
    ? 'bg-gradient-to-br from-[#f4fff9] via-[#e7f9ef] to-[#d5f2e3] border-emerald-500/80 card-shadow'
    : 'bg-gradient-to-br from-[#ffffff] to-[#f4efe4] border-stone-300 card-shadow';

  const inkClass = isRed ? 'text-rose-700' : 'text-slate-900';

  // --- VERTICAL STACK LAYOUT (Authentic Guan Dan Column Card) ---
  if (layout === 'stack') {
    return (
      <button
        type="button"
        disabled={disabled}
        onClick={onClick}
        style={baseStyle}
        className={[
          'relative select-none w-[70px] h-[94px] rounded-xl border text-left transition-all duration-150 shrink-0 flex flex-col justify-between overflow-hidden',
          surfaceClass,
          selected
            ? 'ring-[3px] ring-amber-400 -translate-y-1.5 shadow-lg shadow-amber-500/40'
            : highlighted
            ? 'ring-2 ring-emerald-400'
            : 'hover:-translate-y-0.5',
          onClick && !disabled ? 'cursor-pointer' : 'cursor-default',
          disabled ? 'opacity-65' : '',
        ].join(' ')}
      >
        {/* Top 30px header bar: ALWAYS 100% visible in vertical stacks! */}
        <div
          className={[
            'w-full px-1.5 pt-1.5 pb-1 flex items-center justify-between gap-0.5 leading-none transition-colors',
            selected ? 'bg-amber-400/35' : '',
          ].join(' ')}
        >
          <div className={`flex items-center gap-0.5 font-extrabold ${inkClass}`}>
            <span className="text-[14px] tracking-tight">{rankLabel}</span>
            <span className="text-[13px]">{suitSym}</span>
          </div>

          {selected ? (
            <span className="px-1 py-[2px] rounded bg-amber-500 text-[8px] font-black text-jade-950 leading-none shadow-sm">
              ✓
            </span>
          ) : wild ? (
            <span className="px-1 py-[2px] rounded bg-amber-700 text-[7px] font-extrabold tracking-wide text-amber-50 leading-none">
              WILD
            </span>
          ) : isLevel ? (
            <span className="px-1 py-[2px] rounded bg-emerald-700 text-[7px] font-extrabold tracking-wide text-amber-200 leading-none">
              LV
            </span>
          ) : null}
        </div>

        {/* Center suit artwork (visible on the front/bottom card of the column) */}
        <div
          className={[
            'flex-1 flex items-center justify-center pointer-events-none pb-1.5',
            isRed ? 'text-rose-600/85' : 'text-slate-800/85',
          ].join(' ')}
        >
          {isRJ || isBJ ? (
            <div className="flex flex-col items-center">
              <span className="text-2xl leading-none">{isRJ ? '♛' : '♚'}</span>
              <span className="text-[8px] tracking-widest font-extrabold uppercase opacity-80 mt-0.5">
                {isRJ ? 'RED' : 'BLK'}
              </span>
            </div>
          ) : (
            <span className="text-3xl leading-none opacity-85">{suitSym}</span>
          )}
        </div>
      </button>
    );
  }

  // --- TILE & HORIZONTAL FAN LAYOUT (Never covers rank or suit!) ---
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      style={baseStyle}
      className={[
        'relative select-none flex flex-col justify-between p-1.5 text-left transition-all duration-150 shrink-0 border overflow-hidden',
        SIZE_CLASSES[size],
        surfaceClass,
        selected ? '-translate-y-3 ring-[2.5px] ring-amber-400 shadow-lg shadow-amber-500/30' : '',
        highlighted && !selected ? '-translate-y-1.5 ring-2 ring-emerald-400' : '',
        onClick && !disabled ? 'cursor-pointer hover:-translate-y-2' : 'cursor-default',
        disabled ? 'opacity-65' : '',
      ].join(' ')}
    >
      {/* Top-left rank & suit: ALWAYS 100% unobstructed */}
      <div className={`flex flex-col items-center leading-none font-extrabold w-fit z-10 ${inkClass}`}>
        <span className={size === 'xs' ? 'text-[11px]' : size === 'sm' ? 'text-[13px]' : 'text-[15px]'}>
          {rankLabel}
        </span>
        <span className={size === 'xs' ? 'text-[11px]' : size === 'sm' ? 'text-xs' : 'text-sm'}>
          {suitSym}
        </span>
      </div>

      {/* Center artwork */}
      <div
        className={[
          'absolute inset-0 flex items-center justify-center pointer-events-none',
          isRed ? 'text-rose-600/80' : 'text-slate-800/80',
        ].join(' ')}
      >
        {isRJ || isBJ ? (
          <div className="flex flex-col items-center translate-x-1">
            <span className={size === 'lg' ? 'text-2xl' : size === 'md' ? 'text-xl' : 'text-base'}>
              {isRJ ? '♛' : '♚'}
            </span>
            {size !== 'xs' && size !== 'sm' && (
              <span className="text-[8px] tracking-widest font-bold uppercase opacity-80">
                {isRJ ? 'RED' : 'BLK'}
              </span>
            )}
          </div>
        ) : (
          <span
            className={
              size === 'lg'
                ? 'text-3xl opacity-80 translate-x-1 translate-y-1'
                : size === 'md'
                ? 'text-2xl opacity-75 translate-x-1 translate-y-1'
                : 'text-sm opacity-65 translate-x-1 translate-y-1.5'
            }
          >
            {suitSym}
          </span>
        )}
      </div>

      {/* Bottom row: WILD / LV badge neatly placed at bottom-left (NEVER covers top-left rank!) */}
      <div className="w-full flex items-end justify-between z-10">
        {wild ? (
          <span className="px-1 py-[2px] rounded bg-amber-700 text-[7px] font-extrabold tracking-wider text-amber-50 leading-none">
            WILD
          </span>
        ) : isLevel ? (
          <span className="px-1 py-[2px] rounded bg-emerald-700 text-[7px] font-extrabold text-amber-200 leading-none">
            LV
          </span>
        ) : (
          <span />
        )}

        {size !== 'xs' && size !== 'sm' && (
          <span className={`text-[10px] leading-none font-bold rotate-180 opacity-75 ${inkClass}`}>
            {rankLabel}
          </span>
        )}
      </div>
    </button>
  );
};

export const CardBack: React.FC<{ count?: number; small?: boolean }> = ({ count, small }) => (
  <div
    className={[
      'relative rounded-lg border border-amber-400/50 bg-gradient-to-br from-[#7c1515] via-[#560c0c] to-[#320606] flex items-center justify-center shadow-md',
      small ? 'w-8 h-11' : 'w-11 h-16',
    ].join(' ')}
  >
    <div className="inset-1 absolute rounded border border-amber-300/30 pointer-events-none" />
    {count !== undefined ? (
      <span className="font-mono font-bold text-amber-200 text-xs">{count}</span>
    ) : (
      <span className="text-amber-300/70 text-xs font-display">掼</span>
    )}
  </div>
);
