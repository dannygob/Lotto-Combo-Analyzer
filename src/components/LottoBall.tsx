import React from 'react';
import { PoolKind } from '../types/lottery';

export interface LottoBallProps {
  number: number | string;
  kind?: PoolKind | 'primary' | 'bonus' | 'supplementary' | 'reintegro';
  variant?: 'primary' | 'bonus' | 'supplementary' | 'reintegro';
  size?: 'sm' | 'md' | 'lg';
  className?: string;
}

export const LottoBall: React.FC<LottoBallProps> = ({
  number,
  kind,
  variant,
  size = 'md',
  className = '',
}) => {
  const actualKind = kind || variant || 'primary';
  let kindClass = 'lotto-ball-primary';
  if (actualKind === 'bonus') {
    kindClass = 'lotto-ball-bonus';
  } else if (actualKind === 'supplementary') {
    kindClass = 'lotto-ball-supplementary';
  } else if (actualKind === 'reintegro') {
    kindClass = 'lotto-ball-reintegro';
  }

  let sizeClass = '';
  if (size === 'sm') sizeClass = 'lotto-ball-sm';
  if (size === 'lg') sizeClass = 'lotto-ball-lg';

  return (
    <span className={`lotto-ball ${kindClass} ${sizeClass} ${className}`} title={`Ball ${number}`}>
      {number}
    </span>
  );
};

