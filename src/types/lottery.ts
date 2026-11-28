export type PoolKind = 'primary' | 'bonus' | 'supplementary' | 'reintegro';

export interface Pool {
  pool_id: string;
  kind: PoolKind;
  minimum: number;
  maximum: number;
  numbers_drawn: number;
  allow_replacement: boolean;
}

export interface Ruleset {
  lottery_id: string;
  version: string;
  effective_from: string;
  effective_to?: string | null;
  pools: Pool[];
}

export interface Draw {
  draw_id: string | number;
  lottery_id: string;
  ruleset_version: string;
  draw_date: string;
  event_id: string;
  session?: string;
  draw_time?: string;
  pool_numbers: Record<string, number[]>;
  attributes?: Record<string, any>;
}

export interface Lottery {
  lottery_id: string;
  name: string;
  created_at: string;
}

export interface CsvSchemaProfile {
  lottery_id: string;
  ruleset_version: string;
  pool_columns: Record<string, string[]>;
  date_column: string | null;
  event_id_column: string | null;
  session_column: string | null;
  draw_time_column: string | null;
  allowed_attribute_columns: string[];
  ignored_columns: string[];
  chronological_order_confirmed: boolean;
}

export interface CsvInspectionResult {
  filename: string;
  rows: number;
  columns: string[];
  number_columns: string[];
  date_columns: string[];
  event_id_columns: string[];
  earliest_draw_date?: string;
  warning: string;
  suggested_format?: {
    minimum: number;
    maximum: number;
    numbers_drawn: number;
  };
  sample_rows: Record<string, any>[];
}

export interface Candidate {
  numbers: number[];
  bonusNumbers?: number[];
  complementaryNumber?: number;
  reintegro?: number;
  rank: number;
  score: number;
  model_implied_combination_probability: number;
  score_definition?: string;
  gaussianSumScore?: number;
  markovScore?: number;
  correlationScore?: number;
  densityScore?: number;
  parity?: string;
  sum?: number;
  bonusSum?: number;
}

export interface NumberDelayMetric {
  number: number;
  delay: number;
  maxHistoricalDelay: number;
  avgHistoricalDelay: number;
}

export interface SecondPoolMetrics {
  poolId: string;
  kind: PoolKind;
  numbersDrawn: number;
  minimum: number;
  maximum: number;
  totalDraws: number;
  frequencies: FrequencyMetric[];
  hotNumbers: number[];
  coldNumbers: number[];
  shannonEntropy: number;
  maxTheoreticalEntropy: number;
  redundancy: number;
  observedMean: number;
  theoreticalMean: number;
  observedStd: number;
  delays: NumberDelayMetric[];
}

export interface PoolPrediction {
  number_inclusion_probabilities: Record<string, number>;
  candidates: Candidate[];
}

export interface PredictionResult {
  status: 'research_prediction';
  event: {
    event_id: string;
    event_date: string;
    scheduled_at?: string;
    timezone?: string;
  };
  model_version: string;
  dataset_sha256: string;
  ruleset_version: string;
  model_metrics: Record<string, any>;
  pools: Record<string, PoolPrediction>;
  scientific_note: string;
}

export interface FrequencyMetric {
  number: number;
  count: number;
  frequency: number;
  expectedFrequency: number;
  zScore: number;
}

export interface ClusterAssignment {
  drawIndex: number;
  eventId: string;
  numbers: number[];
  sum: number;
  cluster: number;
}

export interface ClusterSummary {
  clusterId: number;
  size: number;
  percentage: number;
  meanSum: number;
  minSum: number;
  maxSum: number;
  centroid: number[];
}

export interface AssociationRuleItem {
  id: string;
  antecedents: number[];
  consequents: number[];
  support: number;
  confidence: number;
  lift: number;
}

export interface ModelTrainingDiagnostics {
  algorithm: string;
  trainSamples: number;
  iterationsOrTrees: number;
  paramCount: number;
  trainLogLoss: number;
  fitTimeMs: number;
}

export interface ModelMetricComparison {
  name: string;
  type: string;
  accuracy: number;
  logLoss: number;
  brierScore: number;
  ece: number;
  mce: number;
  sharpness: number;
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
  mape: number;
  partialMatch3: number;
  partialMatch4: number;
  partialMatch5: number;
  status: 'active' | 'candidate' | 'baseline';
  trainingDiagnostics?: ModelTrainingDiagnostics;
}

export interface CorrelationMatrixData {
  columns: string[];
  matrix: number[][];
}

export interface PearsonAnalysisMetrics {
  meanPairwiseCorrelation: number;
  maxPairwiseCorrelation: number;
  minPairwiseCorrelation: number;
  linearDependencyIndex: number;
  significantPairsCount: number;
  matrixData: CorrelationMatrixData;
}

export interface DifferentialItem {
  drawIndex: number;
  eventId: string;
  date: string;
  sum: number;
  differential: number;
  change: 'Up' | 'Down' | 'Same';
}

export interface InformationTheoreticMetrics {
  shannonEntropy: number;
  maxTheoreticalEntropy: number;
  entropyRatio: number;
  redundancy: number;
  kullbackLeiblerDivergence: number;
  jensenShannonDivergence: number;
  channelCapacity: number;
  conditionalEntropy: number;
  mutualInformation: number;
  spectralEntropy: number;
  regimeState: 'Estable (Baja varianza)' | 'Dinámico / Transición' | 'Caótico / Estocástico Puro';
  averageReturnDraws: number;
}

export interface StatisticalStructureMetrics {
  totalDraws: number;
  meanSum: number;
  medianSum: number;
  stdSum: number;
  varianceSum: number;
  skewness: number;
  kurtosis: number;
  minSum: number;
  maxSum: number;
  theoreticalMinSum: number;
  theoreticalMaxSum: number;
  theoreticalMeanSum: number;
  spaceReductionPercentage: number;
  differentials: {
    up: number;
    down: number;
    same: number;
    meanDiff: number;
    stdDiff: number;
  };
  histogram: { range: string; count: number; min: number; max: number; density: number; normalPdf: number }[];
  timeSeriesDiffs: DifferentialItem[];
}

export type IndividualModelId =
  | 'transformer'
  | 'xgboost'
  | 'lstm'
  | 'markov'
  | 'spectral_wave'
  | 'copula_flow'
  | 'dirichlet_poisson';

export interface IndividualModelResult {
  id: IndividualModelId;
  name: string;
  type: string;
  weight: number;
  accuracy: number;
  logLoss: number;
  brierScore: number;
  ece: number;
  sharpness: number;
  mae: number;
  rmse: number;
  r2: number;
  topNumbers: number[];
  probabilities: Record<number, number>;
  description: string;
  trainingDiagnostics?: ModelTrainingDiagnostics;
}

export interface PipelineStep1Features {
  startIndex: number;
  endIndex: number;
  sampleSize: number;
  driftDetected: boolean;
  driftScore: number;
  entropyRegime: string;
  temporalDensities: Record<number, number>;
  recentLags: Record<number, number>;
  averageReturnDraws: number;
}

export type EnsembleStrategy =
  | 'adaptive_brier'
  | 'stacking_elasticnet'
  | 'moe_regime'
  | 'hierarchical_residual'
  | 'deep_covariance_attention';

export interface PipelineStep3Ensemble {
  strategy: EnsembleStrategy;
  strategyName: string;
  strategyDescription: string;
  weights: Record<IndividualModelId, number>;
  fusedProbabilities: Record<number, number>;
  ensembleEntropy: number;
  effectiveParameters: number;
  shrinkageAlpha?: number;
  r2Score: number;
  r2Gain: number;
  mae: number;
  rmse: number;
  brierScore: number;
  logLoss: number;
  metaModelSummary: string;
  allStrategyMetrics?: Record<
    EnsembleStrategy,
    {
      r2Score: number;
      r2Gain: number;
      mae: number;
      rmse: number;
      brierScore: number;
      logLoss: number;
      accuracy: number;
      shrinkageAlpha?: number;
    }
  >;
  uniformBaseline?: {
    logLoss: number;
    brierScore: number;
    accuracy: number;
    mae: number;
    rmse: number;
  };
}

export interface PipelineStep4FilterFunnel {
  initialCandidates: number;
  passedBounds: number;
  passedGaussianSum: number;
  passedParity: number;
  passedConsecutives: number;
  passedClusters: number;
  finalCandidates: number;
  reductionRate: number;
}

export type CalibrationMethod = 'isotonic' | 'platt';

export interface ReliabilityBin {
  binConfidence: number;
  empiricalAccuracy: number;
  count: number;
}

export interface PipelineStep5Calibration {
  method: CalibrationMethod;
  eceBefore: number;
  eceAfter: number;
  brierBefore: number;
  brierAfter: number;
  calibrationGain: number;
  reliabilityCurve: ReliabilityBin[];
}

export interface PipelineStep6Report {
  timestamp: string;
  lotteryId: string;
  rulesetVersion: string;
  recommendedPrimaryNumbers: number[];
  recommendedBonusNumbers?: number[];
  recommendedComplementaryNumber?: number;
  recommendedReintegro?: number;
  overallProbability: number;
  confidenceScore: number;
  expectedValue: number;
  entropyIndex: number;
  summary: string;
}

export interface PipelinePoolExecution {
  poolId: string;
  poolKind: PoolKind;
  numbersDrawn: number;
  minimum: number;
  maximum: number;
  step1Features: PipelineStep1Features;
  step2Models: IndividualModelResult[];
  step3Ensemble: PipelineStep3Ensemble;
  step4Funnel: PipelineStep4FilterFunnel;
  step5Calibration: PipelineStep5Calibration;
  step6Report: PipelineStep6Report;
}

export interface FullPipelineExecutionResult {
  executionId: string;
  timestamp: string;
  lotteryId: string;
  ensembleStrategy?: EnsembleStrategy;
  primaryExecution: PipelinePoolExecution;
  secondaryExecution?: PipelinePoolExecution | null;
  complementaryExecution?: PipelinePoolExecution | null;
  reintegroExecution?: PipelinePoolExecution | null;
  combinedRecommendedCombo: {
    primary: number[];
    bonus?: number[];
    complementary?: number;
    reintegro?: number;
    jointProbability: number;
    jointConfidence: number;
  };
}

export interface HitRecord {
  id: string;
  drawId: string;
  drawDate: string;
  number: number;
  poolId: string;
  poolKind: PoolKind;
  assignedProbability: number;
  uniformProbability: number;
  probabilityRatio: number;
  rankInDraw: number;
  domainSize: number;
  percentile: number;
  wasInTopPredictedCombo: boolean;
}

export interface DrawBacktestResult {
  drawId: string;
  drawDate: string;
  actualPrimary: number[];
  actualSecondary?: number[];
  actualComplementary?: number;
  actualReintegro?: number;
  predictedPrimary: number[];
  predictedSecondary?: number[];
  primaryHits: number;
  secondaryHits: number;
  complementaryHit: boolean;
  reintegroHit: boolean;
  hitPrimaryNumbers: number[];
  hitSecondaryNumbers: number[];
  maxAssignedProb: number;
  meanAssignedProbForHits: number;
  top10HitsInDraw?: number;
  top12HitsInDraw?: number;
  top10Numbers?: number[];
  top12Numbers?: number[];
}

export interface DecileHitMetric {
  decile: number;
  decileLabel: string;
  minProb: number;
  maxProb: number;
  hitsCount: number;
  totalPredictionsInDecile: number;
  hitRate: number;
  expectedUniformRate: number;
  relativePerformance: number;
}

export interface QuintileBreakdown {
  quintile: number; // 5 = Top 20% más probable, 1 = Bottom 20% cola fría
  label: string;
  percentileRange: string;
  hitsCount: number;
  hitPercentage: number;
  shareOfNonTop20?: number;
  expectedRandomPercentage: number;
  relativeGain: number;
  classification: 'core_signal' | 'secondary_signal' | 'neutral_noise' | 'cold_tail' | 'black_swan';
}

export interface NonTop20Distribution {
  totalNonTop20Hits: number;
  nonTop20Share: number; // Porcentaje del total de aciertos que está fuera del Top 20% (ej. 46.2%)
  quintiles: QuintileBreakdown[];
  q4ShareOfRemaining: number; // % del remanente que está en Q4 (Medio-Alto)
  q3ShareOfRemaining: number; // % del remanente que está en Q3 (Neutro)
  q2ShareOfRemaining: number; // % del remanente que está en Q2 (Medio-Bajo)
  q1ShareOfRemaining: number; // % del remanente que está en Q1 (Cola Fría)
  blackSwanHitsCount: number;
  drawCompositionProfile: {
    avgTop20BallsPerDraw: number;
    avgNonTop20BallsPerDraw: number;
    pctDrawsWithAtLeast3Top20: number;
    top20CountHistogram: Record<number, number>;
    top20CountPercentages: Record<number, number>;
  };
}

export interface SubTierBreakdown {
  tierName: string;
  rankRangeLabel: string;
  minRank: number;
  maxRank: number;
  hitsCount: number;
  shareOfTotalHits: number;
  shareOfParentTier: number;
  presenceInDrawsPct: number;
  relativeGain: number;
  isSweetSpot?: boolean;
  isSafePruneZone?: boolean;
}

export interface ExtremaMicroStructure {
  top20SubTiers: SubTierBreakdown[];
  sweetSpotSummary: {
    recommendedBand: string;
    confidenceIndex: number;
    coverageInDrawsPct: number;
    explanation: string;
  };
  bottom20SubTiers: SubTierBreakdown[];
  pruningEfficiency: {
    prunedBallsCount: number;
    prunedDomainPct: number;
    retainedWinningBallsPct: number;
    sacrificedWinningBallsPct: number;
    combinatorialReductionPct: number;
    explanation: string;
  };
}

export interface HitPeriodBlock {
  periodIndex: number;
  periodLabel: string;
  startDate: string;
  endDate: string;
  drawsCount: number;
  drawsWith1PlusHit: number;
  drawsWith2PlusHit: number;
  hit1PlusRatePct: number;
  top10Hit1PlusCount: number;
  top10Hit1PlusPct: number;
  top12Hit1PlusCount: number;
  top12Hit1PlusPct: number;
  secondary1PlusCount: number;
  maxHitsInPeriod: number;
  totalPrimaryHits: number;
  status: 'hot' | 'normal' | 'cold';
}

export interface HitStreakEpisode {
  startDate: string;
  endDate: string;
  lengthDraws: number;
  totalPrimaryHits: number;
  maxHitsInSingleDraw: number;
  drawDates: string[];
}

export interface LastDrawAudit {
  drawId: string;
  drawDate: string;
  actualPrimary: number[];
  actualSecondary?: number[];
  predictedPrimary: number[];
  predictedSecondary?: number[];
  hitPrimaryNumbers: number[];
  hitSecondaryNumbers: number[];
  primaryHits: number;
  secondaryHits: number;
  top10Numbers: number[];
  top12Numbers: number[];
  top10Hits: number[];
  top12Hits: number[];
}

export interface HitPeriodTimelineItem {
  drawDate: string;
  drawId: string;
  primaryHits: number;
  secondaryHits: number;
  top12HitsCount: number;
  hitPrimaryNumbers: number[];
}

export interface HitPeriodAnalysis {
  drawsEvaluated: number;
  drawsWithAtLeast1Hit: number;
  singleTicket1PlusPct: number;
  zeroHitsCount: number;
  zeroHitsPct: number;
  theoreticalUniform1PlusPct: number;
  theoreticalUniformTop12Pct: number;
  top10AtLeast1HitPct: number;
  top12AtLeast1HitPct: number;
  secondaryAtLeast1HitPct: number;
  anyPoolAtLeast1HitPct: number;
  totalHitPeriods: number;
  avgHitPeriodLength: number;
  maxHitPeriodLength: number;
  totalZeroDroughts: number;
  avgZeroDroughtLength: number;
  maxZeroDroughtLength: number;
  currentStreakType: 'hit' | 'zero';
  currentStreakLength: number;
  probHitAfterZeroPct: number;
  probHitAfterHitPct: number;
  probHitAfter2ZerosPct: number;
  periodBlocks: HitPeriodBlock[];
  hitStreaks: HitStreakEpisode[];
  recentTimeline: HitPeriodTimelineItem[];
  lastDrawAudit: LastDrawAudit | null;
}

export interface BacktestStudyReport {
  lotteryId: string;
  lotteryName: string;
  drawsEvaluated: number;
  windowSize: number;
  ensembleStrategy: EnsembleStrategy;
  calibrationMethod: CalibrationMethod;
  maxPrimaryHits: number;
  maxSecondaryHits: number;
  bestDraw: DrawBacktestResult | null;
  primaryHitDistribution: Record<number, number>;
  secondaryHitDistribution: Record<number, number>;
  totalPrimaryHitsCount: number;
  allHitRecordsSortedByProb: HitRecord[];
  decileHitMetrics: DecileHitMetric[];
  top10PercentHitShare: number;
  top20PercentHitShare: number;
  top30PercentHitShare: number;
  nonTop20Distribution: NonTop20Distribution;
  extremaMicroStructure: ExtremaMicroStructure;
  reliabilityRatio: number;
  meanProbabilityOfHits: number;
  meanProbabilityOfNonHits: number;
  predictiveDiscriminantGain: number;
  hitPeriodAnalysis?: HitPeriodAnalysis;
}

export interface AlphaDualBandBall {
  number: number;
  bando: 'bando1' | 'bando2';
  subZone: 'alfa' | 'beta' | 'gamma' | 'banda_a' | 'banda_b' | 'banda_c';
  subZoneLabel: string;
  subZoneShort: string;
  rank: number;
  probability: number;
  normalizedProbabilityPct: number;
}

export interface AlphaAssertiveCombination {
  rank: number;
  primaryNumbers: number[];
  bonusNumbers?: number[];
  strategy: '3_top_2_ext' | '2_top_3_ext';
  ballsDetail: AlphaDualBandBall[];
  totalSum: number;
  theoreticalMeanSum: number;
  sumDeviation: number;
  sumZScore: number;
  parity: string;
  evenCount: number;
  oddCount: number;
  assertiveScore: number;
  logLikelihood: number;
  jointProbability: number;
  confidenceIndex: number;
  bando1Count: number;
  bando2Count: number;
  zoneFootprint: string;
}

export interface AlphaModelPerformanceMetrics {
  strategy: EnsembleStrategy;
  strategyName: string;
  r2Score: number;
  r2Gain: number;
  mae: number;
  rmse: number;
  brierScore: number;
  logLoss: number;
  eceBefore: number;
  eceAfter: number;
  calibrationGain: number;
  modelsBreakdown: IndividualModelResult[];
  uniformLogLoss?: number;
  uniformBrierScore?: number;
  allStrategyMetrics?: Record<
    EnsembleStrategy,
    {
      r2Score: number;
      r2Gain: number;
      mae: number;
      rmse: number;
      brierScore: number;
      logLoss: number;
      accuracy: number;
    }
  >;
}

export interface WheelingTicket {
  ticketIndex: number;
  numbers: number[];
  bonusNumbers?: number[];
  bando1Count: number;
  bando2Count: number;
  zoneFootprint: string;
  pairLiftAverage: number;
  ballsDetail: AlphaDualBandBall[];
}

export interface WheelingCoverageSystem {
  selectedNumbers: number[];
  guarantee: string;
  totalCandidatePairs: number;
  coveredPairsCount: number;
  coveragePercentage: number;
  tickets: WheelingTicket[];
  historicalPerformance: {
    drawsEvaluated: number;
    atLeast2HitsPct: number;
    atLeast3HitsPct: number;
    atLeast4HitsPct: number;
    maxHitsInSingleDraw: number;
  };
  averagePairLift: number;
}

export interface CooccurringPairItem {
  pair: [number, number];
  lift: number;
  jointCount: number;
  label: string;
  pValues: [number, number];
}

export interface AlphaDualBandResult {
  lotteryId: string;
  lotteryName: string;
  strategy: '3_top_2_ext' | '2_top_3_ext';
  generatedAt: string;
  totalHistoricalDraws: number;
  theoreticalMeanSum: number;
  theoreticalStdSum: number;
  bando1Balls: {
    alfa: AlphaDualBandBall[];
    beta: AlphaDualBandBall[];
    gamma: AlphaDualBandBall[];
  };
  bando2Balls: {
    bandaA: AlphaDualBandBall[];
    bandaB: AlphaDualBandBall[];
    bandaC: AlphaDualBandBall[];
  };
  mostAssertiveCombo: AlphaAssertiveCombination | null;
  topCandidateCombos: AlphaAssertiveCombination[];
  bando1HitSharePct: number;
  bando2HitSharePct: number;
  prunedDomainCount: number;
  modelMetrics: AlphaModelPerformanceMetrics;
  wheelingSystem?: WheelingCoverageSystem;
  topCooccurringPairs?: CooccurringPairItem[];
}

export type CycleRegime = 'signal' | 'mixed' | 'noise';

export interface BallGapBucketComparison {
  gapBucket: string;
  minGap: number;
  maxGap: number;
  observedCount: number;
  observedPct: number;
  geometricPct: number;
}

export interface BallCycleDiagnostic {
  number: number;
  hitsCount: number;
  empiricalRate: number;
  theoreticalRate: number;
  recentGaps: number[];
  allGapsCount: number;
  meanGap: number;
  theoreticalMeanGap: number;
  stdGap: number;
  estimatedPeriod: number;
  dominantSpectralPeriod: number;
  currentLag: number;
  phase: number;
  cvRatio: number;
  gapEntropyRatio: number;
  spectralSnr: number;
  permutationPValue: number;
  fdrQValue: number;
  half1Period: number;
  half2Period: number;
  splitHalfStability: number;
  regime: CycleRegime;
  histogramComparison: BallGapBucketComparison[];
}

export interface SynchronizedNumberPair {
  a: number;
  b: number;
  synchrony: number;
  phaseAlignment: number;
  periodSimilarity: number;
  cycleDiff: number;
}

export interface CrossNumberSynchronySummary {
  domainSize: number;
  numbers: number[];
  cycleSimilarityMatrix: number[][];
  meanAbsSynchrony: number;
  repetitionIndex: number;
  globalRegime: CycleRegime;
  signalBallsCount: number;
  mixedBallsCount: number;
  noiseBallsCount: number;
  fdrSignificantCount: number;
  maxPair: SynchronizedNumberPair | null;
  topPairs: SynchronizedNumberPair[];
}

export interface DrawSumDistributionBin {
  label: string;
  minSum: number;
  maxSum: number;
  midSum: number;
  count: number;
  observedPct: number;
  gaussianPct: number;
  inRange: boolean;
}

export interface DrawSumDistributionStats {
  drawsCount: number;
  meanSum: number;
  stdSum: number;
  theoreticalMeanSum: number;
  theoreticalStdSum: number;
  medianSum: number;
  minObservedSum: number;
  maxObservedSum: number;
  q10Sum: number;
  q25Sum: number;
  q75Sum: number;
  q90Sum: number;
  sigmaBand: number;
  rangeMin: number;
  rangeMax: number;
  inBandPct: number;
  lastDrawSum: number | null;
  lastDrawSumZ: number | null;
  bins: DrawSumDistributionBin[];
}

export interface RegimeSegmentationInfo {
  applied: boolean;
  totalRawDraws: number;
  activeDraws: number;
  trimmedDraws: number;
  regimeStartDate: string | null;
  reason: string;
}

export interface CycleAnalysisSnapshot {
  lotteryId: string;
  poolId: string;
  poolKind: PoolKind;
  minimum: number;
  maximum: number;
  numbersDrawn: number;
  drawsAnalyzed: number;
  theoreticalRate: number;
  theoreticalMeanGap: number;
  theoreticalCv: number;
  regimeInfo: RegimeSegmentationInfo;
  sumDistribution: DrawSumDistributionStats;
  pairLiftMatrix: number[][];
  ballDiagnostics: BallCycleDiagnostic[];
  synchrony: CrossNumberSynchronySummary;
}

export interface CycleNetConfig {
  lookbackDraws: number;
  gapSeqLen: number;
  hiddenDim: number;
  attentionHeads: number;
  epochs: number;
  learningRate: number;
  l2Decay: number;
  noiseSnrThreshold: number;
  sumSigmaBand: number;
  maxConsecutives: number;
  maxTicketOverlap: number;
  portfolioSize: number;
  selectionMode: 'wheeling' | 'diversified';
  antiPopularityWeight: number;
  baggingSeeds: number;
  autoRegimeSegmentation: boolean;
  earlyStoppingPatience: number;
  applyStructuralFilters: boolean;
}

export interface CycleNetEpochMetric {
  epoch: number;
  trainLogLoss: number;
  valLogLoss: number;
  valBrier: number;
  uniformLogLoss: number;
}

export interface CycleNetBallPrediction {
  number: number;
  rawLogit: number;
  probability: number;
  normalizedSharePct: number;
  phaseScore: number;
  lowNoiseWeight: number;
  attentionBoost: number;
  jointScore: number;
  topAttentionPartners: { partner: number; weight: number }[];
}

export interface CycleNetCandidateCombo {
  rank: number;
  numbers: number[];
  bonusNumbers?: number[];
  jointScore: number;
  meanProb: number;
  meanPhase: number;
  meanSnr: number;
  meanAttentionSynergy: number;
  meanPairLift: number;
  maxConsecRun: number;
  decadesCovered: number;
  antiPopularityScore: number;
  popularityRiskScore: number;
  birthdayCount: number;
  sum: number;
  sumZScore: number;
  inSumRange: boolean;
  sumRangeMin: number;
  sumRangeMax: number;
  parity: string;
  reasons: string[];
}

export interface CycleNetPortfolioCoverage {
  portfolioSize: number;
  selectionMode: 'wheeling' | 'diversified';
  blockSize: number;
  blockNumbers: number[];
  pairCoveragePct: number;
  tripleCoveragePct: number;
  guarantee2IfKPct: number;
  guarantee3IfKPct: number;
  uniqueBallsUsed: number;
  avgAntiPopularityScore: number;
}

export interface ManualTicketAuditResult {
  numbers: number[];
  isValid: boolean;
  validationError: string | null;
  sum: number;
  sumZScore: number;
  inSumRange: boolean;
  sumRangeMin: number;
  sumRangeMax: number;
  parity: string;
  decadesCovered: number;
  maxConsecRun: number;
  birthdayCount: number;
  endingDigitRepeats: number;
  arithmeticPatternCount: number;
  antiPopularityScore: number;
  popularityRiskScore: number;
  evLabel: 'EV Alto (Poco jugado)' | 'EV Equilibrado' | 'EV Bajo (Combinación muy popular)';
  meanPairLift: number;
  meanPhase: number;
  meanProb: number | null;
  lowNoiseCount: number;
  strengths: string[];
  warnings: string[];
}

export interface CycleNetOosTicketBacktest {
  drawsTested: number;
  avgHitsPerDraw: number;
  theoreticalAvgHits: number;
  atLeast1HitPct: number;
  theoreticalAtLeast1HitPct: number;
  atLeast2HitsPct: number;
  theoreticalAtLeast2HitsPct: number;
  top10CapturePct: number;
  theoreticalTop10Pct: number;
  maxHitsInDraw: number;
  bestDrawDate: string | null;
  portfolioBestAvgHits: number;
  portfolioAtLeast2Pct: number;
  portfolioAtLeast3Pct: number;
  portfolioMaxHitsInDraw: number;
  hitDistribution: { hits: number; count: number; pct: number; theoreticalPct: number }[];
}

export interface CycleNetTrainingResult {
  lotteryId: string;
  poolId: string;
  poolKind: PoolKind;
  minimum: number;
  maximum: number;
  numbersDrawn: number;
  drawsUsed: number;
  trainDraws: number;
  valDraws: number;
  paramCount: number;
  fitTimeMs: number;
  bestEpoch: number;
  earlyStopped: boolean;
  baggingSeeds: number;
  regimeInfo: RegimeSegmentationInfo;
  calibrationTemperature: number;
  valEce: number;
  epochHistory: CycleNetEpochMetric[];
  finalValLogLoss: number;
  finalValBrier: number;
  finalValTopKAccuracy: number;
  uniformBaselineLogLoss: number;
  uniformBaselineBrier: number;
  uniformBaselineTopKAccuracy: number;
  ensembleBenchmark: {
    name: string;
    logLoss: number;
    brierScore: number;
  } | null;
  globalNoiseVerdict: CycleRegime;
  noiseFloorRatio: number;
  attentionMatrix: number[][];
  ballPredictions: CycleNetBallPrediction[];
  candidateCombos: CycleNetCandidateCombo[];
  portfolioCoverage?: CycleNetPortfolioCoverage;
  oosTicketBacktest: CycleNetOosTicketBacktest;
  coupledSecondaryPool?: {
    poolId: string;
    poolKind: PoolKind;
    numbers: number[];
    rotatedCombos?: number[][];
    meanProb: number;
  } | null;
}




