// Real API payloads of the comparison endpoints (generated from the backend code; identical copies live in
// backend/tests/fixtures/comparison, guarded by a test). Each fixture is checked against the TS types of api/comparison.ts at
// COMPILE time (`satisfies Widen<T>`: a field the type requires and the payload lacks fails tsc) and at run time (contract tests).
// Test support only: nothing in the app imports this file.
import type { BacktestComparison } from "../api/comparison";
import type { Job } from "../api/client";
import type { ResearchRunSummary } from "../api/types";

import comparable from "./__fixtures__/comparison/comparison_comparable.json";
import caveat from "./__fixtures__/comparison/comparison_caveat_no_period_data.json";
import notComparable from "./__fixtures__/comparison/comparison_not_comparable.json";
import noBenchmarkSamplesDiffer from "./__fixtures__/comparison/comparison_no_benchmark_samples_differ.json";
import study from "./__fixtures__/comparison/study_comparison.json";
import studyAfterDelete from "./__fixtures__/comparison/study_comparison_after_delete.json";
import study409 from "./__fixtures__/comparison/study_comparison_409.json";
import jobDownloading from "./__fixtures__/comparison/job_downloading.json";
import jobBacktest from "./__fixtures__/comparison/job_backtest.json";
import jobSucceeded from "./__fixtures__/comparison/job_succeeded.json";
import jobFailedCandidate from "./__fixtures__/comparison/job_failed_candidate.json";
import job422Common from "./__fixtures__/comparison/job_422_common_config.json";
import job422Candidate from "./__fixtures__/comparison/job_422_candidate_field.json";
import job422Duplicate from "./__fixtures__/comparison/job_422_duplicate.json";
import job422Unknown from "./__fixtures__/comparison/job_422_unknown_strategy.json";
import researchRow from "./__fixtures__/comparison/research_list_row.json";

/** The type with every string literal widened to `string` (JSON imports have no literal types). Required fields stay required. */
export type Widen<T> = T extends string ? string : T extends ReadonlyArray<infer U> ? Array<Widen<U>>
  : T extends object ? { [K in keyof T]: Widen<T[K]> } : T;

/** Fields the normalisation of the fixtures turned into placeholder strings (ids, timestamps, durations). */
type StudyExtras = { research_run_id: string; name: string | null; missing_backtest_ids: string[]; missing_note: string | null };

export const comparisonFixtures = {
  comparable: comparable satisfies Widen<BacktestComparison> as unknown as BacktestComparison,
  caveat: caveat satisfies Widen<BacktestComparison> as unknown as BacktestComparison,
  notComparable: notComparable satisfies Widen<BacktestComparison> as unknown as BacktestComparison,
  noBenchmarkSamplesDiffer: noBenchmarkSamplesDiffer satisfies Widen<BacktestComparison> as unknown as BacktestComparison,
  study: study satisfies Widen<BacktestComparison & StudyExtras> as unknown as BacktestComparison & StudyExtras,
  studyAfterDelete: studyAfterDelete satisfies Widen<BacktestComparison & StudyExtras> as unknown as BacktestComparison & StudyExtras,
};

export const jobFixtures = {
  downloading: jobDownloading satisfies Widen<Job> as unknown as Job,
  backtest: jobBacktest satisfies Widen<Job> as unknown as Job,
  succeeded: jobSucceeded satisfies Widen<Job> as unknown as Job,
  failedCandidate: jobFailedCandidate satisfies Widen<Job> as unknown as Job,
};

/** `{status_code, body}` of an error answer (the body as `request()` reads it). */
export interface ErrorFixture { status_code: number; body: Record<string, unknown> }
export const errorFixtures = {
  study409: study409 as ErrorFixture,
  common422: job422Common as ErrorFixture,
  candidate422: job422Candidate as ErrorFixture,
  duplicate422: job422Duplicate as ErrorFixture,
  unknown422: job422Unknown as ErrorFixture,
};

type RowShape = Widen<Omit<ResearchRunSummary, "created_at" | "duration_ms">> & { created_at: string; duration_ms: string };
export const researchRowFixture = researchRow satisfies RowShape as unknown as ResearchRunSummary;
