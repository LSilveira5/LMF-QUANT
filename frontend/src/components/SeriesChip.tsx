import { seriesStyle, seriesColor } from "../lib/comparison";

/** The mark of a backtest in tables and lists: a short line in the colour (and dash) of its line in the charts, so the 9th and
 * 10th (same colour as the 1st and 2nd, dashed) never look like them. Decorative: the number next to it is the identifier. */
export function SeriesChip({ index }: { index: number }) {
  const st = seriesStyle(index);
  return (
    <svg aria-hidden width="18" height="10" viewBox="0 0 18 10" className="inline-block align-middle mr-1.5" focusable="false">
      <line x1="1" y1="5" x2="17" y2="5" stroke={seriesColor(index)} strokeWidth="3" strokeLinecap="butt" strokeDasharray={st.dashed ? "4 3" : undefined} />
    </svg>
  );
}
