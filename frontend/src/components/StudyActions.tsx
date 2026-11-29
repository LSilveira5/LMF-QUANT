import { ObjectOrganization } from "./OrgPanel";
import { ReportButton } from "./ReportButton";

/** What every opened study offers: the HTML report (U2) and the user's own annotations (U3). */
export function StudyActions({ id }: { id: string }) {
  return (
    <div className="space-y-2 mb-4">
      <div className="flex flex-wrap items-start justify-end gap-2"><ReportButton kind="study" id={id} /></div>
      <ObjectOrganization type="research_run" id={id} title="Organização do estudo" />
    </div>
  );
}
