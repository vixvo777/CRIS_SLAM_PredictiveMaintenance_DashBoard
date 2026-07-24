import { HealthStatus } from "@/types";
import { STATUS_BG } from "@/lib/health";

export default function StatusBadge({ status }: { status: HealthStatus }) {
  return (
    <span className={`text-xs font-semibold px-2 py-0.5 rounded-full border ${STATUS_BG[status]}`}>
      {status}
    </span>
  );
}
