interface StatCardProps {
  label:     string;
  value:     string | number;
  sub?:      string;
  color?:    string;
  icon?:     string;
  pulse?:    boolean;
}

export default function StatCard({ label, value, sub, color = "#7dd3fc", icon, pulse }: StatCardProps) {
  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl px-4 py-3 flex items-center gap-3">
      {icon && (
        <span className="text-2xl">{icon}</span>
      )}
      <div>
        <div className="flex items-center gap-1.5">
          <span className="text-xl font-bold" style={{ color }}>
            {value}
          </span>
          {pulse && (
            <span className="w-2 h-2 rounded-full animate-pulse" style={{ background: color }} />
          )}
        </div>
        <div className="text-xs text-slate-500 leading-tight">{label}</div>
        {sub && <div className="text-xs mt-0.5" style={{ color }}>{sub}</div>}
      </div>
    </div>
  );
}
