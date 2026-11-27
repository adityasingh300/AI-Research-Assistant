import React from "react";

interface AgentGraphProps {
  workflowLog: string[];
  isProcessing?: boolean;
  editingApplied?: boolean;
}

const PIPELINE_STEPS = [
  { id: "research", label: "1. Research Agent", desc: "Vector retrieval" },
  { id: "summarize", label: "2. Summarizer Agent", desc: "Grounded synthesis" },
  { id: "critique", label: "3. Critic Agent", desc: "Gap & accuracy check" },
  { id: "edit", label: "4. Editor Agent", desc: "Polish or skip" },
];

export default function AgentGraph({
  workflowLog,
  isProcessing = false,
  editingApplied = false,
}: AgentGraphProps) {
  const joined = workflowLog.join(" ").toLowerCase();

  const isStepDone = (idx: number) => {
    const marker = `[${idx + 1}/4]`;
    return workflowLog.some((line) => line.includes(marker) && line.toLowerCase().includes("complete")) ||
      (idx === 3 && joined.includes("skipped"));
  };

  return (
    <div className="rounded-xl border border-slate-700 bg-slate-900/70 p-4 text-slate-100">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-sky-400">
          Multi-Agent LangGraph Pipeline
        </h3>
        {isProcessing && (
          <span className="text-xs text-amber-400 animate-pulse">Running...</span>
        )}
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-4">
        {PIPELINE_STEPS.map((step, idx) => {
          const done = isStepDone(idx);
          const skipped = idx === 3 && !editingApplied && joined.includes("skipped");
          return (
            <div
              key={step.id}
              className={`rounded-lg border p-2.5 text-xs ${
                done
                  ? "border-emerald-500/40 bg-emerald-500/10"
                  : "border-slate-700 bg-slate-800/70"
              }`}
            >
              <div className="font-semibold">
                {step.label} {done ? (skipped ? "(Skipped)" : "✓") : ""}
              </div>
              <div className="mt-0.5 text-slate-400">{step.desc}</div>
            </div>
          );
        })}
      </div>

      {workflowLog.length > 0 && (
        <ul className="mt-3 space-y-1 text-xs text-slate-300">
          {workflowLog.map((entry, index) => (
            <li key={index} className="truncate">
              • {entry}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
