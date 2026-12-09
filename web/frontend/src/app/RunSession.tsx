"use client";
import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from "react";

type Job = { label: string; stage: string; started: number };
type Session = { busy: boolean; start: (label: string) => boolean; stage: (stage: string) => void; finish: () => void };
const Context = createContext<Session | null>(null);
export function useRunSession() {
  const value = useContext(Context);
  if (!value) throw new Error("Missing run session");
  return value;
}
export function RunSession({ children }: { children: ReactNode }) {
  const lock = useRef(false);
  const [job, setJob] = useState<Job | null>(null);
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!job) return;
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - job.started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [job]);
  return <Context.Provider value={{ busy: !!job,
    start: label => {
      if (lock.current) return false;
      lock.current = true;
      setSeconds(0);
      setJob({ label, stage: "Preparing request…", started: Date.now() });
      return true;
    },
    stage: stage => setJob(job => job ? { ...job, stage } : null),
    finish: () => { lock.current = false; setJob(null); },
  }}>
    {job && <div role="status" className="sticky top-0 z-50 bg-primary-fixed text-on-primary-fixed border-b p-3 text-sm">
      <strong>{job.label}</strong> · {seconds}s elapsed — {job.stage}
      <p className="text-xs mt-1">You can browse results while this runs. Other run buttons are temporarily disabled. Backend progress percentages are unavailable.</p>
    </div>}
    {children}
  </Context.Provider>;
}
