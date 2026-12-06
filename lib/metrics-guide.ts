export const OPEN_METRICS_GUIDE_EVENT = "unpause:open-metrics-guide";

export interface MetricGuideItem {
  id: string;
  group: "speaking" | "camera";
  name: string;
  shortHint: string;
  target: string;
  whatItIs: string;
  howToImprove: string;
}

export const METRICS_GUIDE: MetricGuideItem[] = [
  {
    id: "pace",
    group: "speaking",
    name: "Pace (WPM)",
    shortHint: "Words per minute",
    target: "125–165 WPM (> 180 is rushed, < 105 drags)",
    whatItIs: "How fast you speak in words per minute.",
    howToImprove:
      "Stop briefly at full stops and pause one beat after any number.",
  },
  {
    id: "fillers",
    group: "speaking",
    name: "Fillers",
    shortHint: "Um, uh, like, and repeats",
    target: "Under 3–5 per minute",
    whatItIs: "Extra sounds, crutch words (“like”, “so”), and repeated words.",
    howToImprove:
      "Stay silent for half a second when thinking instead of saying “um” or “uh”.",
  },
  {
    id: "pauses",
    group: "speaking",
    name: "Pauses",
    shortHint: "Mid-answer silences",
    target: "Under 1.5s mid-sentence",
    whatItIs: "Silent gaps of 1 second or longer inside an answer.",
    howToImprove:
      "Plan three beats first — problem, your action, result — so you never stall.",
  },
  {
    id: "fluency",
    group: "speaking",
    name: "Fluency",
    shortHint: "Overall smooth flow",
    target: "80+ / 100",
    whatItIs: "How smoothly your words flow without fillers, repeats, or stalls.",
    howToImprove:
      "Know the first verb of your next sentence before you start speaking.",
  },
  {
    id: "steadiness",
    group: "speaking",
    name: "Steadiness",
    shortHint: "Voice strength and tone",
    target: "80+ / 100 (even pitch, no trailing off)",
    whatItIs: "Whether your tone stays steady and doesn't fade out at sentence ends.",
    howToImprove:
      "Keep steady breath through the last three words of each sentence.",
  },
  {
    id: "clarity",
    group: "speaking",
    name: "Clarity",
    shortHint: "Clear speech and phrasing",
    target: "80+ / 100",
    whatItIs: "How clearly your words and complete sentences come across.",
    howToImprove:
      "Speak key technical terms cleanly and finish one thought before starting another.",
  },
  {
    id: "eye_contact",
    group: "camera",
    name: "Eye contact",
    shortHint: "Looking at camera lens",
    target: "75%+",
    whatItIs: "How often you look toward the camera lens while answering.",
    howToImprove:
      "Look straight at the lens when stating your result (try “Hide me”).",
  },
  {
    id: "composure",
    group: "camera",
    name: "Composure",
    shortHint: "Calm, natural expression",
    target: "80%+",
    whatItIs: "How relaxed or warm your face stays compared to your resting baseline.",
    howToImprove:
      "Relax your shoulders during the question and pause calmly before replying.",
  },
];

export function openMetricsGuide(metricId?: string): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(
    new CustomEvent(OPEN_METRICS_GUIDE_EVENT, {
      detail: { metricId: metricId ?? null },
    })
  );
}
