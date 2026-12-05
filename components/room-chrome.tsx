"use client";

import { usePathname } from "next/navigation";
import { isStudioPath } from "@/lib/studio";

/**
 * Inside the app area (dashboard, practice, debriefs) the sidebar replaces the
 * marketing header and footer, so the room fits one screen with no scrolling.
 */
export default function RoomChrome() {
  const pathname = usePathname();
  if (!isStudioPath(pathname)) return null;

  return (
    <style>{`
      footer.footer { display: none; }
      main { padding-top: 0; }
    `}</style>
  );
}
