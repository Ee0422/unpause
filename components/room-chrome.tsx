"use client";

import { usePathname } from "next/navigation";

/**
 * On /practice the room fits one screen with no scrolling and shows no
 * marketing chrome: the footer is hidden there.
 */
export default function RoomChrome() {
  const pathname = usePathname();
  const isRoom = pathname === "/practice";

  if (!isRoom) return null;

  return (
    <style>{`
      footer.footer { display: none; }
    `}</style>
  );
}
