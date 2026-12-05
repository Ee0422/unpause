import StudioSidebar from "@/components/studio-sidebar";

/** The signed-in app area: a persistent sidebar beside Dashboard, Practice and Past debriefs. */
export default function StudioLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="studio">
      <StudioSidebar />
      <div className="studio-main">{children}</div>
    </div>
  );
}
